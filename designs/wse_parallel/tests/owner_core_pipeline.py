"""Run a complete owner-local kernel on one real SuperScalar core."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from compressor_graph import pool_norm_source, projection_source
from engram_graph import gate_source, rows_unpack_source
from index_graph import (
    all_positions_source,
    apply_candidate_source,
    candidate_source,
    decode_score_source,
    reduce_score_source,
    score_reduce_source,
)
from local_fused_probe import build
from lm_head_graph import lm_head_source, output_norm_source, pack_bf16_vocabulary_rows
from mhc_graph import (
    coefficient_rms_source,
    coefficient_shard_source,
    post_source,
    pre_norm_source,
)
from moe_graph import combine_source
from packed_kv_pipeline import GraphLowering
from partition_graph import export
from quant_pipeline import oracle, packed_oracle
from token_graph import token_merge_source, token_shard_source


def combine_fixture(rng):
    hidden = 5120
    source, out = combine_source(hidden)
    data = {}
    accumulator = np.zeros((1, hidden), np.float32)
    for i, name in enumerate([f"routed{i}" for i in range(6)] + ["shared"]):
        values = rng.standard_normal((1, hidden), dtype=np.float32) * (2 ** (i - 4))
        values = oracle(values, "BF16")
        data[name] = packed_oracle(values, "BF16")
        accumulator += values
    return source, out, data, packed_oracle(accumulator, "BF16"), {"hidden": hidden}


def unpack_fixture(rng):
    rows, cols = 24, 256
    source, out, constants = rows_unpack_source(rows, cols)
    weight = rng.standard_normal((rows, cols), dtype=np.float32) * 17
    scale = rng.integers(110, 132, (rows, cols // 32), np.uint8)
    data = {
        "packed_rows": packed_oracle(weight, "FP8E4M3FN"),
        "row_scales": scale.tobytes(),
        **{name: np.asarray(values, np.float32) for name, values in constants.items()},
    }
    rounded = oracle(weight, "FP8E4M3FN").reshape(rows, cols // 32, 32)
    decoded = np.ldexp(rounded, scale[..., None].astype(np.int32) - 127)
    return (
        source,
        out,
        data,
        packed_oracle(decoded, "BF16"),
        {"rows": rows, "columns": cols},
    )


def engram_gate_fixture(rng, hidden):
    eps = 1e-20
    source, out = gate_source(hidden, eps)
    residual = rng.integers(-31, 32, (4, hidden)).astype(np.float32) / 64
    keys = rng.integers(-31, 32, (4, hidden)).astype(np.float32) / 64
    # Exercise both signs and an exactly-zero dot at the clamp floor.
    direction = np.array([[1], [-1], [0]], np.float32)
    keys[:3] = direction * abs(keys[:3]) * np.sign(residual[:3])
    value = rng.integers(-25, 26, (1, hidden)).astype(np.float32) / 128
    qw, kw = (
        rng.integers(8, 25, (4, hidden)).astype(np.float32) / 16 for _ in range(2)
    )
    h, k = (x.astype(np.float64) for x in (residual, keys))
    rstd = 1 / np.sqrt((np.mean(h**2, axis=1) + eps) * (np.mean(k**2, axis=1) + eps))
    dot = np.sum(h * qw * kw * k, axis=1) * (hidden**-0.5 * rstd)
    signed = np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)
    update = h + value / (1 + np.exp(-signed[:, None]))
    data = {
        "residual": packed_oracle(residual, "BF16"),
        "projected_keys": packed_oracle(keys, "BF16"),
        "projected_value": packed_oracle(value, "BF16"),
        "q_weight": packed_oracle(qw, "BF16"),
        "k_weight": packed_oracle(kw, "BF16"),
        "zero": np.zeros((4, 1), np.float32),
    }
    return (
        source,
        out,
        data,
        packed_oracle(update.astype(np.float32), "BF16"),
        {"hidden": hidden, "norm_eps": eps},
        "<u2",
    )


def compressor_fixture(rng, hidden, kernel):
    if kernel.startswith("compressor-pool") or kernel == "query-norm":
        ratio = 1 if kernel == "query-norm" else int(kernel[-1])
        width, eps = (hidden if kernel == "query-norm" else 512), 1e-20
        source, out = pool_norm_source(width, ratio, eps)
        values = rng.integers(-31, 32, (ratio, width)).astype(np.float32) / 32
        gamma = rng.integers(16, 49, (1, width)).astype(np.float32) / 32
        data = {"gamma": packed_oracle(gamma, "BF16")}
        if ratio == 2:
            scores = rng.integers(-96, 97, values.shape).astype(np.float32) / 16
            exp = np.exp(scores.astype(np.float64) - scores.max(0))
            mixed = np.sum(values * (exp / exp.sum(0)), axis=0, keepdims=True)
            data.update(values=values, scores=scores)
            values = oracle(mixed.astype(np.float32), "BF16")
        else:
            data["projection"] = packed_oracle(values, "BF16")
        fp = values.astype(np.float64)
        expected = (fp * gamma) / np.sqrt(np.mean(fp**2, axis=1, keepdims=True) + eps)
        return (
            source,
            out,
            data,
            packed_oracle(expected.astype(np.float32), "BF16"),
            {"width": width, "ratio": ratio},
            "<u2",
        )
    _, _, columns, dtype = kernel.split("-")
    columns = int(columns)
    source, out = projection_source(hidden, columns, dtype.upper())
    x = rng.integers(-15, 16, (1, hidden)).astype(np.float32) / 32
    weights = rng.integers(-19, 20, (hidden, columns)).astype(np.float32) / 64
    expected = (x.astype(np.float64) @ weights.astype(np.float64)).astype("<f4")
    data = {
        "hidden": packed_oracle(x, "BF16"),
        "weights": packed_oracle(weights, "BF16"),
    }
    encoded = packed_oracle(expected, "BF16") if dtype == "bf16" else expected.tobytes()
    return (
        source,
        out,
        data,
        encoded,
        {"hidden": hidden, "columns": columns, "output_dtype": dtype},
        "<u2" if dtype == "bf16" else "<f4",
    )


def index_fixture(rng, kernel, count):
    if kernel in ("index-dot", "index-score-reduce"):
        build_scores = (
            decode_score_source if kernel == "index-dot" else score_reduce_source
        )
        graph, source, out = build_scores(count)
        data = {}
        values = {}
        for name, rows in (("q", 32), ("key", count)):
            # Representable E2M1 values. Use distinct per-32 exponents.
            matrix = rng.integers(-6, 7, (rows, 128)).astype(np.float32) / 2
            encoded = rng.integers(123, 128, (rows, 4), dtype=np.uint8)
            data[name + "_packed"] = packed_oracle(matrix, "FP4")
            data[name + "_scales"] = encoded.tobytes()
            rounded = oracle(matrix, "FP4").reshape(rows, 4, 32)
            values[name] = np.ldexp(
                rounded, encoded[..., None].astype(np.int32) - 127
            ).reshape(rows, 128)
        expected = values["q"].astype(np.float64) @ values["key"].astype(np.float64).T
        if kernel == "index-score-reduce":
            weights = rng.integers(-59, 60, (32, 1)).astype(np.float32) / 32
            data["weights"] = packed_oracle(weights, "BF16")
            dots = oracle(expected.astype(np.float32), "BF16")
            expected = oracle(np.maximum(dots, 0) * (weights / 64), "BF16").sum(
                axis=0, dtype=np.float64
            )
        dtype = "<u2"
    elif kernel == "index-reduce":
        graph, source, out = reduce_score_source(count)
        scores = rng.integers(-151, 152, (32, count)).astype(np.float32) / 64
        weights = rng.integers(-59, 60, (32, 1)).astype(np.float32) / 32
        data = {
            "scores": packed_oracle(scores, "BF16"),
            "weights": packed_oracle(weights, "BF16"),
        }
        expected = oracle(np.maximum(scores, 0) * (weights / 64), "BF16").sum(
            axis=0, dtype=np.float64
        )
        dtype = "<u2"
    elif kernel == "index-candidate":
        graph, source, out = candidate_source(count)
        scores = rng.integers(-15, 16, (1, count)).astype(np.float32)
        dead = 1 + abs(int(scores[0, 0])) % ((count - 1) // 8 - 1)
        scores[0, dead * 8 : (dead + 1) * 8] = -np.inf
        scores[0, (count - 1) // 8 * 8 :] = -np.inf
        data = {"scores": packed_oracle(scores, "BF16")}
        expected = np.zeros((1, count), "<f4")
        for start in range(0, count, 8):
            expected[0, start : start + 8] = (
                np.isfinite(scores[0, start : start + 8]).any() or start + 8 >= count
            )
        dtype = "<f4"
    elif kernel == "index-mask":
        graph, source, out = apply_candidate_source(count)
        scores = rng.integers(-45, 46, (1, count)).astype(np.float32) / 8
        mask = rng.integers(0, 2, (1, count)).astype(np.float32)
        data = {"scores": packed_oracle(scores, "BF16"), "mask": mask}
        expected = np.where(mask > 0, scores, -np.inf)
        dtype = "<u2"
    else:
        graph, source, out = all_positions_source(count)
        data = {}
        expected = np.arange(count, dtype="<i4")
        dtype = "<i4"
    data.update(
        {name: np.asarray(value, np.float32) for name, value in graph.constants.items()}
    )
    encoded = (
        packed_oracle(expected.astype(np.float32), "BF16")
        if dtype == "<u2"
        else np.asarray(expected, dtype).tobytes()
    )
    return source, out, data, encoded, {"width": count}, dtype


def token_fixture(rng, role):
    lanes, vocab = 136, 129280
    first_core = 80  # Pinned checkpoint's cyclic head.weight placement.
    offsets = {950: 135, 951: 56}
    full = rng.integers(-1024, 1024, vocab).astype("<f4") / 128
    # Equal maxima within and across the two real shard widths. The
    # higher-ID shard lands at slot zero, ahead of the lower-ID winner.
    full[135 + lanes * np.array([rng.integers(10, 500), 949])] = 16
    full[56 + lanes * np.array([rng.integers(650, 900), 950])] = 16
    metadata = {
        "lanes": lanes,
        "full_logits_sha256": hashlib.sha256(full.tobytes()).hexdigest(),
        "full_vocab_winner": int(full.argmax()),
    }
    if role == "token-merge":
        source, out, constants = token_merge_source(lanes, vocab)
        scores, ids = (np.empty((1, lanes), np.float32) for _ in range(2))
        for core in range(lanes):
            first = (core - first_core) % lanes
            logits = full[first::lanes]
            best = int(logits.argmax())
            scores[0, core], ids[0, core] = logits[best], first + lanes * best
        expected = np.array([full.argmax()], "<i4")
        data = {"scores": scores, "token_ids": ids}
        metadata["vocab_size"] = vocab
    else:
        width = int(role.removeprefix("token-shard"))
        source, out, constants = token_shard_source(width, lanes)
        first = offsets[width]
        logits = full[first::lanes].reshape(1, width)
        expected = np.array([logits.max(), first + lanes * int(logits.argmax())], "<f4")
        data = {"logits": logits, "first_token": np.array([[first]], dtype=np.float32)}
        metadata.update(columns=width, physical_core=(first + first_core) % lanes)
    data.update(
        {name: np.asarray(values, np.float32) for name, values in constants.items()}
    )
    return source, out, data, expected.tobytes(), metadata, expected.dtype.str


def lm_head_fixture(rng, hidden, columns):
    source, out = lm_head_source(hidden, columns)
    activation = rng.integers(-19, 20, (1, hidden)).astype(np.float32) / 64
    rows = (
        rng.integers(-31, 32, (columns, hidden), dtype=np.int16).astype(np.float32)
        / 128
    )
    expected = (activation.astype(np.float64) @ rows.astype(np.float64).T).astype("<f4")
    packed = np.frombuffer(packed_oracle(rows, "BF16"), "<u2").reshape(columns, hidden)
    data = {"hidden": activation, "weights": pack_bf16_vocabulary_rows(packed)}
    return (
        source,
        out,
        data,
        expected.tobytes(),
        {"hidden": hidden, "columns": columns},
        "<f4",
    )


def output_norm_fixture(rng, hidden, identity_pre=False):
    eps = 1e-20
    source, out = output_norm_source(hidden, eps)
    residual = rng.integers(-17, 18, (4, hidden)).astype(np.float32) / 32
    gamma = rng.integers(32, 96, (1, hidden)).astype(np.float32) / 64
    mix = np.array(
        [[1, 0, 0, 0]] if identity_pre else [[0.125, 0.375, 0.25, 0.5]], "<f4"
    )
    collapsed = oracle(mix @ residual, "BF16").astype(np.float64)
    normalized = collapsed / np.sqrt(np.mean(collapsed**2) + eps)
    output = oracle((normalized * gamma).astype(np.float32), "BF16").astype("<f4")
    data = {
        "residual": packed_oracle(residual, "BF16"),
        "mix": mix,
        "gamma": packed_oracle(gamma, "BF16"),
    }
    return (
        source,
        out,
        data,
        output.tobytes(),
        {"hidden": hidden, "norm_eps": eps},
        "<f4",
    )


def mhc_fixture(rng, hidden, kernel, identity_pre=False):
    if kernel == "mhc-pre":
        _, _, data, expected, meta, _ = output_norm_fixture(rng, hidden, identity_pre)
        meta["identity_pre"] = identity_pre
        source, out = pre_norm_source(hidden, meta["norm_eps"])
        return (
            source,
            out,
            data,
            packed_oracle(np.frombuffer(expected, "<f4"), "BF16"),
            meta,
            "<u2",
        )
    residual = rng.integers(-31, 32, (4, hidden)).astype(np.float32) / 64
    data = {"residual": packed_oracle(residual, "BF16")}
    metadata = {"hidden": hidden}
    if kernel == "mhc-post":
        source, out = post_source(hidden)
        sublayer = rng.integers(-15, 16, (1, hidden)).astype(np.float32) / 16
        post = np.array([[0.75, 1.125, 0.875, 1.25]], "<f4")
        # Deliberately nonsymmetric so reversed stream orientation fails.
        comb = rng.integers(1, 16, (4, 4)).astype(np.float32) / 16
        data.update(sublayer=packed_oracle(sublayer, "BF16"), post=post, comb=comb)
        expected = (
            comb.astype(np.float64).T @ residual.astype(np.float64) + post.T * sublayer
        )
        return (
            source,
            out,
            data,
            packed_oracle(expected.astype(np.float32), "BF16"),
            metadata,
            "<u2",
        )
    flat = residual.reshape(1, 4 * hidden).astype(np.float64)
    if kernel == "mhc-coeff-shard":
        source, out = coefficient_shard_source(hidden)
        weight = rng.integers(-11, 12, (4 * hidden, 1)).astype(np.float32) / 64
        data["weight"] = weight
        expected = flat @ weight.astype(np.float64)
    else:
        eps = 1e-20
        source, out = coefficient_rms_source(hidden, eps)
        projected = rng.integers(-32, 33, (1, 24)).astype(np.float32) / 32
        data["projected"] = projected
        expected = projected.astype(np.float64) / np.sqrt(np.mean(flat**2) + eps)
        metadata["norm_eps"] = eps
    return source, out, data, expected.astype("<f4").tobytes(), metadata, "<f4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1017)
    parser.add_argument("--latency", type=int, default=660)
    parser.add_argument(
        "--kernel",
        choices=(
            "moe-combine",
            "engram-unpack",
            "index-dot",
            "index-score-reduce",
            "index-reduce",
            "index-candidate",
            "index-mask",
            "index-select-all",
            "index-proj-1-bf16",
            "activation-pack",
            "query-rope",
            "inverse-rope-quant",
            "window-pack",
            "window-append",
            "window-unpack",
            "query-norm",
            "compressor-pool1",
            "compressor-pool2",
            "compressor-proj-3-bf16",
            "compressor-proj-4-bf16",
            "compressor-proj-3-fp32",
            "compressor-proj-4-fp32",
            "engram-gate",
            "token-shard950",
            "token-shard951",
            "token-merge",
            "lm-head950",
            "lm-head951",
            "output-norm",
            "mhc-pre",
            "mhc-post",
            "mhc-coeff-shard",
            "mhc-coeff-rms",
        ),
        default="moe-combine",
    )
    parser.add_argument("--input-features", type=int, default=5120)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--identity-pre", action="store_true")
    parser.add_argument("--position", type=int, default=127)
    parser.add_argument("--rope-compressed", action="store_true")
    args = parser.parse_args()
    if args.identity_pre and args.kernel != "mhc-pre":
        parser.error("--identity-pre requires --kernel mhc-pre")
    rng = np.random.default_rng(args.seed)
    if args.kernel.startswith("window-"):
        from window_fixture import pack, append, unpack

        sample = (
            pack(rng, args.position, args.rope_compressed)
            if args.kernel == "window-pack"
            else (
                append(rng, args.position % 128)
                if args.kernel == "window-append"
                else unpack(rng)
            )
        )
        execute(args, *sample[:-1], additional=sample[-1])
        return
    if args.kernel == "activation-pack":
        from quant_graph import activation_pack_source
        from mx_quant_pipeline import reference

        width = args.input_features
        graph, source, out, scales = activation_pack_source(width)
        values = rng.integers(-448, 449, (width // 32, 32)).astype(np.float32)
        values *= np.exp2(rng.integers(-16, 8, (width // 32, 1))).astype(np.float32)
        values[0] = 0
        # Exact scale boundary and both adjacent representable BF16 values.
        for row, maximum in enumerate((446, 448, 450), 1):
            values[row] = np.linspace(-maximum, maximum, 32, dtype=np.float32)
        _, packed, encoded = reference(values, "FP8E4M3FN")
        data = {
            name: np.asarray(value, np.float32)
            for name, value in graph.constants.items()
        }
        data["x"] = packed_oracle(values.reshape(1, width), "BF16")
        execute(
            args,
            source,
            out,
            data,
            packed,
            {"width": width},
            "|u1",
            additional={scales: encoded},
        )
        return
    if args.kernel in ("query-rope", "inverse-rope-quant"):
        from rope_fixture import fixture

        source, out, data, expected, metadata, dtype = fixture(
            rng,
            args.position,
            args.rope_compressed,
            args.kernel == "inverse-rope-quant",
        )
    elif args.kernel.startswith("token-"):
        source, out, data, expected, metadata, dtype = token_fixture(rng, args.kernel)
    elif args.kernel.startswith("mhc-"):
        source, out, data, expected, metadata, dtype = mhc_fixture(
            rng, args.input_features, args.kernel, args.identity_pre
        )
    elif args.kernel in ("query-norm", "index-proj-1-bf16") or args.kernel.startswith(
        "compressor-"
    ):
        source, out, data, expected, metadata, dtype = compressor_fixture(
            rng, args.input_features, args.kernel
        )
    elif args.kernel.startswith("index-"):
        source, out, data, expected, metadata, dtype = index_fixture(
            rng, args.kernel, args.width
        )
    elif args.kernel == "engram-gate":
        source, out, data, expected, metadata, dtype = engram_gate_fixture(
            rng, args.input_features
        )
    elif args.kernel == "output-norm":
        source, out, data, expected, metadata, dtype = output_norm_fixture(
            rng, args.input_features
        )
    elif args.kernel.startswith("lm-head"):
        columns = int(args.kernel.removeprefix("lm-head"))
        source, out, data, expected, metadata, dtype = lm_head_fixture(
            rng, args.input_features, columns
        )
    else:
        fixture = combine_fixture if args.kernel == "moe-combine" else unpack_fixture
        source, out, data, expected, metadata = fixture(rng)
        dtype = "<u2"
    execute(args, source, out, data, expected, metadata, dtype)


def execute(args, source, out, data, expected, metadata, dtype, *, additional=None):
    additional = additional or {}
    origin = args.output / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source), args.ssm, data, core, observations=[out, *additional]
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected)
    np.savez(
        origin / "oracle.npz",
        **{out: np.frombuffer(expected, dtype)},
        **{k: np.frombuffer(v, np.uint8) for k, v in additional.items()},
    )
    max_cycles = (
        16_000_000
        if args.kernel == "dense-projection"
        else (
            100_000_000
            if args.kernel.startswith("lm-head") and args.input_features == 5120
            else (
                8_000_000
                if args.kernel in ("window-unpack", "kv-unpack", "index-pack-query")
                else 2_000_000
            )
        )
    )
    tolerance = 1e-6 if args.kernel == "mhc-coeff-rms" else 0.0
    (origin / "runtime.txt").write_text(
        f"scope {args.kernel}\nmax_cycles {max_cycles}\ntick_limit {40 * max_cycles + 1}\n"
        + (f"absolute_tolerance {tolerance:g}\n" if tolerance else "")
    )
    precision = json.loads((core / "graph.json").read_text())["precision_mode"]
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": (
                    "mixed diagnostic"
                    if precision == "declared_mixed_diagnostic"
                    else "FP32 diagnostic"
                ),
                "model_acceptance": False,
                "sram_placement": "assigned-core",
                "native_active_cards": 1,
                "device_decision_checks": [
                    {
                        "tensor": out,
                        "producer": out,
                        "dtype": dtype,
                        **({"fp32_absolute_tolerance": tolerance} if tolerance else {}),
                    },
                ],
            }
        )
    )
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(file.relative_to(origin)): digest(file)
                for file in origin.rglob("*")
                if file.is_file()
            }
        )
    )
    partition = args.output / "bundle"
    export(origin, partition, args.ssm)
    reference = build(partition, args.output / "reference", args.ssm)
    cmd = [
        str(args.binary),
        str(reference),
        str(args.output / "execution"),
        str(args.latency),
        "1",
        "1",
        "event",
    ]
    with (args.output / "run.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    output = args.output / f"execution.core0.tensor_{out}.bin"
    for key, gold in additional.items():
        path = args.output / f"execution.core0.tensor_{key}.bin"
        if path.read_bytes() != gold:
            raise ValueError(f"native {key} differs from independent oracle")
        metadata[key + "_sha256"] = digest(path)
    actual = output.read_bytes()
    exact = actual == expected
    error = 0.0
    if not exact and tolerance:
        error = float(
            np.max(
                np.abs(np.frombuffer(actual, "<f4") - np.frombuffer(expected, "<f4"))
            )
        )
    if not exact and not (tolerance and np.isfinite(error) and error <= tolerance):
        raise ValueError("native output differs from independent oracle")
    (args.output / "validation.json").write_text(
        json.dumps(
            {
                "native_command": cmd,
                "seed": args.seed,
                **metadata,
                "latency": args.latency,
                "numeric_exact": exact,
                "numeric_pass": True,
                "absolute_tolerance": tolerance,
                "max_absolute_value_error": error,
                "output_sha256": digest(output),
                "source_sha256": digest(reference / "core0/source.py"),
                "elf_sha256": digest(reference / "core0/kernel.elf"),
                "probe_sha256": digest(args.binary),
                "bundle_sha256": digest(reference / "manifest.json"),
                "core_config_sha256": digest(
                    args.output / "execution.core_config.json"
                ),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
