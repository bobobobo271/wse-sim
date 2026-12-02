"""Pair production owner kernels with complete local SuperScalarModel windows."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import struct

from core_operator_inventory import all_cases
from fast_runtime import (
    activation_pack,
    compressor_native,
    query_norm,
    rope,
    window,
    index_projection,
    kv_unpack,
    index_pack,
    dense_projection,
    engram_gate,
    engram_unpack,
    lm_head,
    mhc_streams,
    moe_combine,
    token_selection,
)
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from local_fused_probe import benchmark_window, capture_window
from streamed_attention_accuracy import document, isolate, paired

read_window = lru_cache(maxsize=32)(capture_window)

PROFILES = {
    "moe_combine": (moe_combine, ".", "combined_bf16", {"hidden": moe_combine.HIDDEN}),
    "engram_unpack": (
        engram_unpack,
        "unpack",
        "engram_rows",
        dict(zip(("rows", "columns"), engram_unpack.SHAPE, strict=True)),
    ),
}
MHC_OUTPUTS = {
    "mhc-pre": "normalized_bf16",
    "mhc-post": "updated_bf16",
    "mhc-coeff-rms": "hc_mix",
    "mhc-coeff-shard": "projection",
}
FIT = ("fit", 1017, 660)
INPUT = ("input", 1059, 660)
HEAD_CONTROLS = (FIT, INPUT, ("response", 1059, 1320))
MHC_PRE_CONTROLS = (*HEAD_CONTROLS, ("identity", 1059, 660))
DEFAULT_CONTROLS = (
    FIT,
    INPUT,
    ("short", 1059, 330),
    ("slow", 1059, 1320),
    ("stress", 1059, 2640),
)


def evidence(
    args,
    plan,
    lookup,
    config,
    op,
    refdir,
    output,
    parameters,
    profile,
    controls=DEFAULT_CONTROLS,
    absolute_tolerance=0,
    benchmark=False,
    shape_only=False,
    fit_directory="fit",
):
    reads, writes, residual_cycles, allocated_bytes = profile
    source = args.bundle / "composites/ir" / (op["local_witness"] + ".py")
    fit = None
    input_control = None
    samples = []
    for case, seed, latency in controls:
        root = refdir / (fit_directory if case == "fit" else case)
        info, summary, actual, occupied, hist = read_window(root)
        bundle = root / "reference"
        core = bundle / "core0"
        cfg = json.loads((root / "execution.core_config.json").read_text())
        files = json.loads((bundle / "manifest.json").read_text())["file_sha256"]
        workload = json.loads((root / "bundle/workload.json").read_text())
        code_base = workload["code_start"]
        data_bytes = sum(
            int(length)
            for line in (bundle / "regions.tsv").read_text().splitlines()
            for start, length, _, _ in (line.split(),)
            if int(start) != code_base
        )
        output_path = root / f"execution.core0.tensor_{output}.bin"
        expected = core / "expected.bin"
        if absolute_tolerance:
            actual_bytes, expected_bytes = (
                output_path.read_bytes(),
                expected.read_bytes(),
            )
            maximum = max(
                abs(a[0] - b[0])
                for a, b in zip(
                    struct.iter_unpack("<f", actual_bytes),
                    struct.iter_unpack("<f", expected_bytes),
                    strict=True,
                )
            )
            output_matches = (
                isfinite(maximum)
                and maximum == info["max_absolute_value_error"]
                and maximum <= absolute_tolerance
                and info["absolute_tolerance"]
                == summary["absolute_tolerance"]
                == absolute_tolerance
                and not any(
                    not isfinite(x[0])
                    for x in struct.iter_unpack("<f", actual_bytes + expected_bytes)
                )
            )
        else:
            output_matches = sha(expected) == info["output_sha256"]
        if (
            summary["stop_code"]
            or (cfg["logical_instances"], cfg["frequency_hz"]) != (1, 1_650_000_000)
            or (info["seed"], info["latency"]) != (seed, latency)
            or any(info[k] != v for k, v in parameters.items())
            or sha(bundle / "manifest.json") != info["bundle_sha256"]
            or any(sha(bundle / f) != digest for f, digest in files.items())
            or sha(core / "source.py") != info["source_sha256"]
            or sha(source) != info["source_sha256"]
            or sha(core / "kernel.elf") != info["elf_sha256"]
            or sha(root / "execution.core_config.json") != info["core_config_sha256"]
            or sha(output_path) != info["output_sha256"]
            or not output_matches
            or data_bytes != allocated_bytes
            or int((core / "code_size.txt").read_text())
            > plan["hardware"]["memory_plan"]["per_core_code_bytes"]
        ):
            raise ValueError(
                f"native owner provenance, output or layout differs at {root}"
            )
        loads = dict(
            line.split()
            for line in (core / "initial_memory.tsv").read_text().splitlines()
        )
        inputs = {name: sha(core / name) for name in loads.values()}
        if case == "fit":
            expected = Counter(
                {
                    (size, bool(read)): read + write
                    for size, read, write in (*reads, *writes)
                }
            )
            if hist != expected or round((actual - occupied) / 40) != residual_cycles:
                raise ValueError(
                    "owner calibration no longer matches the native sample"
                )
            fit = info, inputs
            continue
        if any(
            info[key] != fit[0][key]
            for key in (
                "probe_sha256",
                "elf_sha256",
                "core_config_sha256",
                "source_sha256",
            )
        ):
            raise ValueError("native reference executable or core changed")
        if case == "input":
            same_input = inputs == fit[1]
            same_output = info["output_sha256"] == fit[0]["output_sha256"]
            if (same_input, same_output) != (shape_only, shape_only):
                raise ValueError(
                    "owner holdout differs from its declared data dependence"
                )
            input_control = inputs, info["output_sha256"]
        elif case == "identity":
            (mix,) = (t for t in workload["tensors"] if t["tensor_id"] == "mix")
            mix_file = loads[str(mix["address"])]
            changed = {key for key in inputs if inputs[key] != input_control[0][key]}
            if (
                changed != {mix_file}
                or (core / mix_file).read_bytes() != struct.pack("<4f", 1, 0, 0, 0)
                or not info["identity_pre"]
                or info["output_sha256"] == input_control[1]
            ):
                raise ValueError(
                    "identity holdout must only change the one-hot coefficients"
                )
        elif (inputs, info["output_sha256"]) != input_control:
            raise ValueError("latency holdout changed the input or output")
        ids = [op["id"] + offset for offset in config["phase_members"]]
        candidate = isolate(plan, lookup, ids, latency)
        for node in candidate["operations"]:
            node.pop("buffer_id", None)
        estimate, _ = simulate(candidate)
        sample = paired(
            {
                "native_ticks": actual,
                "native_sram_service_ticks": occupied,
                "native_sram_requests": [
                    [size, "read" if is_read else "write", count]
                    for (size, is_read), count in sorted(hist.items())
                ],
            },
            estimate["model_ticks"],
            {**info, "allocated_sram_bytes": data_bytes},
        )
        if (args.benchmark or benchmark) and case == "input":
            sample["host_timing"] = benchmark_window(
                info, summary, candidate, args.output / "quiet" / op["local_witness"]
            )
        samples.append(sample)
    return document(samples, "full_operation")


def check_pack_bytes(root, width):
    import numpy as np
    from mx_quant_pipeline import reference as quant_reference

    info = json.loads((root / "validation.json").read_text())
    bundle = root / "reference/core0"
    tensors = json.loads((root / "bundle/workload.json").read_text())["tensors"]
    (x,) = (tensor for tensor in tensors if tensor["tensor_id"] == "x")
    by_address = dict(
        line.split()
        for line in (bundle / "initial_memory.tsv").read_text().splitlines()
    )
    values = np.fromfile(
        bundle / by_address[str(x["address"])], dtype="<u2", count=width
    )
    values = (values.astype(np.uint32) << 16).view(np.float32).reshape(1, width)
    _, codes, scales = quant_reference(values, "FP8E4M3FN")
    scale_file = root / "execution.core0.tensor_activation_scales.bin"
    if (
        (root / "execution.core0.tensor_activation_packed.bin").read_bytes() != codes
        or scales != scale_file.read_bytes()
        or len(scales) != width // 32
        or sha(scale_file) != info["activation_scales_sha256"]
    ):
        raise ValueError(
            "activation FP8 codes or E8M0 scales differ from the resident BF16 input"
        )


def rope_positions(result, refdir, role):
    semantic = json.loads((refdir / "semantics/semantics.json").read_text())
    records = [r for r in semantic["cases"] if r["inverse"] == (role == "inverse")]
    if (
        not semantic["passed"]
        or {(r["position"], r["compressed"]) for r in records}
        != {
            (p, c)
            for p in (127, 128, 129, 32768, 131072, 1048575)
            for c in (False, True)
        }
        or len(records) != 12
    ):
        raise ValueError("missing RoPE frequency or position holdout")
    reference = result["samples"][0]
    for record in records:
        path = Path(record["reference"])
        info, summary, ticks, occupied, hist = read_window(path)
        output = "rotated_bf16" if role == "query" else "attention_output"
        if (
            summary["stop_code"]
            or info["latency"] != 660
            or any(
                info[k] != reference["reference"][k]
                for k in (
                    "source_sha256",
                    "elf_sha256",
                    "probe_sha256",
                    "core_config_sha256",
                )
            )
            or any(info[k] != record[k] for k in info)
            or sha(path / "reference/manifest.json") != info["bundle_sha256"]
            or sha(path / "reference/core0/expected.bin") != info["output_sha256"]
            or sha(path / f"execution.core0.tensor_{output}.bin")
            != info["output_sha256"]
            or sha(path / "execution.core_config.json") != info["core_config_sha256"]
        ):
            raise ValueError(
                "RoPE position holdout lost numerical or native provenance"
            )
        result["samples"].append(
            paired(
                {
                    "native_ticks": ticks,
                    "native_sram_service_ticks": occupied,
                    "native_sram_requests": [
                        [size, "read" if read else "write", n]
                        for (size, read), n in sorted(hist.items())
                    ],
                },
                reference["predicted_ticks"],
                {**info, "control": "position-frequency-holdout", "path": str(path)},
            )
        )
    return document(result["samples"], "full_operation")


def token_composition(refdir):
    """Match both native shard outputs to the merge inputs for one vocabulary."""
    measured = []
    for case in ("fit", "input", "short", "slow", "stress"):
        merge = refdir / "token-merge" / case
        ctrl = json.loads((merge / "validation.json").read_text())
        tensors = json.loads((merge / "bundle/workload.json").read_text())["tensors"]
        core = merge / "reference/core0"
        initial = dict(
            line.split()
            for line in (core / "initial_memory.tsv").read_text().splitlines()
        )
        data = {
            tensor["tensor_id"]: (core / initial[str(tensor["address"])]).read_bytes()
            for tensor in tensors
            if tensor["tensor_id"] in ("scores", "token_ids")
        }
        (winner,) = struct.unpack(
            "<i", (merge / "execution.core0.tensor_token.bin").read_bytes()
        )
        checked = []
        for width in (950, 951):
            leaf = refdir / f"token-shard{width}" / case
            info = json.loads((leaf / "validation.json").read_text())
            local = (leaf / "execution.core0.tensor_candidate_pair.bin").read_bytes()
            offset = 4 * info["physical_core"]
            pair = b"".join(
                data[name][offset : offset + 4] for name in ("scores", "token_ids")
            )
            if (
                local != pair
                or any(
                    info[name] != ctrl[name]
                    for name in (
                        "full_logits_sha256",
                        "full_vocab_winner",
                        "seed",
                        "latency",
                    )
                )
                or winner != ctrl["full_vocab_winner"]
            ):
                raise ValueError(
                    "native shard candidate differs from the full-vocabulary merge"
                )
            checked.append(info["physical_core"])
        measured.append(
            {
                "case": case,
                "native_token": winner,
                "native_shard_slots": checked,
                "full_logits_sha256": ctrl["full_logits_sha256"],
            }
        )
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "references", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--token-references", type=Path)
    parser.add_argument("--head-references", type=Path)
    parser.add_argument("--mhc-references", type=Path)
    parser.add_argument("--engram-gate-references", type=Path)
    parser.add_argument("--index-projection-references", type=Path)
    parser.add_argument("--benchmark-index-projection", action="store_true")
    parser.add_argument("--activation-references", type=Path)
    parser.add_argument("--benchmark-activation", action="store_true")
    parser.add_argument("--rope-references", type=Path)
    parser.add_argument("--benchmark-rope", action="store_true")
    parser.add_argument("--window-references", type=Path)
    parser.add_argument("--kv-unpack-references", type=Path)
    parser.add_argument("--index-pack-references", type=Path)
    parser.add_argument("--dense-projection-references", type=Path)
    parser.add_argument(
        "--benchmark-dense-projection",
        nargs="*",
        choices=sorted(dense_projection.PROFILES),
        help="benchmark these shard configurations, or all when no keys are given",
    )
    parser.add_argument("--benchmark-index-pack", action="store_true")
    parser.add_argument("--benchmark-kv-unpack", action="store_true")
    parser.add_argument("--benchmark-window", action="store_true")
    parser.add_argument("--query-norm-references", type=Path)
    parser.add_argument("--benchmark-query-norm", action="store_true")
    parser.add_argument("--compressor-references", type=Path)
    parser.add_argument("--benchmark-compressor", action="store_true")
    parser.add_argument("--benchmark-mhc", action="store_true")
    args = parser.parse_args()
    plan, cases, _ = all_cases(args.bundle)
    models = {kind: support[0].MODEL for kind, support in PROFILES.items()}
    if plan["hardware"]["core_period_ticks"] != 40 or any(
        plan.get(kind + "_model") != version for kind, version in models.items()
    ):
        raise ValueError("the sealed plan must use both owner-core profiles")
    lookup = {op["id"]: op for op in plan["operations"]}
    if (
        args.token_references is not None
        and plan.get("token_selection_model") != token_selection.MODEL
    ):
        raise ValueError("token references require the cyclic token selection profile")
    results, coverage = {}, Counter()
    token_samples = {}
    vocabulary_samples = {}
    mhc_coverage = Counter()
    compressor_coverage = Counter()
    projected = Counter()
    act_widths = set()
    rope_roles = set()
    window_roles = set()
    kv_rows = set()
    pack_roles = set()
    dense_shapes = set()
    if args.mhc_references and plan.get("mhc_stream_model") != mhc_streams.MODEL:
        raise ValueError("mHC references require the native four-stream profile")
    measure_norm = (
        args.head_references is not None
        and plan.get("output_norm_model") == lm_head.NORM_MODEL
    )
    measure_head = (
        args.head_references is not None and plan.get("lm_head_model") == lm_head.MODEL
    )
    if args.head_references is not None and not (measure_norm or measure_head):
        raise ValueError("head references require a native output-head profile")
    for uid, case in cases.items():
        config = case["config"]
        kind = config["operation"]["kind"]
        op = lookup[case["occurrences"][0]["id"]]
        if kind in PROFILES:
            model, suite, output, parameters = PROFILES[kind]
            profile = (
                model.READS,
                model.WRITES,
                model.RESIDUAL_CYCLES,
                model.SCRATCH_BYTES + model.OUTPUT_BYTES,
            )
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.references / suite,
                output,
                parameters,
                profile,
            )
        elif args.token_references is not None and kind == "token_argmax":
            width = op["shape"][1]
            lanes = token_selection.LANES
            if width not in token_samples:
                suite, output, parameters = (
                    (
                        "token-merge",
                        "token",
                        {"lanes": lanes, "vocab_size": token_selection.VOCAB},
                    )
                    if width == lanes
                    else (
                        f"token-shard{width}",
                        "candidate_pair",
                        {"lanes": lanes, "columns": width},
                    )
                )
                token_samples[width] = evidence(
                    args,
                    plan,
                    lookup,
                    config,
                    op,
                    args.token_references / suite,
                    output,
                    parameters,
                    token_selection.PROFILES[width],
                )
            results[uid] = token_samples[width]
        elif measure_head and kind == "lm_head_project":
            width = op["shape"][2]
            if width not in vocabulary_samples:
                vocabulary_samples[width] = evidence(
                    args,
                    plan,
                    lookup,
                    config,
                    op,
                    args.head_references / f"lm-head{width}",
                    "logits",
                    {"hidden": lm_head.HIDDEN, "columns": width},
                    lm_head.PROFILES[width],
                    HEAD_CONTROLS,
                )
            results[uid] = vocabulary_samples[width]
        elif args.index_projection_references and kind == "index_project":
            role = op["native_opcode"]
            k = index_projection.GEOMETRY[role][0]
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.index_projection_references / f"k{k}",
                "projected_bf16",
                {"hidden": k, "columns": 1, "output_dtype": "bf16"},
                index_projection.PROFILES[role],
                (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640)),
                benchmark=args.benchmark_index_projection and not projected[role],
            )
            projected[role] += sum(
                lookup[row["id"]]["cores"] for row in case["occurrences"]
            )
        elif args.activation_references and kind == "activation_pack":
            width = op["shape"][1]
            controls = (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640))
            root = args.activation_references / f"k{width}"
            if width not in act_widths:
                for tag, _, _ in controls:
                    check_pack_bytes(root / tag, width)
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                root,
                "activation_packed",
                {"width": width},
                activation_pack.PROFILES[width],
                controls,
                benchmark=args.benchmark_activation and width not in act_widths,
            )
            act_widths.add(width)
        elif args.dense_projection_references and kind == "dense_projection":
            from dense_projection_pipeline import check_outputs

            key = op["native_opcode"]
            _, k, n = op["shape"]
            root = args.dense_projection_references / key
            controls = (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640))
            if key not in dense_shapes:
                for tag, _, _ in controls:
                    check_outputs(root / ("fit16" if tag == "fit" else tag))
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                root,
                "projection_bf16",
                {"k": k, "n": n, "precision": op["dtype"], "column_offset": 7},
                dense_projection.PROFILES[key],
                controls,
                benchmark=(
                    args.benchmark_dense_projection is not None
                    and (
                        not args.benchmark_dense_projection
                        or key in args.benchmark_dense_projection
                    )
                    and key not in dense_shapes
                ),
                fit_directory="fit16",
            )
            dense_shapes.add(key)
        elif args.index_pack_references and kind == "index_pack":
            from index_pack_pipeline import check_outputs

            role = op["native_opcode"]
            root = args.index_pack_references / (
                "query-fixed" if role == "query" else "source"
            )
            controls = (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640))
            if role not in pack_roles:
                for tag, _, _ in controls:
                    check_outputs(root / tag, role)
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                root,
                "query_codes31" if role == "query" else "main_packed",
                {
                    "role": role,
                    "position": 127,
                    "ratio": 2,
                    "frequency_position": 127 if role == "query" else 126,
                },
                index_pack.PROFILES[role],
                controls,
                benchmark=args.benchmark_index_pack and role not in pack_roles,
            )
            pack_roles.add(role)
        elif args.kv_unpack_references and kind == "kv_unpack":
            from kv_unpack_pipeline import check_outputs

            rows = op["shape"][0]
            root = args.kv_unpack_references / f"n{rows}"
            controls = (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640))
            if rows not in kv_rows:
                for tag, _, _ in controls:
                    check_outputs(root / tag)
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                root,
                "kv_bf16",
                {
                    "rows": rows,
                    "width": 512,
                    "scale_block": 16,
                    "packed_bytes": rows * 288,
                },
                kv_unpack.PROFILES[rows],
                controls,
                benchmark=args.benchmark_kv_unpack and rows not in kv_rows,
            )
            kv_rows.add(rows)
        elif args.window_references and kind == "window":
            from window_fixture import check_outputs

            role = op["native_opcode"]
            root = args.window_references / ("unpack8m" if role == "unpack" else role)
            controls = (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640))
            if role not in window_roles:
                for tag, _, _ in controls:
                    check_outputs(root / tag, role)
            output, parameters = (
                ("window_packed", {"width": 512, "position": 127, "compressed": False})
                if role == "pack"
                else (
                    ("window_bf16", {"rows": 128, "width": 512})
                    if role == "unpack"
                    else ("updated_codes", {"slot": int(role.removeprefix("append"))})
                )
            )
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                root,
                output,
                parameters,
                window.PROFILES[role],
                controls,
                benchmark=args.benchmark_window and role not in window_roles,
            )
            window_roles.add(role)
        elif args.rope_references and kind == "rope":
            role = op["native_opcode"]
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.rope_references / role,
                "rotated_bf16" if role == "query" else "attention_output",
                {
                    "width": 512,
                    "rotary": 64,
                    "position": 127,
                    "compressed": False,
                    "inverse": role == "inverse",
                },
                rope.PROFILES[role],
                (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640)),
                benchmark=args.benchmark_rope and role not in rope_roles,
            )
            results[uid] = rope_positions(results[uid], args.rope_references, role)
            rope_roles.add(role)
        elif args.query_norm_references and kind == "query_norm":
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.query_norm_references,
                "latent_bf16",
                {"width": query_norm.WIDTH, "ratio": 1},
                query_norm.PROFILE,
                (*HEAD_CONTROLS, ("short", 1059, 330), ("stress", 1059, 2640)),
                benchmark=args.benchmark_query_norm,
            )
        elif measure_norm and kind == "output_norm":
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.head_references / "output-norm",
                "head_activation",
                {"hidden": lm_head.HIDDEN, "norm_eps": lm_head.NORM_EPS},
                lm_head.NORM,
                HEAD_CONTROLS,
            )
        elif args.compressor_references and kind == "compressor_core":
            opcode = op["native_opcode"]
            projection = opcode.startswith("proj-")
            if projection:
                _, _, cols = op["shape"]
                output = op["output_dtype"]
                parameters = {
                    "hidden": compressor_native.HIDDEN,
                    "columns": cols,
                    "output_dtype": output,
                }
                tensor = "projected_bf16" if output == "bf16" else "projection"
            else:
                ratio, width = op["shape"]
                parameters = {"ratio": ratio, "width": width}
                tensor = "latent_bf16"
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.compressor_references / ("compressor-" + opcode),
                tensor,
                parameters,
                compressor_native.PROFILES[opcode],
                HEAD_CONTROLS,
                benchmark=(
                    args.benchmark_compressor and not compressor_coverage[opcode]
                ),
            )
            compressor_coverage[opcode] += sum(
                lookup[row["id"]]["cores"] for row in case["occurrences"]
            )
            continue
        elif args.engram_gate_references and kind == "engram_gate":
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.engram_gate_references,
                "engram_hidden",
                {"hidden": engram_gate.HIDDEN, "norm_eps": engram_gate.NORM_EPS},
                (
                    engram_gate.READS,
                    engram_gate.WRITES,
                    engram_gate.RESIDUAL_CYCLES,
                    engram_gate.SCRATCH_BYTES
                    + engram_gate.OUTPUT_BYTES
                    + 2 * engram_gate.WEIGHT_BYTES,
                ),
                HEAD_CONTROLS,
            )
        elif args.mhc_references and kind == "mhc_stream":
            opcode = op["native_opcode"]
            parameters = {"hidden": mhc_streams.HIDDEN}
            if opcode in ("mhc-pre", "mhc-coeff-rms"):
                parameters["norm_eps"] = mhc_streams.NORM_EPS
            results[uid] = evidence(
                args,
                plan,
                lookup,
                config,
                op,
                args.mhc_references / opcode,
                MHC_OUTPUTS[opcode],
                parameters,
                mhc_streams.PROFILES[opcode],
                MHC_PRE_CONTROLS if opcode == "mhc-pre" else HEAD_CONTROLS,
                benchmark=args.benchmark_mhc and not mhc_coverage[opcode],
                absolute_tolerance=(
                    mhc_streams.FP32_ABSOLUTE_TOLERANCE
                    if opcode == "mhc-coeff-rms"
                    else 0
                ),
            )
            mhc_coverage[opcode] += sum(
                lookup[row["id"]]["cores"] for row in case["occurrences"]
            )
            continue
        else:
            continue
        coverage[kind] += len(case["occurrences"])
    reqsteps = plan["batch_size"] * plan["decode_steps"]
    expected = {
        "moe_combine": 40 * reqsteps,
        "engram_unpack": 2 * reqsteps,
    }
    if args.dense_projection_references:
        if (
            dense_shapes != dense_projection.PROFILES.keys()
            or plan.get("dense_projection_model") != dense_projection.MODEL
        ):
            raise ValueError("dense projection evidence omitted a physical shard shape")
        expected["dense_projection"] = (40 * 5 + 8) * 136 * reqsteps
        models["dense_projection"] = dense_projection.MODEL
    if args.token_references is not None:
        expected["token_argmax"] = 4 * reqsteps  # Three placement runs and one merge.
        models["token_argmax"] = token_selection.MODEL
    if measure_head:
        expected["lm_head_project"] = 3 * reqsteps
        models["lm_head_project"] = lm_head.MODEL
        if vocabulary_samples.keys() != lm_head.PROFILES.keys():
            raise ValueError("native vocabulary references omitted a shard width")
    if args.index_projection_references:
        cfg = plan["parameter_shapes"]
        expected_lanes = Counter()
        for step in range(plan["decode_steps"]):
            length = plan["context_len"] + step + 1
            for layer in cfg["index_source_layers"]:
                ratio = cfg["compress_ratios"][layer]
                if length >= ratio:
                    expected_lanes["weight"] += 32 * plan["batch_size"]
                if layer in cfg["kv_source_layers"] and length % ratio == 0:
                    expected_lanes["key"] += 128 * plan["batch_size"]
        if (
            projected != expected_lanes
            or plan.get("index_projection_model") != index_projection.MODEL
        ):
            raise ValueError("missing projected index lanes")
        expected["index_project"] = sum(
            row["kind"] == "index_project" for row in lookup.values()
        )
        models["index_project"] = index_projection.MODEL
    if args.activation_references:
        if (
            act_widths != activation_pack.PROFILES.keys()
            or plan.get("activation_pack_model") != activation_pack.MODEL
        ):
            raise ValueError("activation pack evidence omitted a production width")
        cfg = plan["parameter_shapes"]
        index_layers = sum(
            (plan["context_len"] + step + 1) // cfg["compress_ratios"][layer] > 0
            for step in range(plan["decode_steps"])
            for layer in cfg["index_source_layers"]
        )
        expected["activation_pack"] = 160 * reqsteps + index_layers * plan["batch_size"]
        models["activation_pack"] = activation_pack.MODEL
    if args.index_pack_references:
        if (
            pack_roles != {"query", "source"}
            or plan.get("index_pack_model") != index_pack.MODEL
        ):
            raise ValueError("index/source pack evidence omitted a production role")
        expected["index_pack"] = 8 * reqsteps + plan["batch_size"] * sum(
            1 + 3 * int((plan["context_len"] + step + 1) % 2 == 0)
            for step in range(plan["decode_steps"])
        )
        models["index_pack"] = index_pack.MODEL
    if args.kv_unpack_references:
        if plan.get("kv_unpack_model") != kv_unpack.MODEL:
            raise ValueError("selected KV evidence requires production native profile")
        expected["kv_unpack"] = 38 * reqsteps
        models["kv_unpack"] = kv_unpack.MODEL
    if args.window_references:
        slots = {
            (plan["context_len"] + step) % 128 for step in range(plan["decode_steps"])
        }
        if (
            window_roles != {"pack", "unpack", *(f"append{slot}" for slot in slots)}
            or plan.get("window_model") != window.MODEL
        ):
            raise ValueError("SWA evidence omitted a production kernel or ring slot")
        expected["window"] = 120 * reqsteps
        models["window"] = window.MODEL
    if args.rope_references:
        if rope_roles != rope.PROFILES.keys() or plan.get("rope_model") != rope.MODEL:
            raise ValueError("RoPE evidence omitted a production kernel")
        expected["rope"] = 80 * reqsteps
        models["rope"] = rope.MODEL
    if args.query_norm_references:
        if plan.get("query_norm_model") != query_norm.MODEL:
            raise ValueError(
                "query normalization evidence requires the production profile"
            )
        expected["query_norm"] = 40 * reqsteps
        models["query_norm"] = query_norm.MODEL
    if measure_norm:
        expected["output_norm"] = reqsteps
        models["output_norm"] = lm_head.NORM_MODEL
    if args.compressor_references:
        if plan.get("compressor_native_model") != compressor_native.MODEL:
            raise ValueError("compressor evidence requires the native path")
        models["compressor_core"] = compressor_native.MODEL
        start = plan["context_len"]
        expected_pool2 = (
            3 * plan["batch_size"] * ((start + plan["decode_steps"]) // 2 - start // 2)
        )
        if compressor_coverage != Counter(
            {
                "pool1": reqsteps,
                "pool2": expected_pool2,
                "proj-3-bf16": 32 * reqsteps,
                "proj-4-bf16": 104 * reqsteps,
                "proj-3-fp32": 32 * 6 * reqsteps,
                "proj-4-fp32": 104 * 6 * reqsteps,
            }
        ):
            raise ValueError(
                "compressor evidence omitted a production lane or normalization"
            )
    if args.engram_gate_references:
        if plan.get("engram_gate_model") != engram_gate.MODEL:
            raise ValueError(
                "Engram gate evidence requires the native gate in the sealed path"
            )
        expected["engram_gate"] = 2 * reqsteps
        models["engram_gate"] = engram_gate.MODEL
    if args.mhc_references:
        models["mhc_stream"] = mhc_streams.MODEL
        if mhc_coverage != {
            "mhc-pre": 80 * reqsteps,
            "mhc-post": 80 * reqsteps,
            "mhc-coeff-rms": 80 * reqsteps,
            "mhc-coeff-shard": 80 * 24 * reqsteps,
        }:
            raise ValueError("mHC references did not cover every physical lane")
    if coverage != expected or (
        args.token_references is not None
        and token_samples.keys() != token_selection.PROFILES.keys()
    ):
        raise ValueError(
            "owner references do not cover the complete production workload"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "owner_core_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "core_models": models,
            "covered_occurrences": dict(coverage),
            "mhc_physical_lane_occurrences": dict(mhc_coverage),
            "index_projection_physical_lane_occurrences": dict(projected),
            "compressor_physical_lane_occurrences": dict(compressor_coverage),
            "full_vocabulary_functional_composition": (
                token_composition(args.token_references)
                if args.token_references is not None
                else []
            ),
            "results": results,
        },
    )
    print("owner kernels", {key: row["status"] for key, row in results.items()})
    if any(row["status"] != "passed" for row in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
