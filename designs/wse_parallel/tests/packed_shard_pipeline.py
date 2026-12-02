"""Execute the complete local packed projection shard in native SSM."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from fast_runtime.packed import K_TILE, N_TILE
from local_fused_probe import build as fuse
from mx_quant_pipeline import reference as mx
from packed_kv_pipeline import GraphLowering
from packed_sram_service import phase
from partition_graph import export
from quant_linear_pipeline import encode_weights
from quant_moe_graph import packed_shard_source
from quant_pipeline import oracle as convert, packed_oracle


def ir_phase(op):
    name = op["output"]
    return "activation" if name == "packed_input_fp32" else phase(name)


def build(args):
    k, n = args.k, args.n
    precision = "FP4" if args.dtype == "fp4" else "FP8E4M3FN"
    rng = np.random.default_rng(args.seed)
    x = rng.integers(-31, 32, (1, k)).astype(np.float32) / 32
    weights = rng.integers(-31, 32, (n, k)).astype(np.float32) / 32
    activation, _, _ = mx(x, "FP8E4M3FN")
    accumulated = np.zeros((1, n), np.float32)
    s, source, result = packed_shard_source(
        k, n, precision, K_TILE, N_TILE, bf16_output=args.bf16_output
    )
    data = {"x": packed_oracle(x, "BF16")}
    for col in range(0, n, N_TILE):
        for first in range(0, k, K_TILE):
            panel = weights[col : col + N_TILE, first : first + K_TILE]
            decoded, packed, scale = encode_weights(panel, precision)
            prefix = f"packed_n{col}_k{first}"
            data[prefix + "_packed"] = packed
            data[prefix + "_scales"] = scale
            partial = (
                activation[:, first : first + panel.shape[1]].astype(np.float64)
                @ decoded.astype(np.float64).T
            ).astype(np.float32)
            accumulated[:, col : col + N_TILE] += partial
    expected = convert(accumulated, "BF16")
    data.update(
        {key: np.asarray(value, np.float32) for key, value in s.constants.items()}
    )
    origin = args.output / "frontend" / "bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        data,
        core,
        observations=[result],
        code_start=32 << 20,
        backing_bytes=64 << 20,
    ).lower()
    (core / "source.py").write_text(source)
    if args.bf16_output:
        expected = np.frombuffer(packed_oracle(expected, "BF16"), "<u2")
    else:
        expected = expected.astype("<f4")
    (core / "expected.bin").write_bytes(expected.tobytes())
    (origin / "runtime.txt").write_text(
        "scope packed_shard\nmax_cycles 40000000\ntick_limit 1600000001\n"
    )
    (origin / "backing_bytes.txt").write_text(f"{64 << 20}\n")
    np.savez(origin / "oracle.npz", **{result: expected})
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "sram_placement": "assigned-core",
                "native_active_cards": 1,
                "device_decision_checks": [
                    {"tensor": result, "producer": result, "dtype": expected.dtype.str}
                ],
                "seed": args.seed,
                "k": k,
                "n": n,
                "dtype": args.dtype,
                "bf16_output": args.bf16_output,
            }
        )
    )
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(origin)): digest(f)
                for f in origin.rglob("*")
                if f.is_file()
            }
        )
    )
    bundle = args.output / "bundle"
    export(origin, bundle, args.ssm)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input-bundle", type=Path)
    parser.add_argument("--dtype", choices=("fp4", "fp8"), required=True)
    for dim in ("k", "n"):
        parser.add_argument("--" + dim, type=int, required=True)
    parser.add_argument("--seed", type=int, default=1017)
    parser.add_argument("--latency", type=int, default=660)
    parser.add_argument("--bf16-output", action="store_true")
    parser.add_argument("--scope", choices=("whole", "phase"), default="phase")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    partition = args.input_bundle or build(args)
    fields = ("dtype", "k", "n", "seed")
    sealed = json.loads((partition / "decision.json").read_text())
    if (
        any(sealed[field] != getattr(args, field) for field in fields)
        or sealed.get("bf16_output", False) != args.bf16_output
    ):
        raise ValueError("packed shard input bundle differs from current experiment")
    reference = fuse(
        partition,
        args.output / "reference",
        args.ssm,
        group=ir_phase if args.scope == "phase" else None,
    )
    command = [
        str(args.binary),
        str(reference),
        str(args.output / "execution"),
        str(args.latency),
        "1",
        "1",
        "event",
    ]
    with (args.output / "run.log").open("w") as logfile:
        subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((args.output / "execution.summary.json").read_text())
    if not (
        summary["numeric_equal"]
        and summary["drained"]
        and summary["retired_blocks"]
        and summary["retired_insts"]
        and not summary["stop_code"]
        and summary["sent"] == summary["received"]
        and not summary["wire_bytes"]
        and (args.output / "execution.core0.output.bin").read_bytes()
        == (reference / "core0/expected.bin").read_bytes()
    ):
        raise ValueError("packed shard result or retirement differs")
    (args.output / "validation.json").write_text(
        json.dumps(
            {
                **{field: sealed[field] for field in fields},
                "scope": args.scope,
                "bf16_output": args.bf16_output,
                "latency": args.latency,
                "argv": command,
                "bundle": str(reference.resolve()),
                "source_partition": str(partition.resolve()),
                "bundle_sha256": digest(reference / "manifest.json"),
                "probe_sha256": digest(args.binary),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
