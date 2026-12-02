"""Compile and execute a D512 per-head streamed attention kernel in native SSM."""

import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from local_fused_probe import build as fuse
from packed_kv_pipeline import GraphLowering
from partition_graph import export
from quant_pipeline import oracle as convert, packed_oracle
from sparse_attention_graph import streamed_attention_source
from sparse_attention_pipeline import reference


def phase_key(op):
    name = op["output"]
    if name == "query_fp32":
        return "q_cast", None
    match = re.fullmatch(r"attention_block(\d+)_(.+)", name)
    if match is None:
        return "finish", None
    block, suffix = match.groups()
    phase = {
        "kv": "kv_cast",
        "kv_fp32": "kv_cast",
        "keys": "scores",
        "dot": "scores",
        "pv": "values",
        "old_output": "accumulate",
        "running_output": "accumulate",
    }
    return phase.get(suffix, "update"), 64 * int(block)


def build(args):
    rng = np.random.default_rng(args.seed)
    values = rng.integers(-31, 32, (args.rows, 512)).astype(np.float32) / 128
    query = rng.integers(-31, 32, (1, 512)).astype(np.float32) / 8
    sinks = np.array([[0.25]], np.float32)
    expected_fp32 = reference(query, values, sinks, rounded=False)
    expected = convert(expected_fp32, "BF16")
    source, text, result = streamed_attention_source(args.rows, 512)
    data = {
        "input": packed_oracle(values, "BF16"),
        "query": packed_oracle(query, "BF16"),
        "sinks": sinks,
        **{k: np.array(v, np.float32) for k, v in source.constants.items()},
    }
    origin = args.output / "frontend" / "bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(text),
        args.ssm,
        data,
        core,
        observations=[result, "attention_normalized"],
    ).lower()
    (core / "source.py").write_text(text)
    (core / "expected.bin").write_bytes(expected.astype("<f4").tobytes())
    np.savez(
        origin / "oracle.npz",
        **{result: expected, "attention_normalized": expected_fp32},
    )
    (origin / "runtime.txt").write_text(
        "scope streamed_attention_d512\nmax_cycles 16000000\n"
        "tick_limit 640000001\nabsolute_tolerance 0.001\n"
    )
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "native_active_cards": 1,
                "sram_placement": "assigned-core",
                "seed": args.seed,
                "device_decision_checks": [
                    {
                        "tensor": result,
                        "producer": result,
                        "fp32_absolute_tolerance": 0.001,
                    }
                ],
            }
        )
    )
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file()
            }
        )
    )
    bundle = args.output / "bundle"
    export(origin, bundle, args.ssm)
    return bundle


def check(reference_bundle, output):
    with np.load(reference_bundle / "oracle.npz") as data:
        expected = data["attention_output"]
        normalized = data["attention_normalized"]
    rounded = np.fromfile(output / "execution.core0.output.bin", "<f4").reshape(1, 512)
    pre_round = np.fromfile(
        output / "execution.core0.tensor_attention_normalized.bin", "<f4"
    ).reshape(1, 512)
    # Independently verify that every native result is correctly rounded from
    # its own FP32 state. A one-BF16-ULP oracle difference is only allowed
    # when that state agrees with the gold recurrence at FP32 precision.
    oracle_distance = (rounded.view("<i4") >> 16).astype(np.int32) - (
        expected.view("<i4") >> 16
    )
    max_ulp = int(np.abs(oracle_distance).max())
    max_fp32 = float(np.abs(pre_round - normalized).max())
    if (
        not np.isfinite(pre_round).all()
        or max_ulp > 1
        or max_fp32 > 2e-6
        or not np.array_equal(rounded, convert(pre_round, "BF16"))
    ):
        raise ValueError(
            f"attention rounding/recurrence mismatch: {max_ulp} BF16 ULP, {max_fp32} FP32"
        )
    return {"max_bf16_ulp": max_ulp, "max_fp32_absolute_error": max_fp32}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input-bundle", type=Path)
    parser.add_argument("--scope", choices=("ir", "phase", "whole"), default="phase")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1017)
    parser.add_argument("--latency", type=int, default=660)
    parser.add_argument("--scheduler", choices=("cycle", "event"), default="event")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    partition = args.input_bundle or build(args)
    if args.input_bundle:
        manifest = json.loads((partition / "decision.json").read_text())
        tensor = next(
            t
            for t in json.loads((partition / "workload.json").read_text())["tensors"]
            if t["tensor_id"] == "input"
        )
        if manifest["seed"] != args.seed or tensor["shape"] != [args.rows, 512]:
            raise ValueError("native bundle input differs")
    bundle = (
        partition
        if args.scope == "ir"
        else fuse(
            partition,
            args.output / "reference",
            args.ssm,
            group=phase_key if args.scope == "phase" else None,
        )
    )
    command = [
        str(args.binary),
        str(bundle),
        str(args.output / "execution"),
        str(args.latency),
        "1",
        "1",
        args.scheduler,
    ]
    with (args.output / "run.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((args.output / "execution.summary.json").read_text())
    if not (
        summary["numeric_equal"]
        and summary["drained"]
        and summary["retired_blocks"]
        and summary["retired_insts"]
        and not summary["stop_code"]
        and summary["sent"] == summary["received"]
        and not summary["wire_bytes"]
    ):
        raise ValueError("native attention retirement/output/traffic checks failed")
    results = check(partition, args.output)
    (args.output / "validation.json").write_text(
        json.dumps(
            {
                **results,
                "argv": command,
                "rows": args.rows,
                "seed": args.seed,
                "latency": args.latency,
                "bundle": str(bundle.resolve()),
                "source_partition": str(partition.resolve()),
                "scope": args.scope,
                "bundle_sha256": digest(
                    bundle / ("hashes.json" if args.scope == "ir" else "manifest.json")
                ),
                "probe_sha256": digest(args.binary),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
