#!/usr/bin/env python3
"""Checkpoint sparse attention order with a 64+64+1 selected-KV tail.

Seed1017, two heads of32, BF16 Q/KV, FP32 online state and sinks, BF16
unnormalized probability and final output. Independent CPU block recurrence.
The native test compares final BF16 values exactly; no timing comes from CPU.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from partition_graph import export
from sparse_attention_graph import append_sparse_attention
from quant_pipeline import oracle as convert, packed_oracle
from quant_graph import cast
from artifact_io import digest


def reference(query, values, sinks, *, rounded=True):
    maximum = np.full((query.shape[0], 1), -1e30, np.float32)
    denominator = np.zeros((query.shape[0], 1), np.float32)
    accumulated = np.zeros_like(query)
    for begin in range(0, len(values), 64):
        block = values[begin : begin + 64]
        dot = (query.astype(np.float64) @ block.astype(np.float64).T).astype(np.float32)
        scores = dot * np.float32(query.shape[1] ** -0.5)
        current_max = np.maximum(maximum, np.max(scores, axis=1, keepdims=True))
        factor = np.exp((maximum - current_max).astype(np.float64)).astype(np.float32)
        probability = np.exp((scores - current_max).astype(np.float64)).astype(
            np.float32
        )
        denominator = denominator * factor + np.sum(
            probability.astype(np.float64), axis=1, keepdims=True
        ).astype(np.float32)
        partial = (
            convert(probability, "BF16").astype(np.float64) @ block.astype(np.float64)
        ).astype(np.float32)
        accumulated = accumulated * factor + partial
        maximum = current_max
    denominator += np.exp((sinks - maximum).astype(np.float64)).astype(np.float32)
    output = accumulated / denominator
    return convert(output, "BF16") if rounded else output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=129)
    parser.add_argument("--cols", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=3000000)
    args = parser.parse_args()
    if not 0 < args.rows * args.cols <= 16000000:
        raise ValueError("bounded attention input requires at most 64 MB")
    rng = np.random.default_rng(1017)
    values = convert(
        rng.integers(-31, 32, (args.rows, args.cols)).astype(np.float32) / 32, "BF16"
    )
    query = convert(
        rng.integers(-31, 32, (args.heads, args.cols)).astype(np.float32) / 32, "BF16"
    )
    sinks = np.resize(np.array([0.25, -0.5], np.float32), (args.heads, 1))
    expected = reference(query, values, sinks)
    s = Source()
    s.param("input", values.shape, "BF16")
    s.param("query", query.shape, "BF16")
    s.param("sinks", sinks.shape)
    q = cast(s, "query_fp32", "query", "FP32")
    kv = cast(s, "input_fp32", "input", "FP32")
    output = append_sparse_attention(s, "attention", q, kv, "sinks")
    source = s.render(output, "SparseAttention")
    data = {
        "input": packed_oracle(values, "BF16"),
        "query": packed_oracle(query, "BF16"),
        "sinks": sinks,
    }
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    origin = args.output / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        data,
        core,
        code_start=128 << 20,
        backing_bytes=256 << 20,
        observations=[output],
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (origin / "backing_bytes.txt").write_text(str(256 << 20) + "\n")
    (origin / "runtime.txt").write_text(
        f"scope checkpoint_sparse_attention\nmax_cycles {args.max_cycles}\ntick_limit {args.max_cycles*40+1}\n"
    )
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "sram_placement": "card-pool",
                "device_decision_checks": [{"tensor": output, "producer": output}],
            }
        )
    )
    np.savez(origin / "oracle.npz", **{output: expected})
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file()
            }
        )
    )
    export(origin, args.output / "bundle", args.ssm)
    command = [
        str(args.binary),
        str(args.output / "bundle"),
        str(args.output / "execution"),
        "660",
        "1",
        "8",
    ]
    with (args.output / "run.log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    output = args.output / "execution.core0.output.bin"
    passed = (
        status.returncode == 0
        and output.exists()
        and output.read_bytes() == expected.tobytes()
    )
    report = {
        "passed": passed,
        "argv": command,
        "shape": {"heads": args.heads, "selected_kv": args.rows, "head_dim": args.cols},
        "input_storage": "BF16",
        "tolerance": 0,
        "seed": 1017,
        "condition": __doc__,
    }
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
