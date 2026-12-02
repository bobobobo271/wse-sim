"""Native local-SRAM references for mHC gates and Engram's complete hash body."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from engram_graph import hash_source
from fast_runtime.local_operators import bucket_primes
from local_fused_probe import build
from mhc_graph import sinkhorn_source
from packed_kv_pipeline import GraphLowering
from partition_graph import export


def engram_inputs(config, layer, rng):
    lookbacks = config["engram_max_ngram_size"]
    vocab = config["engram_compressed_vocab_size"]
    tables = bucket_primes(config)
    rng_layer = np.random.default_rng(10007 * layer)
    multipliers = (
        2
        * rng_layer.integers(
            0, (np.iinfo(np.int64).max // vocab) // 2, (1, lookbacks), dtype=np.int64
        )
        + 1
    )
    tokens = rng.integers(1, vocab, (1, lookbacks), dtype=np.int64)
    primes = tables[layer]
    products = [int(x) * int(y) for x, y in zip(tokens[0], multipliers[0], strict=True)]
    rows = []
    offset = 0
    for prefix, gram in enumerate(primes, 2):
        rolling = products[0]
        for value in products[1:prefix]:
            rolling ^= value
        for size in gram:
            rows.append(offset + rolling % size)
            offset += size
    expected = np.array([rows], "<i8")
    data = {
        "compressed_tokens": tokens.astype("<i8").tobytes(),
        "multipliers": multipliers.astype("<i8").tobytes(),
        "row_ids": np.zeros_like(expected).tobytes(),
    }
    return hash_source(primes), data, expected, {"primes": primes, "layer": layer}


def mhc_inputs(rng):
    mixed, base = [
        rng.integers(-63, 64, (1, 24)).astype(np.float32) / 32 for _ in range(2)
    ]
    scale = np.array([[0.25, 0.5, 0.125]], np.float32)
    logits = mixed.astype(np.float64) * np.repeat(scale, [4, 4, 16], 1) + base
    pre = 1 / (1 + np.exp(-logits[:, :4])) + 1e-6
    post = 2 / (1 + np.exp(-logits[:, 4:8]))
    matrix = logits[:, 8:].reshape(4, 4)
    exp = np.exp(matrix - matrix.max(axis=1, keepdims=True))
    matrix = exp / exp.sum(axis=1, keepdims=True) + 1e-6
    matrix /= matrix.sum(axis=0, keepdims=True) + 1e-6
    for _ in range(19):
        matrix /= matrix.sum(axis=1, keepdims=True) + 1e-6
        matrix /= matrix.sum(axis=0, keepdims=True) + 1e-6
    expected = np.concatenate((pre, post, matrix.reshape(1, 16)), axis=1).astype("<f4")
    data = {
        "mixed": mixed,
        "base": base,
        "scale": scale,
        "out_buffer": np.zeros_like(expected),
    }
    return sinkhorn_source(), data, expected, {"streams": 4, "sinkhorn_iterations": 20}


def execute(args):
    rng = np.random.default_rng(args.seed)
    if args.operator == "mhc":
        fixture = mhc_inputs(rng)
        atol = 2e-6
    else:
        if args.checkpoint_config is None:
            raise ValueError("Engram requires the pinned inference config")
        fixture = engram_inputs(
            json.loads(args.checkpoint_config.read_text()), args.layer, rng
        )
        atol = 0
    (source, result), data, expected, metadata = fixture
    origin = args.output / "frontend" / "bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source), args.ssm, data, core, observations=[result]
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    np.savez(origin / "oracle.npz", **{result: expected})
    (origin / "runtime.txt").write_text(
        f"scope {args.operator}_local_ssm\nmax_cycles 4000000\n"
        f"tick_limit 160000001\nabsolute_tolerance {atol}\n"
    )
    decision = {
        "precision": "FP32 diagnostic" if atol else "mixed diagnostic",
        "model_acceptance": False,
        "native_active_cards": 1,
        "intra_card_tp": 1,
        "sram_placement": "assigned-core",
    }
    decision["device_decision_checks"] = [
        {"tensor": result, "producer": result, "dtype": expected.dtype.str}
    ]
    (origin / "decision.json").write_text(json.dumps(decision))
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file() and p.name != "hashes.json"
            }
        )
    )
    partition = args.output / "bundle"
    export(origin, partition, args.ssm)
    native = build(
        partition, args.output / "fused", args.ssm, fp32_absolute_tolerance=atol
    )
    command = [
        str(args.binary),
        str(native),
        str(args.output / "execution"),
        str(args.latency),
        "1",
        "1",
        "cycle",
    ]
    with (args.output / "run.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((args.output / "execution.summary.json").read_text())
    raw = args.output / f"execution.core0.tensor_{result}.bin"
    actual = np.frombuffer(raw.read_bytes(), expected.dtype).reshape(expected.shape)
    max_error = (
        float(np.max(np.abs(actual.astype(np.float64) - expected))) if atol else 0
    )
    numeric_ok = max_error <= atol if atol else np.array_equal(expected, actual)
    if not (
        numeric_ok
        and summary["numeric_equal"]
        and summary["drained"]
        and summary["retired_blocks"]
        and summary["retired_insts"]
        and not summary["stop_code"]
        and summary["sent"] == summary["received"]
    ):
        raise ValueError("reference output, retirement, or drain failed")
    (args.output / "validation.json").write_text(
        json.dumps(
            {
                **metadata,
                "operator": args.operator,
                "seed": args.seed,
                "native_command": command,
                "local_sram_first_ticks": args.latency,
                "output_sha256": digest(raw),
                "numeric_pass": True,
                "max_absolute_error": max_error,
                "absolute_tolerance": atol,
                "probe_sha256": digest(args.binary),
                "checkpoint_config_sha256": (
                    digest(args.checkpoint_config) if args.checkpoint_config else None
                ),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ssm", "binary", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--checkpoint-config", type=Path)
    p.add_argument("--operator", choices=("mhc", "engram"), required=True)
    p.add_argument("--layer", type=int, choices=(1, 14), default=1)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--latency", type=int, default=660)
    execute(p.parse_args())


if __name__ == "__main__":
    main()
