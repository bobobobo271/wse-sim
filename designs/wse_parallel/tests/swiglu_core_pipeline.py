"""Execute the full packed-expert SwiGLU lane from local BF16 operands."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from packed_kv_pipeline import GraphLowering
from partition_graph import export
from local_fused_probe import build
from quant_moe_graph import swiglu_source
from quant_pipeline import oracle, packed_oracle


def execute(args, case, weighted):
    rng = np.random.default_rng(args.seed)
    shape = (1, args.columns)
    gate, up = [
        oracle(rng.integers(-200, 201, shape).astype(np.float32) / 16, "BF16")
        for _ in range(2)
    ]
    weight = np.array([[0.375]], np.float32)
    data = {"gate": packed_oracle(gate, "BF16"), "up": packed_oracle(up, "BF16")}
    if weighted:
        data["weight"] = weight
    source, result = swiglu_source(args.columns, weighted)
    bounded_gate = np.minimum(gate, 10)
    sigmoid = (1 / (1 + np.exp(-bounded_gate.astype(np.float64)))).astype(np.float32)
    expected = (sigmoid * bounded_gate) * np.clip(up, -10, 10)
    expected = packed_oracle(expected * weight if weighted else expected, "BF16")

    origin = case / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source), args.ssm, data, core, observations=[result]
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected)
    np.savez(origin / "oracle.npz", **{result: np.frombuffer(expected, "<u2")})
    (origin / "runtime.txt").write_text(
        "scope packed_expert_swiglu\nmax_cycles 1000000\ntick_limit 40000001\n"
    )
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "native_active_cards": 1,
                "intra_card_tp": 1,
                "sram_placement": "assigned-core",
                "device_decision_checks": [
                    {"tensor": result, "producer": result, "dtype": "<u2"}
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
    bundle = case / "bundle"
    export(origin, bundle, args.ssm)
    if not args.granular:
        bundle = build(bundle, case / "fused", args.ssm)
    cmd = [
        str(args.binary),
        str(bundle),
        str(case / "execution"),
        str(args.latency),
        "1",
        "1",
        "cycle",
    ]
    with (case / "run.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((case / "execution.summary.json").read_text())
    raw = (case / f"execution.core0.tensor_{result}.bin").read_bytes()
    if (
        raw != expected
        or not summary["drained"]
        or not summary["retired_blocks"]
        or summary["stop_code"]
        or summary["sent"] != summary["received"]
    ):
        raise ValueError("native SwiGLU output, retirement or drain failed")
    return {
        "native_command": cmd,
        "seed": args.seed,
        "columns": args.columns,
        "weighted": weighted,
        "local_sram_first_ticks": args.latency,
        "output_bf16_sha256": digest(case / f"execution.core0.tensor_{result}.bin"),
        "bundle_sha256": digest(
            bundle / ("hashes.json" if args.granular else "manifest.json")
        ),
        "probe_sha256": digest(args.binary),
        "numeric_exact": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ssm", "binary", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--columns", type=int, default=32)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--latency", type=int, default=660)
    p.add_argument("--granular", action="store_true")
    a = p.parse_args()
    for name in ("shared", "expert"):
        root = a.output / name
        result = execute(a, root, name == "expert")
        (root / "validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
