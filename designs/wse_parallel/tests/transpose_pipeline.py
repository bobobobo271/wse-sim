#!/usr/bin/env python3
"""Native FP32 transpose decomposition through PyPTO and physical SRAM.

Seed1017, exact dyadic values, zero tolerance. Real TLOAD/TSTORE column chunks
are bounded at 4096 rows; no unvalidated TTRANS is used. This is one data-rearrangement
operator, not a decode or expert-compute acceptance claim.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from partition_graph import export
from artifact_io import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=33)
    parser.add_argument("--cols", type=int, default=65)
    parser.add_argument("--max-cycles", type=int, default=3000000)
    args = parser.parse_args()
    if not 0 < args.rows * args.cols <= 16000000:
        raise ValueError("bounded transpose observation requires at most 64 MB")
    values = (
        np.random.default_rng(1017)
        .integers(-31, 32, (args.rows, args.cols))
        .astype(np.float32)
        / 32
    )
    expected = values.T.copy()
    s = Source()
    s.param("input", values.shape)
    s.op("output", "pl.transpose(input, axis1=0, axis2=1)", expected.shape)
    source = s.render("output", "NativeTranspose")
    origin = args.output / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        {"input": values},
        core,
        code_start=128 << 20,
        backing_bytes=256 << 20,
        observations=["output"],
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (origin / "backing_bytes.txt").write_text(str(256 << 20) + "\n")
    (origin / "runtime.txt").write_text(
        f"scope native_transpose\nmax_cycles {args.max_cycles}\ntick_limit {args.max_cycles*40+1}\n"
    )
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "FP32 diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "sram_placement": "card-pool",
                "device_decision_checks": [{"tensor": "output", "producer": "output"}],
            }
        )
    )
    np.savez(origin / "oracle.npz", output=expected)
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
        "shape": [args.rows, args.cols],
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
