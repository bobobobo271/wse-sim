#!/usr/bin/env python3
"""Native tiled GEMM with M/N/K tails and exact dyadic data (seed1017).

M33 N159 K261 forces multiple tiles on all axes, K accumulation, and padding.
Maximum Local Tile is 64 KiB. Every staging copy and partial sum runs on SSM.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(1017)
    data = {
        "a": rng.integers(-7, 8, (33, 261)).astype(np.float32) / 8,
        "b": rng.integers(-7, 8, (261, 159)).astype(np.float32) / 8,
    }
    expected = (data["a"].astype(np.float64) @ data["b"].astype(np.float64)).astype(
        "<f4"
    )
    s = Source()
    s.param("a", (33, 261))
    s.param("b", (261, 159))
    s.op("output", "pl.matmul(a, b)", (33, 159))
    source = s.render("output", "TiledMatmul")
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (bundle / "runtime.txt").write_text(
        "scope tiled_matmul\nmax_cycles 3000000\ntick_limit 120000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {"precision": "FP32 diagnostic", "model_acceptance": False, "seed": 1017}
        )
    )
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(bundle)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(bundle.rglob("*"))
                if f.is_file()
            },
            indent=2,
        )
    )
    validate(bundle)
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(bundle),
        str(a.output / "execution"),
        "660",
        "4",
        "1",
    ]
    with (a.output / "run.log").open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    report = {
        "pass": result.returncode == 0,
        "argv": cmd,
        "seed": 1017,
        "shape": {"m": 33, "n": 159, "k": 261},
        "tolerance": 0,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
