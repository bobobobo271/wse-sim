#!/usr/bin/env python3
"""Bit-exact packed view/assemble through real UINT8 tile transfers.

Seed1017, 33 rows and 257 bytes force both tile tails; source/destination
strides are 518/523 bytes. The FP4 case addresses the same bits as two nibbles.
Untouched destination bytes must retain their sentinel, with zero tolerance.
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
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(1017)
    raw = rng.integers(0, 256, (35, 518), dtype=np.uint8)
    raw[0, :256] = np.arange(256, dtype=np.uint8)
    sentinel = np.full((35, 523), 0xA5, np.uint8)
    expected = sentinel.copy()
    expected[1:34, 5:262] = raw[1:34, 3:260]
    s, data = Source(), {}
    for name, dtype, factor in (("u8", "UINT8", 1), ("fp4", "FP4", 2)):
        s.param(name + "_source", (35, 518 * factor), dtype)
        s.param(name + "_dest", (35, 523 * factor), dtype)
        data[name + "_source"] = raw.tobytes()
        data[name + "_dest"] = sentinel.tobytes()
        value = s.op(
            name + "_view",
            f"pl.view({name}_source, [33, {257 * factor}], [1, {3 * factor}])",
            (33, 257 * factor),
        )
        s.op(
            name + "_output",
            f"pl.assemble({name}_dest, {value}, [1, {5 * factor}])",
            (35, 523 * factor),
        )
    source = s.render("u8_output", "PackedCopy", output_dtype="UINT8")
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (bundle / "runtime.txt").write_text(
        "scope packed_copy\nmax_cycles 3000000\ntick_limit 120000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {"precision": "mixed diagnostic", "model_acceptance": False, "seed": 1017}
        )
    )
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(bundle)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in bundle.rglob("*")
                if f.is_file()
            },
            indent=2,
        )
    )
    validate(bundle)
    argv = [str(a.binary), str(bundle), str(a.output / "execution"), "660", "1", "1"]
    with (a.output / "run.log").open("w") as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
    checks = {}
    for name in ("u8", "fp4"):
        path = a.output / f"execution.core0.tensor_{name}_output.bin"
        checks[name] = path.exists() and path.read_bytes() == expected.tobytes()
    report = {
        "passed": result.returncode == 0 and all(checks.values()),
        "argv": argv,
        "returncode": result.returncode,
        "seed": 1017,
        "copy_shape_bytes": [33, 257],
        "strides_bytes": [518, 523],
        "source_offset_bytes": [1, 3],
        "destination_offset_bytes": [1, 5],
        "checks": checks,
        "tolerance": 0,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
