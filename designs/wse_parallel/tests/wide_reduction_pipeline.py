#!/usr/bin/env python3
"""Native wide reductions: M33/K513 and M3/K20481, including every tail.

Seed1017, exact dyadic values, negative-only first rows. The independent
FP64 sum/max oracle is exact in FP32 for these bounded inputs; tolerance0.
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
    s, data, expected = Source(), {}, []
    rng = np.random.default_rng(1017)
    result = s.param("result_buffer", (72, 1))
    data[result] = np.zeros((72, 1), np.float32)
    offset = 0
    for rows, cols in ((33, 513), (3, 20481)):
        name = f"input{rows}_{cols}"
        values = rng.integers(-7, 8, (rows, cols)).astype(np.float32) / 8
        values[0] = -np.abs(values[0]) - 0.125
        data[name] = values
        s.param(name, (rows, cols))
        for op in ("sum", "max"):
            out = s.op(name + "_" + op, f"pl.row_{op}({name})", (rows, 1))
            result = s.op(
                out + "_result", f"pl.assemble({result}, {out}, [{offset}, 0])", (72, 1)
            )
            expected.append(
                getattr(values.astype(np.float64), op)(axis=1, keepdims=True).astype(
                    "<f4"
                )
            )
            offset += rows
    source = s.render(result, "WideReduction")
    bundle = a.output / "bundle"
    GraphLowering(pl.parse_program(source), a.ssm, data, bundle / "core0").lower()
    (bundle / "core0/source.py").write_text(source)
    (bundle / "core0/expected.bin").write_bytes(np.concatenate(expected).tobytes())
    (bundle / "runtime.txt").write_text(
        "scope wide_reduction_operator\nmax_cycles 5000000\ntick_limit 200000001\nabsolute_tolerance 0\nrelative_tolerance 0\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "FP32 diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "shapes": [[33, 513], [3, 20481]],
                "reduction_order": "256-column partials, recursively merged",
                "tolerance": 0,
            },
            indent=2,
        )
        + "\n"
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
        + "\n"
    )
    validate(bundle)
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe_shared_checked"),
        str(bundle),
        str(a.output / "execution"),
        "660",
        "4",
        "1",
    ]
    with (a.output / "run.log").open("w") as log:
        run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    actual = a.output / "execution.core0.output.bin"
    exact = (
        actual.exists()
        and actual.read_bytes() == (bundle / "core0/expected.bin").read_bytes()
    )
    report = {
        "passed": run.returncode == 0 and exact,
        "argv": cmd,
        "returncode": run.returncode,
        "byte_exact": exact,
        "seed": 1017,
        "tolerance": 0,
        "scope": "wide sum and max operators, not decode",
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
