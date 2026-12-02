#!/usr/bin/env python3
"""Nonzero INT64 data under >32 distinct scalar store cache lines.

Same frozen PyPTO IR/ELF is usable with the historical and corrected adapter.
This targets the L1D shadow refill deadlock exposed by Engram plus KV gathers.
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
    p.add_argument("--binary", type=Path)
    p.add_argument("--stage", choices=("export", "run", "all"), default="all")
    p.add_argument("--prefix", default="execution")
    a = p.parse_args()
    bundle = a.output / "bundle"
    if a.stage != "run":
        s = Source()
        count = 160
        s.param("input", (1, count), "INT64")
        s.param("zero", (1, 1), "INT64")
        values = np.random.default_rng(1017).integers(
            -100000, 100001, (1, count), dtype=np.int64
        )
        total = "zero"
        for i in range(count):
            v = s.op(f"value{i}", f"pl.view(input, [1, 1], [0, {i}])", (1, 1))
            product = s.op(f"product{i}", f"pl.mul({v}, {i+1})", (1, 1))
            total = s.op(f"sum{i}", f"pl.add({total}, {product})", (1, 1))
        expected = int(sum(int(values[0, i]) * (i + 1) for i in range(count)))
        source = s.render(total, "ScalarStorePressure", output_dtype="INT64")
        core = bundle / "core0"
        GraphLowering(
            pl.parse_program(source),
            a.ssm,
            {"input": values.astype("<i8").tobytes(), "zero": bytes(8)},
            core,
        ).lower()
        (core / "source.py").write_text(source)
        (core / "expected.bin").write_bytes(np.array([expected], "<i8").tobytes())
        (bundle / "runtime.txt").write_text(
            "scope scalar_store_pressure\nmax_cycles 500000\ntick_limit 20000001\n"
        )
        (bundle / "decision.json").write_text(
            json.dumps(
                {
                    "precision": "mixed diagnostic",
                    "model_acceptance": False,
                    "seed": 1017,
                    "count": count,
                    "expected_int64": expected,
                }
            )
            + "\n"
        )
        (bundle / "hashes.json").write_text(
            json.dumps(
                {
                    str(f.relative_to(bundle)): hashlib.sha256(
                        f.read_bytes()
                    ).hexdigest()
                    for f in sorted(bundle.rglob("*"))
                    if f.is_file()
                },
                indent=2,
            )
            + "\n"
        )
        validate(bundle)
    if a.stage == "export":
        return
    binary = a.binary or a.ssm / "bin/wse_ssm_probe"
    cmd = [str(binary), str(bundle), str(a.output / a.prefix), "660", "0", "1"]
    with (a.output / f"{a.prefix}.log").open("w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    actual = a.output / f"{a.prefix}.core0.output.bin"
    result = {
        "pass": completed.returncode == 0
        and actual.exists()
        and actual.read_bytes() == (bundle / "core0/expected.bin").read_bytes(),
        "returncode": completed.returncode,
        "argv": cmd,
        "seed": 1017,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "comparison": "exact INT64 bytes",
    }
    (a.output / f"{a.prefix}.validation.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
