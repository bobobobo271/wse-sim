#!/usr/bin/env python3
"""Device scale lookup boundaries, with exact independently constructed bits."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate
from quant_graph import decode_e8m0_lookup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = Source()
    s.param("encoded", (4, 1), "UINT8")
    output = decode_e8m0_lookup(s, "decoded", "encoded")
    codes = bytes((0, 1, 127, 254))
    # IEEE754 exponent fields; code0 is the exact subnormal 2^-127.
    expected = np.array(
        [0x00400000, 0x00800000, 0x3F800000, 0x7F000000], dtype="<u4"
    ).tobytes()
    data = {"encoded": codes} | {
        k: np.array(v, np.float32) for k, v in s.constants.items()
    }
    source = s.render(output, "ScaleLookup")
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected)
    (bundle / "runtime.txt").write_text(
        "scope e8m0_lookup\nmax_cycles 1000000\ntick_limit 40000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "input_codes": list(codes),
                "tolerance": 0,
            }
        )
    )
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in bundle.rglob("*")
                if p.is_file()
            },
            indent=2,
        )
    )
    validate(bundle)
    argv = [str(a.binary), str(bundle), str(a.output / "execution"), "660", "1", "1"]
    with (a.output / "run.log").open("w") as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
    actual = a.output / "execution.core0.output.bin"
    passed = (
        result.returncode == 0 and actual.exists() and actual.read_bytes() == expected
    )
    report = {
        "passed": passed,
        "argv": argv,
        "returncode": result.returncode,
        "input_codes": list(codes),
        "expected_bits": ["00400000", "00800000", "3f800000", "7f000000"],
        "tolerance": 0,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
