#!/usr/bin/env python3
"""Official mHC input-stream reduction, tested with a non-symmetric matrix.

Seed1017; four distinct residual streams, hidden32, dyadic FP32 values.
The broadcast/reduce oracle follows Block.hc_post's explicit tensor axes.
Zero tolerance makes a transposed stream mapping observable without roundoff.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate
from mhc_graph import append_post
from mhc_pipeline import reference_post
from artifact_io import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(1017)
    data = {
        "residual": rng.integers(-15, 16, (4, 32)).astype(np.float32) / 16,
        "sublayer": rng.integers(-7, 8, (1, 32)).astype(np.float32) / 16,
        "post": np.array([[0.25, 0.5, 1.0, 1.5]], np.float32),
        "comb": np.array(
            [[1, 2, 4, 1], [4, 1, 1, 2], [2, 4, 1, 1], [1, 1, 2, 4]], np.float32
        )
        / 8,
    }
    expected = reference_post(
        data["sublayer"], data["residual"], data["post"], data["comb"]
    )
    wrong = data["post"].T * data["sublayer"] + data["comb"] @ data["residual"]
    assert not np.array_equal(expected, wrong)
    s = Source()
    for name, value in data.items():
        s.param(name, value.shape)
    result = append_post(s, "output", "sublayer", "residual", "post", "comb")
    source = s.render(result, "OfficialMhcPost")
    bundle = args.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), args.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (bundle / "runtime.txt").write_text(
        "scope mhc_post_axes\nmax_cycles 1000000\ntick_limit 40000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "FP32 diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "mhc_post_semantics": "official-input-axis-reduction-v1",
            }
        )
    )
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(bundle)): digest(p)
                for p in bundle.rglob("*")
                if p.is_file()
            }
        )
    )
    validate(bundle)
    command = [
        str(args.binary),
        str(bundle),
        str(args.output / "execution"),
        "660",
        "1",
        "1",
    ]
    with (args.output / "run.log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    actual = args.output / "execution.core0.output.bin"
    passed = (
        status.returncode == 0
        and actual.exists()
        and actual.read_bytes() == expected.tobytes()
    )
    report = {
        "passed": passed,
        "argv": command,
        "tolerance": 0,
        "seed": 1017,
        "wrong_orientation_max_error": float(np.max(np.abs(wrong - expected))),
        "condition": __doc__,
    }
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
