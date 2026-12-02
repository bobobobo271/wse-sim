#!/usr/bin/env python3
"""Real PyPTO/SSM MXFP4 and MXFP8 storage, plus exact E8M0 boundaries."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from packed_kv_pipeline import Source, GraphLowering, validate
from quant_pipeline import oracle, packed_oracle
from quant_graph import append_mx_quant, append_e8m0_scale


def scale_reference(values):
    bits = values.astype(np.float32).view(np.uint32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)
    scale = (exponent.astype(np.uint32) << 23).view(np.float32)
    return exponent.astype(np.uint8).tobytes(), scale


def reference(values, kind):
    x = oracle(values, "BF16").reshape(-1, 32)
    limit = 6.0 if kind == "FP4" else 448.0
    maximum = np.maximum(
        np.max(np.abs(x), axis=1, keepdims=True),
        np.float32(6 * 2**-126 if kind == "FP4" else 1e-4),
    )
    encoded, scale = scale_reference(maximum * np.float32(1 / limit))
    normalized = np.clip(x / scale, -limit, limit)
    output = oracle(oracle(normalized, kind) * scale, "BF16").reshape(values.shape)
    return output, packed_oracle(normalized, kind), encoded


def run_case(a, kind):
    root = a.output / kind
    bundle = root / "bundle"
    core = bundle / "core0"
    s = Source()
    if kind == "E8M0":
        base = np.array([2.0**e for e in (-100, -20, -8, 0, 16, 100)], np.float32)
        values = np.stack(
            [
                np.nextafter(base, np.float32(0)),
                base,
                np.nextafter(base, np.float32(np.inf)),
            ],
            axis=1,
        ).reshape(-1, 1)
        s.param("x", values.shape)
        _, output = append_e8m0_scale(s, "scale", "x")
        encoded, expected = scale_reference(values)
        expected_bytes = {"scale": encoded}
    else:
        values = (
            np.random.default_rng(1017).integers(-47, 48, (4, 32)).astype(np.float32)
            / 19
        )
        values[0] = 0
        values[1] *= np.float32(2**-12)
        s.param("x", values.shape)
        output, _, _ = append_mx_quant(s, "mx", "x", kind)
        expected, packed, encoded = reference(values, kind)
        expected_bytes = {"mx_packed": packed, "mx_scales": encoded}
    data = {"x": values} | {k: np.array(v, np.float32) for k, v in s.constants.items()}
    source = s.render(output, "MXQuant")
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope mx_quant\nmax_cycles 3000000\ntick_limit 120000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "scale_encoding": "E8M0 in UINT8 storage",
            }
        )
    )
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(bundle)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(bundle.rglob("*"))
                if f.is_file()
            }
        )
    )
    validate(bundle)
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(bundle),
        str(root / "execution"),
        "660",
        "4",
        "1",
    ]
    with (root / "run.log").open("w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    checks = {"values": completed.returncode == 0}
    for name, expected in expected_bytes.items():
        path = root / ("execution.core0.tensor_" + name + ".bin")
        checks[name] = path.exists() and path.read_bytes() == expected
    report = {
        "pass": all(checks.values()),
        "checks": checks,
        "argv": cmd,
        "shape": list(values.shape),
        "seed": 1017,
        "tolerance": 0,
    }
    (root / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(kind, report["checks"], flush=True)
    return report["pass"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    results = [run_case(a, k) for k in ("E8M0", "FP4", "FP8E4M3FN")]
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
