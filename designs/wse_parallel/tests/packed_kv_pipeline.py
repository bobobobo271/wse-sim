#!/usr/bin/env python3
"""Nonzero and all-zero block quantization, exact packed bytes, real SSM/WSE.

Input is 4x32, seed 1017; each group has 16 elements and one E4M3 scale.
Packed and decoded outputs must match exactly; no numerical tolerance added.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from pypto import language as pl

from quant_pipeline import oracle, packed_oracle

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "frontend"), str(PROJECT / "kernels")]
from attention_graph import Source  # noqa: E402
from lower_graph import GraphLowering  # noqa: E402
from quant_graph import append_kv_quant  # noqa: E402
from validate_graph import validate  # noqa: E402


def reference(values):
    grouped = oracle(values, "BF16").reshape(-1, 16)
    amax = np.maximum(
        np.max(np.abs(grouped), axis=1, keepdims=True), np.float32(6 * 2**-9)
    )
    scale = oracle(amax * np.float32(1 / 6), "FP8E4M3FN")
    normalized = np.clip(grouped / scale, -6, 6)
    decoded = oracle(oracle(normalized, "FP4") * scale, "BF16").reshape(values.shape)
    return (
        decoded,
        packed_oracle(normalized, "FP4"),
        packed_oracle(amax * np.float32(1 / 6), "FP8E4M3FN"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = Source()
    s.param("x", (4, 32))
    append_kv_quant(s, "kv", "x")
    source = s.render("kv", "PackedKV")
    values = (
        np.random.default_rng(1017).integers(-47, 48, (4, 32)).astype(np.float32) / 19
    )
    values[0, :16] = 0
    values[1, :16] *= np.float32(2**-12)
    expected, packed, scales = reference(values)
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, {"x": values}, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope packed_kv\nmax_cycles 200000\ntick_limit 8000001\n"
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
                for f in sorted(bundle.rglob("*"))
                if f.is_file()
            }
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
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    checks = {"decoded": completed.returncode == 0}
    for name, data in [("kv_packed", packed), ("kv_scales", scales)]:
        path = a.output / ("execution.core0.tensor_" + name + ".bin")
        checks[name] = path.exists() and path.read_bytes() == data
    result = {
        "pass": all(checks.values()),
        "checks": checks,
        "argv": cmd,
        "seed": 1017,
        "packed_bytes": len(packed),
        "scale_bytes": len(scales),
        "tolerance": 0,
    }
    (a.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
