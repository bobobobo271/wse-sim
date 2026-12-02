#!/usr/bin/env python3
"""Three-projection quantized expert driven by rectangular PyPTO IR.

Seed1017, BF16 input, packed FP4 weights and E8M0 scales, FP8 activations,
clipped SwiGLU and routing weight before down projection. CPU is only the oracle.
Default hidden96/intermediate64; full model execution is a separate gate.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from quant_moe_graph import expert
from mx_quant_pipeline import reference as mx
from quant_pipeline import oracle as convert
from partition_graph import export
from artifact_io import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-features", type=int, default=96)
    parser.add_argument("--output-features", type=int, default=64)
    args = parser.parse_args()
    ni, no = args.input_features, args.output_features
    if ni <= 0 or no <= 0 or ni % 32 or no % 32 or ni * no > 12000000:
        raise ValueError(
            "positive aligned dimensions and bounded operator oracle required"
        )
    rng = np.random.default_rng(1017)
    x = convert(rng.integers(-31, 32, (1, ni)).astype(np.float32) / 32, "BF16")
    data = {"x": x, "routing_weight": np.array([[0.25]], np.float32)}
    decoded = {}
    packed_bytes = scale_bytes = 0
    for suffix, shape in (("w1", (no, ni)), ("w3", (no, ni)), ("w2", (ni, no))):
        values = rng.integers(-7, 8, shape).astype(np.float32) / 64
        decoded[suffix], packed, scales = mx(values, "FP4")
        data[f"expert0_{suffix}_packed"] = packed
        data[f"expert0_{suffix}_scales"] = scales
        packed_bytes += len(packed)
        scale_bytes += len(scales)

    def projection(value, suffix):
        quantized, _, _ = mx(value, "FP8E4M3FN")
        return convert(
            (
                quantized.astype(np.float64) @ decoded[suffix].astype(np.float64).T
            ).astype(np.float32),
            "BF16",
        )

    gate = np.minimum(projection(x, "w1"), np.float32(10))
    up = np.clip(projection(x, "w3"), -10, 10)
    activated = (
        gate.astype(np.float64) / (1 + np.exp(-gate.astype(np.float64))) * up
    ).astype(np.float32)
    hidden = convert(activated * np.float32(0.25), "BF16")
    expected = projection(hidden, "w2")
    s = Source()
    s.param("x", (1, ni))
    s.param("routing_weight", (1, 1))
    result = expert(s, "expert0", "x", "FP4", "routing_weight", no)
    source = s.render(result, "QuantizedExpert")
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    origin = args.output / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        data,
        core,
        code_start=2 << 30,
        backing_bytes=4 << 30,
        observations=[result],
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (origin / "backing_bytes.txt").write_text(str(4 << 30) + "\n")
    (origin / "runtime.txt").write_text(
        "scope quantized_expert\nmax_cycles 100000000\ntick_limit 4000000001\n"
    )
    np.savez(origin / "oracle.npz", **{result: expected})
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "sram_placement": "card-pool",
                "device_decision_checks": [{"tensor": result, "producer": result}],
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
    actual = args.output / "execution.core0.output.bin"
    passed = (
        status.returncode == 0
        and actual.exists()
        and actual.read_bytes() == expected.tobytes()
    )
    report = {
        "passed": passed,
        "argv": command,
        "input_features": ni,
        "output_features": no,
        "weight_dtype": "FP4",
        "weight_packed_bytes": packed_bytes,
        "weight_scale_bytes": scale_bytes,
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
