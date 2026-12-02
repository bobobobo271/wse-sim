#!/usr/bin/env python3
"""Small checkpoint-precision SWA attention, including grouped wo_a and KV write.

Seed1017; hidden32, two heads of32, qrank32, two output groups/rank32,
RoPE8, initial context127. Packed FP8 dense weights and SWA, BF16 wo_a,
online64 softmax. Final BF16 and packed cache bytes use zero tolerance.
This covers attention's precision order; compressed sources remain separate.
"""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from checkpoint_attention_graph import AttentionShape, append_attention
from quant_graph import cast
from quant_pipeline import oracle as convert, packed_oracle
from mx_quant_pipeline import reference as mx, scale_reference
from sparse_attention_pipeline import reference as sparse
from partition_graph import export
from artifact_io import digest


def functional_case(seed=1017, position=127, x_override=None):
    shape = AttentionShape(
        hidden=32, heads=2, head_dim=32, q_rank=32, o_rank=32, groups=2, rope_dim=8
    )
    rng = np.random.default_rng(seed)
    data, weights = {}, {}
    for name, dims in {
        "wqa": (32, 32),
        "wqb": (64, 32),
        "wkv": (32, 32),
        "wob": (32, 64),
    }.items():
        raw = rng.integers(-7, 8, dims).astype(np.float32) / 32
        decoded, normalized = np.empty_like(raw), np.empty_like(raw)
        encoded = np.empty((dims[0] // 32, dims[1] // 32), np.uint8)
        for row in range(0, dims[0], 32):
            for col in range(0, dims[1], 32):
                block = raw[row : row + 32, col : col + 32] * np.float32(
                    2 ** ((row + col) // 32 % 3)
                )
                bits, scale = scale_reference(
                    np.array(
                        [[max(float(np.max(np.abs(block))), 1e-4) / 448]], np.float32
                    )
                )
                normalized[row : row + 32, col : col + 32] = block / scale
                decoded[row : row + 32, col : col + 32] = (
                    convert(block / scale, "FP8E4M3FN") * scale
                )
                encoded[row // 32, col // 32] = bits[0]
        data[name + "_packed"] = packed_oracle(normalized, "FP8E4M3FN")
        data[name + "_scales"] = encoded.tobytes()
        weights[name] = decoded
    x = convert(rng.integers(-15, 16, (1, 32)).astype(np.float32) / 16, "BF16")
    if x_override is not None:
        x = convert(np.asarray(x_override, np.float32), "BF16")
        if x.shape != (1, 32):
            raise ValueError("reduced reference input shape")
    data["x"] = packed_oracle(x, "BF16")
    data.update(
        {name: np.ones((1, 32), np.float32) for name in ("gamma", "qgamma", "kvgamma")}
    )
    rotation = np.eye(8, dtype=np.float32)
    for pair in range(4):
        angle = position * 10000.0 ** (-2 * pair / 8)
        c, sn = np.float32(np.cos(angle)), np.float32(np.sin(angle))
        rotation[2 * pair : 2 * pair + 2, 2 * pair : 2 * pair + 2] = [[c, sn], [-sn, c]]
    data.update(
        rope=rotation,
        inverse_rope=rotation.T.copy(),
        sinks=np.array([[0.25], [-0.5]], np.float32),
    )
    for group in range(2):
        weights[f"woa{group}"] = convert(
            rng.integers(-7, 8, (32, 32)).astype(np.float32) / 32, "BF16"
        )
        data[f"woa{group}_weight"] = packed_oracle(weights[f"woa{group}"], "BF16")
    cache, cache_bytes, cache_scales = mx(
        rng.integers(-15, 16, (128, 32)).astype(np.float32) / 16, "FP8E4M3FN"
    )
    data.update(cache_packed=cache_bytes, cache_scales=cache_scales)

    def mm(a, b):
        return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)

    def projection(value, name):
        activation, _, _ = mx(value, "FP8E4M3FN")
        return convert(mm(activation, weights[name].T), "BF16")

    def norm(value):
        v = value.astype(np.float64)
        return convert(
            (v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + 1e-20)).astype(
                np.float32
            ),
            "BF16",
        )

    def rotate(value, inverse=False):
        output = value.copy()
        output[:, -8:] = convert(
            mm(value[:, -8:], rotation.T if inverse else rotation), "BF16"
        )
        return output

    normalized = norm(x)
    qr = norm(projection(normalized, "wqa"))
    q = rotate(projection(qr, "wqb").reshape(2, 32))
    kv = rotate(norm(projection(normalized, "wkv")))
    new, packed, scale = mx(kv, "FP8E4M3FN")
    cache[position % 128] = new[0]
    updated, scales = bytearray(cache_bytes), bytearray(cache_scales)
    updated[(position % 128) * 32 : (position % 128 + 1) * 32] = packed
    scales[position % 128] = scale[0]
    attention = rotate(sparse(q, cache, data["sinks"]), inverse=True)
    quantized, _, _ = mx(attention, "FP8E4M3FN")
    grouped = np.concatenate(
        [convert(mm(quantized[[g]], weights[f"woa{g}"].T), "BF16") for g in range(2)],
        axis=1,
    )
    expected = projection(grouped, "wob")
    oracle = {
        "cache_packed_updated": np.frombuffer(updated, np.uint8),
        "cache_scales_updated": np.frombuffer(scales, np.uint8),
    }
    return shape, data, expected, oracle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    shape, data, expected, oracle = functional_case()
    s = Source()
    s.param("x", (1, shape.hidden), "BF16")
    x = cast(s, "x_fp32", "x", "FP32")
    result = append_attention(s, shape, 127, x)
    source = s.render(result, "CheckpointAttention")
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    oracle[result] = expected
    origin = a.output / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source),
        a.ssm,
        data,
        core,
        code_start=128 << 20,
        backing_bytes=256 << 20,
        observations=oracle,
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (origin / "backing_bytes.txt").write_text(str(256 << 20) + "\n")
    (origin / "runtime.txt").write_text(
        "scope checkpoint_attention\nmax_cycles 10000000\ntick_limit 400000001\n"
    )
    np.savez(origin / "oracle.npz", **oracle)
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "sram_placement": "card-pool",
                "device_decision_checks": [
                    {
                        "tensor": k,
                        "producer": k,
                        "dtype": "|u1" if k.startswith("cache_") else "<f4",
                    }
                    for k in oracle
                ],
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
    export(origin, a.output / "bundle", a.ssm)
    command = [
        str(a.binary),
        str(a.output / "bundle"),
        str(a.output / "execution"),
        "660",
        "1",
        "8",
    ]
    with (a.output / "run.log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    output = a.output / "execution.core0.output.bin"
    passed = (
        status.returncode == 0
        and output.exists()
        and output.read_bytes() == expected.tobytes()
    )
    report = {
        "passed": passed,
        "argv": command,
        "shape": shape.__dict__,
        "seed": 1017,
        "position": 127,
        "tolerance": 0,
        "condition": __doc__,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
