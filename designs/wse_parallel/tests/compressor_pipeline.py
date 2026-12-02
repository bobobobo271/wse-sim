#!/usr/bin/env python3
"""Three-position compressor/KV state gate, not teacher-forced model decode.

The 127-token initial state is independently prefilled. Device positions
127/128/129 share one persistent ELF and backing; ratio-two appends at 127/129.
Byte comparisons cover the entire packed cache including untouched history.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from packed_kv_pipeline import (
    Source,
    GraphLowering,
    validate,
    reference as quant_reference,
)
from quant_pipeline import oracle
from attention_pipeline import rms, inputs
from compressor_graph import (
    append_compressor,
    append_compressed_kv,
    read_compressed_row,
)


def mm(a, b):
    return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)


def reference_latent(kv, scores, gamma):
    shifted = scores.astype(np.float64) - scores.max(axis=0, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    pooled = (
        (kv.astype(np.float64) * probabilities)
        .sum(axis=0, keepdims=True)
        .astype(np.float32)
    )
    return oracle(rms(oracle(pooled, "BF16"), gamma), "BF16")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(1017)

    def values(shape):
        return rng.integers(-31, 32, shape).astype(np.float32) / 64

    raw = oracle(values((130, 32)), "BF16")
    wkv, wgate = values((32, 32)), values((32, 32))
    gamma = np.ones((1, 32), np.float32)
    projected, scores = mm(raw, wkv), mm(raw, wgate)
    packed, scales, decoded = [], [], []
    # Reference prefill includes actual pooling, norm, group-start RoPE and quantization.
    for j in range(65):
        latent = reference_latent(
            projected[j * 2 : j * 2 + 2], scores[j * 2 : j * 2 + 2], gamma
        )
        rotated = mm(latent, inputs(1017, j * 2)["rope"])
        result, row, scale = quant_reference(rotated)
        packed.append(row)
        scales.append(scale)
        decoded.append(result)
    s = Source()
    data = {
        "kv_state": projected[[126, 125]],
        "score_state": scores[[126, 125]],
        "compressor_wkv": wkv,
        "compressor_wgate": wgate,
        "compressor_gamma": gamma,
        "cache": b"".join(packed[:63]) + bytes(32),
        "scales": b"".join(scales[:63]) + bytes(4),
        "output_buffer": np.zeros((1, 64), np.float32),
    }
    s.param("kv_state", (2, 32))
    s.param("score_state", (2, 32))
    s.param("cache", (65, 32), "FP4")
    s.param("scales", (65, 2), "FP8E4M3FN")
    kv_state, score_state, cache, scale_cache = (
        "kv_state",
        "score_state",
        "cache",
        "scales",
    )
    transitions = []
    for position in (127, 128, 129):
        prefix = f"p{position}"
        x = s.param(prefix + "_x", (1, 32))
        data[x] = raw[position : position + 1]
        latent, kv_state, score_state = append_compressor(
            s, prefix, x, position, 2, kv_state, score_state
        )
        if latent is not None:
            rope = s.param(prefix + "_rope", (32, 32))
            data[rope] = inputs(1017, position - 1)["rope"]
            _, cache, scale_cache = append_compressed_kv(
                s, prefix, latent, rope, cache, scale_cache, position, 2, 65
            )
        transitions.append(
            {
                "position": position,
                "kv_version": position + 1,
                "partial_slot": position % 2,
                "append": latent is not None,
                "valid_compressed_positions": (position + 1) // 2,
                "cache_tensor": cache,
                "scale_tensor": scale_cache,
            }
        )
    s.param("output_buffer", (1, 64))
    output = "output_buffer"
    for index, slot in enumerate((63, 64)):
        row = read_compressed_row(s, f"read{slot}", cache, scale_cache, slot)
        output = s.op(
            f"result{slot}", f"pl.assemble({output}, {row}, [0, {index*32}])", (1, 64)
        )
    source = s.render(output, "CompressedState")
    bundle = a.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(
        np.concatenate(decoded[63:], axis=1).astype("<f4").tobytes()
    )
    (bundle / "runtime.txt").write_text(
        "scope compressor_state\nmax_cycles 1000000\ntick_limit 40000001\n"
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "mode": "compressor_state_test",
                "transitions": transitions,
            },
            indent=2,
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
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    checks = {"final_values": completed.returncode == 0}
    for name, expected in [
        (cache, b"".join(packed)),
        (scale_cache, b"".join(scales)),
        (kv_state, projected[[128, 129]].astype("<f4").tobytes()),
        (score_state, scores[[128, 129]].astype("<f4").tobytes()),
    ]:
        path = a.output / ("execution.core0.tensor_" + name + ".bin")
        if name in (kv_state, score_state) and path.exists():
            checks[name] = bool(
                np.allclose(
                    np.frombuffer(path.read_bytes(), "<f4"),
                    np.frombuffer(expected, "<f4"),
                    atol=2e-5,
                    rtol=2e-5,
                )
            )
        else:
            checks[name] = path.exists() and path.read_bytes() == expected
    report = {
        "pass": all(checks.values()),
        "checks": checks,
        "argv": cmd,
        "seed": 1017,
        "state_tolerance": {"absolute": 2e-5, "relative": 2e-5},
        "packed_and_final_tolerance": 0,
        "initial_context_len": 127,
        "positions": [127, 128, 129],
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
