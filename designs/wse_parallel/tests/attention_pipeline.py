#!/usr/bin/env python3
"""Reduced layer-0 FP32 attention, including persistent SWA update, on SSM/WSE.

This is an operator integration gate, not a complete checkpoint layer/decode.
Fixed pre-run tolerance: abs=2e-5, rel=2e-5. The longest dot product has 128
FP32 terms (gamma_128 ~ 7.63e-6); normalization/exp/div add rounding. Tests
use well-conditioned nonzero bounded inputs. Routing/argmax need separate
decision-margin checks and are not covered by this tolerance.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from pypto import language as pl

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "frontend"), str(PROJECT / "kernels")]
from attention_graph import attention_source  # noqa: E402
from lower_graph import GraphLowering  # noqa: E402


def rms(x, gamma):
    # FP64 oracle accumulations avoid sharing device reduction/codegen logic.
    xd = x.astype(np.float64)
    return (
        xd / np.sqrt(np.mean(xd * xd, axis=-1, keepdims=True) + 1e-20) * gamma
    ).astype(np.float32)


def inputs(seed, position):
    rng = np.random.default_rng(seed)

    def weight(shape):
        return rng.integers(-7, 8, size=shape).astype(np.float32) / 32

    data = {
        "x": weight((1, 32)),
        "gamma": np.ones((1, 32), np.float32),
        "qgamma": np.ones((1, 32), np.float32),
        "kvgamma": np.ones((1, 32), np.float32),
        "wqa": weight((32, 32)),
        "wqb": weight((32, 64)),
        "wkv": weight((32, 32)),
        "cache": weight((128, 32)),
        "woa0": weight((32, 16)),
        "woa1": weight((32, 16)),
        "wob": weight((32, 32)),
        "out_buffer": np.zeros((1, 32), np.float32),
        "sink0": np.array([[0.25]], np.float32),
        "sink1": np.array([[-0.5]], np.float32),
    }
    # Scaled diagnostic has 8 rotary dimensions. Constants are position data;
    # rotation itself executes as real device matrix arithmetic.
    rope = np.eye(32, dtype=np.float32)
    for j in range(4):
        angle = position * (10000.0 ** (-2 * j / 8))
        c, s = np.float32(np.cos(angle)), np.float32(np.sin(angle))
        k = 24 + 2 * j
        rope[k : k + 2, k : k + 2] = [[c, s], [-s, c]]
    data.update(rope=rope, inverse_rope=rope.T.copy())
    return data


def reference(data, position, packed_swa=False):
    def mm(a, b):
        return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)

    trace = {}
    trace["normalized"] = rms(data["x"], data["gamma"])
    trace["qa"] = mm(trace["normalized"], data["wqa"])
    trace["qr"] = rms(trace["qa"], data["qgamma"])
    trace["queries"] = mm(trace["qr"], data["wqb"])
    trace["kv_projected"] = mm(trace["normalized"], data["wkv"])
    trace["kv_normalized"] = rms(trace["kv_projected"], data["kvgamma"])
    trace["kv_new"] = mm(trace["kv_normalized"], data["rope"])
    cache = data["cache"].copy()
    if packed_swa:
        from mx_quant_pipeline import reference as mx_reference

        trace["kv_quantized"], row, scale = mx_reference(trace["kv_new"], "FP8E4M3FN")
        packed, scales = bytearray(data["cache_packed"]), bytearray(
            data["cache_scales"]
        )
        ring = position % 128
        packed[ring * 32 : (ring + 1) * 32] = row
        scales[ring : ring + 1] = scale
        trace["cache_packed_updated"] = np.frombuffer(bytes(packed), dtype=np.uint8)
        trace["cache_scales_updated"] = np.frombuffer(bytes(scales), dtype=np.uint8)
        cache[position % 128] = trace["kv_quantized"][0]
    else:
        cache[position % 128] = trace["kv_new"][0]
    trace["kv_updated"] = cache
    trace["kt"] = cache.T.copy()
    parts = []
    for h in range(2):
        p = f"h{h}"
        q = mm(trace["queries"][:, h * 32 : (h + 1) * 32], data["rope"])
        trace[p + "rot"] = q
        scores = mm(q, cache.T)
        trace[p + "scores"] = scores
        scaled = scores * np.float32(32**-0.5)
        trace[p + "scaled"] = scaled
        maximum = np.max(scaled, axis=-1, keepdims=True)
        exp = np.exp((scaled - maximum).astype(np.float64)).astype(np.float32)
        denom = exp.astype(np.float64).sum(-1, keepdims=True) + np.exp(
            (data[f"sink{h}"] - maximum).astype(np.float64)
        )
        prob = (exp / denom).astype(np.float32)
        trace[p + "prob"] = prob
        weighted = mm(prob, cache)
        trace[p + "weighted"] = weighted
        unrot = mm(weighted, data["inverse_rope"])
        trace[p + "unrot"] = unrot
        projected = mm(unrot, data[f"woa{h}"])
        trace[p + "projected"] = projected
        parts.append(projected)
    trace["output"] = mm(np.concatenate(parts, axis=1), data["wob"])
    return trace


def export(directory, ssm, seed=1017, position=127, data=None):
    directory = Path(directory)
    bundle = directory / "bundle"
    source = attention_source(position)
    program = pl.parse_program(source)
    data = inputs(seed, position) if data is None else data
    oracle = reference(data, position)
    core = bundle / "core0"
    GraphLowering(program, ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(oracle["output"].astype("<f4").tobytes())
    np.savez(directory / "oracle.npz", **oracle)
    (bundle / "runtime.txt").write_text(
        "scope attention_layer0_fp32_diagnostic\nmax_cycles 2000000\ntick_limit 80000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    contract = {
        "schema_version": "wse-attention-diagnostic-1",
        "seed": seed,
        "layer": 0,
        "position": position,
        "context_len": position,
        "swa_ring": position % 128,
        "kv_version_before": position,
        "kv_version_after": position + 1,
        "mode": "declared_fp32_diagnostic",
        "heads": 2,
        "head_dim": 32,
        "hidden": 32,
        "rope_head_dim": 8,
        "quantization": "not_implemented_in_this_gate",
        "full_layer": False,
        "model_acceptance": False,
        "schedule": "serialized_SYS_boundaries",
        "absolute_tolerance": 2e-5,
        "relative_tolerance": 2e-5,
    }
    (bundle / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    files = {
        str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(bundle.rglob("*"))
        if p.is_file()
    }
    (bundle / "hashes.json").write_text(json.dumps(files, indent=2) + "\n")
    return bundle


def verify_outputs(directory, bundle=None):
    directory = Path(directory)
    bundle = Path(bundle) if bundle else directory / "bundle"
    oracle = (
        bundle / "oracle.npz"
        if (bundle / "oracle.npz").exists()
        else directory / "oracle.npz"
    )
    checks = {}
    decision_path = bundle / "decision.json"
    decision = json.loads(decision_path.read_text()) if decision_path.exists() else {}
    exact_moe = "FP4" in decision.get("moe_precision", "")
    for name, expected in np.load(oracle).items():
        actual = np.fromfile(
            directory / f"execution.core0.tensor_{name}.bin", dtype=expected.dtype
        ).reshape(expected.shape)
        checks[name] = {
            "pass": bool(np.allclose(actual, expected, atol=2e-5, rtol=2e-5)),
            "max_abs_error": float(
                np.max(np.abs(actual.astype(np.float64) - expected))
            ),
            "sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
        }
        if name.endswith(("router_ranks", "index_ranks")):
            checks[name]["pass"] = bool(np.array_equal(actual, expected))
        if expected.dtype == np.uint8:
            checks[name]["pass"] = bool(np.array_equal(actual, expected))
            checks[name]["comparison"] = "exact storage bytes"
        if exact_moe and (
            name == "moe_output"
            or name.endswith("_moe_output")
            or (
                name.endswith("_output")
                and re.search(r"(?:^|_)(?:expert\d+|shared)_", name)
            )
        ):
            checks[name]["pass"] = bool(np.array_equal(actual, expected))
            checks[name]["comparison"] = "exact BF16 values"
    return checks


def run(directory, ssm, latency=660, workers=4, native_trace=False, bundle=None):
    directory = Path(directory)
    bundle = Path(bundle) if bundle else directory / "bundle"
    cmd = [
        str(ssm / "bin/wse_ssm_probe"),
        str(bundle),
        str(directory / "execution"),
        str(latency),
        str(workers),
        "1",
    ]
    start = time.monotonic()
    env = os.environ.copy()
    env.pop("GFSIM_CORE_TRACE_PREFIX", None)
    if native_trace:
        env["GFSIM_CORE_TRACE_PREFIX"] = str((directory / "ssm").resolve())
    with (directory / "run.log").open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    checks = {}
    if result.returncode == 0:
        checks = verify_outputs(directory, bundle)
    report = {
        "argv": cmd,
        "exit_code": result.returncode,
        "host_seconds": time.monotonic() - start,
        "intermediate_checks": checks,
        "pass": result.returncode == 0 and all(c["pass"] for c in checks.values()),
    }
    (directory / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssm", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1017)
    ap.add_argument("--position", type=int, default=127)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--latency-ticks", type=int, default=660)
    ap.add_argument("--stage", choices=["all", "export", "simulate"], default="all")
    args = ap.parse_args()
    if args.stage in ("all", "export"):
        export(args.output, args.ssm, args.seed, args.position)
    if args.stage in ("all", "simulate"):
        result = run(args.output, args.ssm, args.latency_ticks, args.workers)
        print(json.dumps(result, indent=2))
        if not result["pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
