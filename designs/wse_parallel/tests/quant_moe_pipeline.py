#!/usr/bin/env python3
"""B1 hidden32/intermediate32 E16/top6, actual packed EP8 expert execution."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering, validate
from moe_pipeline import moe_inputs, moe_reference
from quant_pipeline import oracle as convert, packed_oracle
from mx_quant_pipeline import reference as mx_reference, scale_reference
from quant_moe_graph import append_quant_moe
from partition_graph import export as partition


def quantized_case(data):
    """Independent value oracle and real packed backing for one MoE input."""
    d = dict(data)
    d["x"] = convert(d["x"], "BF16")
    selected, routing, margin = moe_reference(d)
    oracle = {
        k: routing[k] for k in ("router_ranks", "router_scores", "routing_weights")
    }
    decoded = {}
    backing_experts = range(384) if d["router"].shape[1] == 384 else selected
    for name in ["shared"] + [f"expert{e}" for e in backing_experts]:
        for suffix in ("w1", "w2", "w3"):
            key = name + "_" + suffix
            # Checkpoint layout is [output,input]; old FP32 oracle uses [input,output].
            w = d[key].T.copy()
            if name == "shared":
                scales, scale = scale_reference(
                    np.array([[max(float(np.max(np.abs(w))), 1e-4) / 448]], np.float32)
                )
                normalized = w / scale
                packed = packed_oracle(normalized, "FP8E4M3FN")
                decoded[key] = convert(normalized, "FP8E4M3FN") * scale
            else:
                decoded[key], packed, scales = mx_reference(w, "FP4")
            d[key + "_packed"], d[key + "_scales"] = packed, scales

    def linear(key, x):
        quantized, _, _ = mx_reference(x, "FP8E4M3FN")
        accumulated = (
            quantized.astype(np.float64) @ decoded[key].astype(np.float64).T
        ).astype(np.float32)
        return convert(accumulated, "BF16")

    def expert(name, weight=None):
        gate = np.minimum(linear(name + "_w1", d["x"]), np.float32(10))
        up = np.clip(linear(name + "_w3", d["x"]), -10, 10)
        value = (
            gate.astype(np.float64) / (1 + np.exp(-gate.astype(np.float64))) * up
        ).astype(np.float32)
        if weight is not None:
            value = value * weight
        result = linear(name + "_w2", convert(value, "BF16"))
        oracle[name + "_output"] = result
        return result

    result = np.zeros((1, 32), np.float32)
    for e in sorted(selected):
        result += expert(f"expert{e}", routing["routing_weights"][0, e])
    result += expert("shared")
    result = convert(result, "BF16")
    oracle["moe_output"] = result
    return d, oracle, selected, margin


def export(a):
    d, oracle, selected, margin = quantized_case(moe_inputs(a.seed))
    result = oracle["moe_output"]
    s = Source()
    s.param("x", (1, 32))
    output = append_quant_moe(s, "x", selected)
    d.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    source = s.render(output, "QuantMoE")
    bundle = a.output / "frontend/bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), a.ssm, d, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(result.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope quantized_moe_ep8\nmax_cycles 15000000\ntick_limit 600000001\n"
    )
    np.savez(bundle / "oracle.npz", **oracle)
    decision = {
        "precision": "mixed diagnostic",
        "model_acceptance": False,
        "seed": a.seed,
        "layer": "MoE_only",
        "experts": selected,
        "router_margin": margin,
        "routed_weight": "FP4 packed + E8M0 per row/32",
        "shared_weight": "FP8 + E8M0 per32x32",
        "activation": "BF16 -> FP8 per32 with E8M0; FP32 CUBE accumulate -> BF16",
        "combine_order": "expert ID ascending FP32, shared last, final BF16",
        "not_yet_covered": [
            "full hidden5120/intermediate2304",
            "batched owners",
            "checkpoint weights",
        ],
    }
    (bundle / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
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
    partition(bundle, a.output / "bundle", a.ssm)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--export-only", action="store_true")
    a = p.parse_args()
    export(a)
    if a.export_only:
        return
    cmd = [
        str(a.ssm / "bin/wse_ssm_probe"),
        str(a.output / "bundle"),
        str(a.output / "execution"),
        "660",
        "4",
        "8",
    ]
    with (a.output / "run.log").open("w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    checks = {"completed": completed.returncode == 0}
    with np.load(a.output / "bundle/oracle.npz") as oracle:
        for name in oracle.files:
            path = a.output / f"execution.core0.tensor_{name}.bin"
            actual = np.fromfile(path, dtype="<f4") if path.exists() else np.array([])
            expected = oracle[name].ravel()
            exact = name not in ("routing_weights", "router_scores")
            checks[name] = bool(
                actual.size == expected.size
                and (
                    np.array_equal(actual, expected)
                    if exact
                    else np.allclose(actual, expected, atol=2e-5, rtol=2e-5)
                )
            )
    report = {
        "pass": all(checks.values()),
        "checks": checks,
        "argv": cmd,
        "scope": "packed reduced MoE, EP8",
        "full_model_acceptance": False,
        "tolerance": "BF16 expert/combined output and ranks exact; FP32 router scores/weights atol=rtol=2e-5",
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
