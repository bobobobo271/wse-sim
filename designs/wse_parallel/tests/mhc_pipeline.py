#!/usr/bin/env python3
"""mHC=4, 20 Sinkhorn iterations, independent FP64 oracle, FP32 SSM gate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from pypto import language as pl
from attention_pipeline import GraphLowering, run, PROJECT

sys.path.insert(0, str(PROJECT / "frontend"))
from mhc_graph import mhc_source
from validate_graph import validate


def reference_mixes(residual, fn, base, scale):
    flat = residual.astype(np.float64).reshape(1, -1)
    mixed = (flat @ fn) / np.sqrt(np.mean(flat * flat) + 1e-20)

    def sigmoid(a):
        return 1 / (1 + np.exp(-a))

    pre = sigmoid(mixed[:, :4] * scale[0, 0] + base[:, :4]) + 1e-6
    post = 2 * sigmoid(mixed[:, 4:8] * scale[0, 1] + base[:, 4:8])
    comb = (mixed[:, 8:] * scale[0, 2] + base[:, 8:]).reshape(4, 4)
    comb = np.exp(comb - comb.max(-1, keepdims=True))
    comb = comb / comb.sum(-1, keepdims=True) + 1e-6
    comb = comb / (comb.sum(-2, keepdims=True) + 1e-6)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdims=True) + 1e-6)
        comb = comb / (comb.sum(-2, keepdims=True) + 1e-6)
    return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)


def reference_post(sublayer, residual, post, comb):
    """Independent broadcast/reduce form of official Block.hc_post.

    Use explicit input/output stream axes rather than the lowering's matmul.
    Preserve FP32 multiply, reduction and add boundaries of this diagnostic.
    """
    products = comb[:, :, None] * residual[:, None, :]
    mixed = np.sum(products, axis=0, dtype=np.float32)
    return post.reshape(4, 1) * sublayer + mixed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssm", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hidden", type=int, choices=(32, 5120), default=32)
    args = ap.parse_args()
    rng = np.random.default_rng(1017)

    def values(shape):
        return rng.integers(-7, 8, size=shape).astype(np.float32) / 32

    data = {
        "residual": values((4, args.hidden)),
        "sublayer": values((1, args.hidden)),
        "hc_fn": values((4 * args.hidden, 24)) * np.float32((32 / args.hidden) ** 0.5),
        "hc_base": values((1, 24)),
        "hc_scale": np.array([[0.25, 0.5, 0.125]], np.float32),
    }
    pre, post, comb = reference_mixes(
        data["residual"], data["hc_fn"], data["hc_base"], data["hc_scale"]
    )
    expected = reference_post(data["sublayer"], data["residual"], post, comb)
    source = mhc_source(args.hidden)
    bundle = args.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), args.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope mhc4_sinkhorn20_fp32_diagnostic\nmax_cycles 12000000\ntick_limit 480000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    np.savez(
        args.output / "oracle.npz",
        hc_pre=pre,
        hc_post=post,
        hc_comb_c19=comb,
        output=expected,
    )
    (bundle / "decision.json").write_text(
        json.dumps(
            {
                "precision": "FP32 diagnostic",
                "model_acceptance": False,
                "hidden": args.hidden,
                "seed": 1017,
                "streams": 4,
                "sinkhorn_iterations": 20,
                "fn_scale_relative_to_hidden32": (32 / args.hidden) ** 0.5,
                "absolute_tolerance": 2e-5,
                "relative_tolerance": 2e-5,
                "scope": "mHC operator only",
            },
            indent=2,
        )
        + "\n"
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
        + "\n"
    )
    validate(bundle)
    report = run(args.output, args.ssm)
    report.update(hidden=args.hidden, seed=1017, scope="mHC operator only")
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
