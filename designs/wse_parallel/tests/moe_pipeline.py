#!/usr/bin/env python3
"""Six-of-sixteen router, selected experts and shared expert, real device graph.

FP32 diagnostic decision replay. The CPU supplies a reproducible decision;
device ranks, unnormalized scores and all selected weights are compared.
Expert ownership is recorded for EP8 but this gate executes on one core.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from pypto import language as pl
from attention_pipeline import GraphLowering, run, PROJECT

sys.path.insert(0, str(PROJECT / "frontend"))
from moe_graph import moe_source


def moe_inputs(seed=1017, x=None, expert_count=16):
    rng = np.random.default_rng(seed)

    def values(shape):
        return rng.integers(-7, 8, size=shape).astype(np.float32) / 16

    d = {
        "x": values((1, 32)) if x is None else x,
        "router": values((32, expert_count)),
        "router_bias": values((1, expert_count)),
        "ones_matrix": np.ones((expert_count, expert_count), np.float32),
        "zeros_matrix": np.zeros((expert_count, expert_count), np.float32),
        "zeros_column": np.zeros((expert_count, 1), np.float32),
        "tie_precedence": (
            np.arange(expert_count)[None, :] < np.arange(expert_count)[:, None]
        ).astype(np.float32),
        "rank_limit": np.full((expert_count, 1), 6, np.float32),
    }
    for name in ["shared"] + [f"expert{i}" for i in range(expert_count)]:
        for suffix in ["w1", "w2", "w3"]:
            d[name + "_" + suffix] = values((32, 32))
    return d


def moe_reference(d):
    expert_count = d["router"].shape[1]
    x = d["x"].astype(np.float64)
    scores = np.sqrt(np.logaddexp(0, x @ d["router"]))
    biased = scores + d["router_bias"]
    if expert_count == 384 and (
        not np.all(np.isfinite(biased)) or np.any(biased <= -np.finfo(np.float32).max)
    ):
        raise ValueError(
            "top6 replay scores violate the finite removal-sentinel contract"
        )
    order = np.lexsort((np.arange(expert_count), -biased[0]))
    ranks = np.empty(expert_count, np.float32)
    ranks[order] = np.arange(expert_count)
    if expert_count == 384:
        ranks = np.minimum(ranks, 6)
    experts = [int(i) for i in order[:6]]
    weights = np.zeros((1, expert_count), np.float64)
    weights[0, experts] = scores[0, experts] / (scores[0, experts].sum() + 1e-20) * 1.5

    def expert(name, weight=1):
        gate = np.minimum(x @ d[name + "_w1"], 10)
        up = np.clip(x @ d[name + "_w3"], -10, 10)
        return (gate / (1 + np.exp(-gate)) * up * weight) @ d[name + "_w2"]

    shared = expert("shared")
    output = shared.copy()
    traces = {
        "router_scores": scores.astype(np.float32),
        "router_ranks": ranks.reshape(expert_count, 1),
        "routing_weights": weights.astype(np.float32),
        "shared_output": shared.astype(np.float32),
    }
    for e in experts:
        result = expert(f"expert{e}", weights[0, e])
        output += result
        traces[f"expert{e}_output"] = result.astype(np.float32)
    traces[f"expert{experts[-1]}_combined"] = output.astype(np.float32)
    return experts, traces, float(biased[0, order[5]] - biased[0, order[6]])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssm", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    data = moe_inputs()
    experts, oracle, margin = moe_reference(data)
    source, result = moe_source(experts)
    bundle = args.output / "bundle"
    core = bundle / "core0"
    GraphLowering(pl.parse_program(source), args.ssm, data, core).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(oracle[result].astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope moe_top6_fp32_decision_replay_diagnostic\nmax_cycles 2000000\ntick_limit 80000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    decision = {
        "mode": "functional_decision_replay",
        "seed": 1017,
        "experts": experts,
        "owner_cards": [e % 8 for e in experts],
        "selection_margin": margin,
        "tie_break": "lower expert ID first",
        "execution_cards": 1,
        "EP8_timing_validated": False,
        "decision_producer": "router_ranks",
        "consumption": "after SYS retirement boundary; device routing_weights",
        "precision": "FP32 diagnostic; packed FP4 not yet enabled",
    }
    (bundle / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    np.savez(args.output / "oracle.npz", **oracle)
    report = run(args.output, args.ssm)
    if (args.output / "execution.core0.tensor_router_ranks.bin").exists():
        actual = np.fromfile(
            args.output / "execution.core0.tensor_router_ranks.bin", dtype="<f4"
        )
        report["exact_ranks"] = bool(
            np.array_equal(actual, oracle["router_ranks"].ravel())
        )
        report["pass"] &= report["exact_ranks"]
        (args.output / "validation.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
