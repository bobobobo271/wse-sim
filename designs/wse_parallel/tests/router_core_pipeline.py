"""Run one complete router projector or owner kernel on a native WSE core."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest
from full_router_pipeline import bf16_exact
from local_fused_probe import build as fuse
from moe_graph import resident_owner_source, resident_panel_source
from packed_kv_pipeline import GraphLowering
from partition_graph import export


def phase(op):
    name = op["output"]
    if name == "activation_fp32":
        return "activation"
    if name == "weight_fp32":
        return "weight"
    if name == "logits":
        return "projection"
    if name.startswith("logits_join") or name == "router_logits":
        return "join"
    if name.startswith(
        (
            "router_exp",
            "router_logarg",
            "router_softplus",
            "router_scores",
            "router_biased",
        )
    ):
        return "score"
    return "rank"


def fixture(role, seed):
    rng = np.random.default_rng(seed)
    hidden = 5120
    # Generate exactly the quantized inputs used in the native multi-core probe.
    weight = rng.integers(-7, 8, (hidden, 384)).astype(np.float32) / 256
    bias = rng.integers(-15, 16, (1, 384)).astype(np.float32) / 128
    bias += np.arange(384, dtype=np.float32).reshape(1, -1) / (1 << 20)
    x = rng.integers(-15, 16, (1, hidden)).astype(np.float32) / 16
    logits = x.astype(np.float64) @ weight.astype(np.float64)
    if role == "panel":
        s, text, out = resident_panel_source(hidden)
        data = {"activation": bf16_exact(x), "weight": bf16_exact(weight[:, :48])}
        return s, text, out, data, {out: logits[:, :48].astype(np.float32)}
    s, text, out = resident_owner_source()
    data = {
        f"panel{i}": logits[:, i * 48 : (i + 1) * 48].astype(np.float32)
        for i in range(8)
    }
    data.update(
        logits_buffer=np.zeros((1, 384), np.float32),
        router_bias=bias,
        rank_limit=np.full((384, 1), 6, np.float32),
        zeros_column=np.zeros((384, 1), np.float32),
    )
    scores = np.sqrt(np.logaddexp(0, logits))
    by = (scores + bias)[0]
    indices = np.lexsort((np.arange(384), -by))
    chosen = indices[:6]
    if by[chosen[-1]] - by[indices[6]] <= 2e-5:
        raise ValueError("routing fixture has an ambiguous selection boundary")
    ranks = np.full((384, 1), 6, np.float32)
    ranks[chosen, 0] = np.arange(6)
    expected = np.zeros((1, 384), dtype=np.float32)
    expected[0, chosen] = 1.5 * scores[0, chosen] / (scores[0, chosen].sum() + 1e-20)
    return (
        s,
        text,
        out,
        data,
        {
            "router_logits": logits.astype(np.float32),
            "resident_ranks": ranks,
            out: expected,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ssm", "binary", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--role", choices=("panel", "owner"), required=True)
    parser.add_argument("--scope", choices=("phase", "whole"), default="phase")
    parser.add_argument("--seed", type=int, default=1017)
    parser.add_argument("--latency", type=int, default=660)
    args = parser.parse_args()
    s, source, out, data, expected = fixture(args.role, args.seed)
    origin = args.output / "frontend/bundle"
    core = origin / "core0"
    data.update({k: np.asarray(v, dtype=np.float32) for k, v in s.constants.items()})
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        data,
        core,
        code_start=32 << 20,
        backing_bytes=64 << 20,
        observations=list(expected),
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected[out].astype("<f4").tobytes())
    (origin / "backing_bytes.txt").write_text(f"{64 << 20}\n")
    tol = 2e-5 if args.role == "owner" else 0.0
    (origin / "runtime.txt").write_text(
        f"scope resident_router_core\nmax_cycles 5000000\ntick_limit 200000001\nabsolute_tolerance {tol:.8f}\n"
    )
    np.savez(origin / "oracle.npz", **expected)
    check = {"tensor": out, "producer": out}
    if tol:
        check["fp32_absolute_tolerance"] = tol
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "sram_placement": "assigned-core",
                "native_active_cards": 1,
                "device_decision_checks": [check],
            }
        )
    )
    manifest = origin / "hashes.json"
    manifest.write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file()
            }
        )
    )
    partition = args.output / "bundle"
    export(origin, partition, args.ssm)
    reference = fuse(
        partition,
        args.output / "reference",
        args.ssm,
        group=phase if args.scope == "phase" else None,
    )
    command = [
        str(args.binary),
        str(reference),
        str(args.output / "execution"),
        str(args.latency),
        "1",
        "1",
        "event",
    ]
    with (args.output / "run.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((args.output / "execution.summary.json").read_text())
    if not (
        summary["numeric_equal"]
        and summary["drained"]
        and not summary["stop_code"]
        and summary["retired_blocks"]
        and summary["retired_insts"]
        and summary["sent"] == summary["received"]
        and not summary["wire_bytes"]
    ):
        raise ValueError("resident router kernel did not retire correctly")
    checks = {}
    outputs = {}
    for name, gold in expected.items():
        path = args.output / f"execution.core0.tensor_{name}.bin"
        values = np.fromfile(path, "<f4").reshape(gold.shape)
        error = float(np.max(np.abs(values - gold)))
        if not np.all(np.isfinite(values)) or error > (tol if name == out else 0):
            raise ValueError(
                f"native router {name} does not match independent reference"
            )
        checks[name] = error
        outputs[name] = digest(path)
    (args.output / "validation.json").write_text(
        json.dumps(
            {
                "role": args.role,
                "scope": args.scope,
                "seed": args.seed,
                "latency": args.latency,
                "checks_max_abs": checks,
                "output_sha256": outputs,
                "argv": command,
                "bundle": str(reference.resolve()),
                "probe_sha256": digest(args.binary),
                "bundle_sha256": digest(reference / "manifest.json"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
