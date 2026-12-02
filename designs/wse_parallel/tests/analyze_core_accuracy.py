"""Fit an offline SSM-only model and check it on independent tile shapes."""

import argparse
import json
from math import ceil
from pathlib import Path
import re
from statistics import median

from fast_core_accuracy import digest, save, stream_events


def table(folder):
    rows = json.loads((folder / "raw_comparison.json").read_text())
    return {
        (row["op"], row["dtype"], tuple(row["shape"])): row
        for row in rows
        if "fast" in row and row["latency_ticks"] == 660
    }


def cube_work(row):
    m, k, n = row["executed_shape"]
    # Single-PE SSM geometry from configs/cube.toml and MatrixManager:
    # M16, N4 and a 32-byte K span. FP4 is excluded until a valid native
    # kernel passes; results cannot be inferred from packed backing alone.
    k_tile = {"FP32": 8, "BF16": 16, "FP8E4M3FN": 32}[row["dtype"]]
    k_tiles = ceil(k / k_tile)
    return ceil(m / 16) * ceil(n / 4) * k_tiles, k_tiles


def fit(training):
    keys = (
        ("matmul", "FP32", (1, 16, 16)),
        ("matmul", "FP32", (4, 16, 32)),
        ("matmul", "FP32", (1, 64, 32)),
    )
    a, b, c = (training[key] for key in keys)
    (u0, k0), (u1, _), (u2, k2) = map(cube_work, (a, b, c))
    issue = (b["native_block_cycles"] - a["native_block_cycles"]) / (u1 - u0)
    k_gap = (
        c["native_block_cycles"] - a["native_block_cycles"] - issue * (u2 - u0)
    ) / (k2 - k0)
    base = a["native_block_cycles"] - issue * u0 - k_gap * (k0 - 1)

    def linear(op, small, large, work):
        pairs = [
            (work(shape), training[op, "FP32", shape]["native_block_cycles"])
            for shape in (small, large)
        ]
        (x0, y0), (x1, y1) = pairs
        slope = (y1 - y0) / (x1 - x0)
        return {"intercept": y0 - slope * x0, "slope": slope}

    return {
        "cube": {"base": base, "issue": issue, "k_gap": k_gap},
        "elementwise": linear("add", (1, 128), (1, 1024), repeats),
        "row_reduction": linear("row_sum", (4, 32), (4, 128), lambda shape: shape[1]),
        "exp": linear("exp", (1, 64), (1, 256), repeats),
    }


def repeats(shape):
    return ceil(shape[0] * shape[1] / 32)


def estimate(row, p):
    op = row["op"]
    shape = row["shape"]
    if op == "matmul":
        uops, k = cube_work(row)
        if row["executed_shape"][0] > 16:
            return None
        cube = p["cube"]
        return cube["base"] + cube["issue"] * uops + cube["k_gap"] * (k - 1)
    if op.startswith("row_"):
        cfg, work = p["row_reduction"], shape[1]
    else:
        cfg, work = p["exp" if op == "exp" else "elementwise"], repeats(shape)
    return cfg["intercept"] + cfg["slope"] * work


def packed_projection(root):
    cmd = json.loads((root / "command.json").read_text())
    bundle = Path(cmd["argv"][1])
    workload = json.loads((bundle / "workload.json").read_text())
    op = next(
        o for o in workload["operations"] if o["op_index"] == cmd["expected_op_index"]
    )
    summary = json.loads((root / "execution.summary.json").read_text())
    if not (summary["numeric_equal"] and summary["drained"]):
        raise ValueError("packed projection failed")
    cycles = {}
    with (root / "execution.events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            if (
                e["kind"] in {"op_release", "op_complete"}
                and e["op_index"] == op["op_index"]
            ):
                cycles[e["kind"]] = e["tick"]
    trace = root / "ssm.core0.swimlane.json"
    blocks, mad = [], []
    for e in stream_events(trace):
        if e.get("ph") != "X" or "TMATMUL" not in e["name"]:
            continue
        hint = e.get("args", {}).get("block-hint", "")
        pc = re.search(r"BPC (0x[0-9a-fA-F]+) \[CUBE", hint)
        if not pc or not op["pc_begin"] <= int(pc[1], 16) < op["pc_end"]:
            continue
        match = re.search(r"MAD issue_uops=(\d+)", hint)
        if match:
            mad.append(int(match[1]))
        else:
            blocks.append({"cycles": e["dur"], "hint": hint})
    if len(blocks) != 1 or not mad:
        raise ValueError("packed projection capture did not isolate one CUBE block")
    return {
        "command": cmd,
        "trace_sha256": digest(trace),
        "pypto_output_shape": op["shape"],
        "archived_workload_sha256": digest(bundle / "workload.json"),
        "launch_to_completion_cycles": (cycles["op_complete"] - cycles["op_release"])
        / 40,
        "matmul_block": blocks[0],
        "issued_uops": sum(mad),
        "numeric_equal": True,
        "program_cycles": summary["cores"][0]["cycles"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    args = ap.parse_args()
    root = args.input
    train_rows = table(root / "final-final")
    held = table(root / "holdout-final")
    if set(held) & set(train_rows):
        raise ValueError("holdout includes training shapes")
    p = fit(train_rows)
    rows = []
    for key, row in held.items():
        truth = row["native_block_cycles"]
        pred = estimate(row, p)
        rows.append(
            {
                "case": list(key),
                "ssm": truth,
                "fast": row["fast"]["block_cycles"],
                "fast_signed_relative_error": row["fast"]["signed_error"],
                "offline_ssm_estimate": pred,
                "offline_signed_relative_error": pred / truth - 1,
            }
        )
    native_work = []
    for key, row in {**train_rows, **held}.items():
        if row["op"] == "matmul":
            native_work.append(
                {
                    "case": list(key),
                    "observed": row["issued_uops"],
                    "geometry_count": cube_work(row)[0],
                }
            )
    save(
        root / "analysis.json",
        {
            "offline_ssm_parameters": p,
            "holdout": rows,
            "cube_work_counts": native_work,
            "holdout_max_abs_error": max(
                abs(x["offline_signed_relative_error"]) for x in rows
            ),
            "holdout_median_abs_error": median(
                abs(x["offline_signed_relative_error"]) for x in rows
            ),
            "packed_projection": {
                d: packed_projection(root / f"packed-{d}-projection")
                for d in ("fp4", "fp8")
            },
            "scope": "SSM single-PE timing diagnostic only; default WSE cost model untouched",
        },
    )


if __name__ == "__main__":
    main()
