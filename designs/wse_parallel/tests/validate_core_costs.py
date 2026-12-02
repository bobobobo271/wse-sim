"""Gate the actual event scheduler against captured native SSM core windows."""

import argparse
import json
from pathlib import Path
import re
from statistics import median

from fast_core_accuracy import HOLDOUT_CASES, INDEPENDENT_CASES, save, stream_events
from fast_runtime.costs import SSM_MODEL
from fast_runtime.engine import simulate


def measure(op, model):
    # A dependent barrier must see the actual output-ready boundary.
    ops = [op, {"id": 1, "kind": "barrier", "deps": [0]}]
    summary, events = simulate(
        {"operations": ops, "cost_parameters": {"core_model": model}}
    )
    block, barrier = events
    assert summary["drained"] and block["end_tick"] == barrier["start_tick"]
    return block


def case_key(row):
    return row["op"], tuple(row["shape"]), row["dtype"]


def tiled_reference(path):
    summary = json.loads((path / "execution.summary.json").read_text())
    assert (
        summary["scope"] == "tiled_matmul"
        and summary["numeric_equal"]
        and summary["drained"]
        and summary["retired_insts"]
        and summary["retired_blocks"]
        and summary["sent"] == summary["received"]
    )
    threads = {}
    blocks = []
    for event in stream_events(path / "ssm.core0.swimlane.json"):
        ids = event["pid"], event.get("tid")
        if event["ph"] == "M" and event["name"] == "thread_name":
            threads[ids] = event["args"]["name"]
        if event["ph"] != "X" or not threads.get(ids, "").startswith("CUBE_0_BUF"):
            continue
        hint = event.get("args", {}).get("block-hint", "")
        match = re.search(r"TMATMUL, lb0:(\d+), lb1:(\d+), lb2:(\d+)", hint)
        if not match:
            continue
        m, n, k = map(int, match.groups())
        blocks.append(
            {"shape": [m, k, n], "begin_cycle": event["ts"], "cycles": event["dur"]}
        )
    assert len(blocks) == 24
    blocks.sort(key=lambda b: b["begin_cycle"])
    assert all(
        a["begin_cycle"] + a["cycles"] <= b["begin_cycle"]
        for a, b in zip(blocks, blocks[1:], strict=False)
    )
    op = {"id": 0, "kind": "gemm", "shape": (33, 261, 159), "dtype": "fp32"}
    for block in blocks:
        event = measure({**op, "shape": tuple(block["shape"])}, SSM_MODEL)
        assert event["core_cost_basis"] == "ssm_cube"
        block["calibrated_cycles"] = (event["end_tick"] - event["start_tick"]) / 40
        block["calibrated_error"] = block["calibrated_cycles"] / block["cycles"] - 1
    reference = sum(b["cycles"] for b in blocks)
    predicted = measure(op, SSM_MODEL)
    assert predicted["core_cost_basis"] == "ssm_cube_composed"
    cycles = (predicted["end_tick"] - predicted["start_tick"]) / 40
    return {
        "scope": "CUBE block lifetimes only; excludes TLSU, temporary copies and VEC partial accumulation",
        "shape": op["shape"],
        "blocks": blocks,
        "ssm_cube_cycles": reference,
        "max_block_error": max(abs(b["calibrated_error"]) for b in blocks),
        "calibrated_cube_cycles": cycles,
        "calibrated_error": cycles / reference - 1,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", required=True, type=Path)
    p.add_argument("--independent", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--tiled-reference", type=Path)
    args = p.parse_args()
    rows = []
    for name, expected in (
        ("holdout", HOLDOUT_CASES),
        ("independent", INDEPENDENT_CASES),
    ):
        source = json.loads(getattr(args, name).read_text())
        if len(source) != len(expected) or {case_key(r) for r in source} != set(
            expected
        ):
            raise ValueError(f"incomplete {name} sample set")
        for ref in source:
            op, shape, dtype = case_key(ref)
            if (
                ref["exit_code"] != 0
                or ref["latency_ticks"] != 660
                or not ref["ssm"]["numeric_equal"]
                or not ref["ssm"]["drained"]
                or not ref["ssm"]["retired_insts"]
                or not ref["ssm"]["retired_blocks"]
                or ref["external_transactions_overlapping_operator"][
                    "operand_or_result"
                ]
            ):
                raise ValueError(f"invalid native reference for {case_key(ref)}")
            kind = (
                "gemm"
                if op == "matmul"
                else "reduction" if op.startswith("row_") else "vector"
            )
            operation = {
                "id": 0,
                "kind": kind,
                "shape": shape,
                "dtype": "fp8" if dtype == "FP8E4M3FN" else dtype,
                "native_opcode": op,
            }
            base = measure(operation, None)
            calibrated = measure(operation, SSM_MODEL)
            assert calibrated["core_cost_basis"] == (
                "ssm_cube" if op == "matmul" else "ssm_vector"
            )
            reference = ref["native_block_cycles"]
            old = (base["end_tick"] - base["start_tick"]) / 40
            new = (calibrated["end_tick"] - calibrated["start_tick"]) / 40
            rows.append(
                {
                    "suite": name,
                    "op": op,
                    "shape": shape,
                    "dtype": dtype,
                    "native_trace_sha256": ref["trace_sha256"],
                    "ssm_cycles": reference,
                    "old_cycles": old,
                    "calibrated_cycles": new,
                    "ssm_issue_span_cycles": ref["issue_window_cycles"],
                    "predicted_issue_span_cycles": calibrated["issue_ticks"] / 40,
                    "old_error": old / reference - 1,
                    "calibrated_error": new / reference - 1,
                }
            )
    # Ensure unverified packed formats and composite operations remain visible.
    for kind, shape, dtype in (
        ("gemm", (1, 96, 64), "fp4"),
        ("gemm", (1, 96, 64), "fp8"),
        ("reduction", (4096,), "fp32"),
    ):
        assert (
            measure({"id": 0, "kind": kind, "shape": shape, "dtype": dtype}, SSM_MODEL)[
                "core_cost_basis"
            ]
            == "analytic"
        )
    errors = [abs(r["calibrated_error"]) for r in rows]
    issue_errors = [
        abs(r["predicted_issue_span_cycles"] / r["ssm_issue_span_cycles"] - 1)
        for r in rows
    ]
    tiled = tiled_reference(args.tiled_reference) if args.tiled_reference else None
    passed = max(errors + issue_errors) < 0.10 and (
        not tiled
        or max(abs(tiled["calibrated_error"]), tiled["max_block_error"]) < 0.10
    )
    save(
        args.output,
        {
            "pass": passed,
            "threshold": 0.10,
            "max_old_error": max(abs(r["old_error"]) for r in rows),
            "max_calibrated_error": max(errors),
            "median_calibrated_error": median(errors),
            "max_calibrated_issue_span_error": max(issue_errors),
            "rows": rows,
            "tiled_cube": tiled,
        },
    )
    if not passed:
        raise SystemExit("core timing gate failed")


if __name__ == "__main__":
    main()
