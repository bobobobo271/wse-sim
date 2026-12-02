"""Score the online attention compute recipe on independent native traces."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_runtime.attention import BLOCK, phases  # noqa: E402
from fast_runtime.costs import SSM_MODEL  # noqa: E402
from fast_runtime.engine import simulate  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def active_cycles(blocks):
    end = count = 0
    for row in sorted(blocks, key=lambda row: row["start"]):
        count += max(0, row["end"] - max(end, row["start"]))
        end = max(end, row["end"])
    return count


def phase_key(row):
    tensor = row["tensor"]
    if tensor == "query_fp32":
        return "q_cast"
    if tensor == "input_fp32":
        return "kv_cast"
    match = re.fullmatch(r"attention_block(\d+)_(.+)", tensor)
    if not match:
        return "finish"
    i, tag = match.groups()
    return (
        {
            "dot": "scores",
            "pv": "values",
            "old_output": "accumulate",
            "running_output": "accumulate",
        }.get(tag, "update")
        + "."
        + str(int(i) * BLOCK)
    )


def run_case(path):
    meta = read(path / "validation.json")
    source = read(path / "execution.summary.json")
    traced = read(path / "trace/execution.summary.json")
    if not (
        meta["passed"]
        and source["numeric_equal"]
        and traced["numeric_equal"]
        and traced["drained"]
        and traced["sent"] == traced["received"]
        and source["model_ticks"] == traced["model_ticks"]
        and traced["cores"][0]["retired_insts"]
        and traced["cores"][0]["retired_blocks"]
    ):
        raise ValueError(f"invalid or perturbed native run at {path}")
    s = meta["shape"]
    h, d, n = (s[k] for k in ("heads", "head_dim", "selected_kv"))
    original = [
        {"id": 0, "kind": "gemm", "shape": [h, d, n], "dtype": "bf16"},
        {"id": 1, "kind": "reduction", "shape": [h * n], "repeats": 6, "deps": [0]},
        {"id": 2, "kind": "gemm", "shape": [h, n, d], "dtype": "bf16", "deps": [1]},
    ]
    new, keys = [], []
    for i, (phase, offset, shape) in enumerate(phases(h, d, n)):
        new.append(
            {
                "id": i,
                "kind": "gemm" if phase in {"scores", "values"} else "attention",
                "dtype": "fp32",
                "shape": shape,
                "native_opcode": phase,
                "deps": [i - 1] if i else [],
            }
        )
        keys.append(
            phase if offset is None or phase == "kv_cast" else f"{phase}.{offset}"
        )
    plan = {"cost_parameters": {"core_model": SSM_MODEL}}
    prev, _ = simulate({**plan, "operations": original})
    current, events = simulate({**plan, "operations": new})
    if not current["drained"] or any(
        left["end_tick"] != right["start_tick"]
        for left, right in zip(events, events[1:], strict=False)
    ):
        raise ValueError("recurrence dispatched out of order")
    native = defaultdict(list)
    blocks = read(path / "trace/core_blocks.json")
    for row in blocks:
        native[phase_key(row)].append(row)
    prediction = defaultdict(float)
    for event in events:
        prediction[keys[event["id"]]] += (event["end_tick"] - event["start_tick"]) / 40
    if set(native) != set(prediction):
        raise ValueError("incomplete online attention stage coverage")
    actual = active_cycles(blocks)
    error = current["model_ticks"] / 40 / actual - 1
    return {
        "case": path.name,
        "shape": s,
        "old_cycles": prev["model_ticks"] / 40,
        "predicted_cycles": current["model_ticks"] / 40,
        "native_block_residency_union_cycles": actual,
        "absolute_relative_error": abs(error),
        "phases": {
            key: {
                "predicted": value,
                "native": active_cycles(native[key]),
                "relative_error": value / active_cycles(native[key]) - 1,
            }
            for key, value in prediction.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [run_case(path) for path in args.holdout]
    maximum = max(row["absolute_relative_error"] for row in rows)
    phase_maximum = max(
        abs(phase["relative_error"]) for row in rows for phase in row["phases"].values()
    )
    passed = max(maximum, phase_maximum) <= 0.10
    args.output.write_text(
        json.dumps(
            {
                "scope": "native SSM CUBE/VEC block allocation-time union only; ignores external memory, scalar phases and host timing",
                "shape_set_pass": passed,
                "max_abs_relative_error": maximum,
                "max_abs_phase_relative_error": phase_maximum,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    for row in rows:
        print(
            row["case"],
            row["old_cycles"],
            row["predicted_cycles"],
            row["native_block_residency_union_cycles"],
            row["absolute_relative_error"],
        )
    if not passed:
        raise SystemExit("online attention compute window exceeds 10%")


if __name__ == "__main__":
    main()
