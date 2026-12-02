"""Score native resident FP8 WKV bands against the packed phase model."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import re
from shutil import copyfile
from statistics import median
from time import perf_counter

from extend_core_accuracy import intervals
from packed_expert_accuracy import (
    compute_case,
    metadata,
    read,
    replay,
    request_footprint,
    save,
)
from fast_runtime.costs import ssm_cube
from fast_runtime.packed import K_TILE, N_TILE, vector_cycles


def sample_case(case, workload, begin, end):
    trace = case / "late-trace"
    native = read(case / "execution.summary.json")
    repeat = read(trace / "execution.summary.json")
    if native != repeat:
        raise ValueError("partial trace changed execution summary")
    if (case / "execution.core0.output.bin").read_bytes() != (
        trace / "execution.core0.output.bin"
    ).read_bytes():
        raise ValueError("partial trace changed execution output")
    pattern = re.compile(r"resident_wkv_n(\d+)_k(\d+)_(.*)")
    indices = {}
    for op in workload:
        match = pattern.fullmatch(op["output"])
        if match:
            n, k, _ = match.groups()
            indices[op["op_index"]] = (int(n), int(k))
    releases = defaultdict(list)
    with (case / "execution.events.jsonl").open() as raw:
        for line in raw:
            if not line.startswith(('{"kind":"op_release",', '{"kind":"op_complete",')):
                continue
            event = json.loads(line)
            index = event["op_index"]
            if index in indices:
                releases[indices[index]].append(event["tick"])
    complete = {
        key
        for key, values in releases.items()
        if 40 * begin < min(values) and max(values) < 40 * end
    }
    if not complete:
        raise ValueError("no complete WKV tile inside the native trace window")
    groups = defaultdict(lambda: defaultdict(list))
    for row in intervals(trace / "ssm.core0.swimlane.json", workload):
        match = pattern.fullmatch(row["tensor"])
        if not match:
            continue
        n, k, part = match.groups()
        key = int(n), int(k)
        if key not in complete:
            continue
        phase = "decode" if part.startswith("weight_") else part
        if phase in {"decode", "matmul", "sum"}:
            groups[key][phase].append(row)
    results = []
    rank = read(case / "validation.json")["input_features"]
    for n, k in sorted(complete):
        width = min(K_TILE, rank - k)
        estimates = {
            "decode": vector_cycles("decode", width, N_TILE, "fp8")[0],
            "matmul": ssm_cube((1, width, N_TILE), "fp32", 1, 1, 40).duration / 40,
        }
        if k:
            estimates["sum"] = 12
        observed = {}
        for phase, expected in estimates.items():
            rows = sorted(groups[n, k][phase], key=lambda row: row["start"])
            last = cycles = 0
            for row in rows:
                cycles += max(0, row["end"] - max(last, row["start"]))
                last = max(last, row["end"])
            if not cycles:
                raise ValueError(f"native window lacks {phase} for tile n={n}, k={k}")
            observed[phase] = {
                "predicted": expected,
                "native": cycles,
                "error": expected / cycles - 1,
            }
        results.append({"n": n, "k": k, "phases": observed})
    return {"window_core_cycles": [begin, end], "tiles": results}


def check(case, issue_ticks, demand_only=False, window=None):
    bundle = case / "bundle"
    workload = read(bundle / "workload.json")
    regions = sorted(
        (int(offset), int(offset) + int(size), tier)
        for offset, size, _, tier in (
            line.split() for line in (bundle / "regions.tsv").read_text().splitlines()
        )
    )
    starts = [start for start, _, _ in regions]
    weight_bytes = scale_bytes = 0
    native_allocated_bytes = 0
    for tensor in workload["tensors"]:
        match = re.fullmatch(
            r"resident_wkv_n\d+_k\d+_(packed|scales)", tensor["tensor_id"]
        )
        if not match:
            continue
        begin, size = tensor["address"], tensor["bytes"]
        i = bisect_right(starts, begin) - 1
        if i < 0 or regions[i][1] < begin + size or regions[i][2] != "sram":
            raise ValueError("projection operand or scale spilled out of resident SRAM")
        native_allocated_bytes += size
        if match[1] == "packed":
            weight_bytes += tensor["valid_elements"]
        else:
            scale_bytes += tensor["valid_elements"]
    inputs, native, dtype = metadata(case)
    if (
        weight_bytes != inputs["weight_packed_bytes"]
        or scale_bytes != inputs["weight_scale_bytes"]
        or weight_bytes == 0
        or scale_bytes == 0
        or dtype != "fp8"
        or inputs["weight_storage"] != "SRAM"
    ):
        raise ValueError("resident operand coverage does not match FP8 packing")
    phase_errors = []
    if window:
        work = sample_case(case, workload["operations"], *window)
        phase_errors = [p["error"] for t in work["tiles"] for p in t["phases"].values()]
    elif not demand_only:
        trace = case / "trace"
        if not (trace / "execution.summary.json").exists():
            copyfile(case / "execution.summary.json", trace / "execution.summary.json")
        blocks = intervals(trace / "ssm.core0.swimlane.json", workload["operations"])
        save(trace / "core_blocks.json", blocks)
        work = compute_case(case)
        phase_errors = [row["error"] for row in work["phases"].values()]
    else:
        work = None
    start = perf_counter()
    footprint = request_footprint(case)
    prep_seconds = perf_counter() - start
    estimates = []
    for _ in range(4):
        start = perf_counter()
        for _ in range(100):
            ticks = replay(footprint, issue_ticks)
        estimates.append((perf_counter() - start) / 100)
    relative = ticks / native["model_ticks"] - 1
    return {
        "case": case.name,
        "sram_weight_bytes": weight_bytes,
        "sram_scale_bytes": scale_bytes,
        "native_allocated_weight_and_scale_bytes": native_allocated_bytes,
        "native_compute": work,
        "demand_replay": {
            "calibrated_launch_ticks": issue_ticks,
            "native_ticks": native["model_ticks"],
            "estimated_ticks": ticks,
            "error": relative,
            "preparation_seconds": prep_seconds,
            "host_median_seconds": median(estimates[1:]),
        },
        "pass": all(abs(err) < 0.1 for err in [relative, *phase_errors]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, nargs="+", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demand-only", action="store_true")
    parser.add_argument("--window", nargs=2, type=int)
    args = parser.parse_args()
    if args.window and (args.demand_only or not 0 <= args.window[0] < args.window[1]):
        parser.error("a phase sample requires a nonempty native cycle window")
    issue_ticks = read(args.calibration)["fitted_release_and_issue_ticks"]["fp8"]
    results = [
        check(case, issue_ticks, args.demand_only, args.window) for case in args.cases
    ]
    save(args.output, results)
    if not all(row["pass"] for row in results):
        raise SystemExit("resident FP8 timing failed the strict 10% gate")


if __name__ == "__main__":
    main()
