"""Gate tiled expert compute and replay native single-port diagnostic demand."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_runtime.costs import SSM_MODEL, div  # noqa: E402
from fast_runtime.engine import simulate  # noqa: E402

PHASES = ("activation", "decode", "matmul", "epilogue")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def metadata(path, trace=None):
    meta = read(path / "validation.json")
    root = trace if trace is not None else path
    summary = read(root / "execution.summary.json")
    if not (
        meta["passed"]
        and summary["numeric_equal"]
        and summary["drained"]
        and summary["sent"] == summary["received"] > 0
        and summary["cores"][0]["retired_insts"] > 0
        and summary["cores"][0]["retired_blocks"] > 0
        and summary["stop_code"] == 0
    ):
        raise ValueError(f"invalid native run {path}")
    dtype = "fp4" if meta["weight_dtype"] == "FP4" else "fp8"
    return meta, summary, dtype


def compute_case(path, trace=None):
    trace = path / "trace" if trace is None else trace
    meta, baseline, dtype = metadata(path)
    _, native, _ = metadata(path, trace)
    for key in ("cores", "model_ticks", "sent", "received", "wire_bytes"):
        if key in baseline and native[key] != baseline[key]:
            raise ValueError(f"tracing changed native {key}")
    shape = [1, meta["input_features"], meta["output_features"]]
    plan = {"cost_parameters": {"core_model": SSM_MODEL}}
    ops = []
    for i, phase in enumerate(PHASES):
        cube = phase == "matmul"
        ops.append(
            {
                "id": i,
                "kind": "gemm" if cube else "packed",
                "dtype": "fp32" if cube else dtype,
                "shape": shape,
                "native_opcode": "packed_panel" if cube else phase,
                "deps": [i - 1] if i else [],
            }
        )
    _, events = simulate({**plan, "operations": ops})
    ref = defaultdict(int)
    end = defaultdict(int)
    blocks = read(trace / "core_blocks.json")
    for row in sorted(blocks, key=lambda r: r["start"]):
        name = row["tensor"]
        phase = (
            "matmul"
            if name.endswith("_matmul")
            else (
                "activation"
                if "_activation_" in name
                else "decode" if "_weight_" in name else "epilogue"
            )
        )
        ref[phase] += max(0, row["end"] - max(end[phase], row["start"]))
        end[phase] = max(end[phase], row["end"])
    pred = {PHASES[e["id"]]: (e["end_tick"] - e["start_tick"]) / 40 for e in events}
    old_ops = [
        {"id": 0, "kind": "quant", "shape": [shape[1]], "dtype": dtype},
        {"id": 1, "kind": "gemm", "shape": shape, "dtype": dtype, "deps": [0]},
    ]
    old, _ = simulate({**plan, "operations": old_ops}, trace_level="none")
    return {
        "case": path.name,
        "shape": shape,
        "weight_dtype": dtype,
        "old_compute_cycles": old["model_ticks"] / 40,
        "predicted_cycles": sum(pred.values()),
        "native_cycles": sum(ref.values()),
        "error": sum(pred.values()) / sum(ref.values()) - 1,
        "phases": {
            p: {"predicted": pred[p], "native": ref[p], "error": pred[p] / ref[p] - 1}
            for p in PHASES
        },
    }


def coverage(ranges):
    """Return the exact disjoint byte coverage, rejecting rereads and overlap."""
    spans = []
    for start, size in sorted(ranges):
        end = start + size
        if size <= 0 or (spans and start < spans[-1][1]):
            raise ValueError("invalid or overlapping native HBM byte ranges")
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def request_footprint(path, expected_hbm=None, program=None):
    """Strip everything timed from native events, retaining exact demands by op."""
    bundle = (program or path) / "bundle"
    ordered = read(bundle / "workload.json")["operations"]
    nodes = {op["op_index"]: Counter() for op in ordered}
    nodes[0] = Counter()
    active = None
    finished = []
    hbm = []
    with (path / "execution.events.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            if event.get("src_id") != 0:
                continue
            kind = event["kind"]
            if kind == "op_release":
                if active is not None:
                    raise ValueError("overlapping native launch windows")
                active = event["op_index"]
            elif kind == "op_complete":
                if active != event["op_index"]:
                    raise ValueError("native completion differs from active launch")
                finished.append(active)
                active = None
            if kind != "request":
                continue
            if expected_hbm is not None and event["storage_tier"] == "hbm":
                if not event["is_read"]:
                    raise ValueError("unexpected write to the native HBM backing")
                hbm.append((event["address"], event["bytes"]))
            nodes[event["op_index"]][
                event["storage_tier"],
                event["resource_router"],
                event["bytes"],
                event["is_read"],
            ] += 1
    # card-pool constrains this reference to one SRAM server. The quiet native
    # reference still executes the instruction stream and verifies output.
    ports = {
        port
        for counts in nodes.values()
        for (tier, port, _, _) in counts
        if tier in {"sram", "doorbell"}
    }
    if len(ports) != 1:
        raise ValueError("single-port diagnostic requires one shared native SRAM port")
    if expected_hbm is not None and coverage(hbm) != coverage(expected_hbm):
        raise ValueError("native HBM requests do not cover the registered regions")
    seen = set()
    for op in ordered:
        if any(dep not in seen for dep in op["dependencies"]):
            raise ValueError("unsorted diagnostic op dependencies")
        seen.add(op["op_id"])
    with (bundle / "core0/kernel.elf").open("rb") as elf:
        identity = file_digest(elf, "sha256").hexdigest()
    if finished != [op["op_index"] for op in ordered] or active is not None:
        raise ValueError("native serialized launches differ from the workload")
    indices = [0, *finished]
    return {
        "kernel_elf_sha256": identity,
        "scope": "active SSM core0, serialized IR launch order, one SRAM port",
        "operations": [
            {
                "id": i,
                "bursts": [
                    {
                        "tier": key[0],
                        "port": key[1],
                        "bytes": key[2],
                        "read": key[3],
                        "count": number,
                    }
                    for key, number in sorted(nodes[i].items())
                ],
            }
            for i in indices
        ],
    }


def burst_ticks(tier, size, sram_first):
    first, rate = (13200, 10000) if tier == "hbm" else (sram_first, 1000)
    return 33 * div(first + div(66 * size, rate), 33)


def replay(footprint, issue_ticks, sram_first=660):
    """Fold batches on a serialized launch/ready chain, using request geometry."""
    model_tick = 0
    for node in footprint["operations"]:
        cost = issue_ticks if node["id"] else 0
        for burst in node["bursts"]:
            cost += burst["count"] * burst_ticks(
                burst["tier"], burst["bytes"], sram_first
            )
        model_tick += cost
    return model_tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", type=Path, nargs="+", required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--paired", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    compute = [compute_case(path) for path in args.compute]
    compute_error = max(
        abs(e)
        for row in compute
        for e in (row["error"], *(stage["error"] for stage in row["phases"].values()))
    )
    save(
        args.output / "compute-accuracy.json",
        {
            "pass": compute_error < 0.1,
            "max_error": compute_error,
            "rows": compute,
            "scope": "sum of nonduplicated phase-local CUBE and VEC allocation windows",
        },
    )

    grouped = defaultdict(list)
    for path in args.train:
        _, summary, dtype = metadata(path)
        foot = request_footprint(path)
        grouped[dtype].append(
            (summary["model_ticks"] - replay(foot, 0)) / (len(foot["operations"]) - 1)
        )
    fitted_issue = {k: round(sum(v) / len(v)) for k, v in grouped.items()}
    paired = []
    for path in args.paired:
        _, summary, dtype = metadata(path)
        stamp = perf_counter()
        foot = request_footprint(path)
        prepare = perf_counter() - stamp
        save(args.output / (path.name + "-demand.json"), foot)
        predicted = replay(foot, fitted_issue[dtype])
        samples = []
        for _ in range(3):
            start = perf_counter()
            for _ in range(100):  # reduce timer noise with repeated identical replays
                assert replay(foot, fitted_issue[dtype]) == predicted
            samples.append((perf_counter() - start) / 100)
        paired.append(
            {
                "case": path.name,
                "matched_reference_model_ticks": summary["model_ticks"],
                "candidate_model_ticks": predicted,
                "signed_error": predicted / summary["model_ticks"] - 1,
                "host_replay_seconds_samples": samples,
                "demand_preparation_seconds": prepare,
                "launches": len(foot["operations"]) - 1,
                "weight_dtype": dtype,
            }
        )
    hold_error = max(abs(row["signed_error"]) for row in paired)
    save(
        args.output / "single-port-replay.json",
        {
            "pass": hold_error < 0.1,
            "max_error": hold_error,
            "fitted_release_and_issue_ticks": fitted_issue,
            "scope": "legacy native program, using identical frozen request demand; serialized single-port replay, excludes preparation; this does not model eight-card decode",
            "rows": paired,
        },
    )
    print("compute maximum", compute_error, "single-port replay maximum", hold_error)
    if max(compute_error, hold_error) >= 0.10:
        raise SystemExit("packed expert calibration did not meet the strict 10% gate")


if __name__ == "__main__":
    main()
