"""Score matched native FP4 ports with trace-timestamp-free batch predictions."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from artifact_io import digest
from fast_runtime.native_batch_replay import capture, compile_batches, simulate_batches
from fast_runtime.ssm_calibration import train
from packed_expert_accuracy import burst_ticks
from packed_sram_service import check_summary, read, save


def observe(case):
    ref = read(case / "execution.summary.json")
    check_summary(ref)
    if len(ref["cores"]) != 2 or any(c["retired_blocks"] <= 0 for c in ref["cores"]):
        raise ValueError("two native kernels must complete")
    workload = read(case / "bundle/workload.json")
    shard_output = {
        row["op_index"]: row["core_instance"]
        for row in workload["operations"]
        if row["output"]
        in {"packed_projection_tp0_output", "packed_projection_tp1_output"}
    }
    first, done = {}, {}
    busy, waits, cross, counts, bytes_by_port, peak = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    pending = {}
    ports = defaultdict(deque)
    free = Counter()
    fetch_count, fetch_busy = Counter(), Counter()
    nonpending = Counter()
    last, live = Counter(), defaultdict(set)
    with (case / "execution.events.jsonl").open("rb") as stream:
        for line in stream:
            if not line.startswith(
                (
                    b'{"kind":"sram_queued",',
                    b'{"kind":"sram_complete",',
                    b'{"kind":"op_release",',
                    b'{"kind":"op_complete",',
                    b'{"kind":"request",',
                    b'{"kind":"response",',
                )
            ):
                continue
            row = json.loads(line)
            kind, core, tick = row["kind"], row["src_id"], row["tick"]
            key = core, row["txn_id"]
            if kind in ("request", "response", "op_complete"):
                if not live[core]:
                    nonpending[core] += tick - last[core]
                last[core] = tick
                if kind == "request":
                    live[core].add(key[1])
                    continue
                if kind == "response":
                    live[core].remove(key[1])
                    continue
            if kind == "op_release":
                first.setdefault(core, tick)
                continue
            if kind == "op_complete":
                if row["op_index"] in shard_output:
                    if shard_output[row["op_index"]] != core:
                        raise ValueError("wrong output owner")
                    done[core] = tick
                continue
            tier, port = row["storage_tier"], row["resource_router"]
            start, end = row["start_tick"], row["service_end_tick"]
            if kind == "sram_complete":
                if pending.pop(key) != (port, start, end) or tick < end:
                    raise ValueError("SRAM completion differs from reservation")
                continue
            if key in pending or start != max(tick, free[port]):
                raise ValueError("native SRAM violates per-port FIFO admission")
            if end - start != burst_ticks(tier, row["bytes"], 660):
                raise ValueError("native SRAM width disagrees with the probe config")
            queued = ports[port]
            while queued and queued[0][1] <= tick:
                queued.popleft()
            other = sum(
                finish - max(begin, tick) for begin, finish, c in queued if c != core
            )
            queued.append((start, end, core))
            free[port] = end
            pending[key] = port, start, end
            if tier == "sram" and row["op_index"]:
                if row["address"] >= workload["code_start"]:
                    if not row["is_read"]:
                        raise ValueError("unexpected write to native executable region")
                    fetch_count[core, port] += 1
                    fetch_busy[core, port] += end - start
                    continue
                counts[core, port] += 1
                bytes_by_port[core, port] += row["bytes"]
                busy[core, port] += end - start
                waits[core, port] += start - tick
                cross[core, port] += other
                peak[port] = max(peak[port], len(queued))
    if pending or any(live.values()) or first.keys() != done.keys():
        raise ValueError("native reference is incomplete")
    return {
        "summary": ref,
        "projection_ends": done,
        "projection_starts": first,
        "data_requests_by_core_port": keyed(counts),
        "data_bytes_by_core_port": keyed(bytes_by_port),
        "data_busy_ticks_by_core_port": keyed(busy),
        "data_queue_ticks_by_core_port": keyed(waits),
        "data_cross_core_queue_ticks_by_core_port": keyed(cross),
        "instruction_fetches_by_core_port": keyed(fetch_count),
        "instruction_busy_ticks_by_core_port": keyed(fetch_busy),
        "native_nonpending_ticks_by_core": dict(nonpending),
        "peak_queue_by_port": dict(peak),
    }


def keyed(counter):
    return {f"{core}:{port}": n for (core, port), n in sorted(counter.items())}


def check_pair(shared, split):
    for path in (
        "core0/kernel.elf",
        "core1/kernel.elf",
        "core_routes.tsv",
        "schedule.tsv",
        "topology.txt",
        "decision_0.bin",
    ):
        if digest(shared / "bundle" / path) != digest(split / "bundle" / path):
            raise ValueError(f"port control changed {path}")
    reference = (shared / "bundle/core0/expected.bin").read_bytes()
    if any(
        (p / "execution.core0.output.bin").read_bytes() != reference
        for p in (shared, split)
    ):
        raise ValueError("SRAM port control changed the numeric result")
    moved = 0
    region_rows = [
        (case / "bundle/regions.tsv").read_text().splitlines()
        for case in (shared, split)
    ]
    for left, right in zip(*region_rows, strict=True):
        before, after = left.split(), right.split()
        if before != after:
            if before[2:] != ["1", "sram"] or after != [*before[:2], "3", "sram"]:
                raise ValueError("unrelated allocation changed in the SRAM control")
            moved += 1
    if not moved:
        raise ValueError("SRAM control did not move any ranges")
    return moved


def predict(workload):
    pairs = {}
    operations = compile_batches(workload, 660)
    for mode in (
        "isolated-links",
        "fluid-links",
        "shared-sram-fifo",
        "request-pipeline",
    ):
        args = {
            "shared_links": mode != "isolated-links",
            "shared_sram_fifo": mode == "shared-sram-fifo",
            "overlap_same_card_sram": mode == "request-pipeline",
        }
        samples = []
        for _ in range(4):
            start = perf_counter()
            result = simulate_batches(operations, **args)
            samples.append(perf_counter() - start)
        pairs[mode] = {
            **result,
            "host_samples_seconds": samples,
            "host_median_seconds": median(samples[1:]),
        }
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    moved = check_pair(args.shared, args.split)
    profile = train(args.train / "bundle", args.train / "execution.events.jsonl")
    save(args.output / "core_profile.json", profile)
    rows = {}
    for name, case in (("split", args.split), ("shared", args.shared)):
        ref = observe(case)
        start = perf_counter()
        demand = capture(case / "bundle", case / "execution.events.jsonl", profile)
        elapsed = perf_counter() - start
        for k, actual in (
            ("transactions", ref["summary"]["sent"]),
            (
                "network_payload_bytes",
                ref["summary"]["network_delivered_payload_bytes"],
            ),
            ("network_wire_bytes", ref["summary"]["wire_bytes"]),
        ):
            if demand["traffic"][k] != actual:
                raise ValueError(f"native demand traffic differs in {k}")
        save(args.output / f"{name}-demand.json", demand)
        predictions = predict(demand)
        for result in predictions.values():
            result["signed_error"] = (
                result["model_ticks"] / ref["summary"]["model_ticks"] - 1
            )
        rows[name] = {
            "native": ref,
            "batch_predictions": predictions,
            "trace_extraction_seconds": elapsed,
            "opcode_fallback_ops": demand["opcode_fallback_ops"],
            "predicted_nonpending_ticks_by_router": {
                core: sum(row[3] for row in demand["nodes"] if row[1] == core)
                for core in (0, 2)
            },
        }
    if sum(
        rows["shared"]["native"]["data_cross_core_queue_ticks_by_core_port"].values()
    ) <= sum(
        rows["split"]["native"]["data_cross_core_queue_ticks_by_core_port"].values()
    ):
        raise ValueError("shared-port treatment did not increase cross-core waiting")
    if (
        len(
            {
                sum(case["native"]["data_bytes_by_core_port"].values())
                for case in rows.values()
            }
        )
        != 1
    ):
        raise ValueError("matched SRAM control changed the data byte count")
    native_delta = (
        rows["shared"]["native"]["summary"]["model_ticks"]
        - rows["split"]["native"]["summary"]["model_ticks"]
    )
    deltas = {}
    for mode in rows["shared"]["batch_predictions"]:
        delta = (
            rows["shared"]["batch_predictions"][mode]["model_ticks"]
            - rows["split"]["batch_predictions"][mode]["model_ticks"]
        )
        deltas[mode] = {
            "modeled_delta_ticks": delta,
            "signed_error": delta / native_delta - 1,
        }
    worst = max(
        abs(case["batch_predictions"]["request-pipeline"]["signed_error"])
        for case in rows.values()
    )
    save(
        args.output / "score.json",
        {
            "cases": rows,
            "native_delta_ticks": native_delta,
            "deltas": deltas,
            "moved_sram_ranges": moved,
            "max_absolute_request_pipeline_error": worst,
        },
    )
    print(
        {
            label: (
                row["native"]["summary"]["model_ticks"],
                {
                    mode: d["signed_error"]
                    for mode, d in row["batch_predictions"].items()
                },
            )
            for label, row in rows.items()
        }
    )
    if worst >= 0.1:
        raise SystemExit("shared/split SRAM replay exceeded 10% absolute latency error")


if __name__ == "__main__":
    main()
