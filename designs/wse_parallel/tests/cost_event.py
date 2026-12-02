#!/usr/bin/env python3
"""Compare serialized-gate event waits with cycle execution on one frozen layer.

One sequential pair, cycle first, no warmup. Same binary, bundle, workers,
external latency and output capture. Verify every event's causal contract,
all observed tensor bytes, instruction/block retirement and byte conservation.
The configured model-time error bound defaults to 1 percent.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from stream_verify import verify  # noqa: E402


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sleep(prefix, schedule):
    """Every skipped edge must belong to a real, unresolved launch wait."""
    pending, intervals = {}, {}
    with Path(str(prefix) + ".events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            key = event["src_id"], event["txn_id"]
            if event["kind"] == "dependency_wait_begin":
                pending[key] = (event["tick"] // 40 + 1) * 40
            elif event["kind"] == "response" and key in pending:
                intervals[key[0], event["tick"]] = pending.pop(key)
    if pending:
        raise AssertionError("unanswered dependency wait")
    cycles = [0] * len(schedule["skipped_core_cycles"])
    previous_end = [0] * len(cycles)
    count = 0
    with Path(str(prefix) + ".sleep.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            core, begin, end = (event[k] for k in ("core", "begin_tick", "end_tick"))
            if (
                not previous_end[core] <= begin <= end
                or begin % 40
                or end % 40
                or (core, end) not in intervals
                or begin < intervals[core, end]
            ):
                raise AssertionError("sleep does not match a causal wait/response")
            del intervals[core, end]
            previous_end[core] = end
            cycles[core] += (end - begin) // 40
            count += 1
    if cycles != schedule["skipped_core_cycles"]:
        raise AssertionError("skipped-cycle counter differs from sleep intervals")
    return {"intervals": count, "skipped_core_cycles": sum(cycles)}


def compare(bundle, baseline, candidate, error_bound=0.01):
    summaries = []
    observations = []
    schedules = []
    for prefix in (baseline, candidate):
        root = prefix.parent
        link = root / "bundle"
        if not link.exists():
            link.symlink_to(bundle.resolve(), target_is_directory=True)
        if link.resolve() != bundle.resolve():
            raise ValueError("validation bundle differs from execution bundle")
        verified = verify(root, prefix.name)
        Path(str(prefix) + ".verification.json").write_text(
            json.dumps(verified, indent=2) + "\n"
        )
        summaries.append(json.loads(Path(str(prefix) + ".summary.json").read_text()))
        schedules.append(json.loads(Path(str(prefix) + ".scheduler.json").read_text()))
        files = sorted(root.glob(prefix.name + ".core*.output.bin"))
        files += sorted(root.glob(prefix.name + ".core*.tensor_*.bin"))
        if not files:
            raise ValueError("missing functional observations")
        observations.append({p.name[len(prefix.name) :]: digest(p) for p in files})
    if observations[0] != observations[1]:
        raise AssertionError("functional output bytes differ")
    conserved = [
        "retired_insts",
        "retired_blocks",
        "sent",
        "received",
        "network_injected_payload_bytes",
        "network_delivered_payload_bytes",
        "wire_bytes",
    ]
    for field in conserved:
        if summaries[0][field] != summaries[1][field]:
            raise AssertionError(f"conservation mismatch: {field}")
    error = (summaries[1]["model_ticks"] - summaries[0]["model_ticks"]) / summaries[0][
        "model_ticks"
    ]
    if error_bound is not None and abs(error) > error_bound:
        raise AssertionError(f"model-time relative error {error} exceeds {error_bound}")
    base_seconds, fast_seconds = [s["host_simulation_seconds"] for s in schedules]
    sleep = verify_sleep(candidate, schedules[1])
    result = {
        "passed": True,
        "conditions": __doc__,
        (
            "model_time_relative_error"
            if error_bound is not None
            else "model_time_relative_change"
        ): error,
        "model_time_error_bound": error_bound,
        "timing_accuracy_checked": error_bound is not None,
        "baseline_host_seconds": base_seconds,
        "candidate_host_seconds": fast_seconds,
        "host_speedup": base_seconds / fast_seconds,
        "equal_observation_files": len(observations[0]),
        "baseline_executed_core_cycles": sum(
            c["cycles"] for c in summaries[0]["cores"]
        ),
        "candidate_executed_core_cycles": sum(
            c["cycles"] for c in summaries[1]["cores"]
        ),
        "skipped_core_cycles": sum(schedules[1]["skipped_core_cycles"]),
        "sleep_verification": sleep,
        "raw_system_events_equal": digest(Path(str(baseline) + ".events.jsonl"))
        == digest(Path(str(candidate) + ".events.jsonl")),
        "conserved": {k: summaries[1][k] for k in conserved},
    }
    for index, (root, prefix) in enumerate(
        [(baseline.parent, baseline.name), (candidate.parent, candidate.name)]
    ):
        # Keep each operator's timing error visible even when layer makespan agrees.
        times = {}
        transactions = {}
        requests = Counter()
        with (root / (prefix + ".events.jsonl")).open() as stream:
            for line in stream:
                event = json.loads(line)
                if event["kind"] == "op_complete":
                    times[event["op_index"]] = event["tick"]
                elif event["kind"] in {"request", "response"}:
                    transactions[event["src_id"], event["txn_id"], event["kind"]] = (
                        tuple(
                            event[k]
                            for k in ("tick", "address", "bytes", "is_read", "op_index")
                        )
                    )
                    if event["kind"] == "request":
                        requests[
                            tuple(
                                event[k]
                                for k in ("src_id", "address", "bytes", "is_read")
                            )
                        ] += 1
        if index == 0:
            base_times = times
            base_transactions = transactions
            base_requests = requests
        else:
            if requests != base_requests:
                raise AssertionError(
                    "memory request address/size/direction counts differ"
                )
            result["memory_request_multiset_equal"] = True
            if times.keys() != base_times.keys():
                raise AssertionError("operation coverage differs")
            deltas = [times[k] - base_times[k] for k in times]
            result[
                (
                    "operation_completion_error_ticks"
                    if error_bound is not None
                    else "operation_completion_shift_ticks"
                )
            ] = {
                "count": len(deltas),
                "changed": sum(d != 0 for d in deltas),
                "min": min(deltas),
                "max": max(deltas),
                "mean_absolute": sum(abs(d) for d in deltas) / len(deltas),
            }
            common = transactions.keys() & base_transactions.keys()
            matched = [
                k for k in common if transactions[k][1:] == base_transactions[k][1:]
            ]
            changes = [transactions[k][0] - base_transactions[k][0] for k in matched]
            result["transaction_timing_comparison"] = {
                "baseline_count": len(base_transactions),
                "candidate_count": len(transactions),
                "matching_identity_and_metadata": len(matched),
                "changed_ticks": sum(d != 0 for d in changes),
                "max_absolute_tick_delta": max(map(abs, changes), default=0),
                "changed_outside_op": sum(
                    transactions[k][0] != base_transactions[k][0]
                    and transactions[k][-1] == 0
                    for k in matched
                ),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cores", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--latency", type=int, default=660)
    parser.add_argument("--model-error-bound", type=float, default=0.01)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for mode in ("cycle", "cost-event"):
        prefix = args.output.resolve() / mode
        command = [
            str(args.binary.resolve()),
            str(args.bundle.resolve()),
            str(prefix),
            str(args.latency),
            str(args.workers),
            str(args.cores),
            mode,
        ]
        start = time.perf_counter()
        with Path(str(prefix) + ".log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        records.append(
            {"argv": command, "host_process_seconds": time.perf_counter() - start}
        )
        (args.output / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
    result = compare(
        args.bundle,
        args.output / "cycle",
        args.output / "cost-event",
        args.model_error_bound,
    )
    result["binary_sha256"] = digest(args.binary)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
