"""Score SRAM-resident Engram projection shards against native SSM and WSE."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from artifact_io import digest
from fast_runtime.native_batch_replay import capture, compile_batches, simulate_batches
from fast_runtime.ssm_calibration import keymap, read, train
from native_batch_accuracy import error


def freeze_profile(cases):
    profile = defaultdict(
        lambda: {
            "samples": 0,
            "nonpending_core_ticks": 0,
            "before_gate_ticks": 0,
            "burst_counts": Counter(),
        }
    )
    provenance = []
    for case in cases:
        bundle = case / "bundle"
        trace = case / "execution.events.jsonl"
        summary = read(case / "execution.summary.json")
        if not summary["numeric_equal"] or not summary["drained"]:
            raise ValueError("incomplete reference calibration")
        for sig, row in train(bundle, trace).items():
            profile[sig]["samples"] += row["samples"]
            profile[sig]["nonpending_core_ticks"] += row["nonpending_core_ticks"]
            profile[sig]["before_gate_ticks"] += row["before_gate_ticks"]
            profile[sig]["burst_counts"].update(row["burst_counts"])
        provenance.append(
            {
                "case": str(case.resolve()),
                "workload_sha256": digest(bundle / "workload.json"),
                "trace_sha256": digest(trace),
            }
        )
    return {"inputs": provenance, "profile": profile}


def check_native(bundle, trace, summary, predicted, traffic, widths):
    graph = read(bundle / "workload.json")
    ops = {
        op["output"]: (op["op_index"], op["core_instance"])
        for op in graph["operations"]
    }
    names = {index: name for name, (index, _) in ops.items()}
    owned = defaultdict(list)
    for name, (index, core) in ops.items():
        owned[core].append((name, index))
    tensor = {t["tensor_id"]: t for t in graph["tensors"]}
    shared = tensor["x"]
    routes = dict(
        tuple(map(int, line.split()))
        for line in (bundle / "core_routes.tsv").read_text().splitlines()
    )
    by_router = {routes[core]: core for core in range(len(widths))}
    shard_outputs = {
        core: tensor[f"resident_wkv_tp{core}_output"]["address"]
        for core in range(len(widths))
    }
    remote = Counter()
    waiting = Counter()
    cross_core_waiting = Counter()
    prior_source = {}
    waited = set()
    retired = {}
    releases = {}
    first_release = {}
    input_bytes, output_bytes = Counter(), Counter()
    for raw in trace.open():
        row = json.loads(raw)
        if row["kind"] == "link":
            continue
        index, core, tick = row["op_index"], row["src_id"], row["tick"]
        if row["kind"] == "op_release":
            releases[index] = tick
            first_release.setdefault(core, tick)
        elif row["kind"] == "op_complete":
            retired[index] = tick
        elif row["kind"] == "request" and row["storage_tier"] == "sram":
            port = row["resource_router"]
            peer = by_router.get(port)
            if core != peer and peer is not None and (core == 0 or peer == 0):
                if not row["is_read"]:
                    raise ValueError("remote projection traffic should be reads")
                if core == 0:
                    phase = "output_gather"
                    begin, size = shard_outputs[peer], 4 * widths[peer]
                    by_shard, shard = output_bytes, peer
                else:
                    phase = "shared_input"
                    begin, size = shared["address"], shared["bytes"]
                    by_shard, shard = input_bytes, core
                addr = row["address"]
                if begin <= addr and addr + row["bytes"] <= begin + size:
                    by_shard[shard] += row["bytes"]
                else:
                    phase = "other_remote"
                remote[phase + "_transactions"] += 1
                remote[phase + "_bytes"] += row["bytes"]
        elif row["kind"] == "sram_queued":
            port = row["resource_router"]
            wait = row["start_tick"] - tick
            if port in by_router:
                if wait > 0:
                    waiting[f"router{port}_transactions"] += 1
                    waiting[f"router{port}_ticks"] += wait
                    if prior_source[port] != core:
                        cross_core_waiting[f"router{port}_transactions"] += 1
                        cross_core_waiting[f"router{port}_ticks"] += wait
                prior_source[port] = core
        elif row["kind"] == "dependency_wait_end" and index in names:
            waited.add(names[index])
    if retired.keys() != names.keys() or not retired.keys() <= predicted.keys():
        raise ValueError("projection milestones are incomplete")
    for i, width in enumerate(widths[1:], 1):
        if input_bytes[i] < shared["bytes"] or output_bytes[i] < 4 * width:
            raise ValueError(f"shard {i} did not read its input or send its output")
    phases = {}
    outputs = []
    for i in range(len(widths)):
        prefix = f"resident_wkv_tp{i}"
        before_decode = min(
            op for name, op in owned[i] if name.startswith(prefix + "_n0_k")
        )
        activation = max(op for _, op in owned[i] if op < before_decode)
        output = ops[prefix + "_output"][0]
        phases[f"shard{i}_activation"] = (None, activation)
        phases[f"shard{i}_projection"] = (activation, output)
        outputs.append(output)
    concurrent_ticks = min(retired[i] for i in outputs) - max(first_release.values())
    if concurrent_ticks <= 0:
        raise ValueError("shards did not execute concurrently")
    gather = ops["gather_output"][0]
    for tick_by_op in (retired, predicted):
        if max(tick_by_op[i] for i in outputs) >= tick_by_op[gather]:
            raise ValueError("gather completed before a shard")
    for i, op in enumerate(outputs):
        name = (
            "gather_output"
            if i == len(widths) - 1
            else ("gather_local" if i == 0 else f"gather_shard{i}")
        )
        consumer = ops[name][0]
        if releases[consumer] < retired[op] or predicted[consumer] <= predicted[op]:
            raise ValueError("gather saw an unfinished shard")

    milestones = {
        name: error(
            predicted[finish] - (0 if begin is None else predicted[begin]),
            retired[finish] - (0 if begin is None else retired[begin]),
        )
        for name, (begin, finish) in phases.items()
    }
    milestones[
        "gather_after_both_shards" if len(widths) == 2 else "gather_after_last_shard"
    ] = error(
        predicted[gather] - max(predicted[i] for i in outputs),
        retired[gather] - max(retired[i] for i in outputs),
    )
    milestones["gather_from_launch"] = error(predicted[gather], retired[gather])
    equal = (
        traffic["transactions"] == summary["sent"] == summary["received"]
        and traffic["network_wire_bytes"] == summary["wire_bytes"]
        and traffic["network_payload_bytes"]
        == summary["network_injected_payload_bytes"]
        == summary["network_delivered_payload_bytes"]
    )
    if not equal:
        raise ValueError("reference and replay traffic disagree")
    return {
        "milestones": milestones,
        "native_concurrent_shard_ticks": concurrent_ticks,
        "native_per_remote_shard_input_bytes": dict(input_bytes),
        "native_per_remote_shard_output_bytes": dict(output_bytes),
        "native_remote_sram": dict(remote),
        "native_sram_queueing": dict(waiting),
        "native_sram_queueing_behind_another_core": dict(cross_core_waiting),
        "native_dependencies_waited": sorted(waited),
        "traffic_matches": equal,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--case", type=Path)
    parser.add_argument("--early-gates", action="store_true")
    parser.add_argument("--source-fifo", choices=("shared-sram",))
    parser.add_argument("--latency-holdout", type=int, metavar="TICKS")
    args = parser.parse_args()
    if args.train:
        args.profile.write_text(json.dumps(freeze_profile(args.train), indent=2) + "\n")
    if not args.case:
        return
    case = args.case
    inputs = read(case / "validation.json")
    widths = inputs["shard_output_features"]
    bundle = case / "bundle"
    trace = case / "execution.events.jsonl"
    reference = read(case / "execution.summary.json")
    if not (
        inputs["passed"]
        and reference["numeric_equal"]
        and reference["drained"]
        and reference["stop_code"] == 0
        and len(reference["cores"]) >= len(widths) > 1
        and all(ref["retired_blocks"] > 2 for ref in reference["cores"][: len(widths)])
    ):
        raise ValueError("native numerical or liveness check failed")
    frozen = read(args.profile)
    workload_hash = digest(bundle / "workload.json")
    if workload_hash in {row["workload_sha256"] for row in frozen["inputs"]}:
        raise ValueError("accuracy workload was used for calibration")

    start = perf_counter()
    workload = capture(bundle, trace, frozen["profile"], early_gates=args.early_gates)
    captured = perf_counter() - start
    latency = inputs.get("sram_latency_ticks", int(inputs["argv"][3]))
    start = perf_counter()
    compiled = compile_batches(workload, latency)
    prepared = perf_counter() - start
    measured = []
    for _ in range(6):
        start = perf_counter()
        result = simulate_batches(
            compiled,
            keep_completions=True,
            shared_links=True,
            source_fifo=args.source_fifo,
        )
        measured.append(perf_counter() - start)
    completion = result.pop("completion_ticks")
    if not result["drained"]:
        raise ValueError("batch replay failed to drain")
    evidence = check_native(
        bundle, trace, reference, completion, workload["traffic"], widths
    )
    e2e = error(result["model_ticks"], reference["model_ticks"])
    report = {
        **evidence,
        "seed": inputs["seed"],
        "sram_latency_ticks": latency,
        "input_features": inputs["input_features"],
        "shard_output_features": inputs["shard_output_features"],
        "workload_sha256": workload_hash,
        "profile_sha256": digest(args.profile),
        "reference_events_sha256": digest(trace),
        "end_to_end": e2e,
        "native_traced_seconds": inputs["run_seconds"],
        "replay_capture_seconds": captured,
        "replay_compile_seconds": prepared,
        "replay_warmup_seconds": measured[0],
        "replay_seconds": measured[1:],
        "replay_median_seconds": median(measured[1:]),
        "opcode_fallback_ops": workload["opcode_fallback_ops"],
        "early_gate_nodes": workload.get("early_gate_nodes", 0),
        "early_gate_deferred_nodes": workload.get("early_gate_deferred_nodes", 0),
        "source_fifo": args.source_fifo,
        "opcode_fallback_signatures": dict(
            Counter(
                sig for sig in keymap(bundle).values() if sig not in frozen["profile"]
            )
        ),
        "all_under_ten_percent": all(
            abs(row["signed_error"]) < 0.1
            for row in (e2e, *evidence["milestones"].values())
        ),
        "traffic": workload["traffic"],
        **result,
    }
    if args.latency_holdout is not None:
        varied_ticks = args.latency_holdout
        varied = read(case / f"quiet-{varied_ticks}.summary.json")
        if not (
            varied["numeric_equal"]
            and varied["drained"]
            and varied["stop_code"] == 0
            and varied["retired_blocks"] == reference["retired_blocks"]
            and varied["sent"] == varied["received"]
            and (case / f"quiet-{varied_ticks}.core0.output.bin").read_bytes()
            == (case / "execution.core0.output.bin").read_bytes()
        ):
            raise ValueError("latency holdout failed numeric or liveness check")
        # Keep the original request geometry and calibration sealed. Only
        # change the simulated port delay for the second reference.
        another = simulate_batches(
            compile_batches(workload, varied_ticks),
            shared_links=True,
            source_fifo=args.source_fifo,
        )
        report["latency_holdout"] = {
            "sram_latency_ticks": varied_ticks,
            "end_to_end": error(another["model_ticks"], varied["model_ticks"]),
            "delay_increase": error(
                another["model_ticks"] - result["model_ticks"],
                varied["model_ticks"] - reference["model_ticks"],
            ),
            "native_transaction_delta": varied["sent"] - reference["sent"],
            "replay_used_baseline_request_geometry": True,
        }
    suffix = "-early-gates" if args.early_gates else ""
    if args.source_fifo:
        suffix += "-" + args.source_fifo
    (case / f"batch_workload{suffix}.json").write_text(json.dumps(workload) + "\n")
    (case / f"accuracy{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
