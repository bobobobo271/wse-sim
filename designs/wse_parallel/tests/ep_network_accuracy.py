"""Compare sealed EP8 routes and release waves to one native WSE replay."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter

from fast_accuracy import (
    compare,
    native,
    native_input,
    native_output,
    read,
    route,
    save,
    sha,
)
from fast_runtime.driver import load
from fast_runtime.engine import simulate
from fast_runtime.fabric import EP_SOURCE_MODEL


def assess(
    binary, output, plan, rows, identity, reuse_native, source_fifo, production_fifo
):
    topo = plan["hardware"]["topology"]
    # Shift by whole Calendar periods. Native release is rounded up to a NoC
    # edge. Both timing engines receive the exact same rounded input.
    period = topo["calendar_slots"] * 33
    origin = min(e["ready_tick"] for _, e in rows) // period * period
    jobs, flows = [], []
    for op, event in rows:
        release = (event["ready_tick"] - origin + 32) // 33
        jobs.append(dict(op, deps=[], release_tick=release * 33))
        flows.append((op["src"], [op["dst"]], op["bytes"], release, 0))
    depth = topo["credits_per_directed_link"]
    if reuse_native:
        if (output / "ep.stdin").read_text() != native_input(depth, False, flows):
            raise ValueError("preserved native observation has different input")
        raw = (output / "ep.stdout").read_text()
        ref, paths, arrived, retired = native_output(raw, link_windows=True)
    else:
        ref, paths, arrived, retired, inp, raw = native(
            binary, depth, False, flows, link_windows=True, runtime_release=True
        )
        (output / "ep.stdin").write_text(inp)
        (output / "ep.stdout").write_text(raw)
    if source_fifo:
        # Diagnostic control. Sequence each source until the modeled drain
        # of its previous flow, including zero-hop traffic.
        predecessors = {}
        for op in sorted(jobs, key=lambda row: (row["release_tick"], row["id"])):
            src = op["src"]
            if src in predecessors:
                op["deps"].append(predecessors[src])
            predecessors[src] = op["id"]
    start = perf_counter()
    stats, events = simulate(
        {
            "hardware": plan["hardware"],
            "operations": jobs,
            "ep_source_queue_model": EP_SOURCE_MODEL if production_fifo else None,
        }
    )
    candidate_seconds = perf_counter() - start
    if (
        not stats["drained"]
        or len(events) != len(flows)
        or tuple(
            stats["traffic"][k]
            for k in (
                "network_payload_bytes",
                "received_payload_bytes",
                "network_edge_wire_bytes",
            )
        )
        != (ref["injected"], ref["received"], ref["wire"])
    ):
        raise ValueError("replay did not conserve bytes and drain")

    timing = {e["id"]: e for e in events}
    scores = defaultdict(list)
    for i, ((op, full), (src, (dst,), n, t, _)) in enumerate(
        zip(rows, flows, strict=True)
    ):
        event = timing[op["id"]]
        ready, actual = arrived[i][dst], event["destination_ticks"][str(dst)]
        if paths[i] != set(route(src, dst)) or not (
            t * 33 <= ready <= retired[i]
            and t * 33 <= actual <= event["src_retire_tick"]
        ):
            raise ValueError(
                "native and candidate use different routes or violate causality"
            )
        if n != event["bytes"]:
            raise ValueError("payload contract changed")
        scores[op["layer"], op["name"]].append(
            {
                "op_id": op["id"],
                "request": op["request"],
                "source": src,
                "destination": dst,
                "bytes": n,
                "release_tick": t * 33,
                "candidate_arrived": actual,
                "native_arrived": ready,
                "candidate_retired": event["src_retire_tick"],
                "native_retired": retired[i],
                "rounded_release_delta_ticks": t * 33 + origin - full["ready_tick"],
                "original_trace_latency_ticks": full["end_tick"] - full["ready_tick"],
                "arrival": compare(actual - t * 33, ready - t * 33),
            }
        )
    groups = {}
    for (layer, name), samples in sorted(scores.items()):
        remote = [row for row in samples if row["source"] != row["destination"]]
        local = [row for row in samples if row["source"] == row["destination"]]
        errors = [abs(row["arrival"]["signed_relative_error"]) for row in remote]
        by_request = defaultdict(list)
        for row in samples:
            by_request[row["request"]].append(row)
        gates = {}
        for request, cohort in sorted(by_request.items()):
            if len(cohort) != 6:
                raise ValueError("request lost a routed contribution")
            last_release = max(r["release_tick"] for r in cohort)
            gates[request] = compare(
                max(r["candidate_arrived"] for r in cohort) - last_release,
                max(r["native_arrived"] for r in cohort) - last_release,
            )
        distinct = reversed_pairs = tied = 0
        for a, b in combinations(remote, 2):
            ref_delta = a["native_arrived"] - b["native_arrived"]
            delta = a["candidate_arrived"] - b["candidate_arrived"]
            if ref_delta:
                distinct += 1
                reversed_pairs += ref_delta * delta < 0
                tied += delta == 0
        groups[f"layer{layer}.{name}"] = {
            "flows": len(samples),
            "local_flows": len(local),
            "native_local_arrival_after_release": sum(
                r["native_arrived"] > r["release_tick"] for r in local
            ),
            "candidate_local_arrival_after_release": sum(
                r["candidate_arrived"] > r["release_tick"] for r in local
            ),
            "native_local_max_delay_ticks": max(
                (r["native_arrived"] - r["release_tick"] for r in local), default=0
            ),
            "remote_flows_under_ten_percent": sum(e < 0.10 for e in errors),
            "remote_median_absolute_error": median(errors),
            "remote_max_absolute_error": max(errors),
            "arrivals_by_destination_card": Counter(
                r["destination"] // 160 for r in samples
            ),
            "distinct_native_time_pairs": distinct,
            "reversed_pairs": reversed_pairs,
            "candidate_ties": tied,
            "all_six_arrived_from_last_release": gates,
            "samples": samples,
        }
    return {
        **identity,
        "calendar_aligned_origin_tick": origin,
        "native": ref,
        "replay_seconds": candidate_seconds,
        "candidate_fifo_per_source": source_fifo or production_fifo,
        "production_source_queue_model": EP_SOURCE_MODEL if production_fifo else None,
        "route_delivery_drain_and_bytes_passed": True,
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reuse-native",
        action="store_true",
        help="rescore a preserved ep.stdin and ep.stdout",
    )
    fifo = parser.add_mutually_exclusive_group()
    fifo.add_argument(
        "--source-fifo",
        action="store_true",
        help="test source serialization without changing the production model",
    )
    fifo.add_argument(
        "--production-fifo",
        action="store_true",
        help="use the production event scheduler's source queue",
    )
    args = parser.parse_args()
    plan = load(args.bundle)
    case = args.case / "timed_trace.json"
    identity = read(args.case / "simulation_identity.json")
    index = sha(args.bundle / "index.sha256.json")
    if (
        identity["bundle_manifest_sha256"] != index
        or identity["trace_level"] != "detail"
    ):
        raise ValueError("expected a detailed run of this exact bundle")
    topology = plan["hardware"]["topology"]
    if topology.get("open_calendar") or (
        topology["calendar_slots"],
        topology["collective_slots"],
        topology["noc_hop_cycles"],
        topology["interdie_hop_cycles"],
        topology.get("su_propagation_ticks", 6600),
        topology["credit_return_delay_noc_cycles"],
    ) != (16, 12, 1, 8, 6600, 0):
        raise ValueError(
            "replay requires the native observer's Calendar and link timing"
        )
    layers = (0, 1, 14, 39)
    names = ("ep.dispatch", "ep.combine_return")
    trace = {e["id"]: e for e in read(case)["events"]}
    rows = [
        (op, trace[op["id"]])
        for op in plan["operations"]
        if op["step"] == 0 and op["layer"] in layers and op["name"] in names
    ]
    if len(rows) != len(layers) * len(names) * 8 * 6 or any(
        e["bytes"] != op["bytes"]
        or e["ready_tick"] != max(trace[d]["end_tick"] for d in op["deps"])
        or e["destination_ticks"].keys() != {str(op["dst"])}
        or op.get("priority", "pgas") != "pgas"
        for op, e in rows
    ):
        raise ValueError(
            "EP8 workload or producer releases differ from the sealed trace"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    report = assess(
        args.native,
        args.output,
        plan,
        rows,
        {
            "bundle_sha256": index,
            "timed_trace_sha256": sha(case),
            "native_sha256": sha(args.native),
            "scope": "EP8 traffic only, original producer readiness, no peer HBM/TP",
        },
        args.reuse_native,
        args.source_fifo,
        args.production_fifo,
    )
    mode = (
        "production-fifo"
        if args.production_fifo
        else "source-fifo" if args.source_fifo else ""
    )
    name = f"summary-{mode}.json" if mode else "summary.json"
    save(args.output / name, report)


if __name__ == "__main__":
    main()
