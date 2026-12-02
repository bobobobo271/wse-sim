"""Replay Engram gathers at release times from a sealed decode run in native WSE."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

from fast_accuracy import compare, native, read, route, save, sha
from fast_runtime.driver import load, verify
from fast_runtime.engine import simulate


def endpoints(op):
    return op["destinations"] if "destinations" in op else [op["dst"]]


def network_resources(op):
    src, dsts = op["src"], endpoints(op)
    return {("link", a, b) for dst in dsts for a, b in route(src, dst)} | {
        ("inject", src),
        *(("eject", dst) for dst in dsts if dst != src),
    }


def overlapping(events, network, resources):
    selected = {row["id"] for row in events}
    waves = defaultdict(list)
    for row in events:
        waves[row["ready_tick"]].append(row)
    peers = {}
    for begin, wave in waves.items():
        end = max(row["end_tick"] for row in wave)
        used = set.union(*(resources[row["id"]] for row in wave))
        for row in network:
            key = row["id"]
            if (
                key not in selected
                and row["ready_tick"] < end
                and row["end_tick"] > begin
                and resources[key] & used
            ):
                peers[key] = row
    return list(peers.values())


def receiver(assembly, ops, timed, scores, hardware, origin):
    arrivals = {row["op_id"]: row["arrival"] for row in scores}
    writes = [
        ops[key]
        for key in assembly["deps"]
        if ops[key]["name"] == "engram.wkv.gather_write"
    ]
    if len(writes) != len(arrivals) or {tuple(write["deps"]) for write in writes} != {
        (key,) for key in arrivals
    }:
        raise ValueError("each received shard must have one owner SRAM write")
    fixed = [
        key for key in assembly["deps"] if ops[key]["name"] != "engram.wkv.gather_write"
    ]
    if {ops[key]["name"] for key in fixed} != {"engram.wkv", "engram.wkv.output_read"}:
        raise ValueError("assembly lost its matrix or local shard dependency")

    def sram(op, deps, release=0):
        result = dict(op, deps=deps, release_tick=release)
        # The sealed full plan allocated this sink buffer. The isolated
        # adapter holds its placement fixed over both runs.
        result.pop("buffer_id")
        return result

    fixed_ready = max(timed[key]["end_tick"] for key in fixed) - origin
    sink = {}
    for key in ("candidate_ticks", "reference_ticks"):
        operations = [sram(op, [], arrivals[op["deps"][0]][key]) for op in writes]
        operations.append(sram(assembly, [op["id"] for op in writes], fixed_ready))
        summary, trace = simulate({"hardware": hardware, "operations": operations})
        if not summary["drained"] or len(trace) != len(operations):
            raise ValueError("isolated assembly did not complete")
        end = trace[-1]
        if end["id"] != assembly["id"]:
            raise ValueError("full output became visible before all SRAM writes")
        sink[key] = {"ready_tick": end["ready_tick"], "end_tick": end["end_tick"]}
    frozen_end = timed[assembly["id"]]["end_tick"] - origin
    return {
        "scope": "same wrapped SRAM timing model, native or production network arrivals, fixed local readiness",
        "production_replay": sink["candidate_ticks"],
        "native_arrival_replay": sink["reference_ticks"],
        "production_full_plan_end_tick": frozen_end,
        "production_isolated_difference_ticks": sink["candidate_ticks"]["end_tick"]
        - frozen_end,
        "delta_with_native_arrivals_ticks": sink["reference_ticks"]["end_tick"]
        - sink["candidate_ticks"]["end_tick"],
    }


def replay(case, layer, card, events, peers, ops, timed, hardware, binary, directory):
    # The native command accepts whole NoC cycles. Move the common origin by
    # whole Calendar periods to preserve gating phase and round releases up.
    topo = hardware["topology"]
    period_ticks = topo["calendar_slots"] * 33
    selected = {row["id"] for row in events}
    ordered = sorted((*events, *peers), key=lambda row: row["id"])
    origin = min(row["ready_tick"] for row in ordered) // period_ticks * period_ticks
    flows, by_flow = [], []
    for row in ordered:
        op = ops[row["id"]]
        dsts = endpoints(op)
        priority = op.get("priority", "pgas")
        if (
            row["bytes"] != op["bytes"]
            or set(row["destination_ticks"]) != set(map(str, dsts))
            or priority not in ("pgas", "collective")
        ):
            raise ValueError("network trace differs from sealed plan")
        if row["id"] in selected and (
            row["output_row_offset"] != op["output_row_offset"]
            or row["deps"] != op["deps"]
            or row["ready_tick"] != max(timed[d]["end_tick"] for d in op["deps"])
            or len(dsts) != 1
            or priority != "pgas"
        ):
            raise ValueError("gather interval differs from producer or output mapping")
        release = (row["ready_tick"] - origin + 32) // 33
        flows.append(
            (op["src"], dsts, op["bytes"], release, int(priority == "collective"))
        )
        by_flow.append(row)

    ref, routes, visible, retired, inp, out = native(
        binary, topo["credits_per_directed_link"], False, flows, link_windows=True
    )
    stem = f"step0-layer{layer}-card{card}"
    (directory / f"{stem}.stdin").write_text(inp)
    (directory / f"{stem}.stdout").write_text(out)
    amount = sum(row["bytes"] for row in ordered)
    delivered = sum(n * len(dsts) for _, dsts, n, _, _ in flows)
    wire = sum(row["edge_wire_bytes"] for row in ordered)
    if ref["injected"] != amount or ref["received"] != delivered or ref["wire"] != wire:
        raise ValueError("wire, injected or received bytes differ")

    scores, waves = [], defaultdict(list)
    for i, ((src, dsts, _, release, _), row) in enumerate(
        zip(flows, by_flow, strict=True)
    ):
        if routes[i] != {edge for dst in dsts for edge in route(src, dst)}:
            raise ValueError("native flow uses a different route")
        if row["id"] not in selected:
            continue
        (dst,) = dsts
        actual = visible[i][dst]
        candidate = row["destination_ticks"][str(dst)] - origin
        relative_ready = row["ready_tick"] - origin
        ready = release * 33
        if actual < ready or candidate < relative_ready or retired[i] < actual:
            raise ValueError("release, destination or retirement out of order")
        flow = {
            "op_id": row["id"],
            "source": src,
            "destination": dst,
            "candidate_ready_tick": relative_ready,
            "native_ready_tick": ready,
            "native_retire_tick": retired[i],
            "production_begin_service_tick": row["start_tick"] - origin,
            "production_end_service_tick": row["injection_end_tick"] - origin,
            "arrival": compare(candidate, actual),
            "service_from_release": compare(candidate - relative_ready, actual - ready),
        }
        scores.append(flow)
        waves[release].append(flow)

    def group(rows):
        errors = [abs(r["service_from_release"]["signed_relative_error"]) for r in rows]
        distinct = reversed_order = tied = 0
        for a, b in combinations(rows, 2):
            n = a["arrival"]["reference_ticks"] - b["arrival"]["reference_ticks"]
            c = a["arrival"]["candidate_ticks"] - b["arrival"]["candidate_ticks"]
            if n:
                distinct += 1
                reversed_order += n * c < 0
                tied += c == 0
        return {
            "count": len(rows),
            "under_ten_percent_from_release": sum(e < 0.1 for e in errors),
            "median_absolute_error_from_release": median(errors),
            "max_absolute_error_from_release": max(errors),
            "distinct_native_time_pairs": distinct,
            "reversed_pairs": reversed_order,
            "candidate_ties": tied,
            "last_arrival_from_release": compare(
                max(r["arrival"]["candidate_ticks"] for r in rows)
                - min(r["candidate_ready_tick"] for r in rows),
                max(r["arrival"]["reference_ticks"] for r in rows)
                - min(r["native_ready_tick"] for r in rows),
            ),
        }

    report = {
        "case": str(case.resolve()),
        "layer": layer,
        "card": card,
        "calendar_aligned_origin_tick": origin,
        "max_rounding_delay_ticks": max(
            row["native_ready_tick"] - row["candidate_ready_tick"] for row in scores
        ),
        "native": ref,
        "direct_competitors": [
            {"op_id": row["id"], "name": row["name"], "bytes": row["bytes"]}
            for row in peers
        ],
        "byte_and_route_conservation": True,
        "cohort": group(scores),
        "waves": {tick * 33: group(rows) for tick, rows in sorted(waves.items())},
        "flows": scores,
    }
    (assembly,) = (
        ops[key]
        for key, row in timed.items()
        if row["name"] == "engram.wkv.gather_read"
        and (row["step"], row["layer"], row["card"]) == (0, layer, card)
    )
    report["owner_sram_assembly"] = receiver(
        assembly, ops, timed, scores, hardware, origin
    )
    save(directory / f"{stem}.json", report)
    return {k: v for k, v in report.items() if k != "flows"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument(
        "--bundle", type=Path, help="sealed input when the trace is stored separately"
    )
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card", type=int, nargs="+", default=list(range(8)))
    parser.add_argument(
        "--competition",
        action="store_true",
        help="include overlapping flows from a complete trace",
    )
    args = parser.parse_args()
    bundle = args.bundle or args.case / "bundle"
    plan = load(bundle)
    bundle_hash = sha(bundle / "index.sha256.json")
    identity = read(args.case / "simulation_identity.json")
    if identity["bundle_manifest_sha256"] != bundle_hash:
        raise ValueError("timed trace belongs to a different workload bundle")
    trace = args.case / "timed_trace.json"
    topo = plan["hardware"]["topology"]
    expected = {
        "calendar_slots": 16,
        "collective_slots": 12,
        "noc_hop_cycles": 1,
        "interdie_hop_cycles": 8,
        "credit_return_delay_noc_cycles": 0,
    }
    if (
        not plan.get("engram_packed_wkv")
        or topo.get("open_calendar")
        or any(topo[key] != value for key, value in expected.items())
    ):
        raise ValueError(
            "native diagnostic requires the pinned WKV topology and Calendar"
        )
    ops = {op["id"]: op for op in plan["operations"]}
    groups = defaultdict(list)
    events = read(trace)["events"]
    verified = verify(plan, read(args.case / "summary.json"), events)
    if args.competition and (
        identity["trace_level"] != "detail" or len(events) != len(ops)
    ):
        raise ValueError("competition analysis requires --trace-level detail")
    timed = {event["id"]: event for event in events}
    for event in timed.values():
        if event["name"] == "engram.wkv.gather_rows" and event["step"] == 0:
            if event["card"] in args.card:
                groups[event["layer"], event["card"]].append(event)
    if set(groups) != {(layer, card) for layer in (1, 14) for card in args.card} or any(
        len(rows) != 135 or {row["core"] for row in rows} != set(range(1, 136))
        for rows in groups.values()
    ):
        raise ValueError(
            "trace did not capture all WKV gather rows for the selected cards"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    network = [row for row in events if row["kind"] in {"noc", "network"}]
    resources = (
        {row["id"]: network_resources(ops[row["id"]]) for row in network}
        if args.competition
        else {}
    )
    reports = [
        replay(
            args.case,
            layer,
            card,
            rows,
            overlapping(rows, network, resources) if args.competition else [],
            ops,
            timed,
            plan["hardware"],
            args.native,
            args.output,
        )
        for (layer, card), rows in sorted(groups.items())
    ]
    save(
        args.output / "summary.json",
        {
            "scope": "native WSE gather replay driven by frozen production release ticks",
            "direct_link_or_endpoint_overlap_replayed": args.competition,
            "bundle_sha256": bundle_hash,
            "production_timed_trace_sha256": sha(trace),
            "native_binary_sha256": sha(args.native),
            "source_run_verification": verified,
            "reports": reports,
        },
    )


if __name__ == "__main__":
    main()
