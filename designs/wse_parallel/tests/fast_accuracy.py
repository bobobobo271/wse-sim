"""Compare fast timing to native WSE and frozen SSM references without fitting."""

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast_runtime.driver import load  # noqa: E402
from fast_runtime.engine import simulate  # noqa: E402
from fast_runtime.fabric import route  # noqa: E402
from fast_runtime.packed import column_runs  # noqa: E402
from fast_runtime.ssm_calibration import predict, train  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(fast, ref):
    return {
        "candidate_ticks": fast,
        "reference_ticks": ref,
        "signed_error_ticks": fast - ref,
        "signed_error_ns": (fast - ref) / 66,
        "signed_relative_error": (fast - ref) / ref if ref else None,
    }


def network_cases():
    # Tuple fields are source, destinations, bytes, release in NoC cycles, class.
    yield "local_open", 16, True, [(0, [0], 520, 0, 0)]
    yield "one_hop_open", 16, True, [(0, [1], 520, 0, 0)]
    yield "three_hops_open", 16, True, [(0, [3], 520, 0, 0)]
    yield "multicast_open", 16, True, [(0, [2, 3, 7], 520, 0, 0)]
    yield "cross_die_open", 16, True, [(0, [40], 520, 0, 0)]
    for depth in (2, 16):
        yield f"cross_card_open_d{depth}", depth, True, [(0, [160], 5200, 0, 0)]
        yield f"cross_card_calendar_d{depth}", depth, False, [(0, [160], 5200, 0, 0)]
    yield "cross_card_reverse_open", 16, True, [(320, [0], 5200, 0, 0)]
    for phase in (0, 13):
        yield f"three_hops_calendar_phase{phase}", 16, False, [(0, [3], 520, phase, 0)]
    yield "shared_eject_open", 16, True, [(0, [1], 520, 0, 0), (2, [1], 520, 0, 0)]
    yield "shared_eject_late_open", 16, True, [
        (0, [1], 520, 0, 0),
        (2, [1], 520, 5, 0),
    ]
    yield "shared_link_mixed_calendar", 16, False, [
        (0, [5], 520, 0, 0),
        (1, [5], 520, 5, 1),
    ]

    # Same payloads and core-0 endpoints as full-plan expert transfers.
    yield "decode_dispatch_adjacent", 16, False, [(0, [160], 10244, 0, 0)]
    yield "decode_combine_far", 16, False, [(1120, [0], 10240, 0, 0)]
    yield "decode_dispatch_incast", 16, False, [
        (160 * card, [0], 10244, 3 * (card - 1), 0) for card in range(1, 8)
    ]
    # Engram response sizes below, at, and above one 16-flit credit window.
    for size in (264, 792, 1056):
        yield f"engram_return_{size}", 16, False, [(160, [0], size, 0, 0)]

    shards = [
        ((core // 34) * 40 + core % 34, columns)
        for first, count, columns in column_runs(25600)
        for core in range(first, first + count)
        if core
    ]
    yield "engram_wkv_broadcast", 16, False, [
        (0, [router for router, _ in shards], 2 * 6144, 0, 0)
    ]
    yield "engram_wkv_gather_incast", 16, False, [
        (router, [0], 2 * columns, 0, 0) for router, columns in shards
    ]
    yield "engram_wkv_gather_staggered", 16, False, [
        # Four die bands become ready two Calendar periods apart.
        (router, [0], 2 * columns, 32 * (router // 40), 0)
        for router, columns in shards
    ]


def native_input(depth, open_calendar, flows):
    lines = [f"{depth} {int(open_calendar)} {len(flows)}"]
    for i, (src, dsts, size, release, cls) in enumerate(flows):
        lines.append(" ".join(map(str, [i, src, size, release, cls, len(dsts), *dsts])))
    return "\n".join(lines) + "\n"


def native(
    binary, depth, open_calendar, flows, link_windows=False, runtime_release=False
):
    test_input = native_input(depth, open_calendar, flows)
    command = [str(binary)]
    if runtime_release:
        if not link_windows:
            raise ValueError("runtime release observer emits link windows")
        command.append("--runtime-release")
    elif link_windows:
        command.append("--link-windows")
    result = subprocess.check_output(command, input=test_input, text=True)
    summary, paths, visible, retired = native_output(result, link_windows)
    return summary, paths, visible, retired, test_input, result


def native_output(result, link_windows):
    paths, visible, retired = defaultdict(set), defaultdict(dict), {}
    link_wire = 0
    for line in result.splitlines():
        kind, *data = line.split()
        values = list(map(int, data))
        if kind == "summary":
            summary = dict(
                zip(
                    (
                        "cycles",
                        "injected",
                        "received",
                        "wire",
                        "credit_stalls",
                        "calendar_stalls",
                        "peak_input_flits",
                    ),
                    values,
                    strict=True,
                )
            )
            continue
        if kind == "link_window":
            _, _, _, first, last, wire = values
            if not 0 <= first <= last or wire <= 0:
                raise ValueError("invalid native edge usage window")
            link_wire += wire
            continue
        i, a, b = values
        if kind == "edge":
            paths[i].add((a, b))
        elif kind == "destination":
            if a in visible[i]:
                raise ValueError("duplicate native destination")
            visible[i][a] = b * 33
        elif kind == "retire":
            retired[i] = b * 33
        else:
            raise ValueError(f"unrecognized native output: {line}")
    if link_windows and link_wire != summary["wire"]:
        raise ValueError("native link windows do not account for all wire bytes")
    return summary, paths, visible, retired


def network(args):
    cases = {case[0]: case[1:] for case in network_cases()}
    selected = args.network_case or cases
    if set(selected).difference(cases):
        raise ValueError(
            f"unknown native network case: {sorted(set(selected) - cases.keys())}"
        )
    results = {}
    for name in selected:
        depth, opened, flows = cases[name]
        ref, routes, visible, retired, test_input, raw = native(
            args.native, depth, opened, flows, args.link_windows
        )
        ops = []
        for i, (src, dsts, size, release, cls) in enumerate(flows):
            ops.append(
                {
                    "id": i,
                    "kind": "network",
                    "card": src // 160,
                    "name": name,
                    "src": src,
                    "destinations": dsts,
                    "bytes": size,
                    "deps": [],
                    "release_tick": release * 33,
                    "priority": "collective" if cls else "pgas",
                }
            )
            if {edge for dst in dsts for edge in route(src, dst)} != routes[i]:
                raise ValueError(f"route mismatch in {name} flow {i}")
        plan = {
            "hardware": {
                "topology": {
                    "credits_per_directed_link": depth,
                    "open_calendar": opened,
                }
            },
            "operations": ops,
        }
        summary, events = simulate(plan)
        for counter, native_key in (
            ("network_payload_bytes", "injected"),
            ("received_payload_bytes", "received"),
            ("network_edge_wire_bytes", "wire"),
        ):
            if summary["traffic"][counter] != ref[native_key]:
                raise ValueError(f"byte mismatch in {name}: {counter}")
        if not summary["drained"] or len(events) != len(flows):
            raise ValueError("incomplete flow simulation")
        target_results = []
        for event in events:
            idx = event["id"]
            if {int(x) for x in event["destination_ticks"]} != visible[idx].keys():
                raise ValueError("destination coverage differs")
            targets = {
                node: compare(event["destination_ticks"][str(node)], ticks)
                for node, ticks in visible[idx].items()
            }
            target_results.append(
                {
                    "flow": idx,
                    "destinations": targets,
                    "source_retirement": compare(
                        event["src_retire_tick"], retired[idx]
                    ),
                }
            )
        # A native SU slot counts in-flight flits from injection. Even with
        # immediate consumption at the next router, it is held for 200 NoC cycles.
        credit_floor = None
        if len(flows) == 1 and any(a // 160 != b // 160 for a, b in routes[0]):
            flits = (flows[0][2] + 51) // 52
            credit_floor = ((flits + depth - 1) // depth) * 200
            if ref["cycles"] - flows[0][3] < credit_floor:
                raise ValueError("native reference violated SU credit lower bound")
        (args.output / f"{name}.stdin").write_text(test_input)
        (args.output / f"{name}.stdout").write_text(raw)
        destinations = [
            value for flow in target_results for value in flow["destinations"].values()
        ]
        relative_errors = [
            abs(row["signed_relative_error"])
            for row in destinations
            if row["signed_relative_error"] is not None
        ]
        distinct_native, reversed_order, candidate_ties = 0, 0, 0
        for a, b in combinations(destinations, 2):
            delta = a["reference_ticks"] - b["reference_ticks"]
            if delta:
                distinct_native += 1
                guessed = a["candidate_ticks"] - b["candidate_ticks"]
                reversed_order += delta * guessed < 0
                candidate_ties += guessed == 0
        results[name] = {
            "credit_depth": depth,
            "open_calendar": opened,
            "conditions": "native depth in flits; fast depth in active flows; collective Batcher applies in fast only",
            "routes_and_bytes_equal": True,
            "isolated_su_credit_lower_bound_noc_cycles": credit_floor,
            "native": ref,
            "makespan": compare(summary["model_ticks"], ref["cycles"] * 33),
            "from_first_release": compare(
                summary["model_ticks"] - min(x[3] for x in flows) * 33,
                (ref["cycles"] - min(x[3] for x in flows)) * 33,
            ),
            "destination_accuracy": {
                "count": len(relative_errors),
                "under_ten_percent": sum(err < 0.1 for err in relative_errors),
                "max_absolute_error": max(relative_errors, default=None),
                "distinct_native_time_pairs": distinct_native,
                "reversed_pairs": reversed_order,
                "candidate_ties": candidate_ties,
            },
            "targets": target_results,
        }
    save(args.output / "network_accuracy.json", results)


def ssm(args):
    history = args.history
    training = history / "wse8-layer-20261129/source-e384-tp2-quant-v2"
    frozen = history / "wse8-cost-event-20261130"
    source = training / "execution.events.jsonl"
    table = train(training / "bundle", source)
    save(args.output / "training_table.json", table)
    cases = [
        (
            "corrected_layer_660",
            frozen / "bundle",
            frozen / "control.summary.json",
            660,
        ),
        (
            "corrected_layer_1320",
            args.output / "ssm1320/bundle",
            args.output / "ssm1320/execution.summary.json",
            1320,
        ),
        (
            "tile_copy_660",
            history / "wse8-layer-20261129/source-e384-tp2-tilecopy-v4/bundle",
            history
            / "wse8-layer-20261129/source-e384-tp2-tilecopy-v4/execution.summary.json",
            660,
        ),
        (
            "lookup_660",
            history / "wse8-layer-20261129/source-e384-tp2-lookup-v3/bundle",
            history
            / "wse8-layer-20261129/source-e384-tp2-lookup-v3/execution.summary.json",
            660,
        ),
    ]
    records = {}
    for name, bundle, ref_path, latency in cases:
        ref = read(ref_path)
        if (
            not ref["drained"]
            or not ref["numeric_equal"]
            or ref["sent"] != ref["received"]
        ):
            raise ValueError(f"incomplete detailed SSM execution: {name}")
        try:
            estimate = predict(bundle, table, latency)
        except KeyError as exc:
            records[name] = {
                "status": "uncovered_opcode",
                "missing_key": str(exc),
                "latency_ticks": latency,
            }
            continue
        records[name] = {
            **compare(estimate["ticks"], ref["model_ticks"]),
            "latency_ticks": latency,
            "estimator": estimate,
            "reference_summary": str(ref_path.resolve()),
            "reference_summary_sha256": sha(ref_path),
            "input_sha256": {
                key: sha(bundle / key)
                for key in ("workload.json", "schedule.tsv", "core_routes.tsv")
            },
        }
    save(
        args.output / "ssm_accuracy.json",
        {
            "scope": "legacy SSM launch and transfer protocol; no changes to production component costs",
            "training_trace_sha256": sha(source),
            "training_trace": str(source.resolve()),
            "cases": records,
        },
    )


def sleeping(args):
    from cost_event import compare as compare_sleep

    previous = args.history / "wse8-cost-event-20261130"
    output = args.output
    result = compare_sleep(
        previous / "bundle",
        output / "ssm1320/execution",
        previous / "latency1320/execution",
    )
    result["conditions"] = (
        "Same frozen reduced B1 S127 layer-2 TP2 bundle, same SuperScalarModel binary, "
        "1320-tick SRAM first-response latency, workers=0, all events and tensors. "
        "Reference rerun and historical candidate served as timing/semantic cross-check, "
        "not a controlled host performance measurement."
    )
    save(output / "scheduler1320_comparison.json", result)


def granularity_metrics(results):
    ref = results["reference"]

    def by_id(rows):
        return {x["op_id"]: (x["token"], x["visible_tick"]) for x in rows}

    for name in ("fast", "balanced"):
        s = results[name]
        if s["traffic"] != ref["traffic"] or any(
            not v["drained"] for v in results.values()
        ):
            raise ValueError("traffic or drain differs by fidelity")
        left, right = by_id(s["tokens"]), by_id(ref["tokens"])
        if left.keys() != right.keys() or any(left[k][0] != right[k][0] for k in right):
            raise ValueError("token identity differs")
        s["granularity_delta"] = compare(s["model_ticks"], ref["model_ticks"])
        s["max_abs_token_delta_ticks"] = max(
            abs(left[k][1] - right[k][1]) for k in right
        )

        def intervals(rows):
            ticks = {(row["request"], row["step"]): row["visible_tick"] for row in rows}
            return {
                key: shown - ticks.get((key[0], key[1] - 1), 0)
                for key, shown in ticks.items()
            }

        candidate_spans, reference_spans = intervals(s["tokens"]), intervals(
            ref["tokens"]
        )
        s["request_step_intervals"] = [
            {"request": r, "step": step, **compare(candidate_spans[r, step], ticks)}
            for (r, step), ticks in sorted(reference_spans.items())
        ]


def fidelity(args):
    plan = load(args.bundle)
    results = {}
    for granularity in ("fast", "balanced", "reference"):
        t = perf_counter()
        s, _ = simulate(plan, fidelity=granularity, trace_level="none")
        results[granularity] = {
            "host_seconds": perf_counter() - t,
            "model_ticks": s["model_ticks"],
            "traffic": s["traffic"],
            "tokens": s["output_tokens"],
            "events": s["event_count"],
            "drained": s["drained"],
        }
    granularity_metrics(results)
    save(
        args.output / "full_granularity.json",
        {
            "bundle_sha256": sha(args.bundle / "index.sha256.json"),
            "scope": "same full synthetic workload; all three modes share the flow model and analytic compute costs",
            "cases": results,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["network", "ssm", "sleeping", "fidelity"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native", type=Path)
    p.add_argument("--network-case", nargs="+", metavar="NAME")
    p.add_argument("--link-windows", action="store_true")
    p.add_argument("--bundle", type=Path)
    p.add_argument("--history", type=Path, default=Path("docs/gates/logs"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    {"network": network, "ssm": ssm, "sleeping": sleeping, "fidelity": fidelity}[
        a.experiment
    ](a)


if __name__ == "__main__":
    main()
