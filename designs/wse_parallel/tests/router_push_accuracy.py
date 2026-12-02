"""Score a sealed router window against a live native multicast/return run."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from fast_runtime.driver import load, sha, write
from fast_runtime.engine import simulate
from fast_runtime.bf16_cast import SINGLE_WRITE, SSM_REFERENCE
from fast_runtime.router_core import retime_owner_access
from fast_runtime.router_rank import OWNER_SCRATCH_BYTES
from packed_sram_service import check_summary, read


def native_window(case):
    bundle = case / "bundle"
    summary = read(case / "execution.summary.json")
    check_summary(summary)
    workload = read(bundle / "workload.json")
    decision = read(bundle / "decision.json")
    tensors = {t["tensor_id"]: t for t in workload["tensors"]}
    ids = {op["output"]: op["op_index"] for op in workload["operations"]}
    regions = [
        tuple(map(int, line.split()[:3]))
        for line in (bundle / "regions.tsv").read_text().splitlines()
    ]
    routes = {base: router for base, _, router in regions}
    owner_tensors = {
        t["address"]: t["bytes"]
        for name, t in tensors.items()
        if t["bytes"] and "_projection_tp" not in name and not name.endswith("_x")
    }
    owner_data = sum((n + 255) // 256 * 256 for n in owner_tensors.values())
    if owner_data > OWNER_SCRATCH_BYTES:
        raise ValueError("native owner tensors exceed the modeled reservation")
    starts, ends, transfers, wire = {}, {}, defaultdict(list), Counter()
    checked = set()
    for name in ("router_logits", "router_ranks", "routing_weights"):
        if f"request0_{name}" not in ids:
            raise ValueError("reference lacks the real router and top-six program")
    with (case / "execution.events.jsonl").open("rb") as stream:
        for raw in stream:
            if not raw.startswith(
                (b'{"kind":"op_', b'{"kind":"copy_', b'{"kind":"decision_verified"')
            ):
                continue
            row = json.loads(raw)
            kind = row["kind"]
            if kind == "copy_link":
                wire[row["copy_id"]] += row["wire_bytes"]
            elif kind.startswith("copy_"):
                transfers[row["copy_id"]].append(row)
            elif kind == "op_release":
                starts[row["op_index"]] = row["tick"]
            elif kind == "op_complete":
                ends[row["op_index"]] = row["tick"]
            elif kind == "decision_verified":
                checked.add(row["op_index"])
    if len(starts) != len(ids) or starts.keys() != ends.keys():
        raise ValueError("reference did not execute the complete PyPTO graph")
    if not {ids["request0_router_ranks"], ids["request0_router_logits"]} <= checked:
        raise ValueError("native decision comparisons did not execute")
    with np.load(bundle / "oracle.npz") as oracle:
        for name, expected in oracle.items():
            actual = np.fromfile(case / f"execution.core0.tensor_{name}.bin", "<f4")
            actual = actual.reshape(expected.shape)
            if name.endswith("routing_weights"):
                weight_error = float(np.max(np.abs(actual - expected)))
                if weight_error > 2e-5:
                    raise ValueError("router weight mismatch")
            elif not np.array_equal(actual, expected):
                raise ValueError(f"native value mismatch: {name}")

    copies = []
    for i, desc in enumerate(decision["sram_copies"]):
        src = tensors[desc["source"]]
        destinations = {tensors[name]["address"] for name in desc["destinations"]}
        rows = defaultdict(list)
        for event in transfers[i]:
            rows[event["kind"]].append(event)
        (read_row,), (send,), (retire,) = (
            rows["copy_read"],
            rows["copy_send"],
            rows["copy_retire"],
        )
        arrived = {r["address"]: r for r in rows["copy_arrive"]}
        visible = {r["address"]: r for r in rows["copy_visible"]}
        produce = ends[ids[desc["source"]]] if desc["source"] in ids else 0
        consumers = [starts[ids[name]] for name in desc["before"]]
        if (
            arrived.keys() != visible.keys()
            or visible.keys() != destinations
            or len(rows["copy_arrive"]) != len(destinations)
            or len(rows["copy_visible"]) != len(destinations)
            or not produce
            <= read_row["tick"]
            <= read_row["commit_tick"]
            <= send["tick"]
            or send["commit_tick"] <= send["tick"]
            or max(r["tick"] for r in visible.values()) > min(consumers)
            or src["address"] != send["address"]
            or send["bytes"] != src["bytes"]
        ):
            raise ValueError("native consumers used an incomplete or wrong copy")
        for address, delivery in arrived.items():
            if (
                not send["commit_tick"] <= delivery["tick"] <= retire["tick"]
                or not delivery["tick"]
                < delivery["commit_tick"]
                == visible[address]["tick"]
                or delivery["router"] != routes[address]
                or delivery["bytes"] != send["bytes"]
            ):
                raise ValueError("native copy delivery disagrees with SRAM visibility")
        copies.append(
            {
                "source": routes[src["address"]],
                "targets": sorted(routes[addr] for addr in destinations),
                "bytes": send["bytes"],
                "traffic_class": desc["traffic_class"],
                "issue": send["commit_tick"],
                "source_read": read_row["tick"],
                "arrive": max(r["tick"] for r in arrived.values()),
                "visible": max(r["tick"] for r in visible.values()),
                "wire_bytes": wire[i],
            }
        )
    if len(transfers) != len(copies) or sum(wire.values()) != summary["wire_bytes"]:
        raise ValueError("network traffic escaped the declared copy schedule")
    last_panel = max(
        ends[i]
        for name, i in ids.items()
        if "_projection_tp" in name and name.endswith("_logits")
    )
    milestones = {
        "panel": last_panel,
        "join_start": starts[ids["request0_logits_join0"]],
        "join": ends[ids["request0_router_logits"]],
        "score": ends[ids["request0_router_biased"]],
        "rank": ends[ids["request0_routing_weights"]],
    }
    if milestones["join_start"] < last_panel:
        raise ValueError("owner assembled an unfinished local or remote panel")
    return {
        "copies": copies,
        "milestones": milestones,
        "weight_max_error": weight_error,
        "owner_data_bytes": owner_data,
        "native": summary,
        "scheduler": read(case / "execution.scheduler.json"),
        "native_artifact_manifest_sha256": sha(bundle / "hashes.json"),
    }


def window(plan, layer, latency):
    chosen = {
        row["id"]: row
        for row in plan["operations"]
        if row["request"] == row["step"] == 0
        and row["layer"] == layer
        and row["name"].startswith("router.")
    }
    return dict(
        plan,
        hardware=dict(plan["hardware"], sram_first_ticks=latency),
        operations=[
            retime_owner_access(
                dict(op, deps=[dep for dep in op["deps"] if dep in chosen]), latency
            )
            for op in chosen.values()
        ],
    )


def network_replay(plan, copies):
    """Use recorded injection boundaries to test the fabric independently."""
    period = 33 * plan["hardware"]["topology"]["calendar_slots"]
    origin = min(c["issue"] for c in copies) // period * period
    ops = [
        {
            "id": i,
            "name": (
                "router.input_multicast"
                if c["traffic_class"]
                else "router.logits_return"
            ),
            "kind": "noc",
            "request": 0,
            "step": 0,
            "layer": 0,
            "src": c["source"],
            "destinations": c["targets"],
            "bytes": c["bytes"],
            "priority": "collective" if c["traffic_class"] else "pgas",
            "release_tick": c["issue"] - origin,
        }
        for i, c in enumerate(copies)
    ]
    summary, events = simulate(dict(plan, operations=ops))
    if not summary["drained"] or summary["traffic"]["network_edge_wire_bytes"] != sum(
        c["wire_bytes"] for c in copies
    ):
        raise ValueError("fixed-issue fabric replay lost native bytes")
    predicted = {e["id"]: max(e["destination_ticks"].values()) + origin for e in events}
    result = {}
    for label, matches in (("multicast", [0]), ("returns", range(1, len(copies)))):
        start = min(copies[i]["issue"] for i in matches)
        actual = max(copies[i]["arrive"] for i in matches) - start
        estimate = max(predicted[i] for i in matches) - start
        result[label] = {
            "native_ticks": actual,
            "candidate_ticks": estimate,
            "signed_error": estimate / actual - 1,
        }
    return result


def run_case(case, plan, reference_plan, layer, latency, quiet=None):
    native = native_window(case)
    selected = window(plan, layer, latency)
    report = {}
    for title, graph in (
        ("production", selected),
        ("matched_native_policy", window(reference_plan, layer, latency)),
    ):
        summary, events = simulate(graph)
        trace = defaultdict(list)
        for event in events:
            trace[event["name"]].append(event)
        network = trace["router.input_multicast"] + trace["router.logits_return"]
        ops = {op["id"]: op for op in graph["operations"]}
        observed = [
            (
                ops[e["id"]]["src"],
                tuple(
                    sorted(ops[e["id"]].get("destinations", [ops[e["id"]].get("dst")]))
                ),
                ops[e["id"]]["bytes"],
                int(ops[e["id"]].get("priority") == "collective"),
            )
            for e in network
        ]
        expected = [
            (
                trail["source"],
                tuple(trail["targets"]),
                trail["bytes"],
                trail["traffic_class"],
            )
            for trail in native["copies"]
        ]
        if not summary["drained"] or sorted(observed) != sorted(expected):
            raise ValueError("native route differs from the sealed runtime placement")
        if summary["traffic"]["network_edge_wire_bytes"] != sum(
            c["wire_bytes"] for c in native["copies"]
        ):
            raise ValueError("matched router changed physical network traffic")
        moments = {
            "panel": trace["router.panel_write"][0]["end_tick"],
            "join": trace["router.logits"][0]["end_tick"],
            "score": trace["router.sqrt_softplus_bias"][0]["end_tick"],
            "rank": trace["router.top6_normalize"][0]["end_tick"],
        }
        origin = native["copies"][0]["source_read"]
        reference = {k: v - origin for k, v in native["milestones"].items()}
        phases = {
            "projection": (moments["panel"], reference["panel"]),
            "return_and_join": (
                moments["join"] - moments["panel"],
                reference["join"] - reference["panel"],
            ),
            "score": (
                moments["score"] - moments["join"],
                reference["score"] - reference["join"],
            ),
            "top6": (
                moments["rank"] - moments["score"],
                reference["rank"] - reference["score"],
            ),
            "router": (moments["rank"], reference["rank"]),
        }
        warm = []
        for _ in range(21):
            start = perf_counter()
            simulate(graph, trace_level="none")
            warm.append(perf_counter() - start)
        report[title] = {
            "sim_seconds_median": median(warm[1:]),
            "timings": {
                name: {
                    "candidate_ticks": a,
                    "native_ticks": b,
                    "signed_error": a / b - 1,
                }
                for name, (a, b) in phases.items()
            },
            "traffic": summary["traffic"],
        }
    if quiet:
        control = read(quiet / "execution.summary.json")
        if control != native["native"]:
            raise ValueError("disabling native tracing changed the reference")
        seconds = read(quiet / "execution.scheduler.json")["host_simulation_seconds"]
        report["quiet_same_elf_host_seconds"] = seconds
        report["quiet_native_over_matched_fast"] = (
            seconds / report["matched_native_policy"]["sim_seconds_median"]
        )
    return {
        "native": native,
        "layered_window": report,
        "fixed_injection_network": network_replay(selected, native["copies"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bundle", "reference-bundle"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--quiet-layer0", type=Path)
    args = parser.parse_args()
    source = load(args.bundle)
    reference = load(args.reference_bundle)
    if (
        source.get("router_memory_policy", SINGLE_WRITE) != SINGLE_WRITE
        or reference["router_memory_policy"] != SSM_REFERENCE
        or source["decision_sha256"] != reference["decision_sha256"]
        or source["hardware"]["topology"] != reference["hardware"]["topology"]
        or source["parameter_shapes"] != reference["parameter_shapes"]
    ):
        raise ValueError("router policies must be sealed against the same workload")
    scores = {}
    for label, layer, latency in (("0", 0, 660), ("4", 4, 660), ("4-20", 4, 1320)):
        result = run_case(
            args.root / f"layer{label}",
            source,
            reference,
            layer,
            latency,
            args.quiet_layer0 if layer == 0 else None,
        )
        scores[label] = result
    write(args.root / "score.json", scores)
    for layer, row in scores.items():
        matched = row["layered_window"]["matched_native_policy"]["timings"]
        if any(abs(v["signed_error"]) >= 0.1 for v in matched.values()):
            raise ValueError(f"layer {layer} native-policy timing exceeded 10 percent")
