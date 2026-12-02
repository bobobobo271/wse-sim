"""Compare sealed router multicast and return waves against native WSE."""

import argparse
from pathlib import Path

from engram_network_accuracy import endpoints, network_resources, overlapping
from fast_accuracy import native, route, save, sha
from fast_runtime.driver import load
from fast_runtime.engine import simulate
from fast_runtime.tp import ROUTER_MODEL

LAYERS = (0, 4, 16)
PHASES = {"router.input_multicast", "router.logits_return"}


def compare_window(plan, events, peers, ops, binary, path):
    path.mkdir(parents=True, exist_ok=True)
    hardware = plan["hardware"]
    topology = hardware["topology"]
    period = 33 * topology["calendar_slots"]
    rows = sorted((*events, *peers), key=lambda row: row["id"])
    origin = min(row["ready_tick"] for row in rows) // period * period
    inputs, jobs = [], []
    for row in rows:
        op = ops[row["id"]]
        cycle = (row["ready_tick"] - origin + 32) // 33
        inputs.append(
            (
                op["src"],
                endpoints(op),
                op["bytes"],
                cycle,
                int(op.get("priority") == "collective"),
            )
        )
        jobs.append(dict(op, deps=[], release_tick=cycle * 33))
    ref, routes, arriving, retired, stdin, stdout = native(
        binary,
        topology["credits_per_directed_link"],
        bool(topology.get("open_calendar")),
        inputs,
        link_windows=True,
        runtime_release=True,
    )
    (path / "native.stdin").write_text(stdin)
    (path / "native.stdout").write_text(stdout)
    candidate, trace = simulate(dict(plan, operations=jobs))
    if not candidate["drained"] or tuple(
        candidate["traffic"][name]
        for name in (
            "network_payload_bytes",
            "received_payload_bytes",
            "network_edge_wire_bytes",
        )
    ) != (ref["injected"], ref["received"], ref["wire"]):
        raise ValueError("router window lost traffic or failed to drain")
    lookup = {row["id"]: row for row in trace}
    chosen = {e["id"] for e in events}
    scores = []
    for i, ((source, targets, _, cycle, _), job) in enumerate(
        zip(inputs, jobs, strict=True)
    ):
        observed = lookup[job["id"]]
        if routes[i] != {edge for target in targets for edge in route(source, target)}:
            raise ValueError("native route differs from the production window")
        if job["id"] not in chosen:
            continue
        for target in targets:
            earliest = cycle * 33
            actual = arriving[i][target]
            predicted = observed["destination_ticks"][str(target)]
            if (
                not earliest <= actual <= retired[i]
                or not earliest <= predicted <= observed["src_retire_tick"]
            ):
                raise ValueError("visibility does not follow release and precede drain")
            scores.append(
                {
                    "operation": job["id"],
                    "phase": job["name"],
                    "source": source,
                    "target": target,
                    "release_tick": earliest,
                    "native_arrival": actual,
                    "predicted_arrival": predicted,
                    "native_retire": retired[i],
                    "predicted_retire": observed["src_retire_tick"],
                    "signed_error": (predicted - earliest) / (actual - earliest) - 1,
                }
            )
    phases = {}
    for name in sorted(PHASES):
        stage = [row for row in scores if row["phase"] == name]
        base = min(row["release_tick"] for row in stage)
        actual = max(row["native_arrival"] for row in stage) - base
        predicted = max(row["predicted_arrival"] for row in stage) - base
        phases[name] = {
            "native_ticks": actual,
            "predicted_ticks": predicted,
            "signed_error": predicted / actual - 1,
            "max_destination_abs_error": max(abs(row["signed_error"]) for row in stage),
        }
    return {
        "phases": phases,
        "destinations": scores,
        "competing_flows": len(peers),
        "traffic": ref,
    }


def run(bundle, binary, output):
    plan = load(bundle)
    if plan.get("resident_router_model") != ROUTER_MODEL or plan["batch_size"] != 8:
        raise ValueError("an eight-card sealed resident-router plan is required")
    _, trace = simulate(plan)
    ops = {row["id"]: row for row in plan["operations"]}
    network = [row for row in trace if row["kind"] == "noc" and "src" in ops[row["id"]]]
    resources = {row["id"]: network_resources(ops[row["id"]]) for row in network}
    tests = {}
    for layer in LAYERS:
        selected = [
            row
            for row in network
            if (op := ops[row["id"]])["name"] in PHASES
            and op["layer"] == layer
            and op["step"] == 0
            and op["request"] == 0
        ]
        peers = overlapping(selected, network, resources)
        tests[layer] = {
            "isolated": compare_window(
                plan, selected, [], ops, binary, output / f"layer-{layer}-isolated"
            )
        }
        if peers:
            tests[layer]["competing"] = compare_window(
                plan, selected, peers, ops, binary, output / f"layer-{layer}-competing"
            )
    save(
        output / "score.json",
        {
            "scope": "Same rounded producer release ticks, routes, Calendar, and physical bytes. Includes only selected blocking NoC competitors.",
            "bundle_manifest_sha256": sha(bundle / "index.sha256.json"),
            "native_binary_sha256": sha(binary),
            "owner0_layers": tests,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "native", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.bundle, args.native, args.output)
