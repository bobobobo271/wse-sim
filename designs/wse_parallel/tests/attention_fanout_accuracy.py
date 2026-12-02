"""Compare sealed 64-head KV fanout and an eight-head SSM holdout."""

import argparse
from itertools import combinations
from pathlib import Path

from attention_sram_accuracy import multicast_score
from engram_network_accuracy import network_resources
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

MULTICAST = "attention.kv_tile_multicast"


def replay(name, rows, plan, native_binary, directory, origin=None, *, reference=None):
    if origin is None:
        period = plan["hardware"]["topology"]["calendar_slots"] * 33
        origin = min(t["ready_tick"] for _, t in rows) // period * period
    flows, operations = [], []
    for i, (op, event) in enumerate(rows):
        destinations = op.get("destinations", [op.get("dst")])
        remote = [d for d in destinations if d != op["src"]]
        release = (event["ready_tick"] - origin + 32) // 33
        cls = int(op.get("priority", "pgas") == "collective")
        flows.append((op["src"], remote, op["bytes"], release, cls))
        operations.append(
            dict(op, id=i, deps=[], destinations=remote, release_tick=release * 33)
        )
    depth = plan["hardware"]["topology"]["credits_per_directed_link"]
    if reference is None:
        ref, routes, visible, retired, stdin, stdout = native(
            native_binary, depth, False, flows, link_windows=True
        )
    else:
        ref_path = directory / reference
        stdin = native_input(depth, False, flows)
        if stdin != ref_path.with_suffix(".stdin").read_text():
            raise ValueError("stored native result uses different input")
        stdout = ref_path.with_suffix(".stdout").read_text()
        ref, routes, visible, retired = native_output(stdout, link_windows=True)
    (directory / f"{name}.stdin").write_text(stdin)
    (directory / f"{name}.stdout").write_text(stdout)
    summary, trace = simulate(dict(plan, operations=operations))
    traffic = summary["traffic"]
    if (
        not summary["drained"]
        or len(trace) != len(flows)
        or traffic["network_payload_bytes"] != ref["injected"]
        or traffic["received_payload_bytes"] != ref["received"]
        or traffic["network_edge_wire_bytes"] != ref["wire"]
    ):
        raise ValueError("native or fast multicast lost traffic")
    results = []
    for timed in trace:
        i = timed["id"]
        src, peers, _, release, _ = flows[i]
        op, original = rows[i]
        release_ticks = release * 33
        if routes[i] != {edge for d in peers for edge in route(src, d)} or set(
            peers
        ) != set(visible[i]):
            raise ValueError("native route or destination set differs")
        candidate = {d: timed["destination_ticks"][str(d)] for d in peers}
        actual = visible[i]
        comparisons = {
            d: compare(candidate[d] - release_ticks, actual[d] - release_ticks)
            for d in peers
        }
        reversals, ties = 0, 0
        for a, b in combinations(peers, 2):
            if actual[a] != actual[b]:
                reversals += (actual[a] - actual[b]) * (candidate[a] - candidate[b]) < 0
                ties += candidate[a] == candidate[b]
        errors = [abs(v["signed_relative_error"]) for v in comparisons.values()]
        results.append(
            {
                "operation": op["id"],
                "name": op["name"],
                "release_noc_cycle": release,
                "fast_start_tick": timed["start_tick"],
                "fast_source_wait_ticks": timed.get("source_queue_wait_ticks", 0),
                "source": src,
                "payload_B": op["bytes"],
                "edge_wire_B": timed["edge_wire_bytes"],
                "remote_receivers": len(peers),
                "destination_errors": comparisons,
                "endpoints_under_10_percent": sum(v < 0.10 for v in errors),
                "max_destination_absolute_relative_error": max(errors),
                "receiver_order_reversals": reversals,
                "receiver_order_ties_where_native_distinct": ties,
                "last_arrival": compare(
                    max(candidate.values()) - release_ticks,
                    max(actual.values()) - release_ticks,
                ),
                "source_retirement": compare(
                    timed["src_retire_tick"] - release_ticks, retired[i] - release_ticks
                ),
                "production_last_arrival": (
                    compare(
                        max(original["destination_ticks"][str(d)] for d in peers)
                        - original["ready_tick"],
                        max(actual.values()) - release_ticks,
                    )
                    if "destination_ticks" in original
                    else None
                ),
            }
        )
    return {"origin_tick": origin, "native": ref, "flows": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("bundle", "trace", "native", "heads", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    p.add_argument("--heads-quiet", type=Path)
    p.add_argument("--competing-op", type=int, nargs="+", required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = load(args.bundle)
    ops = {
        row["id"]: row
        for row in plan["operations"]
        if row["kind"] in ("noc", "network", "su")
    }
    events = {row["id"]: row for row in read(args.trace)["events"] if row["id"] in ops}
    templates = {}
    for k, op in ops.items():
        if op["name"] == MULTICAST and op["card"] == 0:
            templates.setdefault(op["bytes"], (op, events[k]))
    if set(templates) != {1024, 2048, 65536} or any(
        len(set(op["destinations"]) - {op["src"]}) != 63 for op, _ in templates.values()
    ):
        raise ValueError("expected full 64-head production BF16 multicast geometry")

    cases = {}

    def run(name, rows, origin=None):
        ordered = sorted(rows, key=lambda v: v[0]["id"])
        cases[name] = replay(name, ordered, plan, args.native, args.output, origin)

    for size, rows in sorted(templates.items()):
        run(f"isolated_{size}", [rows])
    for k in args.competing_op:
        event = events[k]
        selected = ops[k]
        if selected["name"] != MULTICAST:
            raise ValueError("expected a multicast victim")
        vulnerable = network_resources(selected)
        cohort = [
            (ops[j], e)
            for j, e in events.items()
            if j != k
            and event["ready_tick"] < e["end_tick"]
            and e["ready_tick"] < event["end_tick"]
            and vulnerable & network_resources(ops[j])
        ]
        if not cohort:
            raise ValueError("no traffic overlapped the selected multicast")
        run(f"production_overlap_{k}", [(selected, event), *cohort])

    large, _ = templates[65536]
    stress = dict(large, id=-1, card=0, src=40, destinations=[0, 1, 8, 20, 33, 54])
    run(
        "same_class_fork_stress",
        [(large, {"ready_tick": 0}), (stress, {"ready_tick": 16 * 33})],
        origin=0,
    )

    save(
        args.output / "score.json",
        {
            "bundle_sha256": sha(args.bundle / "index.sha256.json"),
            "production_trace_sha256": sha(args.trace),
            "native_wse_binary_sha256": sha(args.native),
            "production_batch": plan["batch_size"],
            "initial_context": plan["context_len"],
            "production_steps": plan["decode_steps"],
            "heads_ssm_holdout": multicast_score(args.heads, args.heads_quiet),
            "network_only": cases,
        },
    )
    for name, case in cases.items():
        if name.startswith("isolated") and any(
            r["max_destination_absolute_relative_error"] >= 0.10
            or r["receiver_order_reversals"]
            for r in case["flows"]
        ):
            raise ValueError(f"isolated attention fanout regression in {name}")


if __name__ == "__main__":
    main()
