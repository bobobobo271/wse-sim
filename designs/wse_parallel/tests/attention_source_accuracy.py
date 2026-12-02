"""Find and replay collective contention in a sealed multi-request decode."""

import argparse
from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path

from attention_fanout_accuracy import MULTICAST, replay
from engram_network_accuracy import network_resources
from fast_accuracy import read, save, sha
from fast_runtime.driver import load
from fast_runtime.fabric import COLLECTIVE_SOURCE_MODEL


def windows(ops, events):
    pairs = defaultdict(list)
    active, ends, ports = {}, [], {}
    for event in sorted(events, key=lambda t: (t["start_tick"], t["id"])):
        key, start = event["id"], event["start_tick"]
        while ends and ends[0][0] <= start:
            active.pop(heappop(ends)[1])
        for other, prior in active.items():
            if MULTICAST not in (prior["name"], event["name"]):
                continue
            for i in (key, other):
                if i not in ports:
                    ports[i] = network_resources(ops[i])
            if not ports[key] & ports[other]:
                continue
            same = ops[key]["src"] == ops[other]["src"]
            kind = "same_source" if same else "different_sources"
            overlap = min(prior["end_tick"], event["end_tick"]) - start
            pairs[kind].append((overlap, prior, event))
        active[key] = event
        heappush(ends, (event["end_tick"], key))
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("bundle", "trace", "native", "output"):
        p.add_argument(f"--{option}", required=True, type=Path)
    p.add_argument("--max-per-kind", type=int, default=1)
    args = p.parse_args()
    if args.max_per_kind < 1:
        p.error("--max-per-kind must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    plan = load(args.bundle)
    ops = {
        op["id"]: op
        for op in plan["operations"]
        if op["kind"] in ("noc", "network", "su") and op.get("priority") == "collective"
    }
    events = [e for e in read(args.trace)["events"] if e["id"] in ops]
    if len(events) != len(ops):
        raise ValueError("collective scan requires the full captured trace")
    pairs = windows(ops, events)
    report = {
        "source_bundle_sha256": sha(args.bundle / "index.sha256.json"),
        "source_trace_sha256": sha(args.trace),
        "native_wse_sha256": sha(args.native),
        "collectives": len(ops),
        "overlapping_pairs": {kind: len(group) for kind, group in pairs.items()},
        "batch": plan["batch_size"],
        "initial_context": plan["context_len"],
        "decode_steps": plan["decode_steps"],
        "replays": {},
    }
    fifo_gate = []
    for name, group in pairs.items():
        selected = sorted(group, key=lambda row: -row[0])[: args.max_per_kind]
        for overlap, a, b in selected:
            tag = f"{name}-{a['id']}-{b['id']}"
            pair = [(ops[e["id"]], e) for e in (a, b)]
            cases = {
                label: replay(
                    f"{tag}-{label}",
                    pair,
                    dict(plan, collective_source_queue_model=model),
                    args.native,
                    args.output,
                    reference=f"{tag}-legacy" if label == "queued" else None,
                )
                for label, model in (
                    ("legacy", None),
                    ("queued", COLLECTIVE_SOURCE_MODEL),
                )
            }
            report["replays"][tag] = {
                "kind": name,
                "original_overlap_ticks": overlap,
                "flows_in_release_order": [a["id"], b["id"]],
                **cases,
            }
            if name != "same_source":
                continue
            served = cases["queued"]["flows"]
            fifo_gate.append(
                sum(f["fast_source_wait_ticks"] > 0 for f in served) == 1
                and all(
                    abs(f["source_retirement"]["signed_relative_error"]) < 0.1
                    for f in served
                )
            )
    save(args.output / "score.json", report)
    if not all(fifo_gate):
        raise ValueError("the reproduced same-source collective failed the FIFO gate")


if __name__ == "__main__":
    main()
