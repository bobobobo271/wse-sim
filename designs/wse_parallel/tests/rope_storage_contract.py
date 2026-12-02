"""Check all production RoPE redistribution, versions, capacity and conservation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from fast_runtime import rope
from fast_runtime.driver import load, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current", "baseline", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    plan, prior = (load(path / "bundle") for path in (args.current, args.baseline))
    current, baseline = (
        json.loads((path / "summary.json").read_text())
        for path in (args.current, args.baseline)
    )
    graph = {op["id"]: op for op in plan["operations"]}
    streams = defaultdict(lambda: defaultdict(list))
    for node in graph.values():
        streams[node["request"], node["step"], node["layer"]][node["name"]].append(node)
    checked = 0
    constants = plan["hardware"]["rope_constants"]
    for (request, step, layer), rows in streams.items():
        if 0 <= layer < 40:
            rope.check(rows, graph, request % 8, step, layer >= 2, constants)
            checked += 1
    if checked != plan["batch_size"] * plan["decode_steps"] * 40:
        raise ValueError("missing a layer RoPE path")
    rows = streams[0, 0, 0]
    rejected = []

    def reject(name, field, value):
        node = rows[name][0]
        old = node[field]
        node[field] = value
        try:
            rope.check(rows, graph, 0, 0, False, constants)
        except ValueError as error:
            rejected.append(str(error))
        else:
            raise AssertionError("RoPE storage mutation accepted")
        finally:
            node[field] = old

    reject(
        "attention.rope.frequency_read", "constant_offset", constants["offset"] + 512
    )
    reject("attention.rope.head_delivery", "dst", 39)
    reject("attention.inverse_rope_quant.group_multicast", "destinations", [1])
    reject(
        "attention.inverse_rope_quant.output_release",
        "deps",
        [rows["attention.inverse_rope_quant"][0]["id"]],
    )
    reject("attention.inverse_rope_quant.group_read", "bytes", 0)

    def tokens(summary):
        return [(v["request"], v["step"], v["token"]) for v in summary["output_tokens"]]

    if sha(args.current / "bundle/decisions.json") != sha(
        args.baseline / "bundle/decisions.json"
    ) or tokens(current) != tokens(baseline):
        raise ValueError("fixed decode decision or token control changed")
    if (
        current["traffic"]["hbm_service_bytes"]
        != baseline["traffic"]["hbm_service_bytes"]
    ):
        raise ValueError("local RoPE altered HBM payload")

    def payload(ops):
        rows = [v for v in ops if v["kind"] in ("noc", "su")]
        return (
            sum(v["bytes"] for v in rows),
            sum(v["bytes"] * len(v.get("destinations", [v.get("dst")])) for v in rows),
        )

    before, after = payload(prior["operations"]), payload(plan["operations"])
    for i, key in enumerate(("network_payload_bytes", "received_payload_bytes")):
        if after[i] - before[i] != current["traffic"][key] - baseline["traffic"][key]:
            raise ValueError("RoPE traffic differs from completed system events")
    expected_query = sum(
        2 * (hi - lo) for c, h, lo, hi in rope.query_segments() if c != h
    )
    # 64 heads send one copy per remote wo_a lane; local lanes still store their input.
    inverse_deliveries = sum(
        17 - int(h // 8 * 17 <= h < (h // 8 + 1) * 17) for h in range(64)
    )
    if after[0] - before[0] != checked * (expected_query + 64 * 1024) or after[
        1
    ] - before[1] != checked * (expected_query + inverse_deliveries * 1024):
        raise ValueError(
            "RoPE transfer volume disagrees with independent head/group geometry"
        )
    memory = json.loads((args.current / "bundle/memory_report.json").read_text())
    if not memory["all_static_budgets_fit"] or not current["drained"]:
        raise ValueError("RoPE exceeds capacity or leaks a live reservation")
    write(
        args.output,
        {
            "passed": True,
            "layer_instances": checked,
            "modeled_head_invocations": checked * 2 * 64,
            "mutations_rejected": rejected,
            "network_payload_delta": after[0] - before[0],
            "received_payload_delta": after[1] - before[1],
            "constant_bytes_per_core": constants["bytes_per_core"],
            "decision_sha256": sha(args.current / "bundle/decisions.json"),
            "baseline_model_ticks": baseline["model_ticks"],
            "current_model_ticks": current["model_ticks"],
        },
    )


if __name__ == "__main__":
    main()
