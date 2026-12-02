"""Check all selected-KV owner deliveries, finite buffers and layer activation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from fast_runtime import kv_unpack
from fast_runtime.driver import load, sha, write


def run(args):
    plan, prior = (load(p / "bundle") for p in (args.current, args.baseline))
    ops = {v["id"]: v for v in plan["operations"]}
    streams = defaultdict(lambda: defaultdict(list))
    for v in ops.values():
        streams[v["request"], v["step"], v["layer"]][v["name"]].append(v)
    instances, expected, retained = 0, 0, 0
    for (request, _step, layer), group in streams.items():
        if not group["kv.unpack"]:
            continue
        (node,) = group["kv.unpack"]
        rows = node["shape"][0]
        kv_unpack.check(group, ops, list(range(rows)), request % 8)
        port = (request + layer) % 8
        expected += rows * 288 * int(port // 2 != 0)
        retained += rows * 1024
        instances += 1
    if instances != 38 * plan["batch_size"] * plan["decode_steps"]:
        raise ValueError("selected KV decode missed a production occurrence")
    group = streams[0, 0, 2]
    gather, decoded = group["kv.selected"][0], group["kv.unpack"][0]
    rejected = []
    for node, field, value in (
        (
            gather,
            "deps",
            [i for i in gather["deps"] if ops[i]["name"] != "attention.q_norm.ready"],
        ),
        (group["kv.unpack.scratch_release"][0], "deps", [decoded["id"]]),
        (group["kv.unpack.ready"][0], "deps", [group["kv.unpack.sram_write"][0]["id"]]),
        (group["kv.unpack.owner_delivery"][0], "dst", 40),
    ):
        old, node[field] = node[field], value
        try:
            kv_unpack.check(group, ops, list(range(decoded["shape"][0])), 0)
        except ValueError as error:
            rejected.append(str(error))
        else:
            raise AssertionError("selected KV dependency or storage mutation accepted")
        finally:
            node[field] = old
    current, baseline = (
        json.loads((p / "summary.json").read_text())
        for p in (args.current, args.baseline)
    )

    def tokens(summary):
        return [(v["request"], v["step"], v["token"]) for v in summary["output_tokens"]]

    if sha(args.current / "bundle/decisions.json") != sha(
        args.baseline / "bundle/decisions.json"
    ) or tokens(current) != tokens(baseline):
        raise ValueError("selected KV timing changed controlled functional decisions")
    if (
        current["traffic"]["hbm_service_bytes"]
        != baseline["traffic"]["hbm_service_bytes"]
    ):
        raise ValueError("selected KV decode changed HBM service bytes")

    def payload(plan):
        return sum(v["bytes"] for v in plan["operations"] if v["kind"] in ("noc", "su"))

    delta = payload(plan) - payload(prior)
    if (
        delta != expected
        or delta
        != current["traffic"]["network_payload_bytes"]
        - baseline["traffic"]["network_payload_bytes"]
    ):
        raise ValueError(
            "selected KV owner delivery bytes differ from native system events"
        )
    if not current["drained"]:
        raise ValueError("selected KV buffers fail to drain")
    write(
        args.output,
        {
            "passed": True,
            "layer_instances": instances,
            "decoded_output_bytes_over_all_invocations": retained,
            "network_payload_delta": delta,
            "mutations_rejected": rejected,
            "decision_sha256": sha(args.current / "bundle/decisions.json"),
            "baseline_model_ticks": baseline["model_ticks"],
            "current_model_ticks": current["model_ticks"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("current", "baseline", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    run(p.parse_args())
