"""Validate packed SWA placement, versions and traffic on a real decode plan."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from fast_runtime import window_validation
from fast_runtime.driver import load, sha, write


def run(args):
    plan = load(args.current / "bundle")
    prior = load(args.baseline / "bundle")
    memory = json.loads((args.current / "bundle/memory_report.json").read_text())
    placements = {
        v["tensor_id"]: v
        for v in json.loads((args.current / "bundle/tensor_placement.json").read_text())
    }
    window_validation.memory(memory, plan["batch_size"], placements)
    ops = {v["id"]: v for v in plan["operations"]}
    streams = defaultdict(lambda: defaultdict(list))
    for node in ops.values():
        streams[node["request"], node["step"], node["layer"]][node["name"]].append(node)
    count = 0
    for request in range(plan["batch_size"]):
        for layer in range(40):
            previous = None
            for step in range(plan["decode_steps"]):
                previous = window_validation.check(
                    streams[request, step, layer],
                    ops,
                    request,
                    layer,
                    plan["context_len"] + step,
                    step,
                    placements[f"layers.{layer}.attn.kv_norm.weight"],
                    plan["hardware"]["rope_constants"],
                    previous,
                )
                count += 1
    rejected = []
    rows = streams[0, 1, 1]
    previous = streams[0, 0, 1]["swa.read"][0]["id"]
    for name, field, value in (
        ("swa.append", "version", 128),
        ("swa.append", "state_scale_offset_bytes", 0),
        (
            "swa.append.reserve",
            "deps",
            [rows["attention.kv_norm_rope_quant.ring_delivery"][0]["id"]],
        ),
        ("attention.swa_unpack.ready", "deps", [rows["attention.swa_unpack"][0]["id"]]),
    ):
        node = rows[name][0]
        old, node[field] = node[field], value
        try:
            window_validation.check(
                rows,
                ops,
                0,
                1,
                128,
                1,
                placements["layers.1.attn.kv_norm.weight"],
                plan["hardware"]["rope_constants"],
                previous,
            )
        except ValueError as error:
            rejected.append(str(error))
        else:
            raise AssertionError("invalid SWA state or dependency accepted")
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
        raise ValueError("decode decisions changed in the controlled experiment")
    if (
        current["traffic"]["hbm_service_bytes"]
        != baseline["traffic"]["hbm_service_bytes"]
    ):
        raise ValueError("SWA local storage changed HBM traffic")

    def payload(operations):
        return sum(v["bytes"] for v in operations if v["kind"] in ("noc", "su"))

    delta = payload(plan["operations"]) - payload(prior["operations"])
    # Every layer gathers 1018 projection bytes; 39/40 layers move a packed
    # row and a full ring. Core zero keeps layer zero's ring locally.
    expected = (
        plan["batch_size"] * plan["decode_steps"] * (40 * 1018 + 39 * (528 + 67584))
    )
    if (
        delta != expected
        or delta
        != current["traffic"]["network_payload_bytes"]
        - baseline["traffic"]["network_payload_bytes"]
    ):
        raise ValueError("SWA injected bytes differ from geometry or events")
    if not current["drained"] or not memory["all_static_budgets_fit"]:
        raise ValueError("SWA reservations fail to drain or exceed capacity")
    write(
        args.output,
        {
            "passed": True,
            "layer_instances": count,
            "mutations_rejected": rejected,
            "network_payload_delta": delta,
            "baseline_model_ticks": baseline["model_ticks"],
            "current_model_ticks": current["model_ticks"],
            "decision_sha256": sha(args.current / "bundle/decisions.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("current", "baseline", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(parser.parse_args())
