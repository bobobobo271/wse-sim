"""Verify production packed storage, publication, and unchanged decode decisions."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

from fast_runtime import activation_pack
from fast_runtime.driver import load, sha, write


def check(args):
    plan = load(args.current / "bundle")
    prior = load(args.baseline / "bundle")
    graph = {op["id"]: op for op in plan["operations"]}
    streams = defaultdict(lambda: defaultdict(list))
    for op in graph.values():
        streams[op["request"], op["step"], op["layer"]][op["name"]].append(op)
    n = 0
    for (request, step, layer), rows in streams.items():
        if not 0 <= layer < 40:
            continue
        ratio = plan["parameter_shapes"]["compress_ratios"][layer]
        indexed = (
            layer in plan["parameter_shapes"]["index_source_layers"]
            and (plan["context_len"] + step + 1) // max(1, ratio) > 0
        )
        activation_pack.check(rows, graph, request % 8, indexed)
        n += sum(
            op["kind"] == "activation_pack" for values in rows.values() for op in values
        )
    rows = streams[0, 0, 0]
    name = "attention.q_a.activation_quant"
    failures = []

    def reject(suffix, field, value):
        (op,) = rows[name + suffix]
        old = op[field]
        op[field] = value
        try:
            activation_pack.check(rows, graph, 0, False)
        except ValueError as exc:
            failures.append(str(exc))
        else:
            raise AssertionError("packed storage mutation accepted")
        finally:
            op[field] = old

    reject(".multicast", "deps", [rows[name][0]["id"]])
    wrong = deepcopy(rows[name + ".sram_write"][0]["packed_outputs"])
    wrong[1]["bytes"] -= 1
    reject(".sram_write", "packed_outputs", wrong)
    reject(".output_release", "deps", [rows[name + ".sram_write"][0]["id"]])
    reject(".replica_read", "bytes", rows[name + ".replica_read"][0]["bytes"] - 160)
    current = json.loads((args.current / "summary.json").read_text())
    baseline = json.loads((args.baseline / "summary.json").read_text())
    if sha(args.current / "bundle/decisions.json") != sha(
        args.baseline / "bundle/decisions.json"
    ):
        raise ValueError("decision stream changed")

    def token(summary):
        return [
            (row["request"], row["step"], row["token"])
            for row in summary["output_tokens"]
        ]

    if token(current) != token(baseline):
        raise ValueError("output tokens changed")
    hbm = "hbm_service_bytes"
    if current["traffic"][hbm] != baseline["traffic"][hbm]:
        raise ValueError("activation packing changed HBM traffic")

    # Independent injection/receive totals from declared multicast endpoint lists.
    def payload(operations):
        result = [0, 0]
        for op in operations:
            if op["kind"] not in ("noc", "su"):
                continue
            # Native transfer kinds expose the same payload at injection and once per destination.
            size = op["bytes"]
            result[0] += size
            result[1] += size * len(op.get("destinations", [op.get("dst")]))
        return result

    before, after = payload(prior["operations"]), payload(plan["operations"])
    for i, key in enumerate(("network_payload_bytes", "received_payload_bytes")):
        if after[i] - before[i] != current["traffic"][key] - baseline["traffic"][key]:
            raise ValueError("declared network payload disagrees with events")
    expected = sum(
        op["shape"][1] * (1 + 1 / 32) * 136
        for op in graph.values()
        if op["kind"] == "activation_pack"
    )
    reads = sum(
        op["bytes"]
        for op in graph.values()
        if op["name"].endswith(".activation_quant.replica_read")
    )
    if reads != expected:
        raise ValueError("replicas did not consume each payload and scale")
    write(
        args.output,
        {
            "passed": True,
            "quantizer_instances": n,
            "mutations_rejected": failures,
            "network_payload_delta": after[0] - before[0],
            "received_payload_delta": after[1] - before[1],
            "packed_consumer_read_bytes": reads,
            "hbm_bytes": current["traffic"][hbm],
            "baseline_ticks": baseline["model_ticks"],
            "model_ticks": current["model_ticks"],
            "decisions_sha256": sha(args.current / "bundle/decisions.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("current", "baseline", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    check(parser.parse_args())
