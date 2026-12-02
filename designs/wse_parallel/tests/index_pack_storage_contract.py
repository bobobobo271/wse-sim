"""Validate packing frequencies, owner gathers, visibility and conserved bytes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from fast_runtime import index_pack, index_pack_validation
from fast_runtime.driver import load, sha, write
from fast_runtime.engine import simulate
from index_pack_graph import source_frequency_table
from index_pack_pipeline import check_outputs
from local_fused_probe import capture_window
from rope_fixture import frequencies
from streamed_attention_accuracy import isolate, paired
import numpy as np


def run(args):
    plan, prior = (load(p / "bundle") for p in (args.current, args.baseline))
    ops = {v["id"]: v for v in plan["operations"]}
    streams = defaultdict(lambda: defaultdict(list))
    for v in ops.values():
        streams[v["request"], v["step"], v["layer"]][v["name"]].append(v)
    placements = {
        v["tensor_id"]: v
        for v in json.loads((args.current / "bundle/tensor_placement.json").read_text())
    }
    memory = json.loads((args.current / "bundle/memory_report.json").read_text())
    limits = {
        (v["card"], v["logical_core"] % 136): v["weight_bytes"]
        for v in memory["per_core"]
    }
    counts, payload = Counter(), 0
    for (request, step, layer), rows in list(streams.items()):
        if layer < 0 or layer >= 40:
            continue
        index_pack_validation.check(
            rows, ops, plan, request, step, layer, placements, limits
        )
        for role, name in index_pack.NAMES.items():
            counts[role] += len(rows.get(name, []))
        payload += sum(
            v["bytes"]
            for name, nodes in rows.items()
            for v in nodes
            if name
            in (
                "index.q_rope_quant.projection_delivery",
                "kv.index_rotate_pack.port_delivery",
            )
        )
    group = streams[0, 0, 2]
    rejected = []
    for node, field, value in (
        (group["kv.index_rotate_pack.frequency_read"][0], "frequency_position", 127),
        (group["index.q_rope_quant.projection_delivery"][0], "dst", 40),
        (
            group["kv.index_rotate_pack.publish_read"][0],
            "deps",
            [group["kv.index_rotate_pack"][0]["id"]],
        ),
        (
            group["kv.index_rotate_pack.ready"][0],
            "deps",
            [group["kv.index_rotate_pack.publish_read"][0]["id"]],
        ),
    ):
        old, node[field] = node[field], value
        try:
            index_pack_validation.check(group, ops, plan, 0, 0, 2, placements, limits)
        except ValueError as error:
            rejected.append(str(error))
        else:
            raise AssertionError(
                "packing frequency, transfer or visibility mutation accepted"
            )
        finally:
            node[field] = old
    current, baseline = (
        json.loads((p / "summary.json").read_text())
        for p in (args.current, args.baseline)
    )

    def network(p):
        return sum(v["bytes"] for v in p["operations"] if v["kind"] in ("noc", "su"))

    def tokens(p):
        return [(v["request"], v["step"], v["token"]) for v in p["output_tokens"]]

    if (
        not current["drained"]
        or network(plan) - network(prior) != payload
        or current["traffic"]["network_payload_bytes"]
        - baseline["traffic"]["network_payload_bytes"]
        != payload
        or current["traffic"]["hbm_service_bytes"]
        != baseline["traffic"]["hbm_service_bytes"]
        or sha(args.current / "bundle/decisions.json")
        != sha(args.baseline / "bundle/decisions.json")
        or tokens(current) != tokens(baseline)
    ):
        raise ValueError(
            "packing changed controlled decisions or violated traffic conservation"
        )
    positions = []
    config = plan["parameter_shapes"]
    predicted = {}
    for role, name in index_pack.NAMES.items():
        ids = [
            group[name + suffix][0]["id"]
            for suffix in (".sram_read", "", ".sram_write")
        ]
        isolated = isolate(plan, ops, ids, 660)
        predicted[role] = simulate(isolated)[0]["model_ticks"]
    for root in sorted((args.references / "positions").iterdir()):
        info, _, ticks, _, _ = capture_window(root)
        check_outputs(root, info["role"])
        if (
            sha(
                args.current
                / "bundle/composites/ir"
                / (index_pack.witness(info["role"]) + ".py")
            )
            != info["source_sha256"]
        ):
            raise ValueError("position holdout compiled a different program")
        sample = paired({"native_ticks": ticks}, predicted[info["role"]], info)
        if abs(sample["relative_error"]) >= 0.1:
            raise ValueError("position holdout exceeds ten percent timing error")
        positions.append(sample)
    for position in (127, 128, 129, 32768, 131072, 1048575):
        actual = np.frombuffer(source_frequency_table(position, 1, config), "<f4")
        cos, sin = frequencies(position - 1, True)
        if not np.array_equal(actual, np.concatenate((cos[0], sin[0]))):
            raise ValueError(
                "compressed group frequency table differs from independent equations"
            )
    write(
        args.output,
        {
            "passed": True,
            "instances": dict(counts),
            "network_payload_delta": payload,
            "mutations_rejected": rejected,
            "position_native_runs": positions,
            "frequency_table_positions": [127, 128, 129, 32768, 131072, 1048575],
            "baseline_model_ticks": baseline["model_ticks"],
            "current_model_ticks": current["model_ticks"],
            "decision_sha256": sha(args.current / "bundle/decisions.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("current", "baseline", "references", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    run(p.parse_args())
