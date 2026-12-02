"""Dense publication, backing and mixed-unit exclusion checks."""

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from fast_runtime import dense_projection_validation
from fast_runtime.driver import execute, load, sha, write
from fast_runtime.engine import simulate


def scheduling():
    mixed = {
        "kind": "dense_projection",
        "name": "mixed",
        "shape": [1, 1280, 30],
        "dtype": "fp8",
        "layout": "K-major",
        "native_opcode": "fp8-k1280-n30",
        "card": 0,
        "core": 0,
        "cores": 1,
        "deps": [],
    }
    vector = {
        "kind": "vector",
        "name": "vector",
        "shape": [4096],
        "dtype": "fp32",
        "card": 0,
        "core": 0,
        "cores": 1,
        "deps": [],
    }
    results = []
    for order in ((mixed, vector), (vector, mixed)):
        for other_core in (0, 1):
            nodes = [
                dict(v, id=i, core=other_core if v is vector else 0)
                for i, v in enumerate(order)
            ]
            summary, events = simulate({"operations": nodes}, trace_level="full")
            left, right = sorted(events, key=lambda row: row["id"])
            if other_core == 0:
                assert right["start_tick"] >= left["end_tick"]
            else:
                assert left["start_tick"] == right["start_tick"] == 0
            assert summary["drained"]
            results.append(
                {
                    "order": [n["name"] for n in nodes],
                    "vector_core": other_core,
                    "model_ticks": summary["model_ticks"],
                    "events": events,
                }
            )
    return results


def gc_policy():
    original = gc.isenabled()
    checked = []
    try:
        with TemporaryDirectory(prefix="wse-gc-policy-") as folder:
            for enabled in (True, False):
                for stage in ("build", "invalid"):
                    (gc.enable if enabled else gc.disable)()
                    args = SimpleNamespace(
                        output=Path(folder), bundle=None, stage=stage
                    )
                    try:
                        execute(args)
                    except ValueError:
                        if stage != "invalid":
                            raise
                    else:
                        assert stage == "build"
                    assert gc.isenabled() == enabled
                    checked.append({"caller_gc_enabled": enabled, "stage": stage})
    finally:
        (gc.enable if original else gc.disable)()
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    plan = load(args.bundle)
    ops = {node["id"]: node for node in plan["operations"]}
    streams = defaultdict(lambda: defaultdict(list))
    for node in ops.values():
        streams[node["request"], node["step"], node["layer"]][node["name"]].append(node)
    placements = {
        n["tensor_id"]: n
        for n in json.loads((args.bundle / "tensor_placement.json").read_text())
    }
    memory = json.loads((args.bundle / "memory_report.json").read_text())
    limits = {
        (v["card"], v["logical_core"] % 136): v["weight_bytes"]
        for v in memory["per_core"]
    }
    rows = streams[0, 0, 2]

    def check():
        dense_projection_validation.check(rows, ops, plan, 0, 2, placements, limits)

    check()
    traffic = {}
    if args.baseline:
        current, baseline = (
            json.loads(p.read_text())
            for p in (
                args.bundle.parent / "summary.json",
                args.baseline / "summary.json",
            )
        )
        scale_bytes = sum(
            n["bytes"]
            for n in ops.values()
            if n["name"].endswith(".scale_fetch") and n["kind"] == "hbm"
        )
        expected = 117_637_120 * plan["batch_size"] * plan["decode_steps"]
        # Each physical core fetch is a separate 64-byte HBM burst stream.
        # Tail padding contributes 286,720 bytes per request per decode step.
        expected_physical = 117_923_840 * plan["batch_size"] * plan["decode_steps"]
        actual = (
            current["traffic"]["hbm_service_bytes"]
            - baseline["traffic"]["hbm_service_bytes"]
        )
        if (
            scale_bytes != expected
            or actual != expected_physical
            or sha(args.bundle / "decisions.json")
            != sha(args.baseline / "bundle/decisions.json")
        ):
            raise ValueError(
                "dense scale HBM delta or controlled decode decisions differ"
            )
        traffic = {
            "expected_dense_scale_read_bytes": expected,
            "planned_dense_scale_read_bytes": scale_bytes,
            "expected_physical_hbm_bytes": expected_physical,
            "hbm_burst_bytes": 64,
            "observed_hbm_byte_delta": actual,
            "decisions_identical": True,
        }
    rejected = []
    name = "attention.q_b"
    for node, field, value in (
        (rows[name + ".scale_fetch"][0], "offset", 0),
        (
            rows[name + ".input_store"][0],
            "deps",
            [
                rows[name + ".activation_read"][0]["id"],
                rows[name + ".scale_fetch"][0]["id"],
            ],
        ),
        (rows[name + ".result_store"][0], "column_end", 0),
        (rows[name][0], "deps", rows[name][0]["deps"][:-1]),
        (rows[name + ".output_release"][0], "deps", [rows[name][0]["id"]]),
    ):
        old, node[field] = node[field], value
        try:
            check()
        except ValueError as error:
            rejected.append({"field": field, "reason": str(error)})
        else:
            raise AssertionError(
                "accepted missing scale, column or publication dependency"
            )
        finally:
            node[field] = old
    write(
        args.output,
        {
            "conditions": "full-shape sealed B1 layer2; one mutation per check; mixed and VEC independent on same or different physical cores",
            "rejected": rejected,
            "scheduling": scheduling(),
            "gc_policy_restored": gc_policy(),
            "controlled_traffic": traffic,
            "pass": True,
        },
    )


if __name__ == "__main__":
    main()
