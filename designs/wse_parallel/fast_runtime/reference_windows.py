"""Paired offline WSE and native diagnostic windows. Never import during production simulation."""

import argparse
import json
from graphlib import TopologicalSorter
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter

from .engine import simulate


def timed(plan, fidelity="fast"):
    samples = []
    for _ in range(4):
        t = perf_counter()
        summary, _ = simulate(plan, fidelity=fidelity, trace_level="none")
        samples.append(perf_counter() - t)
    return {
        "ticks": summary["model_ticks"],
        "warmup": samples[0],
        "samples": samples[1:],
        "host_seconds": median(samples[1:]),
        "events": summary["event_count"],
    }


def diagnostic(bundle, hardware=None):
    """Lower frozen diagnostic operations and explicit local/remote tensor ranges.

    Conservatively load all declared input regions, except true metadata aliases.
    This high-level lowering models tensor traffic. The detailed program also
    fetches instructions and serializes SYS operations at every launch.
    """
    graph_path = bundle / "workload.json"
    if not graph_path.exists():
        graph_path = bundle / "core0/graph.json"
    w = json.loads(graph_path.read_text())
    if graph_path.parent.name == "core0":
        for op in w["operations"]:
            op.update(owner_card=0, core_instance=0)
        for tensor in w["tensors"]:
            tensor["placement_segments"] = [
                {
                    "router": 0,
                    "owner_card": 0,
                    "core": 0,
                    "tier": "sram",
                    "bytes": tensor["bytes"],
                }
            ]
    ts = {t["tensor_id"]: t for t in w["tensors"]}
    ops = []
    completed = {}
    prev = {}
    total_by_kind = {}
    graph = {}
    by = {}
    previous = {}
    for row in w["operations"]:
        key = row["op_id"]
        core = row["core_instance"]
        parents = row["dependencies"] + row.get("control_dependencies", [])
        graph[key] = parents + ([previous[core]] if core in previous else [])
        previous[core] = key
        by[key] = row
    for key in TopologicalSorter(graph).static_order():
        o = by[key]
        card = o["owner_card"]
        core = o["core_instance"] % 2
        target = card * 160 + core
        deps = [
            completed[k] for k in o["dependencies"] + o.get("control_dependencies", [])
        ]
        if (card, core) in prev:
            deps.append(prev[card, core])

        def add(kind, shape, parents, *, o=o, card=card, core=core, **extra):
            i = len(ops)
            ops.append(
                dict(
                    id=i,
                    name=o["pypto_op"] + "/" + kind,
                    kind=kind,
                    card=card,
                    core=core,
                    die=0,
                    cores=1,
                    layer=2,
                    step=0,
                    request=0,
                    shape=shape,
                    dtype=ts.get(o["output"], {}).get("dtype", "FP32"),
                    deps=list(dict.fromkeys(parents)),
                    **extra,
                )
            )
            total_by_kind[kind] = total_by_kind.get(kind, 0) + 1
            return i

        def move(t, parents, write, target=target, add=add):
            tails = []
            for region in t["placement_segments"]:
                node = region["router"]
                n = region["bytes"]
                tier = region["tier"]
                start = list(parents)

                def transfer(a, b, parents, n=n):
                    return add(
                        "network",
                        [n],
                        parents,
                        src=a,
                        dst=b,
                        src_card=a // 160,
                        dst_card=b // 160,
                        bytes=n,
                    )

                if write and node != target:
                    start = [transfer(target, node, start)]
                mem = add(tier, [n], start, bytes=n)
                ops[mem].update(
                    card=region["owner_card"], core=region.get("core", 0) or 0
                )
                tails.append(
                    transfer(node, target, [mem])
                    if not write and node != target
                    else mem
                )
            return tails

        opname = o["pypto_op"]
        ins = [ts[k] for k in o["inputs"] if k in ts]
        if opname in ("tensor.create", "tensor.view", "tensor.reshape"):
            last = add("barrier", [1], deps)
        else:
            reads = [x for t in ins for x in move(t, deps, False)]
            kind = "reduction" if "row_" in opname else "vector"
            shape = [max(1, prod(o["shape"]))]
            if opname == "tensor.matmul":
                kind = "gemm"
                shape = [o["shape"][-2], ins[0]["shape"][-1], o["shape"][-1]]
            i = add(kind, shape, reads or deps)
            dst = ts.get(o["output"])
            ends = move(dst, [i], True) if dst else []
            last = ends[0] if len(ends) == 1 else add("barrier", [1], ends or [i])
        completed[o["op_id"]] = last
        prev[card, core] = last
    return (
        {
            "operations": ops,
            "hardware": (
                hardware
                if hardware is not None
                else json.loads((bundle / "hardware_config.json").read_text())
            ),
        },
        total_by_kind,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--single-core-root", type=Path)
    a = p.parse_args()
    results = {}
    hw = json.loads((a.control / "bundle/hardware_config.json").read_text())
    for f in sorted((a.output / "reference").glob("*src-*.json")):
        native = json.loads(f.read_text())
        ns, n = f.stem.split("src-")
        ops = []
        for i, src in enumerate([0, 2][: int(ns)]):
            ops.append(
                {
                    "id": i,
                    "name": "directed unicast",
                    "kind": "network",
                    "src": src,
                    "dst": 1,
                    "src_card": 0,
                    "dst_card": 0,
                    "bytes": int(n),
                    "deps": [],
                    "shape": [int(n)],
                    "dtype": "UINT8",
                    "card": 0,
                    "core": src,
                    "cores": 1,
                    "step": 0,
                    "layer": 0,
                    "request": 0,
                }
            )
        profile = {
            **hw,
            "topology": {
                **hw["topology"],
                "open_calendar": True,
                "hop_latency_noc_cycles": 1,
            },
        }
        fast = timed({"hardware": profile, "operations": ops})
        samples = native["samples"]
        ticks = samples[0]["model_time"] * 33
        results[f.stem] = {
            "candidate": fast,
            "ref_ticks": ticks,
            "abs_error_ticks": abs(fast["ticks"] - ticks),
            "relative_error": abs(fast["ticks"] - ticks) / ticks,
            "sim_speedup": median(r["run_seconds"] for r in samples)
            / fast["host_seconds"],
            "reference_run_seconds": [r["run_seconds"] for r in samples],
            "scope": "native WSE calendar open, no trace, same packet boundaries and endpoints; native reference measures execution after simulator construction",
        }
    plan, kinds = diagnostic(a.control / "bundle")
    fast = timed(plan)
    ref = json.loads((a.control / "control.scheduler.json").read_text())
    results["diagnostic-layer2"] = {
        "candidate": fast,
        "reference": ref,
        "components": kinds,
        "abs_error_ticks": abs(fast["ticks"] - ref["model_ticks"]),
        "relative_error": abs(fast["ticks"] - ref["model_ticks"]) / ref["model_ticks"],
        "raw_host_ratio": ref["host_simulation_seconds"] / fast["host_seconds"],
        "comparable_host_speedup": None,
        "conditions": "Same 9181 PyPTO-derived ops/decision/shape/core assignment; conservative full tensor input/output traffic. Detailed SSM executes values, instruction fetch, serialized SYS gates and saves full trace; fast consumes decisions with trace off. Host ratio is descriptive only.",
    }
    if a.single_core_root:
        for case in ("tiled-matmul-v1", "packed-kv-v4", "index-130-v3"):
            root = a.single_core_root / case
            stage_plan, kinds = diagnostic(root / "bundle", hw)
            s = timed(stage_plan)
            ref = json.loads((root / "execution.summary.json").read_text())
            assert ref["numeric_equal"] and ref["drained"]
            ticks = ref["model_ticks"]
            results[case] = {
                "candidate": s,
                "reference_ticks": ticks,
                "relative_error": abs(s["ticks"] - ticks) / ticks,
                "abs_error_ticks": abs(s["ticks"] - ticks),
                "stages": kinds,
                "reference_host_seconds": None,
                "conditions": "Same archived single-core PyPTO operation graph and shape, detailed numeric SSM includes scalar staging and instruction traffic. No comparable historical host timer available.",
            }
    (a.output / "accuracy_report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
