"""Offline intrinsic-demand calibration for the legacy SYS-gated SSM ABI.

This diagnostic covers host-independent nonpending core ticks and physical
burst counts. No held-out events, transaction delays, or absolute completion
timestamps are inputs to prediction.
"""

import argparse
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter


# The SYS launch ABI submits this local WDAT before waiting for dependencies.
WAIT_DOORBELL = 0x1000A000


def read(path):
    return json.loads(path.read_text())


def keymap(bundle):
    w = read(bundle / "workload.json")
    tensors = {t["tensor_id"]: (t["shape"], t["dtype"]) for t in w["tensors"]}
    return {
        o["op_index"]: json.dumps(
            [
                o["pypto_op"],
                *(tensors.get(n, ([], None)) for n in o["inputs"]),
                tensors.get(o["output"], (o["shape"], None)),
            ],
            separators=(",", ":"),
        )
        for o in w["operations"]
    }


def train(bundle, trace):
    keys = keymap(bundle)
    mapping = bundle / "core_routes.tsv"
    routes = (
        dict(tuple(map(int, line.split())) for line in mapping.read_text().splitlines())
        if mapping.exists()
        else {core: core * 160 for core in range(8)}
    )
    # At each completion sample the work performed since the previous completed
    # op on this core. A real gate wait always has its doorbell outstanding.
    pending = defaultdict(set)
    since = Counter()
    cpu = Counter()
    transactions = defaultdict(Counter)
    moments = {}
    before_gate = {}

    def record(k, ticks, gate_ticks, bursts):
        d = moments.setdefault(
            k,
            {
                "samples": 0,
                "nonpending_core_ticks": 0,
                "before_gate_ticks": 0,
                "burst_counts": Counter(),
            },
        )
        d["samples"] += 1
        d["nonpending_core_ticks"] += ticks
        d["before_gate_ticks"] += gate_ticks
        d["burst_counts"].update(bursts)

    completed = set()
    for raw in trace.open():
        event = json.loads(raw)
        kind = event["kind"]
        if kind not in {"request", "response", "op_complete"}:
            continue
        core, tick, tx = event["src_id"], event["tick"], event["txn_id"]
        if not pending[core]:
            cpu[core] += tick - since[core]
        since[core] = tick
        if kind == "request":
            if tx in pending[core]:
                raise ValueError("duplicate training transaction")
            pending[core].add(tx)
            tier = event["storage_tier"]
            if tier == "doorbell" and event["address"] == WAIT_DOORBELL:
                before_gate[core] = cpu[core]
            size = event["bytes"]
            dst = event["resource_router"]
            src = routes[core]
            distance = abs(dst // 160 - src // 160)
            bursts = transactions[core]
            bursts[f"{tier}/{size}/{distance}/{int(src!=dst)}"] += 1
        elif kind == "response":
            pending[core].remove(tx)
        else:
            index = event["op_index"]
            if index in completed:
                raise ValueError("duplicate training completion")
            completed.add(index)
            k = keys[index]
            gate_ticks = before_gate.pop(core)
            record(k, cpu[core], gate_ticks, transactions[core])
            record(json.loads(k)[0], cpu[core], gate_ticks, transactions[core])
            cpu[core] = 0
            transactions[core].clear()
    if completed != keys.keys() or any(pending.values()):
        raise ValueError("incomplete training sample")
    return moments


def predict(bundle, table, sram_first):
    keys = keymap(bundle)
    raw = [
        list(map(int, line.split()))
        for line in (bundle / "schedule.tsv").read_text().splitlines()
    ]
    last = {}
    deps = {}
    for idx, core, *predecessors in raw:
        deps[idx] = predecessors + ([last[core]] if core in last else [])
        last[core] = idx
    end = {}
    fallback = 0
    assumed_reads = 0
    for idx in TopologicalSorter(deps).static_order():
        key = keys[idx]
        if key not in table:
            fallback += 1
            key = json.loads(key)[0]
        if key == "tensor.read" and key not in table:
            key = "tensor.view"  # Absent scalar read: proxy for the launch ABI only.
            assumed_reads += 1
        d = table[key]
        total = d["nonpending_core_ticks"]
        for burst, count in d["burst_counts"].items():
            tier, size, card_hops, nonlocal_ = burst.split("/")
            n = int(size)
            # Detailed SRAM port holds through startup and serialization.
            service = (
                13200 + ceil(n * 66 / 10000)
                if tier == "hbm"
                else sram_first + ceil(n * 66 / 1000)
            )
            service = 33 * ceil(service / 33)
            # Two crossings with edge sampling per round trip. Additional hops
            # approximate propagation only; the calibrated counts have no delays.
            crossing = 2 * 33 + 2 * 33 * (int(nonlocal_) + int(card_hops))
            total += count * (service + crossing)
        end[idx] = max((end[i] for i in deps[idx]), default=0) + ceil(
            total / d["samples"]
        )
    return {
        "ticks": max(end.values()),
        "operations": len(end),
        "opcode_fallback_ops": fallback,
        "uncalibrated_scalar_reads_using_view_proxy": assumed_reads,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    train_bundle = args.training / "bundle"
    mapping = dict(
        tuple(map(int, line.split()))
        for line in (train_bundle / "core_routes.tsv").read_text().splitlines()
    )
    if not all(v == (i // 2) * 160 + i % 2 for i, v in mapping.items()):
        raise ValueError("expected frozen EP8/TP2 routes")
    train_trace = args.training / "execution.events.jsonl"
    t = perf_counter()
    table = train(train_bundle, train_trace)
    elapsed = perf_counter() - t
    (output / "legacy_cost_table.json").write_text(
        json.dumps(table, separators=(",", ":")) + "\n"
    )
    b = args.holdout / "bundle"
    samples = []
    for _ in range(4):
        t = perf_counter()
        estimate = predict(b, table, 660)
        samples.append(perf_counter() - t)
    # Only now open the holdout reference timing for scoring.
    ref = read(args.holdout / "control.scheduler.json")
    ref_ticks = ref["model_ticks"]
    report = {
        "model": "legacy serialized doorbell launch ABI, per-core closed-form burst service v1",
        "training": {
            "trace": str(train_trace.resolve()),
            "sha256": hashlib.sha256(train_trace.read_bytes()).hexdigest(),
            "bundle_sha256": hashlib.sha256(
                (train_bundle / "workload.json").read_bytes()
            ).hexdigest(),
            "seconds": elapsed,
            "ops": len(keymap(train_bundle)),
            "table_rows_including_opcode_fallback": len(table),
        },
        "heldout": {
            "bundle": str(b.resolve()),
            "bundle_sha256": hashlib.sha256(
                (b / "workload.json").read_bytes()
            ).hexdigest(),
            "reference_ticks": ref_ticks,
            "estimate": estimate,
            "absolute_error_ticks": abs(estimate["ticks"] - ref_ticks),
            "relative_error": abs(estimate["ticks"] - ref_ticks) / ref_ticks,
            "reference_sim_host_seconds": ref["host_simulation_seconds"],
            "warmup_seconds": samples[0],
            "online_seconds_including_static_plan_parse": samples[1:],
            "median_seconds": median(samples[1:]),
            "host_ratio": ref["host_simulation_seconds"] / median(samples[1:]),
            "comparable_speedup": None,
        },
        "conditions": "Training: earlier reduced layer-2 EP8 TP2 E384 binary. Holdout: corrected mHC program at same reduced dimensions and topology. Shape extrapolation untested. All source work is batch=1 context=127. Detailed stop includes final drain; predictor stops at final semantic completion. Intrinsic demand counts are averaged over all operations with matching input and output shapes/dtypes; opcode-only fallback count is disclosed. Per-core busy ticks when any external transaction is pending are excluded; pending transactions may overlap useful CPU work. Port contention between cores, overlap of bursts within an op, and exact Calendar schedule are not modeled by this isolated legacy-ABI diagnostic. Core serialization uses schedule ordering and the dependency DAG. Latency 660 ticks, NoC 33 ticks. No queue delay or observed completion interval is used as a calibrated cost. Raw host ratio compares cached decisions with a numeric detailed reference and different trace levels.",
    }
    (output / "legacy_calibration_accuracy.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report["heldout"], indent=2))


if __name__ == "__main__":
    main()
