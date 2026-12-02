"""Compare the same local cast service graph against native SSM/WSE intervals."""

import argparse
from collections import Counter, defaultdict
import json
from math import prod
from pathlib import Path

from extend_core_accuracy import intervals
from fast_runtime.bf16_cast import CAST_BEAT, cast_beats, cast_geometry
from fast_runtime.engine import simulate
from packed_sram_service import check_summary, read, save
from router_cast_fixture import CALIBRATION


def observe(directory, latency, repeated_lines=None):
    path = directory / f"sram{latency}"
    bundle = directory / "bundle"
    summary = read(path / "execution.summary.json")
    check_summary(summary)
    config = read(path / "fixture.json")
    workload = read(bundle / "workload.json")
    tensors = {t["tensor_id"]: t for t in workload["tensors"]}
    sources = dict(
        tuple(map(int, line.split()))
        for line in (bundle / "core_routes.tsv").read_text().splitlines()
    )
    stages = {op["op_index"]: op for op in workload["operations"]}
    by_core = defaultdict(list)
    for node in stages.values():
        if node["pypto_op"] != "tensor.cast":
            raise ValueError("unexpected fixture opcode")
        by_core[node.get("core_instance", 0)].append(node)
    begins, ends, busy = {}, {}, Counter()
    reads, writes, live = defaultdict(Counter), defaultdict(Counter), {}
    with (path / "execution.events.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            index = r.get("op_index")
            if index not in stages or r["kind"] not in ("request", "sram_complete"):
                continue
            op = stages[index]
            src, dst = tensors[op["inputs"][0]], tensors[op["output"]]
            if src["dtype"] != "BF16" or dst["dtype"] != "FP32":
                raise ValueError("incorrect cast storage dtype")
            tensor = src if r["is_read"] else dst
            a, size = r["address"], r["bytes"]
            if (
                not tensor["address"]
                <= a
                < a + size
                <= tensor["address"] + tensor["bytes"]
            ):
                continue  # SYS gates and instruction fetch are outside the data window.
            if r["resource_router"] != sources[r["src_id"]]:
                raise ValueError("local cast accessed the wrong SRAM port")
            key = r["src_id"], r["txn_id"]
            if r["kind"] == "request":
                if key in live:
                    raise ValueError("duplicate transaction ID")
                live[key] = (index, a, size)
                begins.setdefault(index, r["tick"])
                (reads if r["is_read"] else writes)[index][a, size] += 1
            else:
                if live.pop(key) != (index, a, size):
                    raise ValueError("missed SRAM request completion")
                ends[index] = r["tick"]
                busy[index] += r["tick"] - r["start_tick"]
    if live or set(begins) != set(stages) or set(ends) != set(stages):
        raise ValueError("cast transfer window did not drain")
    vec = defaultdict(list)
    for core, nodes in by_core.items():
        trace = path / f"ssm.core{core}.swimlane.json"
        for block in intervals(trace, sorted(nodes, key=lambda row: row["pc_begin"])):
            if block["unit"] != "VEC" or block["op"] != "TCVT":
                raise ValueError("unexpected instructions in cast VEC path")
            vec[block["op_index"]].append(block)
    rows = []
    for index, op in stages.items():
        n = prod(op["shape"])
        padded, chunks = cast_geometry(n)
        copied = sum(size for _, size in writes[index])
        write_bytes = sum(size * count for (_, size), count in writes[index].items())
        read_bytes = sum(size * count for (_, size), count in reads[index].items())
        if repeated_lines is not None:
            repeated_lines.update(
                {
                    address: count - 1
                    for (address, _), count in writes[index].items()
                    if count > 1
                }
            )
        if (
            read_bytes != 2 * padded
            or copied != 4 * padded
            or len(vec[index]) != chunks
            or sum(prod(b["dims"]) for b in vec[index]) != padded
        ):
            raise ValueError("cast footprint or TCVT chunk count differs")
        vector_cycles = sum(b["cycles"] for b in vec[index])
        rows.append(
            {
                "elements": n,
                "padded": padded,
                "chunks": chunks,
                "begin": begins[index],
                "end": ends[index],
                "data_ticks": ends[index] - begins[index],
                "sram_ticks": busy[index],
                "vector_cycles": vector_cycles,
                "transport_residual_ticks": ends[index]
                - begins[index]
                - busy[index]
                - 40 * vector_cycles,
                "read_bytes": read_bytes,
                "write_bytes": write_bytes,
                "duplicate_write_bytes": write_bytes - copied,
            }
        )
    if config["exact_tensors"] != len(rows):
        raise ValueError("missing independent value checks")
    return rows


def predict(elements, latency, lanes, repeated_writes=0):
    reads, writes = cast_beats(elements)
    if repeated_writes:
        size, _, count = writes[0]
        writes = ((size, 0, count + repeated_writes),)
    common = {"card": 0, "core": 0, "cores": lanes}
    nodes = [
        {
            "id": 0,
            "kind": "sram",
            "deps": [],
            "bytes": reads[0][0] * reads[0][1] * lanes,
            "segments": lanes,
            "sram_beats": reads,
            "sram_traffic_class": "router_activation",
            **common,
        },
        {
            "id": 1,
            "kind": "bf16_widen_transport",
            "deps": [0],
            "shape": [elements],
            "dtype": "fp32",
            "per_core_work": True,
            **common,
        },
        {
            "id": 2,
            "kind": "bf16_widen",
            "deps": [1],
            "shape": [elements],
            "dtype": "fp32",
            "per_core_work": True,
            **common,
        },
        {
            "id": 3,
            "kind": "sram",
            "deps": [2],
            "bytes": writes[0][0] * writes[0][2] * lanes,
            "segments": lanes,
            "sram_beats": writes,
            "sram_traffic_class": "router_activation",
            **common,
        },
    ]
    summary, events = simulate(
        {"operations": nodes, "hardware": {"sram_first_ticks": latency}}
    )
    vec = next(e for e in events if e["id"] == 2)
    if not summary["drained"]:
        raise ValueError("analytic cast graph did not drain")
    return (
        summary["model_ticks"],
        (vec["end_tick"] - vec["start_tick"]) // 40,
        summary["traffic"],
    )


def fair_score(rows, latency, lanes=1, repeated_writes=0):
    first = rows[0]
    ticks, vec, bytes_ = predict(first["elements"], latency, lanes, repeated_writes)
    reference = max(r["end"] for r in rows) - min(r["begin"] for r in rows)
    if len(rows) != lanes or any(r["elements"] != first["elements"] for r in rows):
        raise ValueError("invalid matched cast group")
    if bytes_["router_activation_sram_read_bytes"] != sum(
        r["read_bytes"] for r in rows
    ) or bytes_["router_activation_sram_write_bytes"] != sum(
        r["write_bytes"] for r in rows
    ):
        raise ValueError("local cast data traffic differs")
    peak = max(abs(vec / r["vector_cycles"] - 1) for r in rows)
    return {
        "elements": first["elements"],
        "lanes": lanes,
        "sram_latency_ticks": latency,
        "native_data_ticks": reference,
        "predicted_ticks": ticks,
        "signed_error": ticks / reference - 1,
        "worst_vec_error": peak,
        "native_lanes": rows,
    }


def eviction_score(row, latency):
    if row["padded"] % 4096:
        raise ValueError("SL2 cold-stream model requires complete aligned tiles")
    # Standalone cold stream in the current native configuration: 64 sets,
    # four ways, and one way occupied by the final BF16 input tile.
    retained_bytes = 3 * 64 * CAST_BEAT
    repeated = max(0, 4 * row["padded"] - retained_bytes) // CAST_BEAT
    score = fair_score([row], latency, repeated_writes=repeated)
    score["modeled_repeated_write_bytes"] = repeated * CAST_BEAT
    score["single_write_projection_ticks"] = predict(row["elements"], latency, 1)[0]
    return score


def verify_evictions(directory, output, repeated_lines):
    original = directory / "k8192" / "sram660"
    control = directory / "eviction-control"
    summary = read(original / "execution.summary.json")
    if summary != read(control / "execution.summary.json"):
        raise ValueError("SL2 diagnostics changed native execution")
    accesses, evicted = {}, Counter()
    with (control / "sl2.ndjson").open() as stream:
        for raw in stream:
            row = json.loads(raw.removeprefix("SL2V|"))
            if row["type"] == "tk" and row["k"] == "TXN":
                accesses[row["tid"]] = row
            if row["type"] == "die" and row["s"] == "SOC" and row["how"] == "evict":
                send = accesses[row["tid"]]
                if send["op"] == "TSTORE":
                    evicted[send["addr"]] += 1
    if (
        evicted != repeated_lines
        or sum(evicted.values()) * CAST_BEAT != output["duplicate_write_bytes"]
    ):
        raise ValueError(
            "SL2 dirty-eviction traffic differs from repeated timed writes"
        )
    return {
        "standalone_shape": output["elements"],
        "dirty_eviction_transactions": sum(evicted.values()),
        "repeated_external_write_bytes": output["duplicate_write_bytes"],
    }


def run(root):
    train, hold = [], []
    group = []
    panels = []
    for latency in (660, 1320):
        for row in observe(root / "independent8", latency):
            if row["elements"] in CALIBRATION:
                train.append({**row, "sram_latency_ticks": latency})
            else:
                hold.append(fair_score([row], latency))
        group.append(fair_score(observe(root / "tp8-final", latency), latency, 8))
        (panel,) = observe(root / "panel", latency)
        panels.append(eviction_score(panel, latency))
    for latency in (330, 2640):
        group.append(fair_score(observe(root / "tp8-final", latency), latency, 8))
    repeated_lines = Counter()
    (large,) = observe(root / "k8192", 660, repeated_lines)
    panels.append(eviction_score(large, 660))
    (large_20ns,) = observe(root / "k8192", 1320)
    panels.append(eviction_score(large_20ns, 1320))
    for row in (*hold, *group, *panels):
        if abs(row["signed_error"]) >= 0.1 or row["worst_vec_error"] >= 0.1:
            raise ValueError("held-out local cast error exceeds ten percent")
    save(
        root / "score.json",
        {
            "window": "first operand data request to last result SRAM commit; launch/finish gates excluded",
            "training_transport": train,
            "holdout_local": hold,
            "holdout_tp8": group,
            "weight_panel_diagnostic_only": panels,
            "eviction_control": verify_evictions(root, large, repeated_lines),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
