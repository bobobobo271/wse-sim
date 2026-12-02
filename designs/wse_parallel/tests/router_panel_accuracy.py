"""Check native split CUBE/VEC router panels against the fast SRAM ledger."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from extend_core_accuracy import checked_summary, intervals
from fast_runtime.engine import simulate
from fast_runtime.router_panel import panel_beats, panel_tiles
from packed_sram_service import read, save


def native_panels(case, latency):
    root = case / f"sram{latency}"
    fixture = read(root / "fixture.json")
    workload = read(case / "bundle/workload.json")
    checked_summary(root, fixture["cores"])
    ops = workload["operations"]
    tiles = {op["op_index"]: op for op in ops if op["pypto_op"] == "tensor.matmul"}
    has_casts = any(op["pypto_op"] == "tensor.cast" for op in ops)
    if len(tiles) != fixture["cores"] or fixture["exact_tensors"] != (
        3 if has_casts else 1
    ) * len(tiles):
        raise ValueError("exact outputs must cover each native panel and any casts")
    tensors = {t["tensor_id"]: t for t in workload["tensors"]}
    ranges = defaultdict(dict)
    for index, op in tiles.items():
        output = op["output"]
        activation, weight = op["inputs"]
        roles = {
            activation: "activation",
            weight: "weight",
            output: "output",
            output + "_partial_tile": "scratch",
            output + "_accum_tile": "scratch",
        }
        for name, role in roles.items():
            t = tensors[name]
            size = (t["bytes"] + 255) // 256 * 256
            ranges[index][t["address"], size] = role

    clocks, counts, busy, live = defaultdict(dict), defaultdict(Counter), Counter(), {}
    operand_addresses = defaultdict(set)
    released, retired = {}, {}
    with (root / "execution.events.jsonl").open() as trace:
        for raw in trace:
            row = json.loads(raw)
            index, kind = row.get("op_index"), row["kind"]
            if kind == "op_release":
                released[index] = row["tick"]
            elif kind == "op_complete":
                retired[index] = row["tick"]
            if index not in tiles or kind not in ("request", "sram_complete"):
                continue
            address, size, is_read = row["address"], row["bytes"], row["is_read"]
            role = next(
                (
                    val
                    for (base, width), val in ranges[index].items()
                    if base <= address < address + size <= base + width
                ),
                None,
            )
            if role is None:
                continue
            core = tiles[index].get("core_instance", 0)
            if row["src_id"] != core or row["resource_router"] != core or size != 128:
                raise ValueError("panel SRAM access changed lane, port or beat size")
            key = core, row["txn_id"]
            if kind == "request":
                if key in live:
                    raise ValueError("duplicate native panel request")
                live[key] = index, address, is_read
                clocks[index].setdefault("begin", row["tick"])
                counts[index][role, is_read] += 1
                if role in ("activation", "weight") and is_read:
                    if address in operand_addresses[index]:
                        raise ValueError("native panel fetched an operand line twice")
                    operand_addresses[index].add(address)
            else:
                if live.pop(key) != (index, address, is_read):
                    raise ValueError("unmatched native panel completion")
                clocks[index]["end"] = row["tick"]
                busy[index] += row["tick"] - row["start_tick"]
    if live or len(retired) != len(ops):
        raise ValueError("unfinished native panel")
    panel_rows = []
    schedule = {
        row[0]: row[2:]
        for row in (
            list(map(int, line.split()))
            for line in (case / "bundle/schedule.tsv").read_text().splitlines()
        )
    }
    for i, panel in tiles.items():
        clock, ledger = clocks[i], counts[i]
        if ledger["activation", False] or ledger["output", True]:
            raise ValueError("unexpected activation write or result refill")
        if (
            not max((retired[d] for d in schedule[i]), default=0)
            <= released[i]
            <= clock["begin"]
            < clock["end"]
            <= retired[i]
        ):
            raise ValueError("native projection used uncommitted operands or result")
        core = panel.get("core_instance", 0)
        lane_ops = [op for op in ops if op.get("core_instance", 0) == core]
        units = intervals(root / f"ssm.core{core}.swimlane.json", lane_ops)
        units = [u for u in units if u["op_index"] == i]
        signatures = Counter((u["unit"], u["op"], tuple(u["dims"])) for u in units)
        _, hidden = tensors[panel["inputs"][0]]["shape"]
        k_tiles = panel_tiles(hidden, 48)
        expected = {
            ("CUBE", "TMATMUL", (1, 32, 128)): k_tiles,
            ("CUBE", "TMATMUL", (1, 16, 128)): k_tiles,
            ("VEC", "TADD", (48, 1, 64)): k_tiles - 1,
        }
        if dict(signatures) != {k: v for k, v in expected.items() if v}:
            raise ValueError("native lowering lost a split CUBE tile or K reduction")
        panel_rows.append(
            {
                "core": core,
                "hidden": hidden,
                "latency_ticks": latency,
                "preceding_casts": has_casts,
                "data_ticks": clock["end"] - clock["begin"],
                "data_sram_ticks": busy[i],
                "operand_read_beats": ledger["activation", True]
                + ledger["weight", True],
                "native_operand_echo_write_beats": ledger["weight", False],
                "scratch_read_beats": ledger["scratch", True],
                "scratch_write_beats": ledger["scratch", False],
                "output_write_beats": ledger["output", False],
                "cube_ticks": 40
                * sum(u["cycles"] for u in units if u["unit"] == "CUBE"),
                "vec_ticks": 40 * sum(u["cycles"] for u in units if u["unit"] == "VEC"),
            }
        )
    return panel_rows


def model(hidden, latency, diagnostic):
    inputs, scratch, output = panel_beats(hidden, 48)
    ops = []

    def append(kind, beats=()):
        i = len(ops)
        node = {"id": i, "kind": kind, "deps": [i - 1] if i else [], "cores": 1}
        if beats:
            node.update(sram_beats=beats, bytes=sum(n * (r + w) for n, r, w in beats))
        else:
            node.update(shape=[1, hidden, 48], dtype="fp32", per_core_work=True)
        ops.append(node)

    append("sram", inputs)
    append("router_panel_cube")
    if scratch:
        append("sram", scratch)
        append("router_panel_reduce")
    if diagnostic:
        # The preceding long cast leaves three of four SL2 ways dirty.
        # Its final lines are evicted by the projection's input reads.
        append("sram", ((128, 0, min(3 * 64, 4 * hidden * 48 // 128)),))
    append("sram", output)
    summary, trace = simulate(
        {"operations": ops, "hardware": {"sram_first_ticks": latency}}
    )
    if not summary["drained"]:
        raise ValueError("analytic split panel did not drain")
    units = {
        e["kind"]: e["end_tick"] - e["start_tick"]
        for e in trace
        if e["kind"].startswith("router_panel")
    }
    return summary["model_ticks"], units


def score(row):
    hidden, latency = row["hidden"], row["latency_ticks"]
    (inputs, scratch, output) = panel_beats(hidden, 48)
    scratch_reads, scratch_writes = scratch[0][1:] if scratch else (0, 0)
    echo_beats = min(3 * 64, 4 * hidden * 48 // 128) if row["preceding_casts"] else 0
    if (
        row["operand_read_beats"] != inputs[0][1]
        or row["output_write_beats"] != output[0][2]
        or row["native_operand_echo_write_beats"] != echo_beats
        or row["scratch_read_beats"] > scratch_reads
        or row["scratch_write_beats"] < scratch_writes
    ):
        raise ValueError(
            "native panel ledger disagrees with operand, result or scratch bounds"
        )
    diagnostic, units = model(hidden, latency, row["preceding_casts"])
    production, _ = model(hidden, latency, False)
    error = diagnostic / row["data_ticks"] - 1
    if (
        abs(error) >= 0.1
        or units.get("router_panel_cube") != row["cube_ticks"]
        or units.get("router_panel_reduce", 0) != row["vec_ticks"]
    ):
        raise ValueError("split panel exceeds the native timing tolerance")
    return dict(
        row,
        diagnostic_ticks=diagnostic,
        signed_error=error,
        production_ticks=production,
        production_vs_native_raw=production / row["data_ticks"] - 1,
        modeled_scratch_read_beats=scratch_reads,
        modeled_scratch_write_beats=scratch_writes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    rows = [
        score(row)
        for case in ("split-tp8", "split5120", "clean-tp8-final")
        for latency in (660, 1320)
        for row in native_panels(args.root / case, latency)
    ]
    training = [
        score(row)
        for latency in (660, 1320)
        for row in native_panels(args.root / "split1024", latency)
    ]
    save(
        args.root / "score.json",
        {
            "scope": "Local panel data request to last SRAM completion",
            "calibration": training,
            "cases": rows,
        },
    )
