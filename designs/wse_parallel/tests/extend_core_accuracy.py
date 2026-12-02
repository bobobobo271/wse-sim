"""Compare packed/composite arithmetic and real TP shards with event-cost."""

import argparse
from bisect import bisect_right
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from fast_core_accuracy import ADDRESSES, digest, fixture, save, stream_events
from validate_core_costs import SSM_MODEL, measure
from fast_runtime.engine import simulate

PERIOD = 40
GATE = 0.10


def read(path):
    return json.loads(path.read_text())


def checked_summary(root, cores):
    summary = read(root / "execution.summary.json")
    if not (
        summary["numeric_equal"]
        and summary["drained"]
        and summary["stop_code"] == 0
        and summary["sent"] == summary["received"] > 0
        and all(
            c["retired_insts"] and c["retired_blocks"] for c in summary["cores"][:cores]
        )
    ):
        raise ValueError(f"incomplete SSM execution at {root}")
    return summary


def intervals(path, workload=()):
    """Return native allocation/retirement slices, with PC-to-IR association."""
    starts = [op["pc_begin"] for op in workload]
    if starts != sorted(starts):
        raise ValueError("unsorted PC ranges")
    tracks = {}
    result = []
    for event in stream_events(path):
        ids = event["pid"], event.get("tid")
        if event["ph"] == "M" and event["name"] == "thread_name":
            tracks[ids] = event["args"]["name"]
        if event["ph"] != "X":
            continue
        name = tracks.get(ids, "")
        unit = (
            "CUBE"
            if name.startswith("CUBE_0_BUF")
            else "VEC" if name.startswith("VECTOR_0_SLOT") else None
        )
        if not unit:
            continue
        hint = event.get("args", {}).get("block-hint", "")
        pc = re.search(r"\bBPC (0x[0-9a-fA-F]+)", hint)
        if not pc:
            continue
        pc = int(pc[1], 16)
        pos = bisect_right(starts, pc) - 1
        if workload and (pos < 0 or pc >= workload[pos]["pc_end"]):
            continue
        dims = re.search(r"lb0:(\d+), lb1:(\d+), lb2:(\d+)", hint)
        row = {
            "unit": unit,
            "pc": pc,
            "op": event["name"].split()[-1],
            "start": event["ts"],
            "end": event["ts"] + event["dur"],
            "cycles": event["dur"],
            "dims": list(map(int, dims.groups())) if dims else None,
            "fp32": "FP32" in hint,
        }
        if workload:
            row.update(
                tensor=workload[pos]["output"],
                ir_op=workload[pos]["pypto_op"],
                op_index=workload[pos]["op_index"],
            )
        result.append(row)
    if not result:
        raise ValueError(f"no native execution-unit intervals in {path}")
    return sorted(result, key=lambda row: row["start"])


def active_cycles(blocks):
    total = end = 0
    for block in blocks:
        total += max(0, block["end"] - max(end, block["start"]))
        end = max(end, block["end"])
    return total


def edges(root):
    release, done = {}, {}
    with (root / "execution.events.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            if event["kind"] == "op_release":
                release[event["op_index"]] = event["tick"]
            elif event["kind"] == "op_complete":
                done[event["op_index"]] = event["tick"]
    if (
        not release
        or release.keys() != done.keys()
        or any(done[i] < t for i, t in release.items())
    ):
        raise ValueError(f"missing or reversed release/completion boundaries in {root}")
    return release, done


def operand_returns(root):
    """Measure actual A/B data ready ticks from matched native read responses."""
    pending = {}
    latest = {}
    operands = Counter()
    queued = {}
    peak_wait = Counter()
    just_responses = set()
    with (root / "execution.events.jsonl").open() as source:
        for line in source:
            event = json.loads(line)
            if event["kind"] not in {"request", "sram_queued", "response"}:
                continue
            core, tx = event["src_id"], event["txn_id"]
            addr = event["address"] - (core << 20)
            if not ADDRESSES[0] <= addr < ADDRESSES[2]:
                continue
            key = (core, tx)
            which = "A" if addr < ADDRESSES[1] else "B"
            if event["kind"] == "request" and event["is_read"]:
                if key in pending or key in just_responses:
                    raise ValueError("duplicate outstanding TP operand read")
                pending[key] = which
            elif key in pending and event["kind"] == "sram_queued":
                queued[key] = event["start_tick"] - event["tick"]
            elif key in pending and event["kind"] == "response":
                operand = (core, pending.pop(key))
                operands[operand] += event["bytes"]
                latest[operand] = event["tick"]
                peak_wait[operand] = max(peak_wait[operand], queued.pop(key))
                just_responses.add(key)
    if pending or queued:
        raise ValueError("TP data transaction did not drain")
    return latest, operands, peak_wait


def scores(prediction, reference):
    error = (prediction - reference) / reference
    return {
        "predicted_cycles": prediction,
        "native_cycles": reference,
        "relative_error": error,
        "within_10_percent": abs(error) <= GATE,
    }


def compute_op(kind, shape, dtype="fp32", **extra):
    return {"id": 0, "kind": kind, "shape": shape, "dtype": dtype, **extra}


def stage_cycles(op):
    interval = measure(op, SSM_MODEL)
    return (interval["end_tick"] - interval["start_tick"]) / PERIOD


def lowered_cube_checks(blocks):
    checks = []
    for row in blocks:
        if row["unit"] != "CUBE":
            continue
        if row["op"] != "TMATMUL" or not row["fp32"]:
            raise ValueError(f"unexpected CUBE path: {row}")
        m, n, k = row["dims"]
        predicted = stage_cycles(compute_op("gemm", (m, k, n)))
        checks.append({**row, **scores(predicted, row["cycles"])})
    if not checks:
        raise ValueError("no lowered native FP32 matmul")
    return checks


def composite(case):
    baseline = checked_summary(case, 1)
    capture = checked_summary(case / "trace", 1)
    if baseline["model_ticks"] != capture["model_ticks"]:
        raise ValueError(f"enabling trace changed model time for {case}")
    validation = read(case / "validation.json")
    workload = read(case / "bundle/workload.json")["operations"]
    release, done = edges(case / "trace")
    if set(release) != {op["op_index"] for op in workload}:
        raise ValueError(f"timed operations differ from workload in {case}")
    op_indices = {op["op_id"]: op["op_index"] for op in workload}
    if any(
        done[op_indices[dep]] > release[op["op_index"]]
        for op in workload
        for dep in op["dependencies"]
    ):
        raise ValueError(f"native op release violated a workload dependency in {case}")
    trace = case / "trace/ssm.core0.swimlane.json"
    blocks = intervals(trace, workload)
    cube = lowered_cube_checks(blocks)
    save(case / "trace/core_blocks.json", blocks)
    common = {
        "case": case.name,
        "native_trace_sha256": digest(trace),
        "native_elf_sha256": digest(case / "bundle/core0/kernel.elf"),
        "native_block_count_by_unit": dict(Counter(row["unit"] for row in blocks)),
        "lowered_cube_checks": cube,
        "native_kernel_release_to_complete_cycles": (
            max(done.values()) - min(release.values())
        )
        / PERIOD,
        "native_program_cycles": capture["cores"][0]["cycles"],
        "native_program_traffic": capture["sent"],
        "native_compute_block_union_cycles": active_cycles(blocks),
    }
    if validation.get("weight_dtype"):
        k, n = validation["input_features"], validation["output_features"]
        component = {
            "activation_quant": lambda row: "_activation_" in row["tensor"],
            "weight_decode_and_layout": lambda row: "_weight_" in row["tensor"],
            "projection": lambda row: row["ir_op"] == "tensor.matmul",
            "output_casts": lambda row: row["tensor"]
            in {"expert0_w1_output", "expert0_w1_bf16"},
        }
        dtype = "fp4" if validation["weight_dtype"] == "FP4" else "fp8"
        projected = {
            "activation_quant": stage_cycles(compute_op("quant", (k,), dtype)),
            "packed_gemm": stage_cycles(compute_op("gemm", (1, k, n), dtype)),
        }
        common.update(
            shape={"M": 1, "K": k, "N": n},
            backing_dtype=dtype,
            packed_weight_bytes=validation["weight_packed_bytes"],
            scale_bytes=validation["weight_scale_bytes"],
            planned_compute=projected,
            native_phase_active_cycles={
                label: active_cycles([row for row in blocks if select(row)])
                for label, select in component.items()
            },
        )
    else:
        shape = validation["shape"]
        h, s, d = shape["heads"], shape["selected_kv"], shape["head_dim"]
        projected = {
            "scores": stage_cycles(compute_op("gemm", (h, d, s), "bf16")),
            "softmax_sink": stage_cycles(compute_op("reduction", (h * s,), repeats=6)),
            "values": stage_cycles(compute_op("gemm", (h, s, d), "bf16")),
        }
        starts = {o["output"]: o["op_index"] for o in workload}
        vector_ranges = [
            (
                starts[f"attention_block{i}_dot"],
                starts[f"attention_block{i}_pv"],
            )
            for i in range(len(cube) // 2)
        ]
        common.update(
            shape=shape,
            native_online_blocks=len(cube) // 2,
            planned_compute=projected,
            native_pre_pv_vector_active_cycles=active_cycles(
                [
                    row
                    for row in blocks
                    if row["unit"] == "VEC"
                    and any(lo < row["op_index"] < hi for lo, hi in vector_ranges)
                ]
            ),
        )
    common["declared_cost_vs_native_block_residency"] = scores(
        sum(projected.values()), common["native_compute_block_union_cycles"]
    )
    sensitivity = case / "sram20"
    if sensitivity.is_dir():
        longer = checked_summary(sensitivity, 1)
        rel, end = edges(sensitivity)
        if longer["sent"] != capture["sent"] or rel.keys() != release.keys():
            raise ValueError(f"changed work in SRAM sensitivity case {case}")
        common["sram_first_response_control"] = {
            "first_response_ns": [10, 20],
            "core_program_cycles": [
                capture["cores"][0]["cycles"],
                longer["cores"][0]["cycles"],
            ],
            "kernel_release_to_complete_cycles": [
                common["native_kernel_release_to_complete_cycles"],
                (max(end.values()) - min(rel.values())) / PERIOD,
            ],
        }
    return common


def tp_case(args, root, n, cores, shared_weight_port=False):
    m, k = 16, 32
    rng = np.random.default_rng(1017)
    a = rng.integers(-8, 9, size=(m, k)).astype(np.float32) / 8
    b = rng.integers(-8, 9, size=(k, n)).astype(np.float32) / 8
    per_core, extra = divmod((n + 15) // 16, cores)
    sizes, begin = [], 0
    for core in range(cores):
        width = min(n - begin, 16 * (per_core + (core < extra)))
        sizes.append(width)
        bundle = fixture(
            args,
            root,
            "matmul",
            (m, k, width),
            "BF16",
            core=core,
            operands=(a, b[:, begin : begin + width]),
            gated=True,
        )
        begin += width
    assert begin == n
    (bundle / "topology.txt").write_text("wse8-line-comb-v1\n")
    (bundle / "core_routes.tsv").write_text("".join(f"{c} {c}\n" for c in range(cores)))
    with (bundle / "regions.tsv").open("w") as regions:
        for c in range(cores):
            base = c << 20
            _, b_addr, out_addr = ADDRESSES
            regions.write(f"{base} {b_addr} {c} sram\n")
            regions.write(
                f"{base + b_addr} {out_addr - b_addr} {0 if shared_weight_port else c} sram\n"
            )
            regions.write(f"{base + out_addr} {(1 << 20) - out_addr} {c} sram\n")
    (bundle / "schedule.tsv").write_text(
        "".join(f"{c + 1} {c}\n" for c in range(cores))
    )
    checks = []
    for c in range(cores):
        directory = bundle / f"core{c}"
        address = int((directory / "output_address.txt").read_text())
        name = f"decision{c}.bin"
        (bundle / name).write_bytes((directory / "expected.bin").read_bytes())
        checks.append(f"{c + 1} {address} {name}\n")
    (bundle / "decision_checks.tsv").write_text("".join(checks))
    env = dict(
        os.environ,
        GFSIM_CORE_TRACE_PREFIX=str(root / "ssm"),
        GFSIM_CORE_TRACE_WINDOW="0:10000",
        GFSIM_CORE_TRACE_IDS=",".join(str(c) for c in range(cores)),
    )
    command = [
        str(args.binary),
        str(bundle),
        str(root / "execution"),
        "660",
        "0",
        str(cores),
        "cycle",
    ]
    with (root / "run.log").open("w") as log:
        subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    summary = checked_summary(root, cores)
    release, done = edges(root)
    if len(release) != cores:
        raise ValueError("missing TP releases")
    ready, read_bytes, peak_wait = operand_returns(root)
    groups, outputs = [], []
    for i, width in enumerate(sizes):
        trace = root / f"ssm.core{i}.swimlane.json"
        cube = [row for row in intervals(trace) if row["unit"] == "CUBE"]
        if len(cube) != 1 or cube[0]["op"] != "TMATMUL":
            raise ValueError("TP shard did not run native CUBE")
        row = cube[0]
        if (
            not release[i + 1]
            <= PERIOD * row["start"]
            <= PERIOD * row["end"]
            <= done[i + 1]
        ):
            raise ValueError("TP shard violated gated release/completion")
        output = np.fromfile(
            root / f"execution.core{i}.output.bin", dtype="<f4"
        ).reshape(m, -1)
        outputs.append(output[:, :width])
        operands_ready = max(ready[i, name] for name in ("A", "B"))
        if not release[i + 1] <= operands_ready <= PERIOD * row["start"]:
            raise ValueError("CUBE started before external data was returned")
        groups.append(
            {
                **row,
                "router": i,
                "columns": width,
                "last_A_response_tick": ready[i, "A"],
                "last_B_response_tick": ready[i, "B"],
                "external_ready_to_cube_start_ticks": PERIOD * row["start"]
                - operands_ready,
                "B_read_bytes": read_bytes[i, "B"],
                "B_max_sram_queue_ticks": peak_wait[i, "B"],
                "native_trace_sha256": digest(trace),
                "operation_release_tick": release[i + 1],
                "operation_complete_tick": done[i + 1],
            }
        )
    oracle = (a.astype(np.float64) @ b.astype(np.float64)).astype("<f4")
    if not np.array_equal(np.hstack(outputs), oracle):
        raise ValueError("TP output assembly differs from independent FP64 oracle")

    op = compute_op("gemm", (m, k, n), "bf16", cores=cores)
    fastest = min(row["start"] for row in groups)
    # Paired replay lets real input-ready skew enter as an explicit release.
    launch = [
        compute_op(
            "gemm",
            (m, k, width),
            "bf16",
            core=i,
            release_tick=(row["start"] - fastest) * PERIOD,
        )
        | {"id": i}
        for i, (row, width) in enumerate(zip(groups, sizes, strict=True))
    ]
    replay, markers = simulate(
        {"operations": launch, "cost_parameters": {"core_model": SSM_MODEL}}
    )
    if not replay["drained"] or any(
        event["start_tick"] != launch[event["id"]]["release_tick"] for event in markers
    ):
        raise ValueError("independent lanes introduced extra waiting")
    native_span = max(row["end"] for row in groups) - fastest
    predicted = stage_cycles(op)
    return {
        "shape": [m, k, n],
        "cores": cores,
        "shared_weight_port": shared_weight_port,
        "argv": command,
        "shards": groups,
        "numeric_equal": True,
        "native_validated_retired_insts": summary["retired_insts"],
        "native_launch_skew_cycles": max(row["start"] for row in groups) - fastest,
        "group_cost_vs_slowest_cubes": scores(
            predicted, max(row["cycles"] for row in groups)
        ),
        "synchronous_group_cost_vs_native_span": scores(predicted, native_span),
        "with_reference_ready_times_vs_native_span": scores(
            replay["model_ticks"] / PERIOD, native_span
        ),
        "native_gate_to_all_complete_cycles": (
            max(done.values()) - min(release.values())
        )
        / PERIOD,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--section", choices=("composite", "tp", "all"), default="all")
    args = p.parse_args()
    if args.section in {"tp", "all"}:
        tp = []
        for n in (64, 70):
            for count in (1, 2, 4):
                tp.append(tp_case(args, args.output / f"tp-n{n}-c{count}", n, count))
                print(
                    "tp",
                    n,
                    count,
                    tp[-1]["synchronous_group_cost_vs_native_span"],
                    flush=True,
                )
                save(args.output / "tp_accuracy.json", tp)
        shared = tp_case(
            args, args.output / "tp-n64-c4-shared", 64, 4, shared_weight_port=True
        )
        tp.append(shared)
        save(args.output / "tp_accuracy.json", tp)
        print("tp shared", shared["synchronous_group_cost_vs_native_span"], flush=True)
    if args.section in {"composite", "all"}:
        rows = []
        names = [
            f"linear-{dtype}-k{k}-n64"
            for dtype in ("FP4", "FP8E4M3FN")
            for k in (64, 128)
        ]
        names.extend(f"attention-s{s}" for s in (64, 65, 129))
        for name in names:
            row = composite(args.output / name)
            rows.append(row)
            print(name, row["declared_cost_vs_native_block_residency"], flush=True)
            save(args.output / "composite_accuracy.json", rows)


if __name__ == "__main__":
    main()
