"""Native TP24 mHC coefficient projection, real result gather, RMS and Sinkhorn."""

import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pypto import language as pl

from artifact_io import digest, read_array
from fast_runtime.driver import write
from lower_graph import GraphLowering
from mhc_graph import coefficients_composite_source
from mhc_pipeline import reference_mixes
from quant_pipeline import packed_oracle
from tile_codegen import Program


def phase(name):
    match = re.match(r"p(\d\d)_", name)
    if match:
        return int(match[1]) + 1
    return {"gather": 25, "rms": 26, "sink": 27}[name.split("_")[0]]


def build(args):
    source, result, projections = coefficients_composite_source(args.hidden)
    rng = np.random.default_rng(args.seed)
    residual = rng.integers(-7, 8, (4, args.hidden)).astype(np.float32) / 32
    weights = rng.integers(-7, 8, (4 * args.hidden, 24)).astype(np.float32) / 256
    base = rng.integers(-31, 32, (1, 24)).astype(np.float32) / 32
    scale = np.array([[0.25, 0.5, 0.125]], np.float32)
    pre, post, comb = reference_mixes(residual, weights, base, scale)
    expected = np.concatenate((pre, post, comb.reshape(1, 16)), axis=1).astype("<f4")
    coefficients = residual.astype(np.float64).reshape(1, -1) @ weights.astype(
        np.float64
    )
    data = {
        "rms_residual": packed_oracle(residual, "BF16"),
        "gather_buffer": np.zeros((1, 24), np.float32),
        "sink_base": base,
        "sink_scale": scale,
        "sink_out_buffer": np.zeros((1, 24), np.float32),
    }
    for column in range(24):
        data[f"p{column:02d}_residual"] = packed_oracle(residual, "BF16")
        data[f"p{column:02d}_weight"] = weights[:, column : column + 1].copy()
    origin = args.output / "origin"
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        data,
        origin,
        observations=[result, *projections],
        code_start=64 << 20,
        backing_bytes=128 << 20,
    ).lower()
    (origin / "source.py").write_text(source)
    graph = json.loads((origin / "graph.json").read_text())
    # Physical core zero is the request owner. A coefficient shard may share it.
    lanes = [(args.first_lane + i) % 136 for i in range(24)]
    physical = [0, *[lane for lane in lanes if lane != 0]]
    owners = {i + 1: physical.index(lane) for i, lane in enumerate(lanes)}
    owners.update({25: 0, 26: 0, 27: 0})
    reference = args.output / "reference"
    reference.mkdir()
    programs = [
        Program(args.ssm, entry=(64 << 20) + i * (1 << 20))
        for i in range(len(physical))
    ]
    instructions = iter(read_array(origin / "instructions.json"))
    mapping, schedule = [], []
    for key, members in groupby(
        graph["operations"], key=lambda op: phase(op["output"])
    ):
        core = owners[key]
        program = programs[core]
        program.op_id = f"stage{key}_entry"
        program.gate(key)
        stage_ops = []
        for op in members:
            program.op_id = op["op_id"]
            begin = program.entry + len(program.code)
            for pc in range(op["pc_begin"], op["pc_end"], 4):
                row = next(instructions)
                if (row["pc"], row["op_id"]) != (pc, op["op_id"]):
                    raise ValueError(
                        "composite program differs from the source IR lowering"
                    )
                program.word(int(row["word"], 16), row["description"])
            stage_ops.append(
                {**op, "pc_begin": begin, "pc_end": program.entry + len(program.code)}
            )
        program.op_id = f"stage{key}_exit"
        program.gate(key, complete=True)
        deps = [] if key <= 24 else list(range(1, 25)) if key == 25 else [key - 1]
        schedule.append(" ".join(map(str, [key, core, *deps])) + "\n")
        mapping.append(
            {
                "index": key,
                "logical_core": core,
                "physical_core": physical[core],
                "operations": stage_ops,
            }
        )
    tensors = {t["tensor_id"]: t for t in graph["tensors"]}
    regions = []
    for t in graph["tensors"]:
        if t["bytes"]:
            lane = physical[owners[phase(t["tensor_id"])]]
            router = lane // 34 * 40 + lane % 34
            regions.append(
                (t["address"], (t["bytes"] + 255) // 256 * 256, router, "sram")
            )
    loads = defaultdict(list)
    for line in (origin / "initial_memory.tsv").read_text().splitlines():
        address, filename = line.split()
        t = next(
            t for t in graph["tensors"] if t["bytes"] and t["address"] == int(address)
        )
        loads[owners[phase(t["tensor_id"])]].append((address, filename))
    checks = []
    for i, program in enumerate(programs):
        core = reference / f"core{i}"
        core.mkdir()
        program.finish()
        code_bytes = len(program.code)
        reservation = max(1 << 20, (code_bytes + 256 + 65535) // 65536 * 65536)
        if reservation > 1 << 20:
            raise ValueError("mHC composite code exceeds its bounded per-core slot")
        program.save(core)
        for _, filename in loads[i]:
            shutil.copyfile(origin / filename, core / filename)
        (core / "initial_memory.tsv").write_text(
            "".join(f"{address} {filename}\n" for address, filename in loads[i])
        )
        if i == 0:
            output_name, output = result, expected.tobytes()
        else:
            column = next(column for column in range(24) if owners[column + 1] == i)
            output_name = projections[column]
            output = coefficients[:, column : column + 1].astype("<f4").tobytes()
        (core / "expected.bin").write_bytes(output)
        (core / "output_address.txt").write_text(
            str(tensors[output_name]["address"]) + "\n"
        )
        (core / "dump_ranges.tsv").write_text(
            f"{tensors[output_name]['address']} {len(output)} checked_output\n"
        )
        lane = physical[i]
        regions.append(
            (program.entry, reservation, lane // 34 * 40 + lane % 34, "sram")
        )
    for column, projection in enumerate(projections):
        filename = f"coefficient{column}.bin"
        (reference / filename).write_bytes(
            coefficients[:, column : column + 1].astype("<f4").tobytes()
        )
        checks.append(f"{column + 1} {tensors[projection]['address']} {filename}\n")
    (reference / "mixes.bin").write_bytes(expected.tobytes())
    checks.append(f"27 {tensors[result]['address']} mixes.bin 0.000002\n")
    (reference / "decision_checks.tsv").write_text("".join(checks))
    (reference / "schedule.tsv").write_text("".join(schedule))
    (reference / "regions.tsv").write_text(
        "".join(" ".join(map(str, row)) + "\n" for row in sorted(regions))
    )
    (reference / "core_routes.tsv").write_text(
        "".join(
            f"{i} {lane // 34 * 40 + lane % 34}\n" for i, lane in enumerate(physical)
        )
    )
    (reference / "topology.txt").write_text("wse8-line-comb-v1\n")
    (reference / "backing_bytes.txt").write_text(f"{128 << 20}\n")
    (reference / "runtime.txt").write_text(
        "scope mhc_composite\nmax_cycles 12000000\ntick_limit 480000001\nabsolute_tolerance 0.000002\n"
    )
    write(reference / "mapped_operations.json", mapping)
    allocated = defaultdict(int)
    for _, size, router, _ in regions:
        allocated[router] += size
    if max(allocated.values()) > 8_000_000:
        raise ValueError("mHC composite local state exceeds its workspace reservation")
    write(
        reference / "manifest.json",
        {
            "schema_version": "wse-mhc-continuous-composite-1",
            "hidden": args.hidden,
            "seed": args.seed,
            "first_lane": args.first_lane,
            "physical_cores": physical,
            "phase_owners": owners,
            "per_router_allocated_bytes": allocated,
            "source_sha256": digest(origin / "source.py"),
            "control": "24 concurrent BF16-input FP32 projections; completion-gated gather of actual device outputs; owner RMS then twenty Sinkhorn iterations; no reset",
            "file_sha256": {
                str(p.relative_to(reference)): digest(p)
                for p in sorted(reference.rglob("*"))
                if p.is_file()
            },
        },
    )
    return reference, len(physical)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ssm", "binary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--hidden", type=int, choices=(32, 5120), default=5120)
    parser.add_argument("--first-lane", type=int, default=0, choices=range(136))
    parser.add_argument("--seed", type=int, default=1059)
    parser.add_argument("--latency", type=int, default=660)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference, count = build(args)
    if args.build_only:
        return
    command = [
        str(args.binary),
        str(reference),
        str(args.output / "execution"),
        str(args.latency),
        "1",
        str(count),
        "event",
    ]
    with (args.output / "run.log").open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    summary = json.loads((args.output / "execution.summary.json").read_text())
    if not (
        summary["numeric_equal"]
        and summary["drained"]
        and summary["retired_insts"]
        and summary["retired_blocks"]
        and not summary["stop_code"]
        and summary["sent"] == summary["received"]
    ):
        raise ValueError("complete native mHC path failed output, retirement or drain")
    write(
        args.output / "validation.json",
        {
            "passed": True,
            "hidden": args.hidden,
            "seed": args.seed,
            "first_lane": args.first_lane,
            "latency": args.latency,
            "native_command": command,
            "bundle": str(reference.resolve()),
            "bundle_sha256": digest(reference / "manifest.json"),
            "probe_sha256": digest(args.binary),
            "core_config_sha256": digest(args.output / "execution.core_config.json"),
            "summary": summary,
        },
    )


if __name__ == "__main__":
    main()
