"""Run one enclosing native gate around a validated serial PyPTO program."""

from collections import Counter
from itertools import groupby
import json
import os
import shutil
import statistics
import subprocess
import time

from artifact_io import digest, read_array
from fast_runtime.engine import simulate
from tile_codegen import Program
from validate_partition import validate


def build(partition, output, ssm, *, fp32_absolute_tolerance=0, group=None):
    # Validate the source/IR, ELF, placement, and output using the ordinary
    # partition path. Keep the exact origin instructions and local storage.
    validate(partition)
    workload = json.loads((partition / "workload.json").read_text())
    instructions = read_array(partition / "origin/core0/instructions.json")
    operations = workload["operations"]
    if (partition / "core_routes.tsv").read_text() != "0 0\n" or (
        partition / "copies.tsv"
    ).exists():
        raise ValueError("a fused scope requires exactly one local core")
    for line in (partition / "regions.tsv").read_text().splitlines():
        if line.split()[2:] != ["0", "sram"]:
            raise ValueError("fused reference requires local SRAM for all operands")
    check = (partition / "decision_checks.tsv").read_text().splitlines()
    if len(check) != 1:
        raise ValueError("expected one checked fused result")
    producer, address, expected, *declared = check[0].split()
    if int(producer) != operations[-1]["op_index"]:
        raise ValueError("fused decision must be produced by the last operation")
    output.mkdir()
    for filename in (
        "core_routes.tsv",
        "regions.tsv",
        "topology.txt",
        "runtime.txt",
        expected,
        "backing_bytes.txt",
    ):
        if (path := partition / filename).exists():
            shutil.copy2(path, output / filename)
    core = output / "core0"
    core.mkdir()
    for filename in (
        "expected.bin",
        "initial_memory.tsv",
        "output_address.txt",
        "dump_ranges.tsv",
        "source.py",
        "ir.py",
    ):
        shutil.copy2(partition / "core0" / filename, core / filename)
    for line in (core / "initial_memory.tsv").read_text().splitlines():
        _, filename = line.split()
        shutil.copy2(partition / "core0" / filename, core / filename)

    program = Program(ssm, entry=workload["code_start"])
    source_ops = json.loads((partition / "origin/core0/graph.json").read_text())[
        "operations"
    ]
    stream = iter(instructions)
    mapping = []
    schedule = []
    key = group if group is not None else lambda _: None
    for index, (phase, members) in enumerate(groupby(source_ops, key=key), 1):
        schedule.append({"index": index, "phase": phase})
        program.op_id = "fused_entry"
        program.gate(index)
        for op in members:
            begin = program.entry + len(program.code)
            program.op_id = op["op_id"]
            for pc in range(op["pc_begin"], op["pc_end"], 4):
                row = next(stream)
                if (row["pc"], row["op_id"]) != (pc, op["op_id"]):
                    raise ValueError(
                        "fused lowering differs from the origin instruction map"
                    )
                program.word(int(row["word"], 16), row["description"])
            mapping.append(
                dict(op, pc_begin=begin, pc_end=program.entry + len(program.code))
            )
        program.op_id = "fused_exit"
        program.gate(index, complete=True)
    program.finish()
    region = next(
        [int(address), int(size)]
        for address, size, _, _ in map(
            str.split, (partition / "regions.tsv").read_text().splitlines()
        )
        if int(address) == program.entry
    )
    if len(program.code) > region[1]:
        raise ValueError(
            "fused executable exceeds the existing physical code allocation"
        )
    program.save(core)
    (output / "schedule.tsv").write_text(
        "".join(f"{row['index']} 0\n" for row in schedule)
    )
    if declared and fp32_absolute_tolerance:
        raise ValueError("the fused check has two declared tolerances")
    tolerance = fp32_absolute_tolerance or (float(declared[0]) if declared else 0)
    suffix = f" {tolerance:g}" if tolerance else ""
    (output / "decision_checks.tsv").write_text(
        f"{len(schedule)} {address} {expected}{suffix}\n"
    )
    if group is not None:
        (output / "phase_mapping.json").write_text(
            json.dumps(schedule, indent=2) + "\n"
        )
    (output / "mapped_pypto_operations.json").write_text(
        json.dumps(mapping, indent=2) + "\n"
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "source_partition_sha256": digest(partition / "hashes.json"),
                "launch_abi": "sys-wdat-wrsp enclosing each contiguous instruction group",
                "file_sha256": {
                    str(path.relative_to(output)): digest(path)
                    for path in sorted(output.rglob("*"))
                    if path.is_file()
                },
            },
            indent=2,
        )
        + "\n"
    )
    return output


def read(path):
    return json.loads(path.read_text())


def capture_window(case):
    validation = read(case / "validation.json")
    summary = read(case / "execution.summary.json")
    if not (
        (
            validation.get("numeric_exact", False)
            or validation.get("numeric_pass", False)
        )
        and summary["numeric_equal"]
        and summary["drained"]
        and summary["retired_insts"]
        and summary["retired_blocks"]
        and not summary["wire_bytes"]
        and summary["sent"] == summary["received"]
    ):
        raise ValueError("incomplete or nonlocal native reference")
    path = case / "execution.events.jsonl"
    with path.open() as stream:
        events = [
            json.loads(line) for line in stream if line.startswith('{"kind":"op_')
        ]
    (release,) = (e for e in events if e["kind"] == "op_release")
    (commit,) = (e for e in events if e["kind"] == "op_complete")
    local = Counter()
    service = boundary = 0
    with path.open() as stream:
        for line in stream:
            if not line.startswith('{"kind":"sram_complete"'):
                continue
            row = json.loads(line)
            if not release["tick"] < row["tick"] <= commit["tick"]:
                continue
            ticks = row["tick"] - row["start_tick"]
            if row["txn_id"] == commit["txn_id"]:
                boundary += ticks
            else:
                if row["storage_tier"] != "sram" or row["resource_router"] != 0:
                    raise ValueError(
                        "a nonlocal access was found inside the lane window"
                    )
                local[(row["bytes"], row["is_read"])] += 1
                service += ticks
    return (
        validation,
        summary,
        commit["tick"] - release["tick"] - boundary,
        service,
        local,
    )


def isolate_window(plan, stage, lookup, latency):
    (reader,) = (lookup[i] for i in stage["deps"])
    (writer,) = (
        op
        for op in lookup.values()
        if op["deps"] == [stage["id"]] and op["name"] == stage["name"] + ".sram_write"
    )
    stages = []
    for i, op in enumerate((reader, stage, writer)):
        row = {
            **op,
            "id": i,
            "deps": [i - 1] if i else [],
            "card": 0,
            "core": 0,
            "cores": 1,
        }
        if "sram_beats" in row:
            row["bytes"] = sum(n * (r + w) for n, r, w in row["sram_beats"])
            row["segments"] = 1
        stages.append(row)
    return {
        "operations": stages,
        "hardware": {**plan["hardware"], "sram_first_ticks": latency},
        "cost_parameters": plan["cost_parameters"],
    }


def benchmark_window(validation, summary, plan, output):
    output.mkdir(parents=True, exist_ok=True)
    cmd = validation["native_command"][:]
    native_samples, fast_samples = [], []
    env = {**os.environ, "WSE_PROBE_DISABLE_SYSTEM_TRACE": "1"}
    for i in range(4):
        stem = output / f"quiet{i}"
        cmd[2] = str(stem)
        with stem.with_suffix(".log").open("w") as stream:
            subprocess.run(
                cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
            )
        if read(stem.with_suffix(".summary.json")) != summary:
            raise ValueError(f"quiet native benchmark changed reference at {output}")
        native_samples.append(
            read(stem.with_suffix(".scheduler.json"))["host_simulation_seconds"]
        )
        repeat = 100
        begin = time.perf_counter()
        for _ in range(repeat):
            simulate(plan, trace_level="off")
        fast_samples.append((time.perf_counter() - begin) / repeat)
    host = {
        "native_seconds_first_is_warmup": native_samples,
        "fast_seconds_first_is_warmup": fast_samples,
        "native_median_seconds": statistics.median(native_samples[1:]),
        "fast_median_seconds": statistics.median(fast_samples[1:]),
    }
    host["host_speedup"] = host["native_median_seconds"] / host["fast_median_seconds"]
    return host
