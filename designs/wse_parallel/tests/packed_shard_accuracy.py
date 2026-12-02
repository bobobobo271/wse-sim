"""Bind complete resident packed-shard probes to sealed production kernel phases."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

from core_operator_inventory import all_cases
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from fast_runtime.packed import LOCAL_PACKED_MODEL, LOCAL_PHASES, packed_bytes
from streamed_attention_accuracy import isolate, paired, document


def read(path):
    return json.loads(path.read_text())


def native(path):
    check = read(path / "validation.json")
    summary = read(path / "execution.summary.json")
    root = Path(check["bundle"])
    actual = path / "execution.core0.output.bin"
    if (
        not summary["numeric_equal"]
        or not summary["drained"]
        or summary["stop_code"]
        or not summary["retired_insts"]
        or not summary["retired_blocks"]
        or summary["sent"] != summary["received"]
        or summary["wire_bytes"]
        or actual.read_bytes() != (root / "core0/expected.bin").read_bytes()
        or sha(root / "manifest.json") != check["bundle_sha256"]
    ):
        raise ValueError(f"incomplete native packed shard at {path}")
    mapping = (
        {row["index"]: row["phase"] for row in read(root / "phase_mapping.json")}
        if check["scope"] == "phase"
        else {1: "whole"}
    )
    releases, commits = {}, {}
    hist = defaultdict(Counter)
    service, door = Counter(), Counter()
    for line in (path / "execution.events.jsonl").open():
        if not line.startswith(('{"kind":"op_', '{"kind":"sram_complete"')):
            continue
        row = json.loads(line)
        i, t = row["op_index"], row["tick"]
        if i not in mapping:
            continue
        if row["resource_router"] or row["src_id"]:
            raise ValueError("packed kernel used a different SRAM endpoint")
        kind = row["kind"]
        if kind == "op_release":
            releases[i] = t
        elif kind == "op_complete":
            commits[i] = t
        elif i in releases and t > releases[i]:
            ticks = t - row["start_tick"]
            if row["storage_tier"] == "doorbell":
                door[i] += ticks
            else:
                service[i] += ticks
                hist[i][row["bytes"], row["is_read"]] += 1
    if releases.keys() != mapping.keys() or commits.keys() != mapping.keys():
        raise ValueError("missing native packed phase gates")
    totals, occupied = Counter(), Counter()
    aggregate = defaultdict(Counter)
    for i, phase in mapping.items():
        if not releases[i] < commits[i] or not door[i] > 0:
            raise ValueError("invalid packed phase interval")
        phase = "epilogue" if phase in ("accumulate", "finish") else phase
        occupied[phase] += service[i]
        totals[phase] += commits[i] - releases[i] - door[i]
        aggregate[phase].update(hist[i])
    if totals.keys() != set(LOCAL_PHASES if check["scope"] == "phase" else ("whole",)):
        raise ValueError("unexpected packed phase family")
    graph = read(Path(check["source_partition"]) / "workload.json")
    workspace = sum(
        int(size)
        for line in (root / "regions.tsv").read_text().splitlines()
        for begin, size, _, _ in (line.split(),)
        if int(begin) != graph["code_start"]
    )
    result = {
        phase: {
            "native_ticks": ticks,
            "native_sram_ticks": occupied[phase],
            "native_residual_cycles": round((ticks - occupied[phase]) / 40),
            "native_sram_beats": [
                (*key, n) for key, n in sorted(aggregate[phase].items())
            ],
        }
        for phase, ticks in totals.items()
    }
    return result, {
        **check,
        "numeric_exact": True,
        "output_sha256": sha(actual),
        "source_sha256": sha(root / "core0/source.py"),
        "elf_sha256": sha(root / "core0/kernel.elf"),
        "instruction_bytes": int((root / "core0/code_size.txt").read_text()),
        "core_config_sha256": sha(path / "execution.core_config.json"),
        "allocated_sram_bytes": workspace,
    }


def resident_window(plan, graph, ids, latency):
    """Replay the kernel after the external arena grant and payload arrival."""
    model = isolate(plan, graph, ids, latency)
    for op in model["operations"]:
        if op["kind"] == "sram":
            op.pop("buffer_id", None)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "references", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    plan, cases, composites = all_cases(args.bundle)
    if plan.get("packed_local_model") != LOCAL_PACKED_MODEL:
        raise ValueError("the production bundle does not use the local packed profile")
    graph = {op["id"]: op for op in plan["operations"]}
    snapshots, stages, groups = {}, {}, {}
    for uid, composite in composites.items():
        if composite["composite"] != "packed_projection":
            continue
        ops = [graph[i] for i in composite["occurrences"][0]["op_ids"]]
        if not all(op.get("packed_local_profile") for op in ops):
            continue
        lanes = defaultdict(list)
        for case, op in zip(composite["ordered_stage_configs"], ops, strict=True):
            lanes[op["core"]].append((case, op))
        whole = []
        for shard in lanes.values():
            first = shard[0][1]
            dtype, (_, k, n) = first["packed_dtype"], first["shape"]
            key = f"{dtype}-{k}-{n}"
            if key not in snapshots:
                phase, p = native(args.references / ("phase-" + key))
                full, f = native(args.references / ("whole-" + key))
                fields = (
                    "dtype",
                    "k",
                    "n",
                    "seed",
                    "latency",
                    "probe_sha256",
                    "core_config_sha256",
                    "source_sha256",
                    "output_sha256",
                )
                if (
                    any(p[name] != f[name] for name in fields)
                    or (p["dtype"], p["k"], p["n"], p["seed"], p["latency"])
                    != (dtype, k, n, 1059, 660)
                    or p["scope"] != "phase"
                    or f["scope"] != "whole"
                ):
                    raise ValueError(
                        "native phase and full probe differ in input or configuration"
                    )
                snapshots[key] = phase, p, full, f
            phase, p, full, f = snapshots[key]
            path = args.bundle / "composites/ir" / (first["packed_witness"] + ".py")
            if sha(path) != p["source_sha256"]:
                raise ValueError(
                    "native packed source differs from the production witness"
                )
            if (
                max(p["allocated_sram_bytes"], f["allocated_sram_bytes"])
                > first["packed_lane_allocation_bytes"]
                or max(p["instruction_bytes"], f["instruction_bytes"])
                > plan["hardware"]["memory_plan"]["per_core_code_bytes"]
            ):
                raise ValueError(
                    "native packed shard exceeds reserved staging or code capacity"
                )
            # Another projection's FP4 panels and the tiny intermediate
            # output remain live while this lane uses the shared arena.
            if dtype == "fp4":
                hidden = plan["parameter_shapes"]["dim"]
                inter = plan["parameter_shapes"]["moe_inter_dim"]
                concurrently_live = (
                    2 * packed_bytes(hidden, 32, dtype)
                    if k == inter
                    else packed_bytes(hidden, 32, dtype)
                    + packed_bytes(inter, 64, dtype)
                )
                if (
                    p["allocated_sram_bytes"] + concurrently_live + 256
                    > first["packed_lane_allocation_bytes"]
                ):
                    raise ValueError(
                        "packed arena cannot hold simultaneously live operands"
                    )
            members = []
            for case, op in shard:
                part = [
                    op["id"] + delta for delta in cases[case]["config"]["phase_members"]
                ]
                members.extend(part)
                estimates, _ = simulate(
                    resident_window(plan, graph, part, p["latency"])
                )
                sample = paired(phase[op["packed_phase"]], estimates["model_ticks"], p)
                stages[case] = document([sample], "packed_phase")
            estimates, _ = simulate(resident_window(plan, graph, members, f["latency"]))
            whole.append(paired(full["whole"], estimates["model_ticks"], f))
            if (k, n) == (2304, 32):
                hold_key = "hold-" + key
                if hold_key not in snapshots:
                    change, h = native(args.references / hold_key)
                    fixed = (
                        "seed",
                        "dtype",
                        "k",
                        "n",
                        "scope",
                        "elf_sha256",
                        "probe_sha256",
                        "core_config_sha256",
                        "output_sha256",
                    )
                    if h["latency"] != 1320 or any(
                        h[name] != f[name] for name in fixed
                    ):
                        raise ValueError(
                            "SRAM holdout changed the packed executable or input"
                        )
                    snapshots[hold_key] = change, h
                change, h = snapshots[hold_key]
                estimates, _ = simulate(
                    resident_window(plan, graph, members, h["latency"])
                )
                whole.append(paired(change["whole"], estimates["model_ticks"], h))
        groups[uid] = document(whole, "full_per_shard_projection")
    if len(snapshots) != 8 or not stages or not groups:
        raise ValueError("missing an actual packed expert shard geometry")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "packed_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "results": stages,
            "composites": groups,
        },
    )
    if any(row["status"] != "passed" for row in (*stages.values(), *groups.values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
