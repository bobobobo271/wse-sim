"""Validate the complete mHC core path, retaining every native projection lane."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from fast_runtime.local_operators import (
    CONTINUOUS_MODEL,
    CONTINUOUS_PREFETCH_BEATS,
    PROFILES,
)
from local_fused_probe import isolate_window
from mhc_graph import coefficient_rms_source, coefficient_shard_source, sinkhorn_source
from packed_shard_accuracy import resident_window
from streamed_attention_accuracy import document, paired


def read(path):
    return json.loads(path.read_text())


def native(path, first_lane, latency, seed=1059):
    validation = read(path / "validation.json")
    root = Path(validation["bundle"])
    manifest = read(root / "manifest.json")
    summary = read(path / "execution.summary.json")
    if not (
        validation["passed"]
        and summary["numeric_equal"]
        and summary["drained"]
        and not summary["stop_code"]
        and summary["retired_insts"]
        and summary["retired_blocks"]
        and summary["sent"] == summary["received"]
        and not summary["runtime_pv_writes"]
        and (
            validation["hidden"],
            validation["seed"],
            validation["first_lane"],
            validation["latency"],
        )
        == (5120, seed, first_lane, latency)
        and sha(root / "manifest.json") == validation["bundle_sha256"]
        and sha(Path(validation["native_command"][0])) == validation["probe_sha256"]
        and sha(path / "execution.core_config.json") == validation["core_config_sha256"]
        and (manifest["hidden"], manifest["seed"], manifest["first_lane"])
        == (5120, seed, first_lane)
        and all(
            sha(root / name) == value for name, value in manifest["file_sha256"].items()
        )
    ):
        raise ValueError(f"invalid complete mHC native reference: {path}")
    physical = manifest["physical_cores"]
    if set(physical) != {0, *((first_lane + i) % 136 for i in range(24))}:
        raise ValueError(
            "mHC reference does not cover its physical coefficient placement"
        )
    cfg = read(path / "execution.core_config.json")
    if (cfg["frequency_hz"], cfg["logical_instances"]) != (
        1_650_000_000,
        len(physical),
    ):
        raise ValueError("mHC reference used a different native core configuration")
    releases, completes, doors, verified = {}, {}, Counter(), set()
    for line in (path / "execution.events.jsonl").open():
        if not line.startswith(
            ('{"kind":"op_', '{"kind":"sram_complete"', '{"kind":"decision_verified"')
        ):
            continue
        row = json.loads(line)
        kind, i, tick = row["kind"], row["op_index"], row["tick"]
        if kind == "op_release":
            if i in releases:
                raise ValueError("duplicate mHC stage launch")
            releases[i] = tick
        elif kind == "op_complete":
            if i in completes:
                raise ValueError("duplicate mHC stage completion")
            completes[i] = tick
        elif kind == "decision_verified":
            verified.add(i)
        elif i in releases and tick > releases[i] and row["storage_tier"] == "doorbell":
            doors[i] += tick - row["start_tick"]
    ids = set(range(1, 28))
    if (
        releases.keys() != ids
        or completes.keys() != ids
        or not set(range(1, 25)) | {27} <= verified
    ):
        raise ValueError("mHC composite missed an executed or checked stage")
    if (
        max(completes[i] for i in range(1, 25)) >= releases[25]
        or completes[25] >= releases[26]
        or completes[26] >= releases[27]
    ):
        raise ValueError("mHC consumer started before its device producer completed")
    windows = {i: completes[i] - releases[i] - doors[i] for i in ids}
    if min(windows.values()) <= 0:
        raise ValueError("invalid native mHC time interval")
    reference = {
        **validation,
        "physical_cores": physical,
        "source_sha256": manifest["source_sha256"],
        "owner_elf_sha256": sha(root / "core0/kernel.elf"),
        "output_sha256": sha(path / "execution.core0.output.bin"),
        "native_gather_adapter_ticks": windows[25],
        "measurement_boundary": "critical core service: max of 24 concurrent projection windows + owner RMS + owner Sinkhorn; native gather adapter/network interval recorded separately",
    }
    return windows, reference


def sinkhorn_context(path):
    """Account transactions by their service window, including prior dirty data.

    IFU fetch can cross a software gate. Transaction op_index is the phase at
    issue, so use completion timestamps to match the measured stage interval.
    This is offline reference analysis, never part of fast simulation.
    """
    mapping = read(path / "reference/mapped_operations.json")
    sink = mapping[-1]["operations"]
    pc_begin, pc_end = sink[0]["pc_begin"], sink[-1]["pc_end"]
    graph = read(path / "origin/graph.json")
    old_data = [
        (t["address"], t["address"] + t["bytes"])
        for t in graph["tensors"]
        if t["bytes"] and t["tensor_id"].startswith("rms_")
    ]
    release = complete = None
    for line in (path / "execution.events.jsonl").open():
        if not line.startswith('{"kind":"op_'):
            continue
        row = json.loads(line)
        if row["op_index"] == 27:
            if row["kind"] == "op_release":
                release = row["tick"]
            elif row["kind"] == "op_complete":
                complete = row["tick"]
    if release is None or complete is None:
        raise ValueError("missing completed Sinkhorn reference window")
    histogram, prefetched = Counter(), set()
    service = doors = previous_writes = 0
    for line in (path / "execution.events.jsonl").open():
        if not line.startswith('{"kind":"sram_complete"'):
            continue
        row = json.loads(line)
        if row["src_id"] != 0:
            continue
        tick, address = row["tick"], row["address"]
        if tick <= release and row["is_read"] and pc_begin <= address < pc_end:
            prefetched.add(address)
        if not release < tick <= complete:
            continue
        duration = tick - row["start_tick"]
        if row["storage_tier"] == "doorbell":
            doors += duration
        else:
            service += duration
            histogram[row["bytes"], row["is_read"]] += 1
            if not row["is_read"] and any(a <= address < b for a, b in old_data):
                previous_writes += 1
    ticks = complete - release - doors
    return {
        "native_ticks": ticks,
        "native_sram_service_ticks": service,
        "native_sram_beats": [(*key, n) for key, n in sorted(histogram.items())],
        "native_residual_cycles": round((ticks - service) / 40),
        "sinkhorn_code_lines_fetched_before_release": len(prefetched),
        "previous_rms_data_writebacks_in_window": previous_writes,
        "code_range": [pc_begin, pc_end],
        "interval_ticks": [release, complete],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "references", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--first-lane", type=int, help="diagnostic subset; omitted for full acceptance"
    )
    args = parser.parse_args()
    plan, cases, composites = all_cases(args.bundle)
    graph = {op["id"]: op for op in plan["operations"]}
    prefetches = {
        (op["name"], op["request"], op["step"], op["layer"]): op["id"]
        for op in graph.values()
        if op["name"].endswith(".sinkhorn.code_prefetch")
    }
    templates = {
        "mhc-coeff-shard": coefficient_shard_source(5120)[0],
        "mhc-coeff-rms": coefficient_rms_source(5120, 1e-20)[0],
        "sinkhorn": sinkhorn_source()[0],
    }
    results, stage_samples, context_cache = {}, {}, {}
    continuous = any(
        op.get("native_opcode") == "sinkhorn-after-rms" for op in graph.values()
    )
    calibration = None
    if continuous:
        calibration_path = args.references / "lane72-cal"
        _, calibration_ref = native(calibration_path, 72, 660, seed=1017)
        calibration = sinkhorn_context(calibration_path)
        reads, writes, cycles, _, _ = PROFILES["sinkhorn-after-rms"]
        expected = sorted((size, bool(r), r + w) for size, r, w in (*reads, *writes))
        observed = sorted(tuple(row) for row in calibration["native_sram_beats"])
        if (
            observed != expected
            or calibration["native_residual_cycles"] != cycles
            or calibration["sinkhorn_code_lines_fetched_before_release"]
            != sum(r for _, r, _ in CONTINUOUS_PREFETCH_BEATS)
            or not calibration["previous_rms_data_writebacks_in_window"]
        ):
            raise ValueError("continuous profile differs from its frozen calibration")
        calibration["reference"] = calibration_ref
    for uid, group in composites.items():
        if group["composite"] not in ("mhc.attention", "mhc.ffn"):
            continue
        members = group["occurrences"][0]["op_ids"]
        stages = [graph[i] for i in members]
        shards = [o for o in stages if o["native_opcode"] == "mhc-coeff-shard"]
        # cyclic_runs emits the zero-based run before the wraparound run.
        first_lane = max(o["core"] for o in shards)
        if args.first_lane is not None and first_lane != args.first_lane:
            continue
        if sum(o["cores"] for o in shards) != 24:
            raise ValueError("mHC projection must cover exactly 24 coefficient lanes")
        samples = []
        controls = [("input", 660, 1059)]
        if (args.references / f"lane{first_lane}-response/validation.json").exists():
            controls.append(("response", 1320, 1059))
        if continuous and first_lane == 72:
            controls.append(("unseen", 1320, 1087))
        for tag, latency, seed in controls:
            windows, ref = native(
                args.references / f"lane{first_lane}-{tag}", first_lane, latency, seed
            )
            if continuous and (
                ref["source_sha256"] != calibration_ref["source_sha256"]
                or ref["output_sha256"] == calibration_ref["output_sha256"]
                or (
                    first_lane == 72
                    and ref["owner_elf_sha256"] != calibration_ref["owner_elf_sha256"]
                )
            ):
                raise ValueError(
                    "continuous input holdout changed code or retained calibration output"
                )
            predictions = {}
            for i, cid in zip(members, group["ordered_stage_configs"], strict=True):
                op = graph[i]
                opcode = op["native_opcode"]
                role = "sinkhorn" if opcode == "sinkhorn-after-rms" else opcode
                source = args.bundle / "composites/ir" / (op["local_witness"] + ".py")
                if sha(source) != hashlib.sha256(templates[role].encode()).hexdigest():
                    raise ValueError(
                        "production mHC body differs from the continuous reference algorithm"
                    )
                phase_ids = (
                    [i + offset for offset in cases[cid]["config"]["phase_members"]]
                    if role != "sinkhorn"
                    else []
                )
                if continuous and role == "mhc-coeff-rms":
                    # Native IFU prefetches the next Sinkhorn body inside the
                    # RMS window. The production prefetch is an explicit event;
                    # include it in this same comparison, not just byte totals.
                    prefetch = prefetches.get(
                        (
                            op["name"].rsplit(".", 1)[0] + ".sinkhorn.code_prefetch",
                            op["request"],
                            op["step"],
                            op["layer"],
                        )
                    )
                    if prefetch is None:
                        raise ValueError(
                            "RMS window omitted its continuous code prefetch"
                        )
                    phase_ids = [prefetch] + phase_ids
                model = (
                    isolate_window(plan, op, graph, latency)
                    if role == "sinkhorn"
                    else resident_window(
                        plan,
                        graph,
                        phase_ids,
                        latency,
                    )
                )
                predicted, _ = simulate(model)
                if (
                    role in predictions
                    and predictions[role] != predicted["model_ticks"]
                ):
                    raise ValueError(
                        "grouped coefficient lanes do not have identical local execution configurations"
                    )
                predictions[role] = predicted["model_ticks"]
                if opcode == "sinkhorn-after-rms":
                    key = (first_lane, tag)
                    if key not in context_cache:
                        context_cache[key] = sinkhorn_context(
                            args.references / f"lane{first_lane}-{tag}"
                        )
                    context = context_cache[key]
                    if context["native_ticks"] != windows[27]:
                        raise ValueError("component and transaction windows disagree")
                    stage_samples.setdefault(cid, {})[key] = paired(
                        context,
                        predicted["model_ticks"],
                        {**ref, "fast_model": CONTINUOUS_MODEL},
                    )
            components = []
            for i in range(1, 28):
                if i == 25:
                    continue
                role = (
                    "mhc-coeff-shard"
                    if i <= 24
                    else "mhc-coeff-rms" if i == 26 else "sinkhorn"
                )
                components.append(
                    {
                        "phase": i,
                        "role": role,
                        "native_ticks": windows[i],
                        "predicted_ticks": predictions[role],
                        "absolute_error_ticks": abs(predictions[role] - windows[i]),
                        "relative_error": predictions[role] / windows[i] - 1,
                    }
                )
            reference_ticks = (
                max(windows[i] for i in range(1, 25)) + windows[26] + windows[27]
            )
            predicted_ticks = sum(predictions.values())
            sample = paired(
                {"native_ticks": reference_ticks, "component_checks": components},
                predicted_ticks,
                ref,
            )
            samples.append(sample)
        result = document(samples, "full_resident_mhc_core_path")
        # A close total must never hide cancellation between inaccurate stages.
        if any(
            abs(c["relative_error"]) >= 0.1
            for sample in samples
            for c in sample["component_checks"]
        ):
            result["status"] = "out_of_tolerance"
        results[uid] = result
    if len(results) != (13 if args.first_lane is None else 1):
        raise ValueError("mHC full-path configuration coverage is incomplete")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "mhc_composite_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "complete_model_coverage": args.first_lane is None,
            "configuration_count": len(results),
            "calibration": calibration,
            "results": {
                cid: document(list(samples.values()), "full_operation")
                for cid, samples in stage_samples.items()
            },
            "composites": results,
        },
    )
    if any(r["status"] != "passed" for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
