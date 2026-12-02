"""Pair complete uninterrupted native Engram bands with issued cost-model phases."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime import engram_panel
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from packed_shard_accuracy import resident_window
from streamed_attention_accuracy import document, paired


def read(path):
    return json.loads(path.read_text())


def native(path, panels, latency, seed=1059):
    validation = read(path / "validation.json")
    reference = Path(validation["bundle"])
    manifest = read(reference / "manifest.json")
    summary = read(path / "execution.summary.json")
    cfg = read(path / "execution.core_config.json")
    graph = read(reference / "core0/graph.json")
    x = next(t for t in graph["tensors"] if t["tensor_id"] == "x")
    if not (
        validation["passed"]
        and summary["numeric_equal"]
        and summary["drained"]
        and not summary["stop_code"]
        and summary["retired_insts"]
        and summary["retired_blocks"]
        and summary["sent"] == summary["received"]
        and not summary["wire_bytes"]
        and not summary["runtime_pv_writes"]
        and (validation["panels"], validation["seed"], validation["latency"])
        == (panels, seed, latency)
        and (manifest["panels"], manifest["seed"]) == (panels, seed)
        and manifest["schema_version"] == "wse-engram-continuous-band-2"
        and x["shape"] == [1, engram_panel.K]
        and cfg["logical_instances"] == 1
        and cfg["frequency_hz"] == 1_650_000_000
        and sha(path / "execution.core_config.json") == validation["core_config_sha256"]
        and sha(Path(validation["native_command"][0])) == validation["probe_sha256"]
        and sha(reference / "manifest.json") == validation["bundle_sha256"]
        and all(
            sha(reference / name) == value
            for name, value in manifest["file_sha256"].items()
        )
        and (path / "execution.core0.output.bin").read_bytes()
        == (reference / "core0/expected.bin").read_bytes()
    ):
        raise ValueError(f"incomplete or mismatched continuous band at {path}")
    checks = [
        line.split()
        for line in (reference / "decision_checks.tsv").read_text().splitlines()
    ]
    if [int(line[0]) for line in checks] != list(range(1, panels + 1)):
        raise ValueError(
            "every panel must have an independent completion-time output check"
        )
    if len({sha(reference / line[2]) for line in checks}) != panels:
        raise ValueError("distinct resident weight banks must produce distinct outputs")
    for i, line in enumerate(checks):
        if (
            int(line[1]) != manifest["output_base"] + i * manifest["output_stride"]
            or (path / f"execution.core0.panel{i}.bin").read_bytes()
            != (reference / line[2]).read_bytes()
        ):
            raise ValueError(
                "panel output was not retained until whole-band completion"
            )
    regions = [
        tuple(map(int, line.split()[:2]))
        for line in (reference / "regions.tsv").read_text().splitlines()
    ]
    local_bytes = sum(size for address, size in regions if address < 32 << 20)
    arena_bytes = (
        local_bytes
        - panels * (engram_panel.WEIGHT_BYTES + engram_panel.SCALE_BYTES)
        + 2 * 5120 * 5
    )
    code_reservation = sum(size for address, size in regions if address >= 32 << 20)
    if arena_bytes > engram_panel.LANE_ARENA_BYTES or code_reservation > 3_200_000:
        raise ValueError("continuous native band exceeds the production allocation")
    releases, completes, doors = {}, {}, Counter()
    window_doors = Counter()
    window_service, window_hist = Counter(), defaultdict(Counter)
    service = 0
    hist = Counter()
    for line in (path / "execution.events.jsonl").open():
        if not line.startswith(('{"kind":"op_', '{"kind":"sram_complete"')):
            continue
        row = json.loads(line)
        kind, i, tick = row["kind"], row["op_index"], row["tick"]
        if kind == "op_release":
            if i in releases:
                raise ValueError("duplicate band panel release")
            releases[i] = tick
        elif kind == "op_complete":
            if i in completes:
                raise ValueError("duplicate band panel completion")
            completes[i] = tick
        elif releases and i in releases and tick > releases[1]:
            if row["src_id"] or row["resource_router"]:
                raise ValueError("band reference used a nonlocal SRAM service")
            duration = tick - row["start_tick"]
            if row["storage_tier"] == "doorbell":
                doors[i] += duration
                if tick > releases[i]:
                    window_doors[i] += duration
            elif i not in completes:
                service += duration
                hist[row["bytes"], row["is_read"]] += 1
                if tick > releases[i]:
                    window_service[i] += duration
                    window_hist[i][row["bytes"], row["is_read"]] += 1
    expected = set(range(1, panels + 1))
    if releases.keys() != expected or completes.keys() != expected:
        raise ValueError("continuous native band did not execute its complete loop")
    for i in range(1, panels + 1):
        if not releases[i] < completes[i] or (
            i > 1 and not completes[i - 1] < releases[i]
        ):
            raise ValueError(
                "scratch reuse occurred before the previous panel completed"
            )
    # Keep scalar inter-panel control and state effects. Remove only artificial
    # software doorbell service, using its observed service begin/end timestamps.
    ticks = completes[panels] - releases[1] - sum(doors.values())
    observation = {
        "native_ticks": ticks,
        "native_sram_service_ticks": service,
        "native_sram_requests": [
            [size, "read" if is_read else "write", count]
            for (size, is_read), count in sorted(hist.items())
        ],
        "panel_windows": [
            {
                "panel": i,
                "release_tick": releases[i],
                "complete_tick": completes[i],
                "native_ticks": completes[i] - releases[i] - window_doors[i],
                "native_sram_service_ticks": window_service[i],
                "native_sram_beats": [
                    (*key, n) for key, n in sorted(window_hist[i].items())
                ],
                "native_residual_cycles": round(
                    (completes[i] - releases[i] - window_doors[i] - window_service[i])
                    / 40
                ),
            }
            for i in range(1, panels + 1)
        ],
    }
    return observation, {
        **validation,
        "source_sha256": sha(reference / "core0/source.py"),
        "elf_sha256": sha(reference / "core0/kernel.elf"),
        "output_sha256": sha(path / "execution.core0.output.bin"),
        "instruction_bytes": manifest["code_bytes"],
        "arena_bytes_including_parameter_padding": arena_bytes,
        "code_reservation_bytes": code_reservation,
        "retained_state": "one core instance, one reusable ELF and scratch allocation, distinct resident weights, no reset or host runtime writes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "references", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    plan, cases, composites = all_cases(args.bundle)
    graph = {op["id"]: op for op in plan["operations"]}
    if plan.get("engram_panel_model") != engram_panel.MODEL:
        raise ValueError("production bundle does not use the resident panel model")
    results, stage_samples = {}, defaultdict(dict)
    continuous = bool(plan.get("engram_band_context_model"))
    calibration = None
    if continuous:
        calibration, calibration_ref = native(
            args.references / "band6-cal", 6, 660, seed=1017
        )
        for index in range(3):
            observed = calibration["panel_windows"][index]
            reads, writes, cycles = engram_panel.profile(engram_panel.context(index))
            expected = sorted((n, bool(r), r + w) for n, r, w in (*reads, *writes))
            if (
                sorted(tuple(row) for row in observed["native_sram_beats"]) != expected
                or observed["native_residual_cycles"] != cycles
            ):
                raise ValueError(
                    "Engram context profile differs from its frozen calibration"
                )
        calibration["reference"] = calibration_ref
    for uid, group in composites.items():
        if group["composite"] != "engram_projection_band":
            continue
        members = group["occurrences"][0]["op_ids"]
        panels = len(members)
        if panels not in (5, 6):
            raise ValueError("unexpected production panel count")
        ids = []
        for stage, case in zip(members, group["ordered_stage_configs"], strict=True):
            ids.extend(
                stage + delta for delta in cases[case]["config"]["phase_members"]
            )
        samples, controls = [], []
        tests = [("input", 660, 1059), ("response", 1320, 1059)]
        if continuous and panels == 5:
            tests.append(("unseen", 1320, 1087))
        for tag, latency, seed in tests:
            observation, info = native(
                args.references / f"band{panels}-{tag}", panels, latency, seed
            )
            source = (
                args.bundle
                / "composites/ir"
                / (graph[members[0]]["local_witness"] + ".py")
            )
            if sha(source) != info["source_sha256"]:
                raise ValueError(
                    "continuous reference differs from issued PyPTO panel body"
                )
            if continuous and (
                info["source_sha256"] != calibration_ref["source_sha256"]
                or info["output_sha256"] == calibration_ref["output_sha256"]
                or (panels == 6 and info["elf_sha256"] != calibration_ref["elf_sha256"])
            ):
                raise ValueError(
                    "Engram input control changed code or reused calibration outputs"
                )
            prediction, events = simulate(resident_window(plan, graph, ids, latency))
            if len(events) != panels * 3:
                raise ValueError(
                    "a continuous panel lost its read/compute/write window"
                )
            by_id = {event["id"]: event for event in events}
            components = []
            for panel, window in enumerate(observation["panel_windows"]):
                nodes = [by_id[3 * panel + j] for j in range(3)]
                ticks = max(e["end_tick"] for e in nodes) - min(
                    e["start_tick"] for e in nodes
                )
                components.append(
                    {
                        "panel": panel + 1,
                        "native_ticks": window["native_ticks"],
                        "predicted_ticks": ticks,
                        "absolute_error_ticks": abs(ticks - window["native_ticks"]),
                        "relative_error": ticks / window["native_ticks"] - 1,
                    }
                )
                if continuous:
                    cid = group["ordered_stage_configs"][panel]
                    stage_samples[cid][panels, tag, panel] = paired(
                        {**window, "test": f"band{panels}/{tag}/panel{panel + 1}"},
                        ticks,
                        {**info, "fast_model": engram_panel.CONTEXT_MODEL},
                    )
            observation["component_checks"] = components
            samples.append(paired(observation, prediction["model_ticks"], info))
            controls.append(info)
        for key in (
            "source_sha256",
            "elf_sha256",
            "probe_sha256",
            "core_config_sha256",
            "output_sha256",
        ):
            if controls[0][key] != controls[1][key]:
                raise ValueError(
                    "external latency control changed the reference program or data"
                )
            if (
                len(controls) > 2
                and key != "output_sha256"
                and controls[0][key] != controls[2][key]
            ):
                raise ValueError(
                    "fresh input control changed executable or core configuration"
                )
        if (
            len(controls) > 2
            and controls[0]["output_sha256"] == controls[2]["output_sha256"]
        ):
            raise ValueError("fresh Engram input did not change the checked output")
        results[uid] = document(samples, "full_continuous_resident_projection_band")
        if any(
            abs(component["relative_error"]) >= 0.1
            for sample in samples
            for component in sample["component_checks"]
        ):
            results[uid]["status"] = "out_of_tolerance"
    if len(results) != 2:
        raise ValueError("missing a distinct Engram band configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "engram_band_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "model": engram_panel.MODEL,
            "calibration": calibration,
            "results": {
                cid: document(list(samples.values()), "full_operation")
                for cid, samples in stage_samples.items()
            },
            "composites": results,
        },
    )
    if any(row["status"] != "passed" for row in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
