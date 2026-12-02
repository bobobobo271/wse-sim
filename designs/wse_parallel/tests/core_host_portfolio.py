"""Measure a deduplicated, complete native-kernel corpus and its event models.

This corpus covers configurations, not all repeated calls in a decode. Native
callbacks execute real instructions; fast models execute their SRAM and compute
events. Preparation, file I/O and native initialization are outside both timers.
"""

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from fast_runtime.local_operators import CONTINUOUS_PREFETCH_BEATS, PROFILES
from fast_runtime.router_core import retime_owner_access
from fast_runtime.swiglu import LANES


def read(path):
    return json.loads(Path(path).read_text())


def memory(beats):
    return {"kind": "sram", "name": "local_service", "sram_beats": beats}


def components(case):
    config = case["config"]
    if "phase_components" in config:
        return deepcopy(config["phase_components"])
    op = config["operation"]
    if op["kind"] == "swiglu":
        reads, writes, _ = LANES[op["native_opcode"]]
    elif op["kind"] == "local_core":
        reads, writes, *_ = PROFILES[op["native_opcode"]]
    else:
        raise ValueError(f"missing complete phase for {case['case_id']}")
    return [memory(reads), deepcopy(op), memory(writes)]


def window(base, nodes, latency):
    operations = []
    for i, node in enumerate(nodes):
        op = {
            **node,
            "id": i,
            "deps": [i - 1] if i else [],
            "card": 0,
            "core": 0,
            "cores": 1,
        }
        op.pop("buffer_id", None)
        if "sram_beats" in op:
            op["bytes"] = sum(n * (r + w) for n, r, w in op["sram_beats"])
            op["segments"] = 1
        operations.append(retime_owner_access(op, latency))
    return {
        **base,
        "hardware": {**base["hardware"], "sram_first_ticks": latency},
        "operations": operations,
    }


def prepare(args):
    from router_core_accuracy import PHASES

    # Read only one full plan; the inventories carry all other phase geometry.
    plan = read(args.bundle / "plan.json")
    base = {k: plan[k] for k in ("hardware", "cost_parameters")}
    del plan
    cases, composites, inputs = {}, {}, {}
    for path in args.inventory:
        inventory = read(path)
        if not inventory["all_latency_configs_passed"]:
            raise ValueError(f"precision inventory has failures: {path}")
        inputs[str(path.resolve())] = sha(path)
        for row in inventory["stage_configurations"]:
            if row["case_id"] in cases:
                assert cases[row["case_id"]]["config"] == row["config"]
            cases[row["case_id"]] = row
        composites.update(
            (r["case_id"], r) for r in inventory["composite_configurations"]
        )
    covered, entries = set(), {}
    # Continuous programs own their member phases. Never benchmark a panel's
    # native enclosing band against just one fast panel.
    ordered = sorted(
        composites.values(), key=lambda r: -len(r["ordered_stage_configs"])
    )
    for row in ordered:
        members = row["ordered_stage_configs"]
        if len(members) == 1 and members[0] in covered:
            continue
        samples = [
            s
            for s in row["reference"]["samples"]
            if s["reference"].get("seed") == 1059
            and s["reference"].get(
                "latency", s["reference"].get("local_sram_first_ticks")
            )
            == 660
        ]
        if not samples:
            raise ValueError(f"no input-control reference: {row['case_id']}")
        for sample in samples:
            ref = sample["reference"]
            selected = members
            if row["composite"] == "packed_projection":
                selected = [
                    cid
                    for cid in members
                    if cases[cid]["config"]["operation"]["shape"]
                    == [1, ref["k"], ref["n"]]
                    and cases[cid]["config"]["operation"]["packed_dtype"]
                    == ref["dtype"]
                ]
            if row["composite"] == "router":
                names = PHASES[ref["role"]]
                selected = [
                    cid
                    for cid in members
                    if cases[cid]["config"]["operation"]["name"].split(".", 1)[1]
                    in names
                ]
            windows = []
            nodes = []
            is_mhc = row["composite"] in ("mhc.attention", "mhc.ffn")
            for cid in selected:
                case = cases[cid]
                local = components(case)
                op = case["config"]["operation"]
                if is_mhc:
                    if op["native_opcode"] == "mhc-coeff-rms":
                        local.insert(0, memory(CONTINUOUS_PREFETCH_BEATS))
                    count = (
                        op["cores"] if op["native_opcode"] == "mhc-coeff-shard" else 1
                    )
                    windows.extend(window(base, local, 660) for _ in range(count))
                else:
                    nodes.extend(local)
            if not is_mhc:
                windows = [window(base, nodes, 660)]
            predictions = [
                simulate(w, trace_level="off")[0]["model_ticks"] for w in windows
            ]
            estimate = (
                max(predictions[:24]) + sum(predictions[24:])
                if is_mhc
                else predictions[0]
            )
            if estimate != sample["predicted_ticks"]:
                raise ValueError(
                    f"reconstructed program differs from sealed accuracy case "
                    f"{row['case_id']}: {estimate} != {sample['predicted_ticks']}"
                )
            command = ref.get("native_command", ref.get("argv"))
            command = list(command)
            for i in (0, 1, 2):
                command[i] = str(Path(command[i]).resolve())
            key = hashlib.sha256(json.dumps(command[1:]).encode()).hexdigest()[:20]
            if key not in entries:
                stem = command[2]
                entries[key] = {
                    "id": key,
                    "native_command": command,
                    "reference_summary": read(stem + ".summary.json"),
                    "reference_config_sha256": sha(Path(stem + ".core_config.json")),
                    "native_input_manifest_sha256": sha(
                        Path(command[1]) / "manifest.json"
                    ),
                    "windows": windows,
                    "excluded_native_ops": [0, 25] if is_mhc else [0],
                    "prediction_ticks": estimate,
                    "native_ticks": sample["native_ticks"],
                    "stage_ids": [],
                    "composite_ids": [],
                }
            entry = entries[key]
            if entry["prediction_ticks"] != estimate or len(entry["windows"]) != len(
                windows
            ):
                raise ValueError("native program reused for a different fast workload")
            entry["stage_ids"] = sorted(set(entry["stage_ids"]) | set(selected))
            entry["composite_ids"] = sorted(
                set(entry["composite_ids"]) | {row["case_id"]}
            )
            covered.update(selected)
    if covered != cases.keys():
        missing = cases.keys() - covered
        raise ValueError(f"uncovered stage configurations: {sorted(missing)}")
    # Singleton composite IDs covered by their enclosing program remain explicit.
    for row in composites.values():
        if len(row["ordered_stage_configs"]) == 1:
            cid = row["ordered_stage_configs"][0]
            target = next(e for e in entries.values() if cid in e["stage_ids"])
            target["composite_ids"] = sorted(
                set(target["composite_ids"]) | {row["case_id"]}
            )
    if {c for e in entries.values() for c in e["composite_ids"]} != composites.keys():
        raise ValueError("incomplete composite coverage")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "portfolio.json",
        {
            "schema_version": "wse-core-host-portfolio-1",
            "scope": "each distinct complete native reference program once; not full decode invocation multiplicity",
            "inventory_sha256": inputs,
            "stage_configurations": len(cases),
            "composite_configurations": len(composites),
            "entries": sorted(
                entries.values(), key=lambda e: e["reference_summary"]["cycles"]
            ),
        },
    )
    print(
        f"prepared {len(entries)} programs; {len(cases)} stages; {len(composites)} composites"
    )


def run(args):
    portfolio = read(args.output / "portfolio.json")
    portfolio_hash = sha(args.output / "portfolio.json")
    env = {
        **os.environ,
        "WSE_PROBE_DISABLE_SYSTEM_TRACE": "1",
        "WSE_PROBE_HOST_BY_OP": "1",
    }
    completed = []
    for entry in portfolio["entries"]:
        directory = args.output / entry["id"]
        result_path = directory / "timing.json"
        if result_path.exists():
            result = read(result_path)
            if result["probe_sha256"] != sha(args.binary):
                raise ValueError("resume binary differs")
            if len(result["samples"]) != args.samples or any(
                s["fast_repeats"] != args.fast_repeats for s in result["samples"]
            ):
                raise ValueError(
                    "resume sample count differs; use a fresh output directory"
                )
            if result["portfolio_sha256"] != portfolio_hash:
                raise ValueError("resume portfolio differs")
            completed.append(result)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        samples = []
        for repeat in range(args.samples):
            stem = directory / f"sample{repeat}"
            command = [
                str(args.binary.resolve()),
                entry["native_command"][1],
                str(stem.resolve()),
                *entry["native_command"][3:],
            ]
            # One native process owns all cores in this program. Runs are serial.
            begin = time.perf_counter()
            with stem.with_suffix(".log").open("w") as stream:
                subprocess.run(
                    command,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            process_seconds = time.perf_counter() - begin
            if read(stem.with_suffix(".summary.json")) != entry["reference_summary"]:
                raise ValueError(f"native outputs/statistics changed: {entry['id']}")
            if (
                sha(stem.with_suffix(".core_config.json"))
                != entry["reference_config_sha256"]
            ):
                raise ValueError("native core configuration changed")
            profile = read(stem.with_suffix(".host_profile.json"))
            core_ns = sum(
                r["work_ns"] + r["xfer_ns"]
                for r in profile["rows"]
                if r["op_index"] not in entry["excluded_native_ops"]
            )
            if core_ns <= 0:
                raise ValueError("empty native operation timing")
            for w in entry["windows"]:
                simulate(w, trace_level="off")
            begin = time.perf_counter()
            for _ in range(args.fast_repeats):
                for w in entry["windows"]:
                    simulate(w, trace_level="off")
            fast = (time.perf_counter() - begin) / args.fast_repeats
            sample = {
                "native_core_callback_seconds": core_ns / 1e9,
                "native_soc_seconds": profile["soc_xfer_ns"] / 1e9,
                "native_loop_seconds": read(stem.with_suffix(".scheduler.json"))[
                    "host_simulation_seconds"
                ],
                "native_process_seconds": process_seconds,
                "fast_event_seconds": fast,
                "fast_repeats": args.fast_repeats,
                "native_command": command,
            }
            samples.append(sample)
            write(directory / "partial_samples.json", samples)
        result = {
            "id": entry["id"],
            "portfolio_sha256": portfolio_hash,
            "probe_sha256": sha(args.binary),
            "samples": samples,
            "native_core_median_seconds": statistics.median(
                s["native_core_callback_seconds"] for s in samples
            ),
            "fast_median_seconds": statistics.median(
                s["fast_event_seconds"] for s in samples
            ),
        }
        result["speedup"] = (
            result["native_core_median_seconds"] / result["fast_median_seconds"]
        )
        write(result_path, result)
        completed.append(result)
        print(
            f"PASS {len(completed)}/{len(portfolio['entries'])} {entry['id']} {result['speedup']:.1f}x",
            flush=True,
        )
    native = sum(r["native_core_median_seconds"] for r in completed)
    fast = sum(r["fast_median_seconds"] for r in completed)
    write(
        args.output / "summary.json",
        {
            "scope": portfolio["scope"],
            "portfolio_sha256": sha(args.output / "portfolio.json"),
            "machine": platform.platform(),
            "python": platform.python_version(),
            "native_core_seconds": native,
            "fast_event_seconds": fast,
            "paired_corpus_speedup": native / fast,
            "target_100x_passed": native / fast >= 100,
            "complete_native_programs": len(completed),
            "stage_configurations": portfolio["stage_configurations"],
            "composite_configurations": portfolio["composite_configurations"],
            "full_decode_multiplicity_speedup": None,
            "timing_boundary": "instrumented core callbacks in active operations versus fast complete compute plus SRAM event windows; native SoC, initialization and file I/O excluded; fast functional oracle excluded",
            "samples_per_native_program": args.samples,
        },
    )


def audit(args):
    """Verify the completed corpus from raw native files, outside host timers."""
    portfolio = read(args.output / "portfolio.json")
    portfolio_hash = sha(args.output / "portfolio.json")
    summary = read(args.output / "summary.json")
    if summary["portfolio_sha256"] != portfolio_hash:
        raise ValueError("summary belongs to another portfolio")
    checked = []
    for entry in portfolio["entries"]:
        directory = args.output / entry["id"]
        timing = read(directory / "timing.json")
        if timing["portfolio_sha256"] != portfolio_hash:
            raise ValueError("sample belongs to another portfolio")
        original = Path(entry["native_command"][2])
        bundle = Path(entry["native_command"][1])
        manifest = bundle / "manifest.json"
        if sha(manifest) != entry["native_input_manifest_sha256"]:
            raise ValueError("native input manifest changed")
        files = read(manifest)["file_sha256"]
        for name, expected in files.items():
            path = (bundle / name).resolve()
            if not path.is_relative_to(bundle.resolve()) or sha(path) != expected:
                raise ValueError(f"native input file changed: {path}")
        expected_outputs = {
            p.name.removeprefix(original.name): sha(p)
            for p in original.parent.glob(original.name + ".core*.bin")
        }
        if not expected_outputs:
            raise ValueError("native reference has no saved numerical output")
        for i, sample in enumerate(timing["samples"]):
            stem = directory / f"sample{i}"
            argv = sample["native_command"]
            if (
                argv[1] != str(bundle)
                or Path(argv[2]) != stem.resolve()
                or argv[3:] != entry["native_command"][3:]
                or sha(Path(argv[0])) != timing["probe_sha256"]
            ):
                raise ValueError("sample command or executable differs")
            result = read(stem.with_suffix(".summary.json"))
            if result != entry["reference_summary"] or not (
                result["numeric_equal"]
                and result["drained"]
                and result["retired_insts"] > 0
                and result["retired_blocks"] > 0
                and result["sent"] == result["received"]
                and not result["stop_code"]
            ):
                raise ValueError("native program did not complete correctly")
            if (
                sha(stem.with_suffix(".core_config.json"))
                != entry["reference_config_sha256"]
            ):
                raise ValueError("core configuration differs")
            outputs = {
                p.name.removeprefix(stem.name): sha(p)
                for p in directory.glob(stem.name + ".core*.bin")
            }
            if outputs != expected_outputs:
                raise ValueError(f"native numerical output differs: {entry['id']}")
            profile = read(stem.with_suffix(".host_profile.json"))
            keys = [(r["core"], r["op_index"]) for r in profile["rows"]]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate host profile operation")
            for core in result["cores"]:
                rows = [r for r in profile["rows"] if r["core"] == core["id"]]
                for field in ("work_calls", "xfer_calls"):
                    if sum(r[field] for r in rows) != core["cycles"]:
                        raise ValueError("missing or duplicated native core edges")
            seconds = (
                sum(
                    r["work_ns"] + r["xfer_ns"]
                    for r in profile["rows"]
                    if r["op_index"] not in entry["excluded_native_ops"]
                )
                / 1e9
            )
            if seconds != sample["native_core_callback_seconds"]:
                raise ValueError("recorded core time differs from raw profile")
        native = statistics.median(
            s["native_core_callback_seconds"] for s in timing["samples"]
        )
        fast = statistics.median(s["fast_event_seconds"] for s in timing["samples"])
        if (
            native != timing["native_core_median_seconds"]
            or fast != timing["fast_median_seconds"]
        ):
            raise ValueError("aggregate timing differs from raw samples")
        checked.append(
            {
                "id": entry["id"],
                "input_files": len(files),
                "output_sha256": expected_outputs,
                "timing_sha256": sha(directory / "timing.json"),
                "native_core_seconds": native,
                "fast_seconds": fast,
            }
        )
    native = sum(r["native_core_seconds"] for r in checked)
    fast = sum(r["fast_seconds"] for r in checked)
    stages = {cid for e in portfolio["entries"] for cid in e["stage_ids"]}
    composites = {cid for e in portfolio["entries"] for cid in e["composite_ids"]}
    if (
        len(checked) != summary["complete_native_programs"]
        or len(stages) != portfolio["stage_configurations"]
        or len(composites) != portfolio["composite_configurations"]
        or native != summary["native_core_seconds"]
        or fast != summary["fast_event_seconds"]
        or native / fast != summary["paired_corpus_speedup"]
    ):
        raise ValueError("summary coverage or timing differs from verified corpus")
    write(
        args.output / "audit.json",
        {
            "passed": True,
            "portfolio_sha256": portfolio_hash,
            "summary_sha256": sha(args.output / "summary.json"),
            "checked_programs": checked,
            "stage_configurations": len(stages),
            "composite_configurations": len(composites),
            "checks": [
                "input file hashes",
                "all saved native output bytes",
                "identical native statistics and core configuration",
                "one Work/Xfer count per native core cycle",
                "host totals recomputed from raw profiles",
                "complete configuration coverage",
            ],
        },
    )
    print(f"audited {len(checked)} complete native programs")


def verify_model(args):
    """Recheck every sealed complete-program prediction after runtime changes."""
    portfolio = read(args.output / "portfolio.json")
    checked = []
    for entry in portfolio["entries"]:
        windows = [
            simulate(window, trace_level="off")[0]["model_ticks"]
            for window in entry["windows"]
        ]
        if 25 in entry["excluded_native_ops"]:
            if len(windows) != 26:
                raise ValueError("mHC requires 24 coefficients, RMS and Sinkhorn")
            ticks = max(windows[:24]) + sum(windows[24:])
        else:
            if len(windows) != 1:
                raise ValueError("unrecognized complete-program composition")
            ticks = windows[0]
        if ticks != entry["prediction_ticks"]:
            raise ValueError(f"sealed prediction changed: {entry['id']}")
        checked.append({"id": entry["id"], "prediction_ticks": ticks})
    import fast_runtime.engine as engine

    runtime = Path(engine.__file__).parent
    write(
        args.output / "model_replay.json",
        {
            "passed": True,
            "scope": "all sealed intrinsic local predictions; no code-overlay or new native execution claim",
            "portfolio_sha256": sha(args.output / "portfolio.json"),
            "runtime_sha256": {p.name: sha(p) for p in sorted(runtime.glob("*.py"))},
            "checked_programs": checked,
            "stage_configurations": portfolio["stage_configurations"],
            "composite_configurations": portfolio["composite_configurations"],
        },
    )
    print(f"PASS {len(checked)} complete-program intrinsic predictions unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "audit", "verify-model"))
    parser.add_argument("--inventory", type=Path, action="append")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--fast-repeats", type=int, default=100)
    args = parser.parse_args()
    if args.samples < 1 or args.fast_repeats < 1:
        parser.error("sample and repeat counts must be positive")
    if args.mode == "prepare" and (not args.bundle or not args.inventory):
        parser.error("prepare requires --bundle and --inventory")
    if args.mode == "run" and not args.binary:
        parser.error("run requires --binary")
    gc.disable()
    {"prepare": prepare, "run": run, "audit": audit, "verify-model": verify_model}[
        args.mode
    ](args)


if __name__ == "__main__":
    main()
