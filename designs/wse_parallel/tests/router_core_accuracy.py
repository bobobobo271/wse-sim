"""Pair the production text router's local phases and complete native paths."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

from core_operator_inventory import all_cases
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from fast_runtime.router_core import (
    LOCAL_ROUTER_CALIBRATION,
    OWNER_FETCH_CURVE,
    ROUTER_CORE_MODEL,
    retime_owner_access,
)
from fast_runtime.router_rank import OWNER_SCRATCH_BYTES
from fast_runtime.tp import router_staging
from full_router_pipeline import case as coupled_source
from local_fused_probe import benchmark_window
from router_push_accuracy import run_case
from streamed_attention_accuracy import document, isolate, paired

PHASES = {
    "panel": {
        "activation_fp32": "activation",
        "expand_fp32": "weight",
        "panel": "projection",
    },
    "owner": {
        "logits": "join",
        "sqrt_softplus_bias": "score",
        "top6_normalize": "rank",
    },
}


def read(path):
    return json.loads(path.read_text())


def native(path):
    info = read(path / "validation.json")
    summary = read(path / "execution.summary.json")
    bundle = Path(info["bundle"])
    core = bundle / "core0"
    files = read(bundle / "manifest.json")["file_sha256"]
    core_config = read(path / "execution.core_config.json")
    checks = info["checks_max_abs"]
    expected = (
        {"logits"}
        if info["role"] == "panel"
        else {"router_logits", "resident_ranks", "routing_weights"}
    )
    if (
        not (summary["numeric_equal"] and summary["drained"])
        or summary["stop_code"]
        or summary["wire_bytes"]
        or not summary["retired_insts"]
        or not summary["retired_blocks"]
        or summary["sent"] != summary["received"]
        or (core_config["frequency_hz"], core_config["logical_instances"])
        != (1_650_000_000, 1)
        or checks.keys() != expected
        or info["output_sha256"].keys() != expected
        or any(
            not 0 <= error <= (2e-5 if name == "routing_weights" else 0)
            for name, error in checks.items()
        )
        or any(
            sha(path / f"execution.core0.tensor_{name}.bin") != digest
            for name, digest in info["output_sha256"].items()
        )
        or sha(bundle / "manifest.json") != info["bundle_sha256"]
        or any(sha(bundle / name) != digest for name, digest in files.items())
    ):
        raise ValueError(f"incomplete native router run at {path}")
    phased = info["scope"] == "phase"
    mapping = (
        {row["index"]: row["phase"] for row in read(bundle / "phase_mapping.json")}
        if phased
        else {1: "whole"}
    )
    if list(mapping.values()) != (
        list(PHASES[info["role"]].values()) if phased else ["whole"]
    ):
        raise ValueError("native router phase order differs")
    starts, ends, hist = {}, {}, defaultdict(Counter)
    service, doors = Counter(), Counter()
    with (path / "execution.events.jsonl").open() as rows:
        for line in rows:
            if not line.startswith(('{"kind":"op_', '{"kind":"sram_complete"')):
                continue
            row = json.loads(line)
            i, tick = row["op_index"], row["tick"]
            if i not in mapping:
                continue
            if row["src_id"] or row["resource_router"]:
                raise ValueError("local router required one SRAM endpoint")
            if row["kind"] == "op_release":
                starts[i] = tick
            elif row["kind"] == "op_complete":
                ends[i] = tick
            elif i in starts and starts[i] < tick:
                ticks = tick - row["start_tick"]
                if row["storage_tier"] == "doorbell":
                    doors[i] += ticks
                else:
                    service[i] += ticks
                    hist[i][row["bytes"], row["is_read"]] += 1
    if starts.keys() != mapping.keys() or ends.keys() != mapping.keys():
        raise ValueError("missing router native phase gates")
    observed = {}
    previous = 0
    for i, phase in mapping.items():
        if not previous <= starts[i] < ends[i] or not doors[i] > 0:
            raise ValueError("invalid local router time window")
        previous = ends[i]
        ticks = ends[i] - starts[i] - doors[i]
        observed[phase] = {
            "native_ticks": ticks,
            "native_sram_ticks": service[i],
            "native_residual_cycles": round((ticks - service[i]) / 40),
            "native_sram_beats": [
                (size, hist[i][size, True], hist[i][size, False])
                for size in sorted({size for size, _ in hist[i]})
            ],
        }
    code_base = read(path / "bundle/workload.json")["code_start"]
    return (
        observed,
        {
            **info,
            "input_hashes": {
                name: sha(core / name)
                for row in (core / "initial_memory.tsv").read_text().splitlines()
                for _, name in (row.split(),)
            },
            "source_sha256": sha(core / "source.py"),
            "elf_sha256": sha(core / "kernel.elf"),
            "core_config_sha256": sha(path / "execution.core_config.json"),
            "allocated_sram_bytes": sum(
                int(length)
                for row in (bundle / "regions.tsv").read_text().splitlines()
                for start, length, _, _ in (row.split(),)
                if int(start) != code_base
            ),
            "instruction_bytes": int((core / "code_size.txt").read_text()),
        },
        summary,
    )


def resident_window(plan, graph, ids, latency):
    window = isolate(plan, graph, ids, latency)
    for i, op in enumerate(window["operations"]):
        op.pop("buffer_id", None)
        window["operations"][i] = retime_owner_access(op, latency)
    return window


def match_references(role, root, source):
    fixtures = {}
    fixed = ("core_config_sha256", "source_sha256", "probe_sha256")
    controls = [
        ("fit", "phase", 1017, 660),
        ("phases", "phase", 1059, 660),
        ("phases-hold", "phase", 1059, 1320),
        ("base", "whole", 1059, 660),
        ("hold", "whole", 1059, 1320),
        ("stress", "whole", 1059, 2640),
    ]
    if role == "owner":
        controls.extend(
            (f"fit-{ticks}", "phase", 1017, ticks)
            for ticks, _, _ in OWNER_FETCH_CURVE
            if ticks != 660
        )
        controls.extend(
            (f"phases-latency-{ticks}", "phase", 1059, ticks)
            for ticks in (330, 990, 1980, 2640)
        )
        controls.extend(
            (f"validation-{ticks}", "phase", 1059, ticks) for ticks in (825, 1650, 2310)
        )
    for name, scope, seed, latency in controls:
        path = root / f"{role}-{name}"
        phases, info, _ = fixtures[name] = native(path)
        if (
            tuple(info[k] for k in ("role", "scope", "seed", "latency"))
            != (role, scope, seed, latency)
            or info["source_sha256"] != sha(source)
            or any(info[k] != fixtures["fit"][1][k] for k in fixed)
        ):
            raise ValueError(f"configuration differs in {path}")
        if name == "fit":
            for phase, row in phases.items():
                beats, residual = LOCAL_ROUTER_CALIBRATION[phase]
                if (tuple(row["native_sram_beats"]), row["native_residual_cycles"]) != (
                    beats,
                    residual,
                ):
                    raise ValueError(
                        f"router calibration no longer matches {role}/{phase}"
                    )
        if name.startswith("fit") and role == "owner":
            row = next(row for row in OWNER_FETCH_CURVE if row[0] == latency)
            if (
                tuple(phases[k]["native_sram_beats"][0][1] for k in ("join", "score"))
                != row[1:]
            ):
                raise ValueError("owner fetch curve differs from the calibration trace")
        if name not in ("fit", "phases"):
            keys = ["input_hashes", "output_sha256"]
            if name != "base":
                keys.append("elf_sha256")
            prior = fixtures[
                (
                    "base"
                    if scope == "whole" and name != "base"
                    else "fit" if seed == 1017 else "phases"
                )
            ][1]
            if any(info[key] != prior[key] for key in keys):
                raise ValueError(
                    "router holdout changed more than the intended condition"
                )
    if fixtures["fit"][1]["input_hashes"] == fixtures["phases"][1]["input_hashes"]:
        raise ValueError("router data holdout did not change the inputs")
    return fixtures


def coupled(root, plan):
    diagnostics = []
    for name, layer, latency in (
        ("layer0", 0, 660),
        ("layer4", 4, 660),
        ("layer4-hold", 4, 1320),
    ):
        path = root / name
        source, *_ = coupled_source(1, 1059, 5120, 8, int(layer != 0))
        if (path / "bundle/core0/source.py").read_text() != source:
            raise ValueError("archived coupled ELF is not from the shared router graph")
        result = run_case(path, plan, plan, layer, latency)
        diagnostics.append(
            {
                "site": str(path),
                "layer": layer,
                "sram_first_ticks": latency,
                "production": result["layered_window"]["production"],
                "native": result["native"],
            }
        )
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "references", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    plan, cases, groups = all_cases(args.bundle)
    if (
        plan.get("router_local_model") != ROUTER_CORE_MODEL
        or plan["hardware"]["core_period_ticks"] != 40
    ):
        raise ValueError(
            "the production bundle does not match the resident router profile"
        )
    graph = {op["id"]: op for op in plan["operations"]}
    references = {
        role: match_references(
            role, args.references, args.bundle / f"ir/resident_router_{role}.py"
        )
        for role in PHASES
    }
    allocation_bounds = {
        # BF16 weight is already charged separately as resident storage.
        "panel": router_staging(5120, 384, True) + 5120 * 48 * 2,
        "owner": OWNER_SCRATCH_BYTES,
    }
    for role, fixtures in references.items():
        for _, info, _ in fixtures.values():
            if (
                info["allocated_sram_bytes"] > allocation_bounds[role]
                or info["instruction_bytes"]
                > plan["hardware"]["memory_plan"]["per_core_code_bytes"]
            ):
                raise ValueError(
                    f"{role} router code or data exceeds production storage"
                )
    diagnostics = coupled(args.references, plan)
    results, composites = {}, {}
    wall = {}
    start = perf_counter()
    for uid, group in groups.items():
        if group["composite"] != "router":
            continue
        members = group["occurrences"][0]["op_ids"]
        stages = {
            graph[opid]["name"].split(".", 1)[1]: (cid, opid)
            for cid, opid in zip(group["ordered_stage_configs"], members, strict=True)
        }
        whole = []
        for role, phases in PHASES.items():
            local = references[role]
            ids = []
            for name, phase in phases.items():
                cid, opid = stages[name]
                nodes = [
                    opid + delta for delta in cases[cid]["config"]["phase_members"]
                ]
                ids.extend(nodes)
                samples = []
                for ref_phases, ref_info, _ in local.values():
                    if ref_info["scope"] != "phase" or ref_info["seed"] != 1059:
                        continue
                    estimate, _ = simulate(
                        resident_window(plan, graph, nodes, ref_info["latency"])
                    )
                    samples.append(
                        paired(
                            ref_phases[phase],
                            estimate["model_ticks"],
                            {**ref_info, "phase": phase},
                        )
                    )
                entry = document(samples, "router_phase")
                if results.setdefault(cid, entry) != entry:
                    raise ValueError(
                        "same router phase configuration gave different timing"
                    )
            for fixture in ("base", "hold", "stress"):
                obs, ref, summary = local[fixture]
                model = resident_window(plan, graph, ids, ref["latency"])
                estimate, _ = simulate(model)
                sample = paired(obs["whole"], estimate["model_ticks"], ref)
                if args.benchmark and fixture == "base":
                    if role not in wall:
                        wall[role] = benchmark_window(
                            {"native_command": ref["argv"]},
                            summary,
                            model,
                            args.output / "host" / role,
                        )
                    sample["host_timing"] = wall[role]
                whole.append(sample)
        composites[uid] = document(whole, "full_resident_router")
    if not composites or not results:
        raise ValueError("no production router was paired")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "router_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "core_model": ROUTER_CORE_MODEL,
            "owner_fetch_curve": OWNER_FETCH_CURVE,
            "results": results,
            "composites": composites,
            "coupled_router_diagnostics": diagnostics,
            "host_benchmark": wall,
            "comparison_seconds_including_host_benchmark": perf_counter() - start,
        },
    )
    failed = [
        key
        for key, row in {**results, **composites}.items()
        if row["status"] != "passed"
    ]
    print(f"router phases={len(results)} composites={len(composites)} failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
