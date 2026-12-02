"""Pair native streamed attention phases and end-to-end per-head kernel timing."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime.attention import (
    STREAMED_MODEL,
    STREAMED_WIDTHS,
    phases as attention_phases,
    profile_workspace,
)
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate


def read(path):
    return json.loads(path.read_text())


def native(path):
    validation = read(path / "validation.json")
    summary = read(path / "execution.summary.json")
    reference = Path(validation["bundle"])
    if (
        validation["max_bf16_ulp"] > 1
        or validation["max_fp32_absolute_error"] > 2e-6
        or not summary["numeric_equal"]
        or not summary["drained"]
        or not summary["retired_blocks"]
        or not summary["retired_insts"]
        or summary["stop_code"]
        or summary["sent"] != summary["received"]
        or summary["wire_bytes"]
        or sha(reference / "manifest.json") != validation["bundle_sha256"]
    ):
        raise ValueError(f"incomplete native attention reference at {path}")
    partition = Path(validation.get("source_partition", path / "bundle"))
    code_base = read(partition / "workload.json")["code_start"]
    data_bytes = sum(
        int(size)
        for begin, size, _, _ in (
            line.split()
            for line in (reference / "regions.tsv").read_text().splitlines()
        )
        if int(begin) != code_base
    )
    if data_bytes > profile_workspace(validation["rows"]):
        raise ValueError("attention data allocations exceed the planned lane workspace")
    mapping = reference / "phase_mapping.json"
    phases = (
        {x["index"]: tuple(x["phase"]) for x in read(mapping)}
        if mapping.exists()
        else {1: ("whole", None)}
    )
    expected = (
        [
            (name, offset)
            for name, offset, _ in attention_phases(1, 512, validation["rows"])
        ]
        if validation["scope"] == "phase"
        else [("whole", None)]
    )
    if list(phases.values()) != expected:
        raise ValueError("native phase order differs from the per-head recurrence")
    releases, completes = {}, {}
    service, doors = Counter(), Counter()
    hist = defaultdict(Counter)
    for line in (path / "execution.events.jsonl").open():
        if not line.startswith(('{"kind":"op_', '{"kind":"sram_complete"')):
            continue
        row = json.loads(line)
        i, t = row["op_index"], row["tick"]
        if i not in phases:
            continue
        if row["src_id"] != 0 or row["resource_router"] != 0:
            raise ValueError("the attention window used a different SRAM port")
        kind = row["kind"]
        if kind == "op_release":
            releases[i] = t
        elif kind == "op_complete":
            completes[i] = t
        elif i in releases and releases[i] < t:
            ticks = t - row["start_tick"]
            if row["storage_tier"] == "doorbell":
                doors[i] += ticks
            else:
                service[i] += ticks
                hist[i][row["bytes"], row["is_read"]] += 1
    if releases.keys() != phases.keys() or completes.keys() != phases.keys():
        raise ValueError("one or more native attention phases did not retire")
    observations = {}
    previous = 0
    for i, key in phases.items():
        if not previous <= releases[i] < completes[i] or not doors[i] > 0:
            raise ValueError("invalid native attention phase window")
        previous = completes[i]
        ticks = completes[i] - releases[i] - doors[i]
        observations[key] = {
            "native_ticks": ticks,
            "native_sram_service_ticks": service[i],
            "native_sram_beats": [(*k, n) for k, n in sorted(hist[i].items())],
            "native_residual_cycles": round((ticks - service[i]) / 40),
        }
    return observations, {
        **validation,
        "source_sha256": sha(reference / "core0/source.py"),
        "elf_sha256": sha(reference / "core0/kernel.elf"),
        "numeric_output_sha256": sha(path / "execution.core0.output.bin"),
        "native_sram_allocation_bytes": data_bytes,
        "workspace_bound_bytes": profile_workspace(validation["rows"]),
        "fp32_output_sha256": sha(
            path / "execution.core0.tensor_attention_normalized.bin"
        ),
        "core_config_sha256": sha(path / "execution.core_config.json"),
        "reference_wall_seconds": read(path / "execution.scheduler.json")[
            "host_simulation_seconds"
        ],
    }


def isolate(plan, graph, node_ids, latency):
    # Replay exactly the issued nodes and local transfer geometry per head.
    # In-card KV multicast is a system dependency, outside the local window.
    nodes = []
    for opid in node_ids:
        row = {
            **graph[opid],
            "id": len(nodes),
            "deps": [len(nodes) - 1] if nodes else [],
            "card": 0,
            "core": 0,
            "cores": 1,
        }
        if "sram_beats" in row:
            row["bytes"] = sum(size * (r + w) for size, r, w in row["sram_beats"])
            row["segments"] = 1
        nodes.append(row)
    return {
        "operations": nodes,
        "hardware": {**plan["hardware"], "sram_first_ticks": latency},
        "cost_parameters": plan["cost_parameters"],
    }


def paired(observation, estimate, ref):
    ticks = observation["native_ticks"]
    return {
        **observation,
        "predicted_ticks": estimate,
        "native_core_cycles_equivalent": ticks / 40,
        "predicted_core_cycles_equivalent": estimate / 40,
        "absolute_error_ticks": abs(estimate - ticks),
        "relative_error": (estimate - ticks) / ticks,
        "reference": ref,
    }


def document(samples, scope):
    return {
        "status": (
            "passed"
            if all(abs(row["relative_error"]) < 0.10 for row in samples)
            else "out_of_tolerance"
        ),
        "measurement_scope": scope,
        "samples": samples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "references", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    plan, cases, composites = all_cases(args.bundle)
    graph = {op["id"]: op for op in plan["operations"]}
    results, group_results, references = {}, {}, {}
    for uid, group in composites.items():
        if group["composite"] != "online_attention":
            continue
        occurrence = group["occurrences"][0]
        stages = [graph[i] for i in occurrence["op_ids"]]
        length = stages[0]["attention_length"]
        if (
            length not in STREAMED_WIDTHS
            or plan.get("streamed_attention_model") != STREAMED_MODEL
        ):
            continue
        key = stages[0]["attention_witness"]
        sha_source = sha(args.bundle / "composites" / "ir" / (key + ".py"))
        if length not in references:
            phase, ref = native(
                args.references
                / ("phase128-input" if length == 128 else f"phase{length}")
            )
            if (
                ref["latency"] != 660
                or ref["rows"] != length
                or ref["scope"] != "phase"
                or ref["source_sha256"] != sha_source
                or ref["seed"] != 1059
            ):
                raise ValueError("native phase reference does not match production")
            complete = []
            matched = (
                "rows",
                "seed",
                "source_sha256",
                "core_config_sha256",
                "probe_sha256",
                "numeric_output_sha256",
                "fp32_output_sha256",
            )
            for suffix, latency in (("-base", 660), ("", 1320)):
                full, complete_ref = native(args.references / f"whole{length}{suffix}")
                if (
                    complete_ref["latency"] != latency
                    or complete_ref["scope"] != "whole"
                    or any(ref[field] != complete_ref[field] for field in matched)
                    or (
                        complete
                        and complete[0][1]["elf_sha256"] != complete_ref["elf_sha256"]
                    )
                ):
                    raise ValueError(
                        "complete attention holdout differs in configuration or input"
                    )
                complete.append((full, complete_ref))
            references[length] = phase, ref, complete
        phase, ref, complete = references[length]
        all_ids = []
        for case_id, op in zip(group["ordered_stage_configs"], stages, strict=True):
            layout = cases[case_id]["config"]["phase_members"]
            # The component identifiers are relative to the arithmetic node.
            ids = [op["id"] + delta for delta in layout]
            all_ids.extend(ids)
            phase_key = op["attention_phase"], op["attention_offset"]
            window = isolate(plan, graph, ids, ref["latency"])
            estimation, _ = simulate(window)
            sample = paired(phase[phase_key], estimation["model_ticks"], ref)
            results[case_id] = document([sample], "attention_phase")
        samples = []
        for full, complete_ref in complete:
            window = isolate(plan, graph, all_ids, complete_ref["latency"])
            estimation, _ = simulate(window)
            samples.append(
                paired(full[("whole", None)], estimation["model_ticks"], complete_ref)
            )
        group_results[uid] = document(samples, "full_per_head_attention")
    if not results or not group_results:
        raise ValueError("no validated production attention configurations")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "attention_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "results": results,
            "composites": group_results,
        },
    )
    if any(
        row["status"] != "passed"
        for row in (*results.values(), *group_results.values())
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
