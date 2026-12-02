"""Pair real resident Engram projection panels with production timing windows."""

import argparse
from collections import Counter
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime import engram_panel
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from packed_shard_accuracy import native, read, resident_window
from streamed_attention_accuracy import document, paired


def references(root, plan):
    samples, input_hashes, metadata = {}, {}, {}
    for tag, seed, latency in (
        ("fit", 1017, 660),
        ("input", 1059, 660),
        ("response", 1059, 1320),
    ):
        path = root / ("panel-" + tag)
        observation, info = native(path)
        bundle = Path(info["bundle"])
        core = bundle / "core0"
        manifest = read(bundle / "manifest.json")["file_sha256"]
        cfg = read(path / "execution.core_config.json")
        if (
            (info["seed"], info["latency"], info["scope"]) != (seed, latency, "whole")
            or (info["dtype"], info["k"], info["n"], info["bf16_output"])
            != ("fp8", engram_panel.K, engram_panel.N, True)
            or (cfg["logical_instances"], cfg["frequency_hz"]) != (1, 1_650_000_000)
            or any(
                sha(bundle / filename) != value for filename, value in manifest.items()
            )
            or info["probe_sha256"] != sha(Path(info["argv"][0]))
            or info["instruction_bytes"]
            > plan["hardware"]["memory_plan"]["per_core_code_bytes"]
            or info["allocated_sram_bytes"]
            - engram_panel.WEIGHT_BYTES
            - engram_panel.SCALE_BYTES
            + 2 * plan["parameter_shapes"]["dim"] * 5
            > engram_panel.LANE_ARENA_BYTES
            or (core / "expected.bin").stat().st_size != 2 * engram_panel.N
        ):
            raise ValueError(
                "Engram panel did not match the production native footprint"
            )
        input_hashes[tag] = {
            name: sha(core / name)
            for line in (core / "initial_memory.tsv").read_text().splitlines()
            for _, name in (line.split(),)
        }
        metadata[tag] = info
        samples[tag] = observation["whole"], info
    fit, _ = samples["fit"]
    expected = Counter(
        {
            (size, bool(reads)): reads + writes
            for size, reads, writes in (*engram_panel.READS, *engram_panel.WRITES)
        }
    )
    if (
        {(size, is_read): count for size, is_read, count in fit["native_sram_beats"]}
        != expected
        or fit["native_residual_cycles"] != engram_panel.RESIDUAL_CYCLES
        or input_hashes["fit"] == input_hashes["input"]
        or input_hashes["input"] != input_hashes["response"]
        or metadata["fit"]["output_sha256"] == metadata["input"]["output_sha256"]
        or metadata["input"]["output_sha256"] != metadata["response"]["output_sha256"]
        or any(
            len({info[key] for info in metadata.values()}) != 1
            for key in (
                "source_sha256",
                "elf_sha256",
                "probe_sha256",
                "core_config_sha256",
            )
        )
    ):
        raise ValueError(
            "Engram panel holdout changed the executable or an uncontrolled input"
        )
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "references", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    plan, cases, _ = all_cases(args.bundle)
    if plan.get("engram_panel_model") != engram_panel.MODEL:
        raise ValueError("sealed plan must use the resident Engram panel")
    if plan.get("engram_band_context_model"):
        args.output.mkdir(parents=True, exist_ok=True)
        write(
            args.output / "engram_panel_accuracy.json",
            {
                "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
                "results": {},
                "pending": "Continuous first/reuse configurations require engram_band_accuracy.py; cold standalone evidence is not applied.",
            },
        )
        return
    graph = {op["id"]: op for op in plan["operations"]}
    scope = "full_operation"
    native_samples = references(args.references, plan)
    results, calls = {}, Counter()
    for uid, case in cases.items():
        op = graph[case["occurrences"][0]["id"]]
        if op["kind"] != "engram_project_panel":
            continue
        source = args.bundle / "composites/ir" / (op["local_witness"] + ".py")
        ids = [op["id"] + delta for delta in case["config"]["phase_members"]]
        samples = []
        for key in ("input", "response"):
            observation, info = native_samples[key]
            if sha(source) != info["source_sha256"]:
                raise ValueError(
                    "Engram probe executable differs from the issued PyPTO source"
                )
            estimate, _ = simulate(resident_window(plan, graph, ids, info["latency"]))
            samples.append(paired(observation, estimate["model_ticks"], info))
        results[uid] = document(samples, scope)
        for row in case["occurrences"]:
            stage = graph[row["id"]]
            calls[stage["layer"], stage["request"], stage["step"]] += stage["cores"]
    if (
        not results
        or len(calls) != 2 * plan["batch_size"] * plan["decode_steps"]
        or set(calls.values())
        != {5 * plan["parameter_shapes"]["dim"] // engram_panel.N}
    ):
        raise ValueError(
            "native kernel evidence omitted a physical Engram panel launch"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "engram_panel_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "model": engram_panel.MODEL,
            "native_panel_calls": sum(calls.values()),
            "band_scope": "each launch paired; uninterrupted multi-launch band comparison pending",
            "results": results,
        },
    )
    if any(row["status"] != "passed" for row in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
