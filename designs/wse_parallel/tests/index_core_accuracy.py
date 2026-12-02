"""Pair index native launches and the continuous packed-score computation."""

import argparse
from collections import Counter
import json
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime import index_native as model
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from local_fused_probe import capture_window
from owner_core_accuracy import HEAD_CONTROLS, evidence
from packed_shard_accuracy import resident_window
from streamed_attention_accuracy import document, paired


def compound(args, plan, lookup, stages):
    width = stages[0]["valid_positions"]
    source = args.bundle / "composites/ir" / f"index_score_reduce_{width}.py"
    samples = []
    same = None
    ids = [stage["id"] + offset for stage in stages for offset in (-1, 0, 1)]
    if [op["native_opcode"] for op in stages] != ["dot", "reduce"] or any(
        stage["valid_positions"] != width for stage in stages
    ):
        raise ValueError("compound index window has mismatched stages")
    for tag, latency in (("input", 660), ("response", 1320)):
        path = args.references / f"score-reduce-{width}" / tag
        info, summary, ticks, service, hist = capture_window(path)
        ref = path / "reference"
        core = ref / "core0"
        manifest = json.loads((ref / "manifest.json").read_text())["file_sha256"]
        output = path / "execution.core0.tensor_reduced_bf16.bin"
        cfg = json.loads((path / "execution.core_config.json").read_text())
        code_base = json.loads((path / "bundle/workload.json").read_text())[
            "code_start"
        ]
        allocated = sum(
            int(size)
            for line in (ref / "regions.tsv").read_text().splitlines()
            for base, size, *_ in (line.split(),)
            if int(base) != code_base
        )
        if (
            allocated > plan["hardware"]["memory_plan"]["per_core_workspace_bytes"]
            or summary["stop_code"]
            or (info["width"], info["seed"], info["latency"]) != (width, 1059, latency)
            or (cfg["logical_instances"], cfg["frequency_hz"]) != (1, 1_650_000_000)
            or sha(ref / "manifest.json") != info["bundle_sha256"]
            or any(sha(ref / f) != value for f, value in manifest.items())
            or sha(source) != sha(core / "source.py")
            or sha(source) != info["source_sha256"]
            or sha(core / "kernel.elf") != info["elf_sha256"]
            or sha(output) != info["output_sha256"]
            or sha(core / "expected.bin") != info["output_sha256"]
            or sha(path / "execution.core_config.json") != info["core_config_sha256"]
            or int((core / "code_size.txt").read_text())
            > plan["hardware"]["memory_plan"]["per_core_code_bytes"]
        ):
            raise ValueError(
                "continuous index native source, output or configuration differs"
            )
        operands = {
            filename: sha(core / filename)
            for line in (core / "initial_memory.tsv").read_text().splitlines()
            for _, filename in (line.split(),)
        }
        fixed = [
            info[k]
            for k in (
                "elf_sha256",
                "source_sha256",
                "core_config_sha256",
                "probe_sha256",
                "output_sha256",
            )
        ]
        if same is None:
            same = operands, fixed
        elif (operands, fixed) != same:
            raise ValueError("continuous index latency holdout changed more than SRAM")
        estimate, _ = simulate(resident_window(plan, lookup, ids, latency))
        samples.append(
            paired(
                {
                    "native_ticks": ticks,
                    "native_sram_service_ticks": service,
                    "native_sram_requests": [
                        [size, "read" if r else "write", n]
                        for (size, r), n in sorted(hist.items())
                    ],
                },
                estimate["model_ticks"],
                {**info, "allocated_sram_bytes": allocated},
            )
        )
    return document(samples, "full_local_score_and_reduce_with_resident_inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "references", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--benchmark-reduce", action="store_true")
    args = parser.parse_args()
    args.benchmark = False
    plan, cases, groups = all_cases(args.bundle)
    if plan.get("index_native_model") != model.MODEL:
        raise ValueError("missing production native index plan")
    lookup = {op["id"]: op for op in plan["operations"]}
    stages, composites = {}, {}
    widths = Counter()
    for uid, case in cases.items():
        op = lookup[case["occurrences"][0]["id"]]
        if op["kind"] != "index_core":
            continue
        role, width = op["native_opcode"], op["valid_positions"]
        stages[uid] = evidence(
            args,
            plan,
            lookup,
            case["config"],
            op,
            args.references / f"{role}-{width}",
            model.RESULTS[role][0],
            {"width": width},
            model.PROFILES[role, width],
            HEAD_CONTROLS,
            shape_only=role == "select-all",
            benchmark=args.benchmark_reduce and (role, width) == ("reduce", 128),
        )
        widths[role, width] += len(case["occurrences"])
    for uid, group in groups.items():
        if group["composite"] == "index_score_reduce":
            ops = [lookup[i] for i in group["occurrences"][0]["op_ids"]]
            composites[uid] = compound(args, plan, lookup, ops)
    if (
        not stages
        or not composites
        or sum(widths.values())
        != sum(op["kind"] == "index_core" for op in lookup.values())
    ):
        raise ValueError("missing production index kernel evidence")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "index_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "coverage": [
                {"role": role, "width": width, "calls": n}
                for (role, width), n in sorted(widths.items())
            ],
            "results": stages,
            "composites": composites,
        },
    )
    if any(
        row["status"] != "passed" for row in (*stages.values(), *composites.values())
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
