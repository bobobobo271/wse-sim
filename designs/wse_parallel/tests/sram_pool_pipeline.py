#!/usr/bin/env python3
"""Controlled placement test: identical ELF/data, HBM spill versus remote SRAM.

Two immutable generated allocations occupy 96 MiB before code. A 4 KiB view
of the first is consumed by a real add. The rest is a declared capacity
fixture, not claimed computation. Both runs use workers1 and SRAM660 ticks.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from generated_input import GeneratedInput
from partition_graph import export
from placement_report import report as memory_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    s = Source()
    s.param("dense_weight", (5120, 4096))
    s.param("other_resident_weight", (1024, 4096))
    s.param("bias", (1, 1024))
    view = s.op("selected", "pl.view(dense_weight, [1, 1024], [0, 0])", (1, 1024))
    s.op("output", f"pl.add({view}, bias)", (1, 1024))
    generated = GeneratedInput("fp32-dyadic-v1", 1017)
    bias = np.arange(1024, dtype=np.float32).reshape(1, 1024) / 32
    expected = np.frombuffer(generated.bytes(4096), dtype="<f4").reshape(1, 1024) + bias
    source = s.render("output", "CardSramPlacement")
    reports = {}
    for policy in ("assigned-core", "card-pool"):
        output = args.output / policy
        origin = output / "frontend/bundle"
        core = origin / "core0"
        GraphLowering(
            pl.parse_program(source),
            args.ssm,
            {
                "dense_weight": generated,
                "other_resident_weight": GeneratedInput("fp32-dyadic-v1", 1018),
                "bias": bias,
            },
            core,
            code_start=128 << 20,
            backing_bytes=192 << 20,
            observations=["output"],
        ).lower()
        (core / "source.py").write_text(source)
        (core / "expected.bin").write_bytes(expected.astype("<f4").tobytes())
        (origin / "backing_bytes.txt").write_text(str(192 << 20) + "\n")
        (origin / "runtime.txt").write_text(
            "scope sram_pool_placement\nmax_cycles 1000000\ntick_limit 40000001\n"
        )
        np.savez(origin / "oracle.npz", output=expected)
        (origin / "decision.json").write_text(
            json.dumps(
                {
                    "precision": "FP32 diagnostic",
                    "model_acceptance": False,
                    "seed": 1017,
                    "layer": "placement_contract",
                    "sram_placement": policy,
                    "device_decision_checks": [
                        {"tensor": "output", "producer": "output"}
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        (origin / "hashes.json").write_text(
            json.dumps(
                {
                    str(f.relative_to(origin)): hashlib.sha256(
                        f.read_bytes()
                    ).hexdigest()
                    for f in origin.rglob("*")
                    if f.is_file()
                },
                indent=2,
            )
            + "\n"
        )
        decision = export(origin, output / "bundle", args.ssm)
        argv = [
            str(args.binary),
            str(output / "bundle"),
            str(output / "execution"),
            "660",
            "1",
            "8",
        ]
        with (output / "run.log").open("w") as log:
            done = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
        if done.returncode:
            raise RuntimeError(f"{policy} native run failed: {done.returncode}")
        memory = memory_report(output)
        summary = json.loads((output / "execution.summary.json").read_text())
        raw = (output / "execution.core0.output.bin").read_bytes()
        reports[policy] = {
            "argv": argv,
            "summary": summary,
            "output_exact": raw == expected.astype("<f4").tobytes(),
            "allocated_capacity_passed": memory["allocated_capacity_passed"],
            "memory_only_core_routers": decision["memory_only_core_routers"],
            "spills": decision["capacity_spills"],
            "elf_sha256": [
                hashlib.sha256(
                    (output / f"bundle/core{i}/kernel.elf").read_bytes()
                ).hexdigest()
                for i in range(8)
            ],
        }
    old, new = reports["assigned-core"], reports["card-pool"]
    passed = all(
        r["output_exact"] and r["allocated_capacity_passed"] and r["summary"]["drained"]
        for r in reports.values()
    )
    passed &= old["elf_sha256"] == new["elf_sha256"]
    passed &= new["memory_only_core_routers"] == [1]
    passed &= old["summary"]["cycles"] > new["summary"]["cycles"]
    result = {"passed": passed, "conditions": __doc__, "runs": reports}
    (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                "cycles": {k: v["summary"]["cycles"] for k, v in reports.items()},
            }
        )
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
