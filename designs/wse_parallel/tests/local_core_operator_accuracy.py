"""Validate local kernel profiles against sealed PyPTO / native SSM pairs."""

import argparse
import json
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from fast_runtime.local_operators import PROFILES, SRAM_DATA_BYTES
from local_fused_probe import benchmark_window, capture_window, isolate_window


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    plan, cases, _ = all_cases(args.bundle)
    lookup = {op["id"]: op for op in plan["operations"]}
    results, benchmarks = {}, {}
    for uid, case in cases.items():
        op = lookup[case["occurrences"][0]["id"]]
        if op["kind"] != "local_core":
            continue
        opcode = op["native_opcode"]
        if opcode == "sinkhorn-after-rms":
            # Its live cache/IFU context is checked by the full mHC reference.
            continue
        role = "mhc" if opcode == "sinkhorn" else f'engram{op["hash_layer"]}'
        reference = args.references / role
        source = args.bundle / "composites/ir" / (op["local_witness"] + ".py")
        source_sha = sha(source)
        reference_elf = sha(reference / "cal/fused/core0/kernel.elf")
        core_config = sha(reference / "cal/execution.core_config.json")
        fit = []
        for phase, seed, latency in (
            ("cal", 1017, 660),
            ("input", 1059, 660),
            ("response330", 1017, 330),
            ("response", 1017, 1320),
            ("response2640", 1017, 2640),
        ):
            root = reference / phase
            validation, summary, native, service, hist = capture_window(root)
            if (
                validation["seed"] != seed
                or validation["local_sram_first_ticks"] != latency
                or validation["operator"]
                != ("mhc" if opcode == "sinkhorn" else "engram")
                or sha(root / "fused/core0/kernel.elf") != reference_elf
                or sha(root / "fused/core0/source.py") != source_sha
                or sha(root / "execution.core_config.json") != core_config
            ):
                raise ValueError(
                    "native/production source, configuration or holdout mismatch"
                )
            if opcode == "engram_hash24" and validation["layer"] != op["hash_layer"]:
                raise ValueError(
                    "Engram native reference uses the other layer's primes"
                )
            candidate = isolate_window(plan, op, lookup, latency)
            simulated, events = simulate(candidate)
            if not simulated["drained"] or len(events) != 3:
                raise ValueError("local cost window did not drain")
            estimate = simulated["model_ticks"]
            row = {
                "test": phase,
                "native_ticks": native,
                "predicted_ticks": estimate,
                "native_core_cycles_equivalent": native / 40,
                "predicted_core_cycles_equivalent": estimate / 40,
                "absolute_error_ticks": abs(estimate - native),
                "relative_error": (estimate - native) / native,
                "native_sram_service_ticks": service,
                "native_requests": [(*key, n) for key, n in sorted(hist.items())],
                "calibration": phase == "cal",
                "reference": validation,
            }
            if phase == "cal":
                reads, writes, cycles, _, _ = PROFILES[opcode]
                expected_hist = {
                    (size, bool(rd)): rd + wr for size, rd, wr in (*reads, *writes)
                }
                regions = (root / "fused/regions.tsv").read_text().splitlines()
                code_pc = json.loads((root / "bundle/workload.json").read_text())[
                    "code_start"
                ]
                local_bytes = sum(
                    int(size)
                    for addr, size, _, _ in map(str.split, regions)
                    if int(addr) != code_pc
                )
                row["native_mapped_local_data_bytes"] = local_bytes
                if (
                    hist != expected_hist
                    or round((native - service) / 40) != cycles
                    or local_bytes != SRAM_DATA_BYTES[opcode]
                ):
                    raise ValueError(
                        "profile constants do not match the frozen calibration"
                    )
            if phase == "input" and args.benchmark:
                if role not in benchmarks:
                    benchmarks[role] = benchmark_window(
                        validation, summary, candidate, args.output / "quiet" / role
                    )
                    row["host_timing"] = benchmarks[role]
                else:
                    row["host_timing_reused_from_identical_kernel"] = role
            fit.append(row)
        if (
            any(
                fit[0]["reference"]["output_sha256"] != v["reference"]["output_sha256"]
                for v in fit[2:]
            )
            or fit[0]["reference"]["output_sha256"]
            == fit[1]["reference"]["output_sha256"]
        ):
            raise ValueError(
                "latency holdout changed data or input holdout failed to vary"
            )
        results[uid] = {
            "name": op["name"],
            "role": role,
            "status": (
                "passed"
                if all(abs(row["relative_error"]) < 0.10 for row in fit)
                else "out_of_tolerance"
            ),
            "measurement_scope": "full_operation",
            "boundary": (
                "All four pre gates, four post gates and the 4x4 Sinkhorn matrix after the RMS-corrected projection; "
                "includes local storage and excludes artificial exit-doorbell service."
                if opcode == "sinkhorn"
                else "Four compressed token IDs to all 24 row IDs; includes local storage and excludes artificial exit-doorbell service."
            ),
            "reference_elf_sha256": reference_elf,
            "pypto_source_sha256": source_sha,
            "reference_core_config_sha256": core_config,
            "fast_model": plan["local_mhc_engram_model"],
            "samples": fit,
        }
    continuous = any(
        op.get("native_opcode") == "sinkhorn-after-rms" for op in lookup.values()
    )
    expected_roles = {"engram1", "engram14"} | (set() if continuous else {"mhc"})
    if (
        len(results) != (2 if continuous else 4)
        or {result["role"] for result in results.values()} != expected_roles
        or set(benchmarks) != (expected_roles if args.benchmark else set())
    ):
        raise ValueError(
            "cold local reference coverage differs from the issued configurations"
        )
    write(
        args.output / "local_core_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "results": results,
            "benchmarks": benchmarks,
        },
    )
    if any(case["status"] != "passed" for case in results.values()):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "references", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="also run fresh host samples; run separately from concurrent accuracy jobs",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
