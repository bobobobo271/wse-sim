"""Pair actual N32 activation lanes with the complete fused SSM program."""

import argparse
from pathlib import Path

from core_operator_inventory import all_cases
from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate


from local_fused_probe import benchmark_window, capture_window, isolate_window


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "calibration", "input-holdout", "response-holdout", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    args = p.parse_args()
    plan, cases, _ = all_cases(args.bundle)
    lookup = {op["id"]: op for op in plan["operations"]}
    results = {}
    for uid, row in cases.items():
        config = row["config"]["operation"]
        if config["kind"] != "swiglu":
            continue
        role = config["native_opcode"]
        case = args.calibration / role
        elf = sha(case / "fused/core0/kernel.elf")
        source_sha = sha(case / "fused/core0/source.py")
        source = args.bundle / f"composites/ir/{role}_swiglu.py"
        if sha(source) != source_sha:
            raise ValueError("production and native SwiGLU PyPTO source are different")
        stage = lookup[row["occurrences"][0]["id"]]
        fits = []
        for label, directory in (
            ("calibration", args.calibration),
            ("different_input", args.input_holdout),
            ("external_response", args.response_holdout),
        ):
            root = directory / role
            validation, summary, native, service, hist = capture_window(root)
            if (
                validation["weighted"] != (role == "expert")
                or validation["columns"] != stage["shape"][-1]
                or sha(root / "fused/core0/kernel.elf") != elf
                or sha(root / "execution.core_config.json")
                != sha(case / "execution.core_config.json")
            ):
                raise ValueError("SwiGLU lane, ELF or core configuration changed")
            candidate = isolate_window(
                plan, stage, lookup, validation["local_sram_first_ticks"]
            )
            predicted, events = simulate(candidate)
            assert predicted["drained"] and len(events) == 3
            fast = predicted["model_ticks"]
            sample = {
                "test": label,
                "native_ticks": native,
                "predicted_ticks": fast,
                "native_core_cycles_equivalent": native / 40,
                "predicted_core_cycles_equivalent": fast / 40,
                "absolute_error_ticks": abs(fast - native),
                "relative_error": (fast - native) / native,
                "native_sram_service_ticks": service,
                "native_requests": [(*k, n) for k, n in sorted(hist.items())],
                "reference": validation,
            }
            if label == "different_input":
                sample["host_timing"] = benchmark_window(
                    validation, summary, candidate, args.output / role
                )
            fits.append(sample)
        if (
            fits[0]["reference"]["seed"] == fits[1]["reference"]["seed"]
            or fits[0]["reference"]["local_sram_first_ticks"]
            != fits[1]["reference"]["local_sram_first_ticks"]
            or fits[0]["reference"]["seed"] != fits[2]["reference"]["seed"]
            or fits[0]["reference"]["local_sram_first_ticks"]
            == fits[2]["reference"]["local_sram_first_ticks"]
        ):
            raise ValueError("SwiGLU holdouts must vary one condition at a time")
        results[uid] = {
            "status": (
                "passed"
                if all(abs(r["relative_error"]) < 0.10 for r in fits[1:])
                else "out_of_tolerance"
            ),
            "measurement_scope": "full_operation",
            "boundary": "One lane with BF16 operands ready in local SRAM to BF16 activation writeback. Artificial exit-doorbell service excluded.",
            "validated_layout": "one continuous N32 output lane replicated over the planned local SRAM banks",
            "reference_elf_sha256": elf,
            "pypto_source_sha256": source_sha,
            "reference_core_config_sha256": sha(case / "execution.core_config.json"),
            "samples": fits,
        }
    if len(results) != 2:
        raise ValueError("expected both actual expert activation configurations")
    args.output.mkdir(parents=True, exist_ok=True)
    write(
        args.output / "swiglu_accuracy.json",
        {
            "source_manifest_sha256": sha(args.bundle / "index.sha256.json"),
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
