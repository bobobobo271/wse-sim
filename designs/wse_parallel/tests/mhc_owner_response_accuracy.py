"""Hold native mHC ELF/data/core fixed; test unseen SRAM response latencies."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import subprocess
import time

from fast_runtime.driver import sha, write
from fast_runtime.engine import simulate
from local_fused_probe import capture_window


def read(path):
    return json.loads(path.read_text())


def memory_footprint(path):
    result = Counter()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "sram_complete" and row["storage_tier"] == "sram":
                result[row["address"], row["bytes"], row["is_read"]] += 1
    return result


def histogram_rows(histogram):
    return [
        {"bytes": size, "is_read": read, "count": n}
        for (size, read), n in sorted(histogram.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    portfolio = read(args.portfolio)
    rows = []
    seen = set()
    for entry in portfolio["entries"]:
        windows = entry["windows"]
        if len(windows) != 1:
            continue
        kernels = [
            o
            for o in windows[0]["operations"]
            if o.get("native_opcode") in ("mhc-pre", "mhc-post")
        ]
        if not kernels:
            continue
        (kernel,) = kernels
        reference = Path(entry["native_command"][1])
        manifest = read(reference / "manifest.json")
        assert sha(reference / "manifest.json") == entry["native_input_manifest_sha256"]
        for name, digest in manifest["file_sha256"].items():
            assert sha(reference / name) == digest
        baseline = read(reference.parent / "validation.json")
        case = kernel["native_opcode"], reference.parent.name
        assert case in {
            ("mhc-pre", "input"),
            ("mhc-pre", "identity"),
            ("mhc-post", "input"),
        }
        assert case not in seen and baseline["seed"] == 1059
        seen.add(case)
        baseline_footprint = memory_footprint(
            reference.parent / "execution.events.jsonl"
        )
        for latency in (330, 2640):
            root = args.output / entry["id"] / str(latency)
            root.mkdir(parents=True, exist_ok=True)
            command = [
                str(args.binary.resolve()),
                str(reference),
                str(root / "execution"),
                str(latency),
                "1",
                "1",
                "event",
            ]
            begin = time.perf_counter()
            with (root / "run.log").open("w") as log:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            wall = time.perf_counter() - begin
            summary = read(root / "execution.summary.json")
            assert summary["stop_code"] == 0
            assert all(
                summary[key] == entry["reference_summary"][key]
                for key in ("retired_insts", "retired_blocks")
            )
            output_name = (
                "normalized_bf16"
                if kernel["native_opcode"] == "mhc-pre"
                else "updated_bf16"
            )
            output = root / f"execution.core0.tensor_{output_name}.bin"
            assert (
                output.read_bytes() == (reference / "core0/expected.bin").read_bytes()
            )
            assert (
                sha(root / "execution.core_config.json")
                == entry["reference_config_sha256"]
            )
            write(
                root / "validation.json",
                {
                    **baseline,
                    "latency": latency,
                    "native_command": command,
                    "numeric_exact": True,
                    "numeric_pass": True,
                    "output_sha256": sha(output),
                    "probe_sha256": sha(args.binary),
                    "core_config_sha256": sha(root / "execution.core_config.json"),
                },
            )
            _, _, native_ticks, _, histogram = capture_window(root)
            window = copy.deepcopy(windows[0])
            window["hardware"]["sram_first_ticks"] = latency
            fast, _ = simulate(window, trace_level="off")
            expected_histogram = Counter()
            for op in window["operations"]:
                for size, reads, writes in op.get("sram_beats", []):
                    if reads:
                        expected_histogram[size, True] += reads
                    if writes:
                        expected_histogram[size, False] += writes
            # IFU prefetch may cross the timed release marker as response
            # latency changes. Compare complete address-level work, and retain
            # the window delta instead of assuming identical marker placement.
            footprint = memory_footprint(root / "execution.events.jsonl")
            assert footprint == baseline_footprint
            predicted = fast["model_ticks"]
            error = abs(predicted - native_ticks) / native_ticks
            rows.append(
                {
                    "program_id": entry["id"],
                    "opcode": kernel["native_opcode"],
                    "input_case": reference.parent.name,
                    "seed": baseline["seed"],
                    "sram_first_ticks": latency,
                    "sram_first_ns": latency / 66,
                    "native_ticks": native_ticks,
                    "predicted_ticks": predicted,
                    "native_cycles": native_ticks / 40,
                    "predicted_cycles": predicted / 40,
                    "relative_error": error,
                    "whole_native_sram_accesses": sum(footprint.values()),
                    "whole_native_address_multiset_matches": True,
                    "timed_window_sram_histogram": histogram_rows(histogram),
                    "fast_window_sram_histogram": histogram_rows(expected_histogram),
                    "passed": error < 0.10,
                    "output_sha256": sha(output),
                    "elf_sha256": sha(reference / "core0/kernel.elf"),
                    "native_manifest_sha256": entry["native_input_manifest_sha256"],
                    "retired_insts": summary["retired_insts"],
                    "retired_blocks": summary["retired_blocks"],
                    "native_process_wall_seconds": wall,
                    "native_command": command,
                }
            )
            print(
                kernel["native_opcode"],
                reference.parent.name,
                latency,
                error,
                flush=True,
            )
    assert seen == {
        ("mhc-pre", "input"),
        ("mhc-pre", "identity"),
        ("mhc-post", "input"),
    }
    assert len(rows) == 6
    report = {
        "conditions": "3 complete native programs (pre ordinary/identity and post), fixed seed1059, BF16[4,5120], same sealed ELF/input/core; only external SRAM first-response latency changed to5ns/40ns; no refit; complete op release-to-commit window excluding finisher boundary service",
        "portfolio_sha256": sha(args.portfolio),
        "probe_sha256": sha(args.binary),
        "samples": rows,
        "passed": all(r["passed"] for r in rows),
        "maximum_relative_error": max(r["relative_error"] for r in rows),
        "runtime_sha256": {
            p.name: sha(p)
            for p in Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("fast_runtime")
            .glob("*.py")
        },
        "test_sha256": sha(Path(__file__)),
    }
    write(args.output / "summary.json", report)
    if not report["passed"]:
        raise SystemExit("mHC response sensitivity exceeded10%")


if __name__ == "__main__":
    main()
