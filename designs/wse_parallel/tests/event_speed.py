#!/usr/bin/env python3
"""Paired host timing of one frozen coupled bundle; equality before speedup.

Same ELF, seed/data, core count, service latency and worker count. Compare
schedulers in one binary, or two builds with the same scheduler. One warmup
per variant; AB/BA order alternates. Record process time and simulation-loop
time separately. Every canonical event/output/summary must match.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument(
        "--baseline-binary",
        type=Path,
        help="compare two builds using the same scheduler",
    )
    p.add_argument("--scheduler", choices=["cycle", "event"], default="event")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cores", type=int, default=2)
    p.add_argument("--latency", type=int, default=660)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    records, golden = [], None
    modes = ["baseline", "candidate"] if a.baseline_binary else ["cycle", "event"]
    for repetition in range(-1, a.repeats):
        for mode in modes if repetition % 2 else list(reversed(modes)):
            prefix = a.output / f"{repetition}-{mode}"
            binary = a.baseline_binary if mode == "baseline" else a.binary
            scheduler = a.scheduler if a.baseline_binary else mode
            command = [
                str(binary.resolve()),
                str(a.bundle.resolve()),
                str(prefix),
                str(a.latency),
                str(a.workers),
                str(a.cores),
                scheduler,
            ]
            with prefix.with_suffix(".log").open("w") as log:
                start = time.perf_counter()
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                elapsed = time.perf_counter() - start
            if result.returncode:
                raise RuntimeError(f"{command} failed: see {prefix}.log")
            artifacts = [
                Path(str(prefix) + ".events.jsonl"),
                Path(str(prefix) + ".summary.json"),
            ]
            artifacts += sorted(a.output.glob(prefix.name + ".core*.output.bin"))
            artifacts += sorted(a.output.glob(prefix.name + ".core*.tensor_*.bin"))
            hashes = {str(x)[len(str(prefix)) :]: digest(x) for x in artifacts}
            if golden is None:
                golden = hashes
            if hashes != golden:
                raise AssertionError(f"event/output/summary mismatch: {prefix}")
            records.append(
                {
                    "mode": mode,
                    "repetition": repetition,
                    "host_seconds": elapsed,
                    "argv": command,
                    "scheduler": json.loads(
                        Path(str(prefix) + ".scheduler.json").read_text()
                    ),
                }
            )
    medians = {
        mode: statistics.median(
            x["host_seconds"]
            for x in records
            if x["mode"] == mode and x["repetition"] >= 0
        )
        for mode in modes
    }
    simulation = {
        mode: statistics.median(
            x["scheduler"]["host_simulation_seconds"]
            for x in records
            if x["mode"] == mode and x["repetition"] >= 0
        )
        for mode in modes
    }
    paired = []
    for repetition in range(a.repeats):
        times = {
            x["mode"]: x["scheduler"]["host_simulation_seconds"]
            for x in records
            if x["repetition"] == repetition
        }
        paired.append(times[modes[0]] / times[modes[1]])
    report = {
        "median_simulation_seconds": simulation,
        "simulation_speedup": simulation[modes[0]] / simulation[modes[1]],
        "paired_simulation_speedups": paired,
        "median_paired_simulation_speedup": statistics.median(paired),
        "passed": True,
        "conditions": __doc__,
        "binary_sha256": digest(a.binary),
        "baseline_binary_sha256": (
            digest(a.baseline_binary) if a.baseline_binary else None
        ),
        "records": records,
        "canonical_hashes": golden,
        "median_host_seconds": medians,
        "speedup": medians[modes[0]] / medians[modes[1]],
    }
    (a.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": True, "median": medians, "speedup": report["speedup"]}))


if __name__ == "__main__":
    main()
