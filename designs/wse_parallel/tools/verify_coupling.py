"""Controlled worker/latency comparisons of one exported native probe bundle."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from trace_report import verify


def run(baseline, output):
    base_summary = json.loads((baseline / "execution.summary.json").read_text())
    base_manifest = json.loads((baseline / "manifest.json").read_text())
    if base_manifest["sram_latency_ticks"] != 660:
        raise ValueError("comparison requires the 660-tick first-latency baseline")
    base_events = (baseline / "execution.events.jsonl").read_bytes()
    results = []
    cases = [
        (worker, 660) for worker in (0, 1, 2, 4) if worker != base_manifest["workers"]
    ]
    for workers, latency in cases + [(4, 1320)]:
        destination = output / f"workers{workers}-latency{latency}"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("run_decode.py")),
                "simulate",
                "--scope",
                "probe",
                "--bundle",
                base_manifest["bundle"],
                "--output",
                str(destination),
                "--workers",
                str(workers),
                "--latency-ticks",
                str(latency),
            ],
            check=True,
        )
        result = verify(destination)
        summary = json.loads((destination / "execution.summary.json").read_text())
        if latency == 660:
            if (
                summary != base_summary
                or (destination / "execution.events.jsonl").read_bytes() != base_events
            ):
                raise ValueError(
                    "worker count changed numerical/timing/canonical-event results"
                )
        else:
            if summary["model_ticks"] <= base_summary["model_ticks"]:
                raise ValueError(
                    "greater external service latency did not increase completion time"
                )
            if (
                summary["retired_insts"] != base_summary["retired_insts"]
                or summary["retired_blocks"] != base_summary["retired_blocks"]
            ):
                raise ValueError("latency comparison changed retired work")
        if result["output_sha256"] != verify(baseline)["output_sha256"]:
            raise ValueError("worker/latency comparison changed numerical output")
        results.append(
            {
                "workers": workers,
                "latency_ticks": latency,
                "model_ticks": summary["model_ticks"],
                "cycles": [c["cycles"] for c in summary["cores"]],
                "events_sha256": result["raw_events_sha256"],
                "passed": True,
            }
        )
    (output / "comparison.json").write_text(
        json.dumps(
            {
                "passed": True,
                "scope": "two-core scalar FP32 GEMM probe only",
                "controls": "same exported ELF/input bundle, clocks, topology, 8-entry queue and 1 TB/s shared SRAM; only worker count or SRAM first latency changes",
                "baseline_workers": base_manifest["workers"],
                "baseline_model_ticks": base_summary["model_ticks"],
                "baseline_latency_ticks": 660,
                "cases": results,
                "note": "speculative instruction-fetch counts can change with external latency; retired instruction count and output must remain equal",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.baseline.resolve(), args.output.resolve())
