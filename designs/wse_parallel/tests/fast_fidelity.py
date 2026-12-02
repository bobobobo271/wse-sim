"""Measured fidelity sweep on a complete request/step from a frozen exported plan."""

import argparse
import cProfile
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_runtime.engine import simulate


def run(out, data):
    plan = json.loads(data.read_text())
    single = {
        **plan,
        "operations": [
            o for o in plan["operations"] if o["step"] == 0 and o["request"] == 0
        ],
    }
    # Larger messages distinguish a service-quantum sensitivity sweep from a
    # small-message workload where every fidelity takes one service interval.
    transfers = [
        {
            "id": i,
            "name": "EP route stress",
            "kind": "network",
            "deps": [],
            "src": 160 * i,
            "dst": 160 * 7,
            "bytes": 4_000_000,
            "release_tick": i * 80,
        }
        for i in range(4)
    ]
    report = {}
    for name, p in (
        ("B1_S127_step1_40layer", single),
        ("four_flow_4MB", {**single, "operations": transfers}),
    ):
        results = {}
        for mode in ("fast", "balanced", "reference"):
            samples = []
            for _ in range(4):
                t = perf_counter()
                s, e = simulate(p, mode, "none")
                samples.append(perf_counter() - t)
            results[mode] = {
                "ticks": s["model_ticks"],
                "events": s["event_count"],
                "wall_warmup": samples[0],
                "wall_samples": samples[1:],
                "wall_median": median(samples[1:]),
                "traffic": s["traffic"],
            }
        ticks = results["reference"]["ticks"]
        for r in results.values():
            r["error_vs_finer_fluid"] = abs(r["ticks"] - ticks) / ticks
        report[name] = results
    out.mkdir(parents=True, exist_ok=True)
    (out / "fidelity.json").write_text(json.dumps(report, indent=2) + "\n")
    pr = cProfile.Profile()
    pr.runcall(simulate, single, "fast", "none")
    pr.dump_stats(str(out / "single.prof"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    a = p.parse_args()
    run(a.output, a.plan)
