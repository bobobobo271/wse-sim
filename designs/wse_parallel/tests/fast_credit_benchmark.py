"""Paired host timing on one immutable decode plan and trace policy."""

import argparse
import gc
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys
from statistics import median
from time import perf_counter
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_runtime import engine  # noqa: E402
from fast_runtime.driver import load, verify  # noqa: E402
from fast_runtime.record import coverage, record  # noqa: E402
from fast_runtime.render import render  # noqa: E402


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(plan, variant):
    gc.collect()
    start = perf_counter()
    summary, events = variant.simulate(plan, fidelity="fast", trace_level="summary")
    trace = record(plan, summary, events, "summary")
    elapsed = perf_counter() - start
    checks = verify(plan, summary, events)
    if any(
        ticks > summary["model_ticks"] + 0.01
        for key, ticks in summary["resources"].items()
        if key.startswith(("NoC.", "SU.", "Eject.", "Inject.", "HBM."))
    ):
        raise ValueError("physical port service exceeds wall-clock capacity")
    sample = {
        "host_seconds": elapsed,
        "model_ticks": summary["model_ticks"],
        "event_count": summary["event_count"],
        "stale_events": summary["stale_events"],
    }
    return sample, summary, trace, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline_package = ModuleType("credit_baseline")
    baseline_package.__path__ = [str(args.before.resolve())]
    sys.modules[baseline_package.__name__] = baseline_package
    baseline = import_module("credit_baseline.engine")
    variants = {"before": baseline, "after": engine}
    plan = load(args.bundle)
    samples = {name: [] for name in variants}
    summaries = {}
    for pair in range(4):
        order = ("before", "after") if pair % 2 == 0 else ("after", "before")
        for name in order:
            sample, summary, trace, checks = run(plan, variants[name])
            if name in summaries and (
                summary["model_ticks"] != summaries[name]["model_ticks"]
                or summary["output_tokens"] != summaries[name]["output_tokens"]
            ):
                raise ValueError("non-deterministic replay")
            summaries[name] = summary
            sample["warmup"] = pair == 0
            samples[name].append(sample)
            save(args.output / "samples.json", samples)
            print(name, sample, flush=True)
            if pair == 3 and name == "after":
                save(args.output / "summary.json", summary)
                save(args.output / "timed_trace.json", trace)
                save(args.output / "validation.json", checks)
    before, after = (summaries[name] for name in variants)

    def tokens(summary):
        return {v["op_id"]: v["token"] for v in summary["output_tokens"]}

    if (
        before["traffic"] != after["traffic"]
        or tokens(before) != tokens(after)
        or not before["drained"]
        or not after["drained"]
    ):
        raise ValueError("traffic, token identity or draining differs")
    med = {
        name: median(s["host_seconds"] for s in rows if not s["warmup"])
        for name, rows in samples.items()
    }
    save(
        args.output / "decode_comparison.json",
        {
            "condition": "single process and host thread, AB/BA order, one warmup and three measured samples per variant; T_sim includes summary capture and excludes preparation, loading, verification, writes and rendering",
            "bundle_sha256": hashlib.sha256(
                (args.bundle / "index.sha256.json").read_bytes()
            ).hexdigest(),
            "host_median_seconds": med,
            "host_time_relative_change": med["after"] / med["before"] - 1,
            "model_ticks": {name: s["model_ticks"] for name, s in summaries.items()},
            "model_time_relative_change": after["model_ticks"] / before["model_ticks"]
            - 1,
            "traffic": after["traffic"],
            "step_completion_ticks": {
                name: s["step_batch_completion_ticks"] for name, s in summaries.items()
            },
            "request_tokens": {
                name: s["output_tokens"] for name, s in summaries.items()
            },
            "tokens_per_model_second": {
                name: s["tokens_per_model_second"] for name, s in summaries.items()
            },
            "output_count": len(tokens(after)),
            "drained": True,
        },
    )
    save(args.output / "costmodel_coverage.json", coverage(plan))
    render(args.output)


if __name__ == "__main__":
    main()
