"""Compare continuous core contexts against the frozen cold-entry decode."""

import argparse
from collections import Counter
import json
from pathlib import Path

from fast_runtime.driver import load, sha, write
from fast_runtime import engram_panel
from fast_runtime.engine import simulate
from fast_runtime.local_operators import CONTINUOUS_PREFETCH_BEATS, PROFILES
from local_fused_probe import isolate_window


def read(path):
    return json.loads(path.read_text())


def beats_bytes(groups):
    return sum(n * (r + w) for group in groups for n, r, w in group)


def check(before, after):
    previous, current = (load(root / "bundle") for root in (before, after))
    old, new = (read(root / "summary.json") for root in (before, after))
    if previous["hardware"] != current["hardware"]:
        raise ValueError("hardware changed during the mHC context comparison")
    for name in ("decisions.json", "model_spec.json"):
        if sha(before / "bundle" / name) != sha(after / "bundle" / name):
            raise ValueError("model or functional decisions changed")

    def tokens(summary):
        return sorted(
            (r["request"], r["step"], r["token"]) for r in summary["output_tokens"]
        )

    if not new["drained"] or tokens(old) != tokens(new):
        raise ValueError("the updated decode lost an output or failed to drain")
    groups = []
    for plan in (previous, current):
        traffic = Counter()
        for op in plan["operations"]:
            if op["kind"] in ("sram", "hbm", "noc", "su", "network"):
                traffic[op["kind"]] += op.get("bytes", 0)
        groups.append(traffic)
    calls = 80 * current["batch_size"] * current["decode_steps"]
    delta = (
        beats_bytes(PROFILES["sinkhorn-after-rms"][:2])
        + beats_bytes([CONTINUOUS_PREFETCH_BEATS])
        - beats_bytes(PROFILES["sinkhorn"][:2])
    )
    panel_totals = []
    for plan in (previous, current):
        panel_totals.append(
            sum(
                op["cores"]
                * beats_bytes(engram_panel.profile(op.get("native_opcode"))[:2])
                for op in plan["operations"]
                if op["kind"] == "engram_project_panel"
            )
        )
    expected_delta = calls * delta + panel_totals[1] - panel_totals[0]
    if any(
        groups[1][kind] - groups[0][kind] != (expected_delta if kind == "sram" else 0)
        for kind in groups[0].keys() | groups[1].keys()
    ):
        raise ValueError("context change lost memory/network bytes outside its profile")
    by_id = {op["id"]: op for op in current["operations"]}
    sinks = [
        o for o in by_id.values() if o.get("native_opcode") == "sinkhorn-after-rms"
    ]
    prefetch = [
        o for o in by_id.values() if o["name"].endswith(".sinkhorn.code_prefetch")
    ]
    if len(sinks) != calls or len(prefetch) != calls:
        raise ValueError("a layer or branch missed the continuous context")
    windows = {}
    for latency in (660, 1320):
        candidate = isolate_window(current, sinks[0], by_id, latency)
        summary, events = simulate(candidate)
        if not summary["drained"] or len(events) != 3:
            raise ValueError("updated Sinkhorn window did not retain SRAM dependencies")
        windows[latency] = summary["model_ticks"]
    if windows[1320] <= windows[660]:
        raise ValueError("external response latency no longer affects the core window")
    return {
        "passed": True,
        "conditions": {
            "batch": current["batch_size"],
            "steps": current["decode_steps"],
            "context_len": current["context_len"],
            "hardware_unchanged": True,
            "decisions_unchanged": True,
        },
        "sinkhorn_calls": calls,
        "early_code_read_bytes_per_call": beats_bytes([CONTINUOUS_PREFETCH_BEATS]),
        "total_sram_byte_delta_per_call": delta,
        "mhc_sram_byte_delta": calls * delta,
        "engram_sram_byte_delta": panel_totals[1] - panel_totals[0],
        "total_sram_byte_delta": expected_delta,
        "response_sensitivity_ticks": windows,
        "before_model_ticks": old["model_ticks"],
        "after_model_ticks": new["model_ticks"],
        "before_bundle_sha256": sha(before / "bundle/index.sha256.json"),
        "after_bundle_sha256": sha(after / "bundle/index.sha256.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write(args.output, check(args.before, args.after))


if __name__ == "__main__":
    main()
