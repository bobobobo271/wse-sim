"""Validate interval return waves and the guarded online fast path."""

import argparse
from pathlib import Path

from fast_accuracy import native, save, sha
from fast_runtime.driver import load
from fast_runtime.engine import simulate
from fast_runtime.return_wave import ROUTER_RETURN_MODEL, isolated_return_wave


def production_cases(plan):
    # Freeze placements and phases before scoring. Include the three
    # previously observed geometries and independent phases and placements.
    for request, layer, phase in (
        (0, 0, 3),
        (0, 4, 6),
        (0, 16, 6),
        (0, 1, 0),
        (0, 7, 4),
        (0, 12, 15),
        (0, 17, 1),
        (0, 26, 10),
        (0, 39, 12),
        (5, 16, 6),
    ):
        jobs = [
            dict(op, deps=[], release_tick=phase * 33)
            for op in plan["operations"]
            if op["name"] == "router.logits_return"
            and (op["request"], op["step"], op["layer"]) == (request, 0, layer)
        ]
        nick = f"layer{layer}" if request == 0 else f"request{request}-layer{layer}"
        yield nick, jobs


def run_wave(binary, root, name, jobs, hardware, kind, opened=False, depth=16):
    root.mkdir(parents=True, exist_ok=True)
    gate = None if opened else (16, 12, 4)
    dsts = {job["dst"] for job in jobs}
    (dst,) = dsts
    packets = [
        (job["src"], (job["bytes"] + 51) // 52, job["release_tick"] // 33)
        for job in jobs
    ]
    inputs = [
        (job["src"], [dst], job["bytes"], job["release_tick"] // 33, 0) for job in jobs
    ]
    before = min(release for _, _, release in packets)
    estimate = isolated_return_wave(packets, dst, gate, depth)
    reference, _, visible, _, stdin, stdout = native(
        binary, depth, opened, inputs, link_windows=True, runtime_release=True
    )
    (root / (name + ".stdin")).write_text(stdin)
    (root / (name + ".stdout")).write_text(stdout)
    final = max(visible[i][dst] for i in range(len(jobs)))
    if reference["cycles"] * 33 != final:
        raise ValueError(
            "native unicast wave did not fully drain at receiver visibility"
        )
    topology = dict(
        hardware["topology"], credits_per_directed_link=depth, open_calendar=opened
    )
    plan = {"hardware": dict(hardware, topology=topology), "operations": jobs}
    old, _ = simulate(plan)
    new, trace = simulate(dict(plan, router_return_model=ROUTER_RETURN_MODEL))
    for stats in (old, new):
        traffic = stats["traffic"]
        if not stats["drained"] or (
            traffic["network_payload_bytes"],
            traffic["received_payload_bytes"],
            traffic["network_edge_wire_bytes"],
        ) != (reference["injected"], reference["received"], reference["wire"]):
            raise ValueError("router wave lost bytes or failed to drain")
    if kind == "too_shallow":
        if estimate is not None or new["router_return_waves"].get("isolated_waves"):
            raise ValueError("short path admitted an unproved credit window")
        if new["model_ticks"] != old["model_ticks"]:
            raise ValueError("fallback changed generic fabric behavior")
        return {
            "kind": kind,
            "native_credit_stalls": reference["credit_stalls"],
            "runtime": new["router_return_waves"],
        }
    if estimate is None or estimate.credit_upper_bound < reference["peak_input_flits"]:
        raise ValueError(
            "raw native occupancy is inconsistent with the credit certificate"
        )
    if estimate.last_visible_cycle * 33 != final:
        raise ValueError(f"isolated batched wave missed native last visibility: {name}")
    if kind == "staggered":
        if (
            new["router_return_waves"].get("isolated_waves")
            or new["model_ticks"] != old["model_ticks"]
        ):
            raise ValueError("online wave specialized staggered releases")
    elif (
        new["router_return_waves"].get("isolated_waves") != 1
        or new["model_ticks"] != final
        or not all(e["network_visibility"] == "atomic_receive_wave" for e in trace)
    ):
        raise ValueError(
            "guarded online specialization disagrees with the interval replay"
        )
    return {
        "kind": kind,
        "native_wave_ticks": final - before * 33,
        "old_wave_ticks": old["model_ticks"] - before * 33,
        "interval_wave_ticks": estimate.last_visible_cycle * 33 - before * 33,
        "native_peak_input_flits": reference["peak_input_flits"],
        "credit_upper_flits": estimate.credit_upper_bound,
        "native_credit_stalls": reference["credit_stalls"],
        "service_intervals": estimate.intervals,
        "runtime": new["router_return_waves"],
    }


def competing_arrival(jobs, hardware):
    ready = min(op["release_tick"] for op in jobs)
    first = jobs[0]
    trigger = max(op["id"] for op in jobs) + 1
    tasks = [
        *jobs,
        {"id": trigger, "kind": "barrier", "deps": [], "release_tick": ready + 33},
        {
            **first,
            "id": trigger + 1,
            "name": "foreign.traffic",
            "deps": [trigger],
            "release_tick": 0,
        },
    ]
    plan = {"hardware": hardware, "operations": tasks}
    baseline, baseline_events = simulate(plan)
    accelerated, accelerated_events = simulate(
        dict(plan, router_return_model=ROUTER_RETURN_MODEL)
    )
    if (
        baseline_events != accelerated_events
        or accelerated["model_ticks"] != baseline["model_ticks"]
    ):
        raise ValueError("isolation fast path displaced a reactive contender")
    return accelerated["router_return_waves"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "native", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.bundle)
    cases = dict(production_cases(plan))
    tests = {
        name: run_wave(args.native, args.output, name, jobs, plan["hardware"], "cohort")
        for name, jobs in cases.items()
    }
    layer = cases["layer16"]
    unequal = [dict(op, bytes=(96, 192, 256)[i % 3]) for i, op in enumerate(layer)]
    staggered = [
        dict(op, release_tick=op["release_tick"] + 33 * (i * 17 % 24))
        for i, op in enumerate(layer)
    ]
    for name, jobs, kind, opened, depth in (
        ("unequal_lengths", unequal, "cohort", False, 16),
        ("staggered", staggered, "staggered", False, 16),
        ("open_calendar", cases["layer4"], "cohort", True, 16),
        ("too_shallow", layer, "too_shallow", False, 2),
    ):
        tests[name] = run_wave(
            args.native, args.output, name, jobs, plan["hardware"], kind, opened, depth
        )
    save(
        args.output / "score.json",
        {
            "scope": "whole-wave visibility only; isolated same-receiver bursts",
            "bundle_manifest": sha(args.bundle / "index.sha256.json"),
            "native_binary": sha(args.native),
            "cases": tests,
            "reactive_contention_fallback": competing_arrival(
                cases["layer0"], plan["hardware"]
            ),
        },
    )
