"""Finite code/data admission: real service events, no cycle/flit loop.

Three programs use 4096-byte code slots and 2048-byte staging pools. The first
two target core 0; the third targets core 1. A second scenario crosses two
cores and pools to check that a blocked admission retains no partial claim.
These are resource/causality tests, not SSM arithmetic or full-decode evidence.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from fast_runtime.engine import simulate


def build():
    operations = []

    def add(kind, name, deps, **fields):
        index = len(operations)
        operations.append(
            {"id": index, "kind": kind, "name": name, "deps": deps, **fields}
        )
        return index

    programs = []
    for program, core in enumerate((0, 0, 1)):
        slot = f"program{program}"
        fields = {"core": core, "cores": 1, "buffer_id": slot}
        acquired = add(
            "reserve",
            "program.acquire",
            [],
            allocation_claims=[
                {"pool": "code", "core": core, "cores": 1, "bytes_per_core": 4096},
                {
                    "pool": "staging",
                    "core": core,
                    "cores": 1,
                    "bytes_per_core": 2048,
                },
            ],
            **fields,
        )
        read = add("hbm", "code.read", [acquired], bytes=512, **fields)
        transfer = add(
            "noc", "code.deliver", [read], bytes=512, src=36, dst=core, **fields
        )
        visible = add("sram", "code.write", [transfer], bytes=512, **fields)
        compute = add("vector", "program.compute", [visible], shape=[32768], **fields)
        write = add("sram", "program.output", [compute], bytes=256, **fields)
        release = add("release", "program.release", [write], **fields)
        programs.append((acquired, visible, compute, release))
    return {
        "operations": operations,
        "hardware": {
            "memory_plan": {
                "per_core_staging_bytes": 2048,
                "per_core_code_image_bytes": 4096,
            },
            "topology": {"open_calendar": True, "hbm_first_response_ticks": 660},
        },
    }, programs


def check():
    plan, programs = build()
    base, events = simulate(plan, trace_level="full")
    by = {row["id"]: row for row in events}
    first, second, independent = programs
    assert by[second[0]]["start_tick"] == by[first[3]]["end_tick"]
    assert by[independent[2]]["start_tick"] < by[first[3]]["end_tick"]
    for acquire, visible, compute, release in programs:
        assert by[compute]["start_tick"] >= by[visible]["end_tick"]
        assert by[release]["start_tick"] >= by[compute]["end_tick"]
        assert by[release]["reserved_since_tick"] == by[acquire]["start_tick"]
    assert base["code_peak_per_core_bytes"] == {"0.0": 4096, "0.1": 4096}
    assert base["staging_peak_per_core_bytes"] == {"0.0": 2048, "0.1": 2048}
    assert base["traffic"]["network_payload_bytes"] == 3 * 512
    assert base["traffic"]["sram_service_bytes"] == 3 * (512 + 256)
    assert base["traffic"]["hbm_service_bytes"] == 3 * 512
    # Only HBM response latency changes. The dependent launches must move later.
    slow = deepcopy(plan)
    slow["hardware"]["topology"]["hbm_first_response_ticks"] += 6600
    delayed, later = simulate(slow, trace_level="full")
    late = {row["id"]: row for row in later}
    for _, _, compute, _ in programs:
        assert late[compute]["start_tick"] > by[compute]["start_tick"]
    assert base["traffic"] == delayed["traffic"]
    assert delayed["model_ticks"] > base["model_ticks"]
    # A future low-ID program must not block a ready higher-ID program.
    deferred = deepcopy(plan)
    deferred["operations"][first[0]]["release_tick"] = 10**9
    _, future_events = simulate(deferred, trace_level="full")
    future = {row["id"]: row for row in future_events}
    assert future[second[3]]["end_tick"] < 10**9

    # B waits for A's code on core 0 while requesting core 1 staging as well.
    # C can finish on core 1 before A releases: B must hold neither resource.
    crossed = deepcopy(plan)
    crossed["operations"][second[0]]["allocation_claims"][1]["core"] = 1
    _, crossed_events = simulate(crossed, trace_level="full")
    cross = {row["id"]: row for row in crossed_events}
    assert cross[independent[0]]["start_tick"] == 0
    assert cross[second[0]]["start_tick"] >= cross[first[3]]["end_tick"]
    # Legacy staging-only claims share the same capacity with atomic requests.
    mixed = deepcopy(plan)
    mixed["operations"][independent[0]].pop("allocation_claims")
    mixed["operations"][independent[0]].update(core=0, bytes=2048)
    for index in range(independent[0], independent[3] + 1):
        mixed["operations"][index]["core"] = 0
        if mixed["operations"][index]["kind"] == "noc":
            mixed["operations"][index]["dst"] = 0
    _, mixed_events = simulate(mixed, trace_level="full")
    mix = {row["id"]: row for row in mixed_events}
    assert mix[independent[0]]["start_tick"] >= mix[first[3]]["end_tick"]
    # Opposite declaration order for disjoint ranges still acquires atomically.
    disjoint = deepcopy(plan)
    for index, order in ((first[0], (0, 2)), (second[0], (2, 0))):
        disjoint["operations"][index]["allocation_claims"] = [
            {"pool": pool, "core": core, "cores": 1, "bytes_per_core": size}
            for core in order
            for pool, size in (("code", 4096), ("staging", 2048))
        ]
    disjoint_summary, disjoint_events = simulate(disjoint, trace_level="full")
    disjoint_by = {row["id"]: row for row in disjoint_events}
    assert disjoint_by[second[0]]["start_tick"] >= disjoint_by[first[3]]["end_tick"]
    assert disjoint_by[independent[0]]["start_tick"] == 0
    assert disjoint_summary["code_peak_per_core_bytes"] == {
        "0.0": 4096,
        "0.1": 4096,
        "0.2": 4096,
    }

    # Identical staging-only plans through the old and unified admission paths.
    legacy = deepcopy(plan)
    for acquire, _, _, _ in programs:
        legacy["operations"][acquire].pop("allocation_claims")
        legacy["operations"][acquire]["bytes"] = 2048
    unified = deepcopy(legacy)
    unified["operations"][first[0]]["allocation_claims"] = [
        {"pool": "staging", "core": 0, "cores": 1, "bytes_per_core": 2048}
    ]
    legacy_summary, legacy_events = simulate(legacy, trace_level="full")
    unified_summary, unified_events = simulate(unified, trace_level="full")
    for field in (
        "model_ticks",
        "traffic",
        "staging_peak_per_core_bytes",
        "event_count",
    ):
        assert legacy_summary[field] == unified_summary[field]

    def times(events):
        return [
            (e["id"], e["ready_tick"], e["start_tick"], e["end_tick"]) for e in events
        ]

    assert times(legacy_events) == times(unified_events)
    return {
        "passed": True,
        "scope": "finite atomic code/data admission and transport causality",
        "full_decode_residency_validated": False,
        "base_model_ticks": base["model_ticks"],
        "delayed_model_ticks": delayed["model_ticks"],
        "traffic": base["traffic"],
        "code_peak_per_core_bytes": base["code_peak_per_core_bytes"],
        "event_count": base["event_count"],
        "controls": "three programs, 512-byte images, 4096-byte slots, 2048-byte staging, core 0/0/1; HBM latency 660 vs 7260 ticks; all other parameters identical",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
