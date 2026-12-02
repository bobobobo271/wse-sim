"""Finite shared workspace, partial writes and completion-gated visibility."""

import argparse
from copy import deepcopy
from pathlib import Path

from fast_runtime.driver import write
from fast_runtime.engine import simulate
from fast_runtime.persistent_state import PersistentState


def fixture():
    ops = []

    def add(kind, name, deps, **fields):
        i = len(ops)
        ops.append(
            {
                "id": i,
                "kind": kind,
                "name": name,
                "deps": deps,
                "card": 0,
                "core": 0,
                "cores": 1,
                "buffer_id": "state",
                **fields,
            }
        )
        return i

    space = add(
        "reserve",
        "state.acquire",
        [],
        persistent_layout={"workspace_offset": 0, "bytes": 256, "address": 4096},
        allocation_claims=[
            {"pool": "workspace", "core": 0, "cores": 1, "bytes_per_core": 256}
        ],
    )

    def memory(name, deps, mode, offset, size, version):
        return add(
            "sram",
            name,
            deps,
            bytes=size,
            persistent_accesses=[
                {
                    "buffer_id": "state",
                    "mode": mode,
                    "offset": offset,
                    "bytes": size,
                    "address": 4096 + offset,
                    "version": version,
                }
            ],
        )

    shards = [memory("gather.write", [space], "write", i * 4, 4, 0) for i in range(4)]
    read0 = memory("reader0", shards, "read", 0, 16, 0)
    read1 = memory("reader1", shards, "read", 0, 16, 0)
    update = memory("version1.write", [read0, read1], "write", 0, 16, 1)
    final = memory("version1.read", [update], "read", 0, 16, 1)
    add("release", "state.release", [final])
    return {
        "persistent_workspace_bases": {"0.0": 4096, "0.1": 4096},
        "operations": ops,
        "hardware": {
            "memory_plan": {
                "per_core_code_image_bytes": 4096,
                "per_core_staging_bytes": 1024,
                "per_core_workspace_bytes": 256,
            },
            "sram_first_ticks": 660,
        },
    }, (shards, read0, read1, update, final)


def must_reject(action, reason):
    try:
        action()
    except ValueError as error:
        if reason not in str(error):
            raise
        return str(error)
    raise AssertionError("invalid visibility was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan, (shards, read0, read1, update, final) = fixture()
    summary, events = simulate(plan, trace_level="full")
    baseline = deepcopy(plan)
    for op in baseline["operations"]:
        op.pop("persistent_layout", None)
        op.pop("persistent_accesses", None)
    ordinary, ordinary_events = simulate(baseline, trace_level="full")
    assert summary["model_ticks"] == ordinary["model_ticks"]
    assert summary["traffic"] == ordinary["traffic"]

    def timeline(rows):
        return [(e["id"], e["start_tick"], e["end_tick"]) for e in rows]

    assert timeline(events) == timeline(ordinary_events)
    assert summary["persistent_state"] == {
        "committed_words": 8,
        "read_words": 12,
        "word_bytes": 4,
        "drained": True,
    }
    by = {e["id"]: e for e in events}
    assert by[read0]["start_tick"] == by[read1]["start_tick"]
    assert all(by[i]["end_tick"] <= by[read0]["start_tick"] for i in shards)
    assert by[update]["start_tick"] >= max(by[i]["end_tick"] for i in (read0, read1))

    # Direct ledger checks isolate completion semantics from event ordering.
    state = PersistentState(256, plan["persistent_workspace_bases"])
    state.acquire(plan["operations"][0])
    overlap = deepcopy(plan["operations"][0])
    overlap["buffer_id"] = "other"
    overlapping_address = must_reject(lambda: state.acquire(overlap), "overlap")
    overlap["core"] = 1
    overlap["allocation_claims"][0]["core"] = 1
    state.acquire(overlap)
    state.release(overlap)
    for i in shards[:-1]:
        state.begin(plan["operations"][i])
        state.complete(plan["operations"][i])
    last = plan["operations"][shards[-1]]
    state.begin(last)
    pending = must_reject(lambda: state.begin(plan["operations"][read0]), "in-flight")
    assert read0 not in state.active
    assert not state.readers
    state.complete(last)
    state.begin(plan["operations"][read0])
    state.begin(plan["operations"][read1])
    conflict = must_reject(lambda: state.begin(plan["operations"][update]), "in-flight")
    release = must_reject(lambda: state.release(plan["operations"][-1]), "in-flight")
    state.complete(plan["operations"][read0])
    state.complete(plan["operations"][read1])
    state.begin(plan["operations"][update])
    state.complete(plan["operations"][update])
    stale = must_reject(lambda: state.begin(plan["operations"][read0]), "stale version")
    duplicate = must_reject(
        lambda: state.begin(plan["operations"][update]), "write version"
    )
    state.release(plan["operations"][-1])
    invalid_base = deepcopy(plan["operations"][0])
    invalid_base["persistent_layout"]["address"] += 256
    wrong_base = must_reject(lambda: state.acquire(invalid_base), "workspace lease")
    state.acquire(plan["operations"][0])
    cleared = must_reject(
        lambda: state.begin(plan["operations"][final]), "missing or stale"
    )
    state.release(plan["operations"][-1])
    assert state.drained()
    state.acquire(plan["operations"][0])
    short_service = deepcopy(plan["operations"][update])
    short_service["bytes"] = 4
    wrong_service = must_reject(lambda: state.begin(short_service), "service bytes")
    assert not state.active and not state.writers
    state.release(plan["operations"][-1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(
        args.output,
        {
            "passed": True,
            "scope": "4-byte version validity only; no numerical oracle",
            "conditions": "256 B workspace; four disjoint 4 B writes, two concurrent 16 B readers, version1 overwrite/read; SRAM first response660 ticks; same event workload with/without ledger",
            "summary": summary,
            "timing_identical_without_ledger": True,
            "rejections": {
                "pending_last_write": pending,
                "write_vs_read": conflict,
                "early_release": release,
                "stale_read": stale,
                "duplicate_write": duplicate,
                "same_address_new_lease": cleared,
                "same_core_overlapping_address": overlapping_address,
                "absolute_base_outside_workspace": wrong_base,
                "undercharged_service": wrong_service,
            },
        },
    )
    write(args.output.with_suffix(".events.json"), events)
    print(
        "PASS finite workspace, partial completion, read overlap, version/reset isolation; modeled timing unchanged"
    )


if __name__ == "__main__":
    main()
