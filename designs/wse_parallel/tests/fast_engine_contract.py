"""Boundaries checked without deriving expected times from the engine."""

from pathlib import Path
from heapq import heappush, heappop
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_runtime.engine import issue_lanes, simulate
from fast_runtime.fabric import (
    COLLECTIVE_SOURCE_MODEL,
    ENGRAM_EJECTION_MODEL,
    EP_SOURCE_MODEL,
    Fabric,
    route,
)


def run(ops, **topology):
    plan = {
        "operations": ops,
        "hardware": {"topology": {"open_calendar": True, **topology}},
    }
    s, e = simulate(plan)
    return s, {v["id"]: v for v in e}


def flow(i, n, **kw):
    return {"id": i, "kind": "network", "bytes": 52 * n, "src": 0, "dst": 1, **kw}


def check_split_ports():
    queue = []
    fabric = Fabric(lambda *event: heappush(queue, event), {})
    left, right = ("left", 1), ("right", 2)
    assert fabric.admit(0, 0, [left, right], 4, 0, 2)
    assert fabric.admit(0, 1, [left], 1, 0, 2)
    assert not fabric.admit(0, 3, [left], 1, 0, 2)
    assert fabric.admit(0, 2, [right], 2, 0, 2)
    finished, wakeups = {}, []
    while queue:
        tick, _, action, i, generation = heappop(queue)
        if action == "start":
            wakeups.append((tick, i))
        elif fabric.finish(tick, i, generation):
            finished[i] = tick
    assert finished == {0: 5, 1: 2, 2: 2} and wakeups == [(2, 3)]
    assert fabric.busy == {"left": 5, "right": 3}


def main():
    check_split_ports()
    # Explicit fan-in waits on both writes. A return submitted after the
    # gather wave must leave the receiver reservation floor as it was.
    gather = [
        {
            **flow(i, 8, src=i + 1, dst=0, release_tick=1000),
            "name": "engram.wkv.gather_rows",
        }
        for i in range(2)
    ]
    writes = [
        {
            "id": i + 2,
            "kind": "barrier",
            "name": "engram.wkv.gather_write",
            "deps": [i],
        }
        for i in range(2)
    ]
    join = {
        "id": 4,
        "kind": "sram",
        "name": "engram.wkv.gather_read",
        "deps": [2, 3],
        "bytes": 64,
    }
    floors = []
    for t in (None, 1001, 0):
        bg = (
            []
            if t is None
            else [
                {**flow(5, 256, src=36, dst=0, release_tick=t), "name": "hbm.read_data"}
            ]
        )
        _, trace = simulate(
            {
                "operations": [*gather, *writes, join, *bg],
                "hardware": {"topology": {"credits_per_directed_link": 2}},
                "engram_gather_ejection_model": ENGRAM_EJECTION_MODEL,
            }
        )
        by_id = {e["id"]: e for e in trace}
        floor = by_id[4]["receiver_ejection_floor_tick"]
        assert by_id[4]["start_tick"] >= max(
            floor, by_id[2]["end_tick"], by_id[3]["end_tick"]
        )
        floors.append(floor)
    assert floors[0] == floors[1] < floors[2]
    # A 64 B read and a 128 B write each leave the serial port 693 ticks
    # after admission at 1 TB/s, NoC period 33 and a 660-tick first response.
    batch = {"kind": "sram", "sram_beats": [[64, 1, 0], [128, 0, 1]], "bytes": 192}
    s, a = run(
        [
            {**batch, "id": 0},
            {**batch, "id": 1},
            {**batch, "id": 2, "core": 1},
            {"id": 3, "kind": "barrier", "deps": [0, 1, 2]},
        ],
        endpoint_transactions=1,
    )
    assert a[0]["end_tick"] == a[2]["end_tick"] == 1386
    assert a[1]["start_tick"] == 1386 and a[3]["start_tick"] == 2772
    assert s["traffic"] == {
        "sram_service_bytes": 576,
        "fp4_sram_read_bytes": 192,
        "fp4_sram_write_bytes": 384,
        "fp4_sram_requests": 6,
    }
    assert s["resources"]["SRAM.0.0"] == 2772
    assert s["resources"]["SRAM.0.1"] == 1386
    # At 1 B/tick the local profiled access alone needs 726 ticks.
    # A bulk access admitted at 660 also needs the same port for 64 ticks.
    s, e = simulate(
        {
            "hardware": {"sram_Bps_per_core": 66_000_000_000},
            "operations": [
                {"id": 0, "kind": "sram", "bytes": 64, "sram_beats": [[64, 1, 0]]},
                {"id": 1, "kind": "sram", "bytes": 64},
            ],
        }
    )
    a = {row["id"]: row for row in e}
    assert a[0]["end_tick"] == 790 and a[1]["end_tick"] == 788
    assert (
        s["resources"]["SRAM.0.0"] == 790 and s["traffic"]["sram_service_bytes"] == 128
    )
    # 100 ticks in a synthetic 1-tick clock setup, independent B releases at 20.
    plan = {
        "hardware": {"core_period_ticks": 1},
        "cost_parameters": {"vec_latency": 1},
        "operations": [
            {"id": "A", "kind": "vector", "shape": [3200]},
            {"id": "B", "kind": "vector", "core": 1, "shape": [32], "release_tick": 20},
            {"id": "C", "kind": "barrier", "deps": ["A", "B"]},
        ],
    }
    s, e = simulate(plan)
    a = {r["id"]: r for r in e}
    assert (
        a["A"]["end_tick"],
        a["B"]["start_tick"],
        a["B"]["end_tick"],
        a["C"]["start_tick"],
    ) == (100, 20, 21, 100)

    # The fifth issue on the first half waits for a retirement, while the
    # second half can issue. The next wide issue rejoins the two histories.
    lanes = [(0, ())] * 4
    for tick in range(4):
        assert issue_lanes(lanes, 0, 2, tick, 1, 10) == tick
    assert issue_lanes(lanes, 0, 4, 4, 1, 10) == 10
    assert issue_lanes(lanes, 2, 2, 4, 7, 10) == 4
    assert issue_lanes(lanes, 0, 4, 10, 1, 10) == 11
    assert issue_lanes(lanes, 0, 4, 11, 1, 10) == 11
    assert issue_lanes(lanes, 0, 4, 12, 1, 11) == 12
    # Fixed wire line 64 B/33 ticks; high-priority arrival preempts low at 33.
    _, a = run([flow(0, 4), flow(1, 1, release_tick=33, priority="collective")])
    assert a[1]["injection_end_tick"] == 66 and a[0]["injection_end_tick"] == 165
    _, a = run([flow(0, 3), flow(1, 1)])
    assert a[1]["injection_end_tick"] == 66 and a[0]["injection_end_tick"] == 132
    _, a = run([flow(0, 3), flow(1, 1)], credits_per_directed_link=1)
    assert a[1]["start_tick"] == 99
    _, a = run([flow(0, 1)], open_calendar=False)
    assert a[0]["injection_end_tick"] == 429  # slots 12..15
    s, a = run([flow(0, 2, destinations=[1, 2]), flow(1, 1, src=4, dst=4)])
    assert a[0]["edge_wire_bytes"] == 256 and a[0]["injection_end_tick"] == 66
    assert a[0]["destination_ticks"] == {"1": 66, "2": 99}
    assert a[0]["drain_tick"] == s["model_ticks"] and a[1]["edges"] == 0
    assert route(38, 78) == ((38, 78),) and route(39, 199) == ((39, 199),)
    _, a = run([flow(0, 2), flow(1, 2, src=2, dst=1)])
    assert a[0]["injection_end_tick"] == a[1]["injection_end_tick"] == 132
    # For 100 flits, a two-credit SU link requires at least 50 flights.
    # Raising depth changes time while leaving the batch event count fixed.
    transfer = [flow(0, 100, src=39, dst=199)]
    shallow, _ = run(transfer, credits_per_directed_link=2)
    deep, _ = run(transfer, credits_per_directed_link=16)
    assert shallow["model_ticks"] >= 50 * 200 * 33
    assert deep["model_ticks"] < shallow["model_ticks"]
    assert shallow["event_count"] == deep["event_count"]
    big, _ = run([flow(0, 100_000, src=39, dst=199)])
    assert big["event_count"] == deep["event_count"]

    # Three 1-cycle links; a 10-flit PGAS train starting at slot 13
    # reaches the destination at cycle 61 after applying slots at each hop.
    _, a = run([flow(0, 10, dst=3, release_tick=13 * 33)], open_calendar=False)
    assert a[0]["destination_ticks"] == {"3": 61 * 33}
    # A memory request at the same timestamp cannot change NoC wire bandwidth.
    _, a = run(
        [
            {"id": "hbm", "kind": "hbm", "bytes": 1000000},
            flow("wire", 100, release_tick=13200),
        ]
    )
    assert a["wire"]["injection_end_tick"] == 13200 + 100 * 33
    s, a = run(
        [{"id": i, "kind": "hbm", "bytes": 1000000, "port": i % 8} for i in range(16)]
    )
    assert s["model_ticks"] >= 13200 + 16 * 6600
    assert all(v <= s["model_ticks"] + 0.01 for v in s["resources"].values())
    # Disjoint local collectives from routers 0 and 2 share Batcher34;
    # router 1 can proceed via Batcher35 while 34's sole credit is occupied.
    s, a = run(
        [
            flow(0, 3, src=0, dst=0, priority="collective"),
            flow(1, 1, src=2, dst=2, priority="collective"),
            flow(2, 1, src=1, dst=1, priority="collective"),
        ],
        batcher_flow_depth=1,
    )
    assert a[1]["start_tick"] == 99 and a[2]["start_tick"] == 0
    assert s["resource_peak_active"]["Batcher.34"] == 1
    reservations = [
        {
            "id": i,
            "kind": "reserve",
            "name": "stage",
            "buffer_id": str(i),
            "bytes": 6,
            "card": 0,
            "core": 0,
            "cores": 2,
        }
        for i in (0, 1)
    ]
    reservations += [
        {"id": 2, "kind": "vector", "deps": [0], "shape": [512]},
        {"id": 3, "kind": "release", "deps": [2], "buffer_id": "0", "cores": 2},
        {"id": 4, "kind": "release", "deps": [1], "buffer_id": "1", "cores": 2},
    ]
    s, e = simulate(
        {
            "operations": reservations,
            "hardware": {"memory_plan": {"per_core_staging_bytes": 5}},
        }
    )
    a = {v["id"]: v for v in e}
    assert a[1]["start_tick"] == a[2]["end_tick"] and a[1]["start_tick"] > 0
    assert max(s["staging_peak_per_core_bytes"].values()) == 3
    # Non-divisible dimensions, partial selection, repeated reductions.
    s, a = run(
        [
            {"id": 0, "kind": "gemm", "shape": [1, 17, 33], "dtype": "FP4"},
            {"id": 1, "kind": "topk", "shape": [1024], "k": 8, "deps": [0]},
            {"id": 2, "kind": "topk", "shape": [1024], "k": 64, "deps": [0]},
        ]
    )
    assert a[0]["padded_work"] > a[0]["logical_work"]
    assert a[2]["end_tick"] - a[2]["start_tick"] > a[1]["end_tick"] - a[1]["start_tick"]
    assert (
        simulate(plan, "fast", "off")[0]["model_ticks"]
        == simulate(plan, "reference", "full")[0]["model_ticks"]
    )
    output = {
        "operations": [
            {
                "id": 0,
                "kind": "topk",
                "name": "token.select",
                "token": 42,
                "request": 0,
                "step": 0,
                "k": 1,
                "shape": [16],
                "deps": [],
            }
        ]
    }
    active, events = simulate(output, "fast", "full")
    silent, none = simulate(output, "fast", "none")
    assert not none
    assert (
        silent["output_tokens"]
        == active["output_tokens"]
        == [
            {
                "request": 0,
                "step": 0,
                "op_id": 0,
                "token": 42,
                "visible_tick": events[0]["end_tick"],
            }
        ]
    )
    assert (
        active["model_ticks"] == silent["model_ticks"]
        and active["traffic"] == silent["traffic"]
    )
    dtypes = [
        {"id": i, "kind": "gemm", "shape": [16, 512, 512], "core": i, "dtype": dtype}
        for i, dtype in enumerate(("bf16", "fp8", "fp4"))
    ]
    _, results = run(dtypes)
    assert results[0]["end_tick"] > results[1]["end_tick"] > results[2]["end_tick"]

    # An HBM controller sends just one flow through the drain point. A second
    # controller can start its own reply at the same time as the first.
    s, replies = simulate(
        {
            "engram_endpoint_transport": True,
            "hardware": {"topology": {"open_calendar": True}},
            "operations": [
                flow(0, 1, src=36, dst=160),
                flow(1, 1, src=36, dst=320),
                flow(2, 1, src=37, dst=1),
            ],
        }
    )
    replies = {row["id"]: row for row in replies}
    assert s["drained"]
    assert replies[0]["start_tick"] == replies[2]["start_tick"] == 0
    assert replies[1]["start_tick"] == replies[0]["drain_tick"]

    ops = [
        flow(0, 10, name="ep.dispatch", dst=160),
        flow(1, 10, name="ep.dispatch", dst=0, release_tick=1),
        flow(2, 10, name="ep.combine_return", dst=320, release_tick=2),
        flow(3, 10, name="ep.dispatch", src=960, dst=1120),
        {"id": 4, "kind": "barrier", "deps": [1]},
    ]
    plan = {"operations": ops, "ep_source_queue_model": EP_SOURCE_MODEL}
    s, timed = simulate(plan)
    legacy, baseline = simulate({"operations": ops})
    timed = {e["id"]: e for e in timed}
    assert s["drained"] and s["traffic"] == legacy["traffic"]
    assert timed[3]["start_tick"] == timed[0]["start_tick"] == 0
    assert timed[1]["end_tick"] == timed[2]["start_tick"] == timed[0]["drain_tick"]
    assert timed[1]["source_queue_wait_ticks"] == timed[1]["end_tick"] - 1
    assert (
        timed[1]["edge_wire_bytes"] == 0
        and timed[4]["start_tick"] == timed[1]["end_tick"]
    )
    assert s["ep_source_queue"]["queued_flows"] == 2
    assert next(e for e in baseline if e["id"] == 1)["end_tick"] == 1
    collectives = [
        flow(0, 128, priority="collective", destinations=[1, 8]),
        flow(1, 64, priority="collective", destinations=[1, 8], release_tick=33),
        flow(2, 128, priority="collective", src=160, destinations=[161, 168]),
        {"id": 3, "kind": "barrier", "deps": [1]},
    ]
    s, timed = simulate(
        {
            "operations": collectives,
            "collective_source_queue_model": COLLECTIVE_SOURCE_MODEL,
        }
    )
    timed = {e["id"]: e for e in timed}
    assert s["drained"] and s["collective_source_queue"]["queued_flows"] == 1
    assert timed[0]["start_tick"] == timed[2]["start_tick"] == 0
    assert timed[1]["start_tick"] == timed[0]["drain_tick"]
    assert timed[1]["source_queue_wait_ticks"] == timed[1]["start_tick"] - 33
    assert timed[3]["start_tick"] == timed[1]["end_tick"]
    boundary, slots = run(
        [
            flow(0, 24, priority="collective", destinations=[1, 8]),
            flow(1, 36, src=34, dst=2),
        ],
        batcher_port_model="external_only",
    )
    assert boundary["drained"]
    assert slots[0]["batcher_routers"] == []
    assert slots[1]["batcher_routers"] == [34]
    assert {r for r in boundary["resources"] if r.startswith("Batcher.")} == {
        "Batcher.34"
    }
    print(
        "PASS independent arrival, dependency release, preemption, redistribution, credit, Calendar phase, multicast, local/ejection, HBM cap, source queues and tile/tail"
    )


if __name__ == "__main__":
    main()
