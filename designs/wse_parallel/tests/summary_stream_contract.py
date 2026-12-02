"""Same scheduler/inputs, bounded summary capture versus post-run filtering."""

import argparse
import json
from pathlib import Path

from fast_runtime.costs import predict
from fast_runtime.driver import write
from fast_runtime.engine import simulate
from fast_runtime.record import record


def fixture():
    nodes = []

    def add(kind, name, layer, deps, **fields):
        index = len(nodes)
        nodes.append(
            {
                "id": index,
                "kind": kind,
                "name": name,
                "layer": layer,
                "step": 0,
                "request": 0,
                "card": 0,
                "core": 0,
                "cores": 1,
                "deps": deps,
                **fields,
            }
        )
        return index

    a = add("sram", "outside.read", 1, [], bytes=128)
    b = add("hbm", "outside.weight", 3, [], bytes=4096, release_tick=700)
    c = add("noc", "outside.network", 3, [], bytes=520, src=0, dst=159)
    d = add("sram", "selected.read", 2, [a, b], bytes=256)
    e = add(
        "noc",
        "selected.network",
        2,
        [],
        card=1,
        bytes=1040,
        src=160,
        dst=0,
        release_tick=512,
    )
    token = add("barrier", "token.select", 40, [c, d, e], step=1, token=7)
    return {
        "operations": nodes,
        "output_ids": [token],
        "hardware": {"memory_plan": {"per_core_staging_bytes": 8000000}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = fixture()
    results = []
    for mode in ("summary", "detail", "none"):
        observed = []
        for stream in (False, True):
            predict.cache_clear()
            summary, events = simulate(plan, trace_level=mode, stream_summary=stream)
            returned = len(events)
            trace = record(plan, summary, events, mode)
            observed.append((summary, trace, returned))
        assert observed[0][:2] == observed[1][:2], mode
        assert json.dumps(observed[0][:2], separators=(",", ":")) == json.dumps(
            observed[1][:2], separators=(",", ":")
        ), mode
        if mode == "summary":
            assert observed[0][2] == 6 and observed[1][2] == 3
            selected = next(
                e for e in observed[1][1]["events"] if e["name"] == "selected.read"
            )
            assert selected["first_dependency_tick"] < selected["ready_tick"]
            assert observed[1][0]["drained"]
        results.append(
            {
                "mode": mode,
                "post_filter_event_count": observed[0][2],
                "streamed_event_count": observed[1][2],
                "model_ticks": observed[0][0]["model_ticks"],
            }
        )
    write(
        args.output,
        {
            "passed": True,
            "conditions": "identical six-node plan; off-window SRAM/HBM parents, selected child, off-window network drain, selected cross-card network, next-step token; clear cost cache before each run",
            "results": results,
            "summary_and_trace_serialization_identical": True,
        },
    )
    print(
        "PASS streamed summary byte identity, cross-window dependencies, network drain and detail/none compatibility"
    )


if __name__ == "__main__":
    main()
