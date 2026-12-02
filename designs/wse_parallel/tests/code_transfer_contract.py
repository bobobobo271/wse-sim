"""One dynamic code-transfer slot/card; waiting future kernels do not block it."""

import argparse
import json
from pathlib import Path

from fast_runtime.engine import simulate


def run():
    ops, launches = [], []
    for program, (card, core, release) in enumerate(
        ((0, 0, 10**9), (0, 1, 0), (0, 2, 0), (1, 0, 0))
    ):
        token = f"program/{program}"

        def add(kind, name, deps, *, _card=card, _core=core, _token=token, **fields):
            index = len(ops)
            ops.append(
                {
                    "id": index,
                    "kind": kind,
                    "name": name,
                    "deps": deps,
                    "card": _card,
                    "core": _core,
                    "cores": 1,
                    "buffer_id": _token,
                    **fields,
                }
            )
            return index

        acquired = add(
            "reserve",
            "kernel.acquire",
            [],
            release_tick=release,
            allocation_claims=[
                {"pool": pool, "core": core, "cores": 1, "bytes_per_core": n}
                for pool, n in (("code", 4096), ("staging", 1024))
            ],
        )
        loader = add(
            "reserve",
            "loader.acquire",
            [acquired],
            core=0,
            buffer_id=token + "/loader",
            allocation_claims=[
                {"pool": "code_transfer", "core": 0, "cores": 1, "slots": 1}
            ],
        )
        read = add("hbm", "code.read", [loader], bytes=512, port=0)
        flow = add(
            "noc",
            "code.deliver",
            [read],
            bytes=512,
            src=card * 160 + 36,
            dst=card * 160 + core,
        )
        visible = add("sram", "code.visible", [flow], bytes=512)
        free_loader = add(
            "release", "loader.release", [visible], core=0, buffer_id=token + "/loader"
        )
        compute = add("vector", "kernel.compute", [free_loader], shape=[32768])
        done = add("release", "kernel.release", [compute])
        launches.append((loader, free_loader, compute, done))
    plan = {
        "operations": ops,
        "hardware": {
            "memory_plan": {
                "per_core_staging_bytes": 1024,
                "per_core_code_image_bytes": 4096,
            },
            "topology": {"open_calendar": True, "hbm_first_response_ticks": 660},
        },
    }
    summary, events = simulate(plan, trace_level="full")
    by = {row["id"]: row for row in events}
    late, first, second, independent = launches
    assert by[first[3]]["end_tick"] < 10**9
    assert by[second[3]]["end_tick"] < 10**9
    assert by[late[0]]["start_tick"] == 10**9
    assert by[first[1]]["end_tick"] == by[second[0]]["start_tick"]
    assert by[second[1]]["end_tick"] < by[first[2]]["end_tick"]
    assert by[independent[0]]["start_tick"] == by[first[0]]["start_tick"] == 0
    assert summary["code_transfer_peak_slots_per_card"] == {"0": 1, "1": 1}
    assert summary["drained"] and summary["traffic"]["hbm_service_bytes"] == 4 * 512
    return {
        "passed": True,
        "scope": "dynamic loader admission, independent cards and compute/load overlap",
        "conditions": "4 programs; 512 B code; 4096 B code slot + 1024 B staging/core; one transfer slot/card; first declared program releases at 1e9 ticks; other three release at zero",
        "summary": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS dynamic per-card loader slots, ready order and overlap")
