"""Check physical tracks and physical time against a retained scheduler trace."""

import argparse
from collections import Counter
import json
from pathlib import Path

from fast_runtime.render import resource_lanes


def check(directory):
    raw = json.loads((directory / "timed_trace.json").read_text())
    trace = json.loads((directory / "perfetto.json").read_text())
    names = {
        (row["pid"], row["tid"]): row["args"]["name"]
        for row in trace["traceEvents"]
        if row["ph"] == "M" and row["name"] == "thread_name"
    }
    actual, flows = Counter(), {}
    for row in trace["traceEvents"]:
        if row["ph"] in ("s", "f"):
            flows.setdefault(row["id"], {})[row["ph"]] = row["ts"]
        if row["ph"] not in ("X", "i"):
            continue
        lane = names[row["pid"], row["tid"]]
        if lane.startswith("Card "):
            assert int(lane.split()[1]) + 1 == row["pid"]
        assert row.get("dur", 0) >= 0
        if lane.endswith(" / 服务"):
            actual[
                row["args"]["id"],
                lane,
                round(row["ts"] * 66000),
                round((row["ts"] + row.get("dur", 0)) * 66000),
            ] += 1
    expected = Counter()
    for event in raw["events"]:
        begin = event.get("service_start_tick", event["start_tick"])
        if event["kind"] == "release":
            begin = event.get("reserved_since_tick", begin)
        for _, lane in resource_lanes(event):
            expected[event["id"], lane + " / 服务", begin, event["end_tick"]] += 1
    assert actual == expected, "rendered service differs from the actual resource group"
    assert all(set(f) == {"s", "f"} and f["s"] <= f["f"] for f in flows.values())
    # Parent nodes must be envelopes only; otherwise their own intervals would
    # disappear when the tree displays children for queue or completion markers.
    occupied = set(names.values())
    assert not any(
        " / ".join(lane.split(" / ")[:i]) in occupied
        for lane in occupied
        for i in range(1, len(lane.split(" / ")))
    ), "a service leaf is also a tree parent"
    return {
        "passed": True,
        "source_events": len(raw["events"]),
        "physical_service_intervals": sum(actual.values()),
        "dependency_flows": len(flows),
        "tracks": len(names),
        "conditions": "same retained events; 1 tick=1/66 ns; physical core group expansion; no resimulation",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.directory), indent=2))
