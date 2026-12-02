"""Stream SSM's native cycle trace and retain a declared diagnostic window."""

import bisect
import hashlib
import json
from pathlib import Path
import re


def stream_events(path):
    # TraceLogger::ToJson().dump(1) has one event object at indentation two.
    # Nested JSON is decoded normally; the indentation identifies boundaries
    # without loading hundreds of MB of counters into Python objects.
    chunk = []
    with Path(path).open() as source:
        for line in source:
            if line.rstrip() == "  {":
                chunk = [line]
            elif chunk:
                chunk.append(line)
                if line.startswith("  }"):
                    yield json.loads("".join(chunk).rstrip().removesuffix(","))
                    chunk = []
    if chunk:
        raise ValueError("truncated native trace event")


def collect(output, end_cycle=5000):
    output = Path(output)
    from coupled_report import core_locations

    core_label = core_locations(output)
    run_manifest = (
        json.loads((output / "manifest.json").read_text())
        if (output / "manifest.json").exists()
        else {}
    )
    decision_file = output / "bundle/decision.json"
    layer = (
        json.loads(decision_file.read_text()).get("layer", 0)
        if decision_file.exists()
        else 0
    )
    capture = run_manifest.get("native_trace", {}).get("cycle_window")
    begin_cycle, end_cycle = map(int, capture.split(":")) if capture else (0, end_cycle)
    slices = []
    points = []
    flow_events = []
    op_bounds = {}
    records = []
    native_lanes = {}
    core_path = output / "bundle/core0"
    if not (core_path / "graph.json").exists():
        return slices, points, [], {}
    graph = json.loads((core_path / "graph.json").read_text())
    operations = graph["operations"]
    starts = [o["pc_begin"] for o in operations]

    def operation(pc):
        i = bisect.bisect_right(starts, pc) - 1
        return operations[i] if i >= 0 and pc < operations[i]["pc_end"] else None

    for path in sorted(output.glob("ssm.core*.swimlane.json")):
        core = int(path.name.split(".")[1][4:])
        instance_graph = output / "bundle" / f"core{core}" / "graph.json"
        if not instance_graph.exists():
            raise ValueError("native trace lacks per-instance PC mapping")
        graph = json.loads(instance_graph.read_text())
        operations = graph["operations"]
        starts = [o["pc_begin"] for o in operations]
        processes = {}
        threads = {}
        kept = set()
        count = 0
        selected = 0
        sha = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        for e in stream_events(path):
            count += 1
            phase = e.get("ph")
            pid = e.get("pid", 0)
            tid = e.get("tid", 0)
            if phase == "M":
                if e["name"] == "process_name":
                    processes[pid] = e["args"]["name"]
                if e["name"] == "thread_name":
                    threads[(pid, tid)] = e["args"]["name"]
                continue
            cycle = e.get("ts", 0)
            args = e.get("args", {})
            hint = args.get("block-hint", "")
            pc = re.search(r"(?:BPC\s+|pc=)(0x[0-9a-fA-F]+)", hint)
            op = operation(int(pc.group(1), 16)) if pc else None
            if phase in ("s", "t", "f"):
                flow_events.append((core, e))
                continue
            if phase != "X" or (op is None and not begin_cycle <= cycle <= end_cycle):
                continue
            if e.get("dur", 0) < 0 or cycle < 0:
                raise ValueError("invalid native interval")
            selected += 1
            if "id" in e:
                kept.add(e["id"])
            process = processes.get(pid, str(pid))
            track = threads.get((pid, tid), str(tid))
            lane = f"{core_label(core)} / SSM / {process} / " + (
                "blocks" if op else track + " [window]"
            )
            native_lanes[(core, pid, tid)] = lane
            raw = dict(
                e,
                original_cycle=cycle,
                original_duration_cycles=e.get("dur", 0),
                clock_domain="core",
                global_start_tick=0,
                op_id=op["op_id"] if op else None,
                source_file=path.name,
            )
            start = cycle * 40
            end = (cycle + e.get("dur", 0)) * 40
            identity = f"ssm:c{core}:e{e.get('id',count)}"
            if re.fullmatch(r"(?:rd|wr)_(?:req|rsp|resp)", e.get("name", "")):
                points.append(
                    {
                        "lane": lane,
                        "name": e["name"],
                        "tick": start,
                        "id": identity,
                        "raw": raw,
                    }
                )
            else:
                slices.append(
                    {
                        "lane": lane,
                        "name": e["name"],
                        "start": start,
                        "end": end,
                        "kind": "native",
                        "id": identity,
                        "raw": raw,
                    }
                )
            if op:
                old = op_bounds.setdefault(op["op_id"], [start, end, op])
                old[0] = min(old[0], start)
                old[1] = max(old[1], end)
        records.append(
            {
                "core": core,
                "file": path.name,
                "sha256": sha,
                "raw_events": count,
                "selected_slices_and_points": selected,
            }
        )
        # Flow endpoints carry original cycles; the nudged display ts is not
        # treated as the producer's completion timestamp.
        flow_events = [
            (c, e)
            for c, e in flow_events
            if c != core
            or (
                e.get("args", {}).get("srcEvent") in kept
                and e.get("args", {}).get("dstEvent") in kept
            )
        ]
    flows = []
    native_flows = {}
    for core, e in flow_events:
        lane = native_lanes.get((core, e.get("pid", 0), e.get("tid", 0)))
        if lane is not None:
            native_flows.setdefault((core, e["id"]), []).append((e, lane))
    for (core, identity), events in native_flows.items():
        begins = [(e, lane) for e, lane in events if e["ph"] == "s"]
        ends = [(e, lane) for e, lane in events if e["ph"] == "f"]
        if len(begins) == 1 and len(ends) == 1:
            a, alane = begins[0]
            b, blane = ends[0]
            flows.append(
                {
                    "id": f"native:c{core}:flow{identity}",
                    "points": [(alane, a["ts"] * 40), (blane, b["ts"] * 40)],
                    "raw": {
                        "original_source_cycle": a["ts"],
                        "original_destination_cycle": b["ts"],
                        "clock_domain": "core",
                        "source": a.get("args", {}),
                        "destination": b.get("args", {}),
                    },
                }
            )
    for oid, (start, end, op) in op_bounds.items():
        name = op["output"]
        stage = (
            "mHC attention"
            if name.startswith("hc_attn")
            else (
                "mHC FFN"
                if name.startswith("hc_ffn")
                else (
                    "MoE"
                    if name.startswith(
                        (
                            "router",
                            "expert",
                            "shared",
                            "routing",
                            "score",
                            "selected",
                            "greater",
                            "ties",
                            "precedes",
                            "weight",
                        )
                    )
                    else "attention and state"
                )
            )
        )
        lane = f"Layer {layer} / card " + str(op.get("owner_card", 0)) + " / " + stage
        slices.append(
            {
                "lane": lane,
                "name": op["pypto_op"] + " / " + name,
                "start": start,
                "end": end,
                "kind": "operation",
                "id": oid,
                "raw": {
                    "op_id": oid,
                    "pc_begin": op["pc_begin"],
                    "pc_end": op["pc_end"],
                    "basis": "union envelope of native block residence events",
                },
            }
        )
        op_bounds[oid].append(lane)
    for oid, bound in op_bounds.items():
        for dep in bound[2]["dependencies"]:
            if dep in op_bounds:
                producer = op_bounds[dep]
                flows.append(
                    {
                        "id": dep + "->" + oid,
                        "points": [(producer[3], producer[1]), (bound[3], bound[0])],
                    }
                )
    manifest = {
        "clock": "SSM cycles -> ticks via cycle*40; global origin=0 for this boot",
        "mapped_blocks": "only events present in the native capture; interval endpoints retained without clipping",
        "detail_window_core_cycles": [begin_cycle, end_cycle],
        "outside_window": "micro events not collected in this derived view, never labeled idle",
        "files": records,
        "mapped_operations": len(op_bounds),
        "native_dependency_events": len(flow_events),
    }
    (output / "native_trace_selection.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    (output / "native_dependency_events.json").write_text(
        json.dumps([dict(e, core_id=c, clock_domain="core") for c, e in flow_events])
        + "\n"
    )
    return slices, points, flows, manifest
