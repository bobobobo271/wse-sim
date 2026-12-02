"""Verify and render only events emitted by the native coupled probe."""

from collections import defaultdict
import hashlib
import html
import json
import math
import re
from pathlib import Path
import shutil
import subprocess
import time


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def overview_group(lane):
    """Readable per-card union of captured occupancy; never a utilization sum."""
    network = re.match(r"NoC / router (\d+) / dir (\d+)", lane)
    if network:
        router, direction = map(int, network.groups())
        kind = "SU" if direction >= 6 else "inter-die" if direction >= 4 else "NoC"
        return f"Card {router // 160} / {kind} links"
    memory = re.match(r"(SRAM|HBM|DOORBELL) / router (\d+) / service", lane)
    if memory:
        return f"Card {int(memory[2]) // 160} / {memory[1]} service"
    card = re.search(r"[Cc]ard (\d+)", lane)
    if card:
        prefix = f"Card {card[1]} / "
        if " / SSM / " in lane:
            unit = lane.split(" / SSM / ", 1)[1].split(" / ", 1)[0].split("_", 1)[0]
            return prefix + "SSM " + unit
        return prefix + lane.rsplit(" / ", 1)[-1]
    request = re.match(r"Request (\d+) / ", lane)
    if request:
        return f"Request {request[1]} / " + lane.rsplit(" / ", 1)[-1]
    return lane


def read(output, detail_window=None):
    raw = output / "execution.events.jsonl"
    events = []
    selected = set()
    digest = hashlib.sha256()
    operation_kinds = {
        "op_release",
        "op_complete",
        "decision_verified",
        "dependency_wait_begin",
        "dependency_wait_end",
    }
    with raw.open("rb") as source:
        for line in source:
            digest.update(line)
            event = json.loads(line)
            if detail_window is None or event["kind"] in operation_kinds:
                events.append(event)
                continue
            key = event["src_id"], event["txn_id"]
            if (
                event["kind"] == "request"
                and detail_window[0] <= event["tick"] < detail_window[1]
            ):
                selected.add(key)
            if key in selected:
                events.append(event)
                if event["kind"] == "response":
                    selected.remove(key)
    summary = json.loads((output / "execution.summary.json").read_text())
    return events, summary, digest.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(output):
    output = Path(output)
    if (output / "bundle/schedule.tsv").exists():
        from stream_verify import verify as verify_coupled
        from placement_report import report

        result = verify_coupled(output)
        report(output)
        return result
    events, summary, digest = read(output)
    check(
        events and summary["numeric_equal"] and summary["drained"],
        "incomplete or incorrect execution",
    )
    check(
        summary["stop_code"] == 0 and summary["runtime_pv_writes"] == 0,
        "abnormal stop or PV bypass",
    )
    check(
        summary["retired_insts"] > 0 and summary["retired_blocks"] > 0,
        "no instruction retirement",
    )
    transactions = defaultdict(dict)
    links = defaultdict(list)
    allowed = {"request", "sram_queued", "sram_complete", "response", "link"}
    for event in events:
        check(event["kind"] in allowed, "unknown timed-event kind")
        check(
            isinstance(event["tick"], int)
            and 0 <= event["tick"] <= summary["model_ticks"],
            "invalid physical timestamp",
        )
        if event["kind"] == "link":
            check(
                event["tick"] % 33 == 0 and event["duration_ticks"] == 33,
                "invalid NoC clock conversion",
            )
            check(event["wire_bytes"] == 64, "invalid wire flit")
            links[(event["node"], event["direction"])].append(event["tick"])
        else:
            key = (event["src_id"], event["txn_id"])
            check(event["kind"] not in transactions[key], "duplicate transaction phase")
            transactions[key][event["kind"]] = event
    port = []
    queue_ticks = 0
    read_bytes = write_bytes = 0
    occupancy = []
    for key, phases in transactions.items():
        check(set(phases) == allowed - {"link"}, f"incomplete transaction {key}")
        req, queued, complete, response = [
            phases[name]
            for name in ("request", "sram_queued", "sram_complete", "response")
        ]
        check(
            req["tick"]
            <= queued["tick"]
            <= queued["start_tick"]
            == complete["start_tick"]
            < complete["tick"]
            <= response["tick"],
            "causal service/visibility violation",
        )
        check(
            all(
                e["address"] == req["address"]
                and e["bytes"] == req["bytes"]
                and e["is_read"] == req["is_read"]
                for e in phases.values()
            ),
            "transaction identity/data range changed",
        )
        check(
            complete["tick"] % 33 == 0 and complete["start_tick"] % 33 == 0,
            "SRAM commit off NoC edge",
        )
        check(0 < req["bytes"] <= 256, "unsupported beat size")
        check(
            req["address"] + req["bytes"] <= 64 << 20
            or (req["address"] == 0x10009000 and req["bytes"] <= 4),
            "address out of probe range",
        )
        port.append((complete["start_tick"], complete["tick"]))
        queue_ticks += queued["start_tick"] - queued["tick"]
        read_bytes += req["bytes"] if req["is_read"] else 0
        write_bytes += req["bytes"] if not req["is_read"] else 0
        occupancy.extend([(req["tick"], 1), (response["tick"], -1)])
    port.sort()
    check(
        all(a[1] <= b[0] for a, b in zip(port, port[1:], strict=False)),
        "shared SRAM port overbooked",
    )
    for times in links.values():
        times.sort()
        check(
            all(a + 33 <= b for a, b in zip(times, times[1:], strict=False)),
            "directional link overbooked",
        )
    outstanding = peak = 0
    for _, change in sorted(occupancy):
        outstanding += change
        peak = max(peak, outstanding)
        check(0 <= outstanding <= 8, "finite outstanding reservation violated")
    check(
        outstanding == 0
        and len(transactions) == summary["sent"] == summary["received"],
        "transaction conservation failed",
    )
    check(
        sum(e.get("wire_bytes", 0) for e in events) == summary["wire_bytes"],
        "wire-byte accounting failed",
    )
    check(
        summary["network_injected_payload_bytes"]
        == summary["network_delivered_payload_bytes"],
        "payload conservation failed",
    )
    result = {
        "schema_version": "wse-probe-verification-1",
        "passed": True,
        "scope": summary["scope"],
        "full_decode_passed": False,
        "raw_events_sha256": digest,
        "transactions": len(transactions),
        "model_time_ns": summary["model_ticks"] / 66,
        "peak_outstanding": peak,
        "sram_read_bytes": read_bytes,
        "sram_write_bytes": write_bytes,
        "sram_queue_wait_sum_ns": queue_ticks / 66,
        "sram_service_sum_ns": sum(end - start for start, end in port) / 66,
        "sram_port_occupancy_fraction": sum(end - start for start, end in port)
        / summary["model_ticks"],
        "sram_effective_GB_s": (read_bytes + write_bytes) * 66 / summary["model_ticks"],
        "link_bound_GB_s_per_direction": 128,
        "output_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.glob("execution.core*.output.bin")
        },
        "not_collected": [
            "internal CUBE/VEC/SPE busy intervals",
            "decode layers",
            "HBM",
            "multi-die/SU",
        ],
        "checks": [
            "native numerical check with declared error bounds in execution.summary.json",
            "real retirement and HALT",
            "transaction phases and visibility",
            "finite 8-entry admission",
            "SRAM/link exclusivity",
            "physical clock edges",
            "payload/wire conservation",
            "all outstanding work drained",
        ],
    }
    save(output / "verification.json", result)
    return result


def render(output, detail_window=None):
    render_begin = time.monotonic()
    output = Path(output)
    if (
        detail_window is None
        and (output / "execution.events.jsonl").stat().st_size > 256 << 20
    ):
        detail_window = (0, 400000)
    events, summary, digest = read(output, detail_window)
    slices, points, flows = [], [], []
    from native_trace import collect

    native_slices, native_points, native_flows, native_manifest = collect(output)
    slices.extend(native_slices)
    points.extend(native_points)
    flows.extend(native_flows)
    from coupled_report import core_locations, operation_view

    core_label = core_locations(output)

    op_slices, op_points, op_flows = operation_view(output, events)
    slices.extend(op_slices)
    points.extend(op_points)
    flows.extend(op_flows)
    state_manifest = None
    if (output / "bundle/schedule.tsv").exists():
        from state_events import export as export_states

        state_manifest = export_states(output)
        for line in (
            (output / "execution.kv_state_events.jsonl").read_text().splitlines()
        ):
            state = json.loads(line)
            points.append(
                {
                    "lane": f"Request {state['request_id']} / step {state['decode_step']} / layer {state['layer_id']} / KV state",
                    "name": state["kind"],
                    "tick": state["tick"],
                    "id": f"state:{state['request_id']}:{state['decode_step']}:{state['layer_id']}:{state['kind']}",
                    "raw": state,
                }
            )
    transactions = defaultdict(dict)
    for event in events:
        key = f"c{event['src_id']}:t{event['txn_id']}"
        if event["kind"] == "link":
            slices.append(
                {
                    "lane": f"NoC / router {event['node']} / dir {event['direction']}",
                    "name": "wire flit 64 B",
                    "start": event["tick"],
                    "end": event["tick"] + 33,
                    "kind": "network",
                    "id": key,
                    "raw": event,
                }
            )
        elif event["kind"] in {
            "request",
            "response",
            "sram_queued",
            "sram_complete",
            "hbm_queued",
            "hbm_complete",
        }:
            transactions[key][event["kind"].replace("hbm_", "sram_")] = event
    for core in summary["cores"]:
        slices.append(
            {
                "lane": f"{core_label(core['id'])} / lifecycle",
                "name": "execute + wait (not FU busy)",
                "start": 0,
                "end": core["cycles"] * 40,
                "kind": "core",
                "id": f"core{core['id']}",
                "raw": dict(original_cycle=core["cycles"], clock_domain="core", **core),
            }
        )
    for key, phases in transactions.items():
        req, queued, complete, response = [
            phases[name]
            for name in ("request", "sram_queued", "sram_complete", "response")
        ]
        name = (
            "read" if req["is_read"] else "write"
        ) + f" {req['bytes']} B @ {req['address']:#x}"
        lane = f"{core_label(req['src_id'])} / transactions"
        tier = req.get("storage_tier", "sram").upper()
        memory_lane = (
            f"{tier} / router {req['resource_router']} / service"
            if "resource_router" in req
            else "SRAM / shared service port"
        )
        # Completion can wait for a dependency/response queue. Only the service
        # interval booked by the actual memory scheduler occupies this port.
        service_end = complete.get("service_end_tick", complete["tick"])
        points.extend(
            [
                {
                    "lane": lane,
                    "name": "issue " + name,
                    "tick": req["tick"],
                    "id": key,
                    "raw": req,
                },
                {
                    "lane": lane,
                    "name": "response " + name,
                    "tick": response["tick"],
                    "id": key,
                    "raw": response,
                },
            ]
        )
        if queued["start_tick"] > queued["tick"]:
            slices.append(
                {
                    "lane": f"{core_label(req['src_id'])} / {tier} queued",
                    "name": name,
                    "start": queued["tick"],
                    "end": queued["start_tick"],
                    "kind": "queue",
                    "id": key,
                    "raw": queued,
                }
            )
        slices.append(
            {
                "lane": memory_lane,
                "name": name,
                "start": complete["start_tick"],
                "end": service_end,
                "kind": "memory",
                "id": key,
                "raw": complete,
            }
        )
        flows.append(
            {
                "id": key,
                "points": [
                    (lane, req["tick"]),
                    (memory_lane, complete["start_tick"]),
                    (memory_lane, complete["tick"]),
                    (lane, response["tick"]),
                ],
            }
        )
    lanes = sorted({s["lane"] for s in slices + points})
    coverage = {}
    if detail_window:
        for lane in lanes:
            if lane.startswith(
                ("NoC /", "SRAM /", "HBM /", "DOORBELL /")
            ) or lane.endswith((" / transactions", " queued")):
                coverage[lane] = list(detail_window)
    native_window = native_manifest.get("detail_window_core_cycles")
    if native_window:
        for item in native_slices + native_points:
            coverage[item["lane"]] = [x * 40 for x in native_window]
    chrome = []
    tids = {lane: i + 1 for i, lane in enumerate(lanes)}
    for lane, tid in tids.items():
        chrome.append(
            {
                "ph": "M",
                "name": "thread_name",
                "pid": 1,
                "tid": tid,
                "args": {"name": lane},
            }
        )
    for s in slices:
        chrome.append(
            {
                "ph": "X",
                "name": s["name"],
                "cat": s["kind"],
                "ts": s["start"] / 66000,
                "dur": (s["end"] - s["start"]) / 66000,
                "pid": 1,
                "tid": tids[s["lane"]],
                "args": dict(transaction=s["id"], **s["raw"]),
            }
        )
    for p in points:
        chrome.append(
            {
                "ph": "i",
                "s": "t",
                "name": p["name"],
                "ts": p["tick"] / 66000,
                "pid": 1,
                "tid": tids[p["lane"]],
                "args": dict(transaction=p["id"], **p["raw"]),
            }
        )
    for flow in flows:
        for i, (lane, tick) in enumerate(flow["points"]):
            chrome.append(
                {
                    "ph": (
                        "s" if i == 0 else "f" if i == len(flow["points"]) - 1 else "t"
                    ),
                    "name": "memory dependency",
                    "cat": "causality",
                    "id": flow["id"],
                    "ts": tick / 66000,
                    "pid": 1,
                    "tid": tids[lane],
                    "bp": "e",
                    "args": flow.get("raw", {}),
                }
            )
    outstanding = 0
    for event in sorted(events, key=lambda e: e["tick"]):
        if event["kind"] in {"request", "response"}:
            outstanding += 1 if event["kind"] == "request" else -1
            chrome.append(
                {
                    "ph": "C",
                    "name": (
                        "selected-window outstanding transactions"
                        if detail_window
                        else "outstanding transactions"
                    ),
                    "ts": event["tick"] / 66000,
                    "pid": 1,
                    "args": {"count": outstanding},
                }
            )
    save(
        output / "perfetto.json",
        {
            "traceEvents": chrome,
            "displayTimeUnit": "ns",
            "metadata": {
                "tick_ns": "1/66",
                "raw_sha256": digest,
                "scope": summary["scope"],
                "native_trace_selection": native_manifest,
                "kv_state_events": state_manifest,
                "memory_network_detail_window_ticks": detail_window,
                "operation_coverage": "all operations; detail-window transactions retained through response",
            },
        },
    )
    data = {
        "slices": slices,
        "points": points,
        "lanes": lanes,
        "total": summary["model_ticks"],
        "raw_sha256": digest,
        "detail_window": detail_window,
        "lane_capture_windows": coverage,
        "groups": {lane: overview_group(lane) for lane in lanes},
    }
    save(output / "view_data.json", data)
    colors = {
        "core": "#6a7897",
        "network": "#17887e",
        "memory": "#c45735",
        "queue": "#d9aa35",
        "native": "#6270c0",
        "operation": "#9562a5",
    }
    overview_groups = defaultdict(list)
    for lane in lanes:
        overview_groups[overview_group(lane)].append(lane)
    overview_lanes = sorted(overview_groups)
    overview_windows = {
        group: coverage[members[0]]
        for group, members in overview_groups.items()
        if members[0] in coverage
        and all(coverage.get(x) == coverage[members[0]] for x in members)
    }
    width, left, row = 1600, 390, 24
    height = 115 + row * len(overview_lanes)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#fff"/><style>text{{font-family:Arial,sans-serif;font-size:12px}}</style>',
        '<text x="20" y="25" style="font-size:20px">Real PyPTO → BlockISA → SSM + WSE: '
        + html.escape(summary["scope"])
        + "</text>",
        '<text x="20" y="48">Per-card occupancy union, not utilization. Exact core/link/layer events remain in HTML/Perfetto. Reduced diagnostic; full decode pending.</text>',
        '<text x="20" y="65">Grey background: outside the detail capture window, not idle. Retained transactions may finish beyond that window.</text>',
    ]
    for i, lane in enumerate(overview_lanes):
        y = 78 + i * row
        svg.append(
            f'<text x="16" y="{y+17}">{html.escape(lane[:52])}</text><path d="M {left} {y+row-1} H {width-20}" stroke="#ddd"/>'
        )
        if lane in overview_windows:
            start, end = overview_windows[lane]
            for a, b in ((0, start), (end, data["total"])):
                a, b = max(0, a), min(data["total"], b)
                if a < b:
                    x = left + (width - left - 20) * a / data["total"]
                    w = (width - left - 20) * (b - a) / data["total"]
                    svg.append(
                        f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="20" fill="#e3e6eb"/>'
                    )
    # Raster-width occupancy bins bound SVG complexity even for millions of
    # wire flits. No new duration is inferred: a bin means at least one raw
    # interval intersects it. Event IDs and exact endpoints remain in view_data.
    pixels = width - left - 20
    occupied = {}
    for s in slices:
        key = (overview_group(s["lane"]), s["kind"])
        bins = occupied.setdefault(key, bytearray(pixels))
        lo = min(pixels - 1, int(pixels * s["start"] / data["total"]))
        hi = min(pixels, max(lo + 1, math.ceil(pixels * s["end"] / data["total"])))
        bins[lo:hi] = b"\1" * (hi - lo)
    lane_indices = {lane: i for i, lane in enumerate(overview_lanes)}
    for (lane, kind), bins in sorted(occupied.items()):
        lo = 0
        while lo < pixels:
            if not bins[lo]:
                lo += 1
                continue
            hi = lo + 1
            while hi < pixels and bins[hi]:
                hi += 1
            y = 78 + lane_indices[lane] * row
            svg.append(
                f'<rect x="{left+lo}" y="{y}" width="{hi-lo}" height="18" fill="{colors[kind]}"/>'
            )
            lo = hi
    for i in range(6):
        x = left + (width - left - 20) * i / 5
        anchor = "end" if i == 5 else "start" if i == 0 else "middle"
        svg.append(
            f'<text x="{x:.2f}" y="{height-12}" text-anchor="{anchor}">{data["total"]*i/5/66:.1f} ns</text>'
        )
    seen_points = set()
    for point in points:
        x = left + (width - left - 20) * point["tick"] / data["total"]
        key = (overview_group(point["lane"]), int(x))
        if key in seen_points:
            continue
        seen_points.add(key)
        y = 87 + lane_indices[overview_group(point["lane"])] * row
        svg.append(
            f'<circle cx="{x:.3f}" cy="{y}" r="1.5" fill="#37465e"><title>{html.escape(point["id"]+" "+point["name"])}</title></circle>'
        )
    svg.append("</svg>")
    (output / "overview.svg").write_text("\n".join(svg))
    converter = shutil.which("rsvg-convert")
    if converter:
        subprocess.run(
            [
                converter,
                "-o",
                str(output / "overview.png"),
                str(output / "overview.svg"),
            ],
            check=True,
        )
    template = (Path(__file__).resolve().parents[1] / "trace/swimlane.html").read_text()
    (output / "swimlane.html").write_text(
        template.replace(
            "__DETAIL__",
            (
                "显示全部算子；访存与网络细节选取 request tick 位于 "
                + str(detail_window)
                + " 的事务，并保留到响应完成。"
                if detail_window
                else "访存与网络事件完整展示。"
            ),
        )
        .replace("__SCOPE__", html.escape(summary["scope"]))
        .replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    )
    save(
        output / "render_manifest.json",
        {
            "schema_version": "wse-render-1",
            "raw_events_sha256": digest,
            "physical_tick_ns": "1/66",
            "chrome_timestamp_unit": "microseconds",
            "intervals": len(slices),
            "points": len(points),
            "dependency_flows": len(flows),
            "scope": summary["scope"],
            "native_trace_selection": native_manifest,
            "memory_network_detail_window_ticks": detail_window,
            "operation_coverage": "all operations",
            "overview_grouping": dict(overview_groups),
            "overview_semantics": "union of captured occupied time bins; no utilization or duration inferred",
            "host_render_seconds": time.monotonic() - render_begin,
            "png_converter": converter,
        },
    )
