"""Render the retained scheduler intervals. All positions are global ticks."""

import json
from pathlib import Path

TITLE = "cost-model predicted timeline"
COLORS = {
    "gemm": "#345dba",
    "dense_projection": "#345dba",
    "vector": "#34877f",
    "hbm": "#d47d35",
    "network": "#884a9f",
    "queue": "#aa853e",
    "step": "#377398",
    "sram": "#bd8c35",
    "core": "#6556a6",
    "point": "#754a63",
}


def resource_lanes(event):
    """Expand only resources actually reserved by a grouped operation."""
    card = event.get("card", 0)
    resource = event["resource"].split(".")[0]
    if resource == "Network":
        router = int(event["resource"].split(".")[1])
        card, die, local = router // 160, router % 160 // 40, router % 40
        scope = "NoC + SU 路由" if event.get("su_wire_bytes") else "NoC 路由"
        yield {
            **event,
            "card": card,
            "core": die * 34 + local if local < 34 else -1,
        }, f"Card {card} / Die {die} / NoC router {local:02d} / {scope}"
    elif resource == "HBM":
        port = event.get("controller_port")
        lane = f"Card {card} / " + (
            f"Die {port // 2} / HBM port {port}"
            if port is not None
            else "HBM / 卡级聚合服务"
        )
        yield {**event, "core": -1}, lane
    elif resource in ("CUBE", "VEC", "SPE", "CORE", "TMA", "SRAM", "expert-staging"):
        first, width = event.get("core", 0), event.get("cores", 1)
        unit = {
            "CORE": "CORE 融合程序（整体服务）",
            "SRAM": "搬运单元 / SRAM port",
            "TMA": "搬运单元 / TMA",
            "expert-staging": "缓冲区预留",
        }.get(resource, resource + "（模型服务）")
        for core in range(first, first + width):
            yield {
                **event,
                "core": core,
                "cores": 1,
                "source_core_group": [first, width],
            }, f"Card {card} / Die {core // 34} / Core {core:03d} / {unit}"
    else:
        yield event, f"Card {card} / 同步与控制 / {resource}"


def render(out):
    data = json.loads((out / "timed_trace.json").read_text())
    events, total = data["events"], data["model_ticks"]
    if not events:
        raise ValueError("render requires --trace-level summary or detail")
    slices, chrome, lanes, lane_pids = [], [], {}, {}
    for card in range(8):
        chrome.append(
            {
                "ph": "M",
                "name": "process_name",
                "pid": card + 1,
                "args": {"name": f"WSE Card {card}"},
            }
        )
    chrome.append(
        {
            "ph": "M",
            "name": "process_name",
            "pid": 0,
            "args": {"name": "Requests / decode steps"},
        }
    )

    def add(event, lane, begin, end, category):
        if end < begin:
            raise ValueError("negative source interval in timeline")
        pid = event.get("card", 0) + 1 if lane.startswith("Card ") else 0
        if lane not in lanes:
            lanes[lane] = len(lanes) + 1
            lane_pids[lane] = pid
            chrome.append(
                {
                    "ph": "M",
                    "name": "thread_name",
                    "pid": pid,
                    "tid": lanes[lane],
                    "args": {"name": lane},
                }
            )
        tid = lanes[lane]
        slices.append(
            [
                begin,
                end,
                lane,
                event["name"],
                category,
                event["id"],
                event.get("request", -1),
                event.get("step", -1),
                event.get("layer", -1),
                event.get("card", -1),
                event.get("deps", []),
                event.get("core", -1),
                event.get("source_core_group"),
            ]
        )
        chrome.append(
            {
                "ph": "X",
                "ts": begin / 66000,
                "dur": (end - begin) / 66000,
                "pid": pid,
                "tid": tid,
                "name": event["name"],
                "cat": category,
                "args": {
                    k: event[k]
                    for k in (
                        "id",
                        "step",
                        "layer",
                        "card",
                        "bytes",
                        "deps",
                        "controller_port",
                        "row_ids",
                        "row_offsets",
                        "tensor",
                        "output_row_offset",
                        "source_admit_tick",
                        "source_queue_wait_ticks",
                        "receiver_ejection_floor_tick",
                        "core_cost_basis",
                        "core",
                        "source_core_group",
                        "ready_tick",
                        "start_tick",
                        "end_tick",
                    )
                    + (
                        (
                            "sram_requests",
                            "sram_reads_bytes",
                            "sram_writes_bytes",
                            "isolated_port_service_ticks",
                        )
                        if category == "sram"
                        else ()
                    )
                    if k in event
                },
            }
        )
        if begin == end:
            chrome[-1].update(ph="i", s="t")
            chrome[-1].pop("dur")
        return pid, tid

    locations = {}
    steps = {}
    for w in data.get("windows", []):
        request, step, layer = (w[k] for k in ("request", "step", "layer"))
        card = request % 8
        label = f"Request {request} / Step {step}"
        span = {
            "name": f"Layer {layer}",
            "card": card,
            "request": request,
            "step": step,
            "layer": layer,
            "id": f"span/{request}/{step}/{layer}",
        }
        add(span, label, w["start_tick"], w["end_tick"], "step")
        a, b = steps.get((step, card), (total, 0))
        steps[step, card] = (min(a, w["start_tick"]), max(b, w["end_tick"]))
    for e in events:
        card = e.get("card", 0)
        representative = None
        for physical, lane in resource_lanes(e):
            if "first_dependency_tick" in e:
                add(
                    physical,
                    lane + " / 等待依赖",
                    e["first_dependency_tick"],
                    e["ready_tick"],
                    "queue",
                )
            admitted = e.get("source_admit_tick", e["ready_tick"])
            if admitted > e["ready_tick"]:
                add(physical, lane + " / 源端排队", e["ready_tick"], admitted, "queue")
            if e["start_tick"] > admitted:
                add(physical, lane + " / 资源排队", admitted, e["start_tick"], "queue")
            begin = e["start_tick"]
            if "service_start_tick" in e:
                begin = e["service_start_tick"]
                if begin > e["start_tick"]:
                    add(physical, lane + " / 等待服务", e["start_tick"], begin, "queue")
            if e["kind"] == "release" and "reserved_since_tick" in e:
                begin = e["reserved_since_tick"]
            pid, tid = add(physical, lane + " / 服务", begin, e["end_tick"], e["kind"])
            if representative is None:
                representative = pid, tid
        pid, tid = representative
        if "wire_bytes" in e or "service_bytes" in e:
            chrome.append(
                {
                    "ph": "C",
                    "name": "completed service bytes per interval",
                    "ts": e["end_tick"] / 66000,
                    "pid": pid,
                    "tid": tid,
                    "args": {"bytes": e.get("wire_bytes", e.get("service_bytes", 0))},
                }
            )
        locations[e["id"]] = (
            pid,
            tid,
            e["end_tick"] if e["kind"] == "release" else begin,
            e["end_tick"],
        )
        if "wire_bytes" in e:
            physical, lane = next(resource_lanes(e))
            if "injection_end_tick" in e:
                add(
                    physical,
                    lane + " / 源端注入区间",
                    e["start_tick"],
                    e["injection_end_tick"],
                    "network",
                )
            for router, tick in e.get("destination_ticks", {}).items():
                router = int(router)
                destination_card, die, local = (
                    router // 160,
                    router % 160 // 40,
                    router % 40,
                )
                arrival = {
                    **e,
                    "card": destination_card,
                    "core": die * 34 + local if local < 34 else -1,
                    "name": e["name"] + " · 数据可用",
                }
                add(
                    arrival,
                    f"Card {destination_card} / Die {die} / NoC router {local:02d} / 数据可用",
                    tick,
                    tick,
                    "point",
                )
            for field, label in (
                ("src_retire_tick", "源端退休"),
                ("drain_tick", "路由排空"),
            ):
                if field in e:
                    add(
                        {**physical, "name": e["name"] + " · " + label},
                        lane + " / " + label,
                        e[field],
                        e[field],
                        "point",
                    )
        if not data.get("windows"):
            key = (e.get("step", -1), card)
            a, b = steps.get(key, (total, 0))
            steps[key] = (min(a, e["start_tick"]), max(b, e["end_tick"]))
    for e in events:
        for pred in e.get("deps", []):
            if pred not in locations:
                continue
            source_pid, p, _, end = locations[pred]
            target_pid, dest, start, _ = locations[e["id"]]
            flow = f"{pred}/{e['id']}"
            for phase, t, pid, lane_id in (
                ("s", end, source_pid, p),
                ("f", start, target_pid, dest),
            ):
                chrome.append(
                    {
                        "ph": phase,
                        "name": "dependency",
                        "cat": "RAW/control",
                        "ts": t / 66000,
                        "pid": pid,
                        "tid": lane_id,
                        "id": flow,
                        "bp": "e",
                    }
                )
    for order, lane in enumerate(sorted(lanes)):
        chrome.append(
            {
                "ph": "M",
                "name": "thread_sort_index",
                "pid": lane_pids[lane],
                "tid": lanes[lane],
                "args": {"sort_index": order},
            }
        )
    (out / "perfetto.json").write_text(
        json.dumps(
            {
                "traceEvents": chrome,
                "displayTimeUnit": "ns",
                "metadata": {
                    "model": TITLE,
                    "capture": data["capture"],
                    "hierarchy": "card / die / physical core / modeled compute unit or data mover",
                    "compute_scope": "cost-model resource reservations; CORE is aggregate fused service, not a fabricated per-unit native busy interval",
                    "dependency_flow_scope": "logical operation group, linked through one representative physical lane",
                    "uncaptured_scope": "not collected, not idle",
                },
            },
            separators=(",", ":"),
        )
    )
    template = Path(__file__).with_name("timeline.html").read_text()
    payload = json.dumps(
        {"rows": slices, "total": total, "coverage": data["capture"], "colors": COLORS},
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    (out / "swimlane.html").write_text(template.replace("__DATA__", payload))
    # Step envelopes include internal stalls; use the retained extent only.
    width = 930
    x0 = 135
    scale = 760 / total
    cards = sorted({card for _, card in steps})
    card_steps = {
        card: sorted((s, a, b) for (s, c), (a, b) in steps.items() if c == card)
        for card in cards
    }
    # A step's retained envelope may start at an independent old-state read.
    # Keep overlapping envelopes visible instead of painting one over another.
    height = 90 + sum(18 + 26 * len(card_steps[c]) for c in cards)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#25334b"><text x="20" y="25" font-size="18">{TITLE}</text><text x="20" y="48" font-size="12">Step resource envelopes, including early state reads and reservations · total {total/66000000:.4f} ms</text>'
    ]
    y = 63
    for card in cards:
        svg.append(f'<text x="20" y="{y+16}" font-size="13">Card {card}</text>')
        for step, a, b in card_steps[card]:
            x = x0 + a * scale
            w = (b - a) * scale
            svg.append(
                f'<rect x="{x:.2f}" y="{y}" width="{max(.1,w):.2f}" height="22" fill="{["#377398","#427d6c","#71598b"][step%3]}"><title>Step {step}, ticks {a}–{b}</title></rect>'
            )
            if w > 52:
                svg.append(
                    f'<text x="{x+5:.2f}" y="{y+16}" fill="white" font-size="12">Step {step}</text>'
                )
            y += 26
        y += 18
    (out / "overview.svg").write_text("".join(svg) + "</g></svg>")
