"""Evidence checks and operation intervals for the persistent EP8 layer gate."""

from collections import defaultdict
import json
import re
from pathlib import Path


def verify(output):
    # One validator for single-card, EP8 and EP8+TP bundles; keep the public API.
    from stream_verify import verify as verify_stream

    return verify_stream(output)


def core_locations(output):
    path = Path(output) / "bundle/decision.json"
    decision = json.loads(path.read_text()) if path.exists() else {}
    routers = decision.get("core_routers")
    if routers is None and decision.get("instantiated_cores", 8) == 8:
        routers = [card * 160 for card in range(8)]

    def label(instance):
        if routers is None or instance >= len(routers):
            return f"Core {instance}"
        router = routers[instance]
        return f"Card {router // 160} / die {router % 160 // 40} / core {router % 40}"

    return label


def operation_view(output, events):
    root = Path(output)
    workload = root / "bundle/workload.json"
    if not workload.exists():
        return [], [], []
    ops = {o["op_index"]: o for o in json.loads(workload.read_text())["operations"]}
    layer = json.loads((Path(output) / "bundle/decision.json").read_text())["layer"]

    def location(op):
        match = re.match(r"(?:request(\d+)_)?(?:step(\d+)_)?layer(\d+)_", op["output"])
        if match:
            return f"Request {match[1] or 0} / step {match[2] or 0} / layer {match[3]}"
        match = re.match(r"step(\d+)_", op["output"])
        return (
            f"Request 0 / step {match[1]} / embedding or head"
            if match
            else f"Layer {layer}"
        )

    core_label = core_locations(output)
    records = defaultdict(dict)
    waits = {}
    slices = []
    points = []
    flows = []
    for e in events:
        if e["kind"] in ("op_release", "op_complete"):
            records[e["op_index"]][e["kind"]] = e
        elif e["kind"] == "dependency_wait_begin":
            waits[(e["src_id"], e["txn_id"])] = e
        elif e["kind"] == "dependency_wait_end":
            a = waits.pop((e["src_id"], e["txn_id"]))
            slices.append(
                {
                    "lane": f"{core_label(e['src_id'])} / dependency wait",
                    "name": "wait for producer completion",
                    "start": a["tick"],
                    "end": e["tick"],
                    "kind": "queue",
                    "id": f"wait:c{e['src_id']}:t{e['txn_id']}",
                    "raw": {"begin": a, "end": e},
                }
            )
        elif e["kind"] == "decision_verified":
            points.append(
                {
                    "lane": f"{location(ops[e['op_index']])} / decisions",
                    "name": "SSM decision verified at producer completion",
                    "tick": e["tick"],
                    "id": f"decision:{e['op_index']}",
                    "raw": e,
                }
            )
    bounds = {}
    for oid, op in ops.items():
        a, b = records[oid]["op_release"], records[oid]["op_complete"]
        lane = f"{location(op)} / {core_label(op.get('core_instance', op['owner_card']))} / IR operations"
        slices.append(
            {
                "lane": lane,
                "name": op["output"],
                "start": a["tick"],
                "end": b["tick"],
                "kind": "operation",
                "id": op["op_id"],
                "raw": {
                    "operation": op,
                    "release": a,
                    "complete": b,
                    "basis": "actual device gate completion; includes compute and waits",
                },
            }
        )
        bounds[op["op_id"]] = (lane, a["tick"], b["tick"])
    for op in ops.values():
        for dep in dict.fromkeys(
            op["dependencies"] + op.get("control_dependencies", [])
        ):
            a, b = bounds[dep], bounds[op["op_id"]]
            flows.append(
                {"id": dep + "->" + op["op_id"], "points": [(a[0], a[2]), (b[0], b[1])]}
            )
    return slices, points, flows
