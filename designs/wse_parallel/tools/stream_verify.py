"""Check native coupled events with bounded live-transaction storage.

All events are checked. Memory is proportional to operations, transaction IDs
and physical resources, not to the number of per-hop link events.
"""

from collections import Counter, defaultdict
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(output, prefix="execution"):
    root = Path(output)
    summary = json.loads((root / f"{prefix}.summary.json").read_text())
    decision = json.loads((root / "bundle/decision.json").read_text())
    core_count = decision.get("instantiated_cores", 8)
    workload = json.loads((root / "bundle/workload.json").read_text())
    backing = workload.get("backing_bytes", 64 << 20)
    regions = sorted(
        (int(a), int(a) + int(n), int(router), tier)
        for a, n, router, tier in (
            row.split()
            for row in (root / "bundle/regions.tsv").read_text().splitlines()
        )
    )
    starts = [r[0] for r in regions]
    ops = {o["op_index"]: o for o in workload["operations"]}
    indices = {o["op_id"]: o["op_index"] for o in ops.values()}
    require(
        summary["numeric_equal"] and summary["drained"] and summary["stop_code"] == 0,
        "incomplete or numerically incorrect execution",
    )
    require(summary["runtime_pv_writes"] == 0, "runtime PV bypass")
    require(
        len(summary["cores"]) == core_count
        and all(c["retired_insts"] and c["retired_blocks"] for c in summary["cores"]),
        "every declared physical core instance must retire real instructions",
    )
    pending, seen, waits = {}, set(), {}
    completed, released, decisions = {}, {}, {}
    ports, hbm, slots = {}, {}, {}
    outstanding = Counter()
    memory_bytes = defaultdict(Counter)
    op_resources = defaultdict(Counter)
    peak = count = queue_ticks = wire = su_wire = 0
    digest = hashlib.sha256()
    previous_tick = -1
    with (root / f"{prefix}.events.jsonl").open("rb") as source:
        for raw in source:
            digest.update(raw)
            e = json.loads(raw)
            tick, kind = e["tick"], e["kind"]
            require(
                isinstance(tick, int)
                and previous_tick <= tick <= summary["model_ticks"],
                "nonmonotonic or out-of-range physical time",
            )
            previous_tick = tick
            if kind == "link":
                require(
                    tick % 33 == 0
                    and e["wire_bytes"] == 64
                    and e["duration_ticks"] == 33,
                    "wire clock/size",
                )
                key = e["node"], e["direction"]
                old_tick, old_count = slots.get(key, (-1, 0))
                n = old_count + 1 if old_tick == tick else 1
                require(n <= (7 if key[1] >= 6 else 1), "directional link overbooked")
                require(tick // 33 % 16 >= 12, "PGAS outside Calendar")
                slots[key] = tick, n
                wire += 64
                su_wire += 64 if key[1] >= 6 else 0
                transaction = pending.get((e["src_id"], e["txn_id"]))
                op = transaction["request"].get("op_index", 0) if transaction else 0
                op_resources[op][
                    "su_wire_bytes" if key[1] >= 6 else "noc_interdie_wire_bytes"
                ] += 64
                continue
            key = e["src_id"], e["txn_id"]
            if kind in {"op_release", "op_complete", "decision_verified"}:
                oid = e["op_index"]
                require(
                    oid in ops
                    and ops[oid].get("core_instance", ops[oid]["owner_card"]) == key[0],
                    "operation identity",
                )
                target = {
                    "op_release": released,
                    "op_complete": completed,
                    "decision_verified": decisions,
                }[kind]
                require(oid not in target, "duplicate operation/decision event")
                if kind == "op_release":
                    require(
                        all(
                            indices[d] in completed and completed[indices[d]] <= tick
                            for d in ops[oid]["dependencies"]
                            + ops[oid].get("control_dependencies", [])
                        ),
                        "future producer consumed",
                    )
                else:
                    require(
                        oid in released and released[oid] < tick,
                        "completion before release",
                    )
                target[oid] = tick
                continue
            if kind == "dependency_wait_begin":
                require(key not in waits, "duplicate wait begin")
                waits[key] = tick
                continue
            if kind == "dependency_wait_end":
                require(key in waits and waits.pop(key) <= tick, "unmatched wait")
                continue
            if kind == "request":
                require(key not in seen, "reused transaction identity")
                require(
                    0 < e["bytes"] <= 256
                    and (
                        e["address"] + e["bytes"] <= backing
                        or e["address"] in (0x10009000, 0x1000A000, 0x1000A004)
                    ),
                    "address/beat bounds",
                )
                if e["address"] not in (0x10009000, 0x1000A000, 0x1000A004):
                    ri = bisect_right(starts, e["address"]) - 1
                    require(
                        ri >= 0
                        and e["address"] + e["bytes"] <= regions[ri][1]
                        and e["resource_router"] == regions[ri][2]
                        and e["storage_tier"] == regions[ri][3],
                        "runtime address outside declared allocation or wrong physical owner",
                    )
                seen.add(key)
                pending[key] = {kind: e}
                outstanding[key[0]] += 1
                require(
                    len(pending) <= core_count * 16 and outstanding[key[0]] <= 16,
                    "finite queue overflow",
                )
                peak = max(peak, len(pending))
                continue
            require(key in pending, "phase without live transaction")
            phases = pending[key]
            req = phases["request"]
            tier = req.get("storage_tier", "sram")
            memory = "hbm" if tier == "hbm" else "sram"
            require(
                kind in {memory + "_queued", memory + "_complete", "response"}
                and kind not in phases,
                "unknown/duplicate transaction phase",
            )
            require(
                all(e[k] == req[k] for k in ("address", "bytes", "is_read")),
                "transaction identity changed",
            )
            phases[kind] = e
            resource = req.get("resource_router", req["src_id"] * 160)
            if kind == memory + "_queued":
                require(req["tick"] <= tick <= e["start_tick"], "queue causality")
                queue_ticks += e["start_tick"] - tick
                op_resources[req.get("op_index", 0)]["memory_queue_ticks"] += (
                    e["start_tick"] - tick
                )
                if tier == "hbm":
                    lo, hi = e["bandwidth_start_units"], e["bandwidth_end_units"]
                    require(
                        lo >= hbm.get(resource // 160, 0)
                        and hi - lo == req["bytes"] * 66,
                        "shared card HBM overbooked",
                    )
                    hbm[resource // 160] = hi
                elif tier == "sram":
                    require(
                        e["start_tick"] >= ports.get(resource, 0),
                        "SRAM port overbooked",
                    )
                    ports[resource] = e["service_end_tick"]
            elif kind == memory + "_complete":
                require(memory + "_queued" in phases, "service without queue")
                q = phases[memory + "_queued"]
                require(
                    e["start_tick"] == q["start_tick"] < tick and tick % 33 == 0,
                    "service completion clock/causality",
                )
                if tier == "hbm":
                    require(
                        tick >= (e["bandwidth_end_units"] + 9999) // 10000 + 13200,
                        "HBM first-response latency",
                    )
            else:
                require(
                    set(phases)
                    == {"request", memory + "_queued", memory + "_complete", "response"}
                    and phases[memory + "_complete"]["tick"] <= tick
                    and tick % 40 == 0,
                    "response visibility/clock",
                )
                memory_bytes[resource // 160][
                    tier + ("_read" if req["is_read"] else "_write")
                ] += req["bytes"]
                counters = op_resources[req.get("op_index", 0)]
                counters[
                    tier + ("_read_bytes" if req["is_read"] else "_write_bytes")
                ] += req["bytes"]
                counters["transactions"] += 1
                outstanding[key[0]] -= 1
                del pending[key]
                count += 1
    require(
        not pending and not waits and not any(outstanding.values()),
        "unretired transaction/wait",
    )
    require(set(released) == set(completed) == set(ops), "unfinished IR operation")
    expected_checks = {
        int(line.split()[0])
        for line in (root / "bundle/decision_checks.tsv").read_text().splitlines()
    }
    require(
        set(decisions) == expected_checks
        and all(t == completed[o] for o, t in decisions.items()),
        "missing or prematurely consumed device decision",
    )
    routers = {
        o["output"].removesuffix("routing_weights"): i
        for i, o in ops.items()
        if o["output"].endswith("routing_weights")
    }
    for oid, op in ops.items():
        expert = re.match(r"(.*?)expert\d+_", op["output"])
        if expert:
            require(
                expert[1] in routers and completed[routers[expert[1]]] <= released[oid],
                "expert consumed future router decision",
            )
    require(count == summary["sent"] == summary["received"], "transaction conservation")
    require(wire == summary["wire_bytes"], "wire byte conservation")
    require(
        summary["network_injected_payload_bytes"]
        == summary["network_delivered_payload_bytes"],
        "payload conservation",
    )
    layers = {}
    for oid, op in ops.items():
        match = re.match(r"(?:request(\d+)_)?(?:step(\d+)_)?layer(\d+)_", op["output"])
        if match:
            key = f"request{match[1] or 0}/step{match[2] or 0}/layer{match[3]}"
            row = layers.setdefault(
                key,
                {
                    "start_tick": released[oid],
                    "end_tick": completed[oid],
                    "operations": 0,
                },
            )
            row["start_tick"] = min(row["start_tick"], released[oid])
            row["end_tick"] = max(row["end_tick"], completed[oid])
            row["operations"] += 1
    result = {
        "schema_version": "wse-ep8-layer-verification-1",
        "passed": True,
        "full_decode_passed": False,
        "scope": summary["scope"],
        "operations": len(ops),
        "model_time_ns": summary["model_ticks"] / 66,
        "transactions": count,
        "peak_outstanding": peak,
        "memory_bytes_by_card": dict(memory_bytes),
        "memory_queue_wait_sum_ns": queue_ticks / 66,
        "su_wire_bytes": su_wire,
        "noc_and_interdie_wire_bytes": wire - su_wire,
        "raw_events_sha256": digest.hexdigest(),
        "layer_intervals": layers,
        "checked_device_decisions": len(decisions),
        "verification_mode": "every event streamed; no event sampling",
        "limitations": [
            "diagnostic precision and dimensions; see bundle decision.json"
        ],
    }
    details = {
        "schema_version": "wse-operation-resources-1",
        "raw_events_sha256": digest.hexdigest(),
        "attribution": "active launch or doorbell op_index; 0 includes boot, speculative fetch without an active op, and any retired-flow tail",
        "wire_bytes": "per-hop wire bytes, distinct from application read/write bytes",
        "operations": [
            {
                "op_index": oid,
                "op_id": ops[oid]["op_id"] if oid in ops else None,
                "output": ops[oid]["output"] if oid in ops else None,
                "counters": dict(counters),
            }
            for oid, counters in sorted(op_resources.items())
        ],
    }
    require(
        sum(
            c.get("su_wire_bytes", 0) + c.get("noc_interdie_wire_bytes", 0)
            for c in op_resources.values()
        )
        == wire,
        "operation wire attribution lost bytes",
    )
    require(
        sum(c.get("transactions", 0) for c in op_resources.values()) == count,
        "operation transaction attribution lost requests",
    )
    (root / "resource_details.json").write_text(json.dumps(details, indent=2) + "\n")
    if decision.get("layer") == "all40":
        token_producers = {}
        initial_reads = {}
        for oid, op in ops.items():
            token = re.fullmatch(r"(?:request(\d+)_)?step(\d+)_token", op["output"])
            initial = re.fullmatch(r"(?:request(\d+)_)?step0_token_index", op["output"])
            if token:
                token_producers[(int(token[1] or 0), int(token[2]))] = oid
            if initial:
                initial_reads[int(initial[1] or 0)] = released[oid]
        expected_tokens = {
            (r, s)
            for r in range(decision["batch_size"])
            for s in range(decision["decode_steps"])
        }
        require(
            set(token_producers) == expected_tokens,
            "missing actual decode token producer",
        )
        steps = []
        for request, step in sorted(expected_tokens):
            begin = (
                completed[token_producers[(request, step - 1)]]
                if step
                else initial_reads[request]
            )
            end = completed[token_producers[(request, step)]]
            require(end > begin, "invalid token feedback interval")
            steps.append(
                {
                    "request_id": request,
                    "decode_step": step,
                    "start_tick": begin,
                    "end_tick": end,
                    "latency_ns": (end - begin) / 66,
                }
            )
        begin, end = min(s["start_tick"] for s in steps), max(
            s["end_tick"] for s in steps
        )
        result["diagnostic_decode"] = {
            "full_shape_acceptance": False,
            "measurement": "first device token-index release through final device token producer completion; later per-request steps start at prior token completion",
            "start_tick": begin,
            "end_tick": end,
            "startup_before_first_issue_ticks": begin,
            "drain_after_last_token_ticks": summary["model_ticks"] - end,
            "system_tokens_per_second": len(steps) * 66e9 / (end - begin),
            "steps": steps,
        }
    (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
