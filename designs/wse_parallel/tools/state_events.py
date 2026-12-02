"""Join declared KV state versions to actual native producer completion events.

No time is estimated. A packed row becomes usable only after both data and
scale producers complete. These point events refer back to the raw event hash,
IR operation IDs and physical byte ranges in the standalone run bundle.
"""

import hashlib
import json
from pathlib import Path


def export(output, prefix="execution"):
    root = Path(output)
    decision = json.loads((root / "bundle/decision.json").read_text())
    workload = json.loads((root / "bundle/workload.json").read_text())
    tensors = {t["tensor_id"]: t for t in workload["tensors"]}
    operations = {o["output"]: o for o in workload["operations"]}
    complete = {}
    digest = hashlib.sha256()
    with (root / f"{prefix}.events.jsonl").open("rb") as events:
        for line in events:
            digest.update(line)
            if b'"op_complete"' in line:
                e = json.loads(line)
                complete[e["op_index"]] = e["tick"]
    records = []
    layers = decision.get("layers", [])
    if not layers and decision.get("requests"):
        layers = [
            dict(
                record,
                layer=decision["layer"],
                step=0,
                output=f"request{record['request_id']}_layer{decision['layer']}_layer_output",
            )
            for record in decision["requests"]
        ]
    if not layers and isinstance(decision.get("layer"), int):
        layers = [
            {
                "layer": decision["layer"],
                "step": 0,
                "position": decision["position"],
                "output": "layer_output",
            }
        ]

    def add(kind, names, request, step, layer, position, source, ratio):
        if not all(name in operations for name in names):
            return
        if kind == "SWA":
            row, before, after = (
                position % 128,
                min(position, 128),
                min(position + 1, 128),
            )
        else:
            if (position + 1) % ratio:
                raise ValueError("KV append at incomplete compression boundary")
            before, after = position // ratio, (position + 1) // ratio
            row = after - 1
        ranges, producers = [], []
        for name in names:
            tensor, op = tensors[name], operations[name]
            if op["op_index"] not in complete:
                raise ValueError("state producer did not complete: " + name)
            rows = tensor["shape"][0]
            if not 0 <= row < rows or tensor["logical_bytes"] % rows:
                raise ValueError("invalid packed state row extent")
            stride = tensor["logical_bytes"] // rows
            ranges.append(
                {
                    "tensor_id": name,
                    "storage_dtype": tensor["dtype"],
                    "base_address": tensor["address"],
                    "row_stride_bytes": stride,
                    "address": tensor["address"] + row * stride,
                    "bytes": stride,
                }
            )
            producers.append(
                {
                    "op_id": op["op_id"],
                    "op_index": op["op_index"],
                    "complete_tick": complete[op["op_index"]],
                }
            )
        records.append(
            {
                "schema_version": "wse-kv-state-event-1",
                "kind": kind + "_append",
                "request_id": request,
                "owner_card": request % 8,
                "decode_step": step,
                "layer_id": layer,
                "source_layer": source,
                "position": position,
                "compression_ratio": ratio,
                "valid_length_before": before,
                "valid_length_after": after,
                "ring_position": row if kind == "SWA" else None,
                "version_before": position,
                "tensor_version": position + 1,
                "tick": max(p["complete_tick"] for p in producers),
                "tick_ns": "1/66",
                "ranges": ranges,
                "producers": producers,
                "basis": "join of native producer completion points",
            }
        )

    for record in layers:
        layer, step, position = record["layer"], record["step"], record["position"]
        request = record.get("request_id", 0)
        stem = record["output"].removesuffix("layer_output")
        add(
            "SWA",
            [stem + "cache_packed_updated", stem + "cache_scales_updated"],
            request,
            step,
            layer,
            position,
            layer,
            1,
        )
        ratio = 2 if 2 <= layer < 20 else 1
        if layer in (2, 8, 14, 20):
            add(
                "KV",
                [stem + "compressed_cache_updated", stem + "compressed_scales_updated"],
                request,
                step,
                layer,
                position,
                layer,
                ratio,
            )
            add(
                "index",
                [stem + "index_cache_updated", stem + "index_scales_updated"],
                request,
                step,
                layer,
                position,
                layer,
                ratio,
            )
    if not layers:
        for record in decision.get("steps", []):
            if "packed_tensor" in record:
                add(
                    "SWA",
                    [record["packed_tensor"], record["scale_tensor"]],
                    0,
                    record["step"],
                    None,
                    record["position"],
                    None,
                    1,
                )
    records.sort(
        key=lambda r: (r["tick"], r["request_id"], r["layer_id"] or 0, r["kind"])
    )
    target = root / f"{prefix}.kv_state_events.jsonl"
    target.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    )
    report = {
        "schema_version": "wse-kv-state-export-1",
        "events": len(records),
        "raw_events_sha256": digest.hexdigest(),
        "state_events_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "coverage": "packed SWA, four compressed KV sources and their index appends; imported initial state excluded",
    }
    (root / f"{prefix}.kv_state_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report
