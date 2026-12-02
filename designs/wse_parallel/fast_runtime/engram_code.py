"""Cold executable residency for whole Engram WKV contexts in decode plans."""

from collections import defaultdict
import json
from pathlib import Path
from .code_layout import place_images

MODEL = "wse-engram-cold-code-v1"


def attach(plan, memory):
    if plan.get("engram_code_residency"):
        raise ValueError("Engram code policy already applied")
    catalog = json.loads(
        Path(__file__).with_name("engram_code_images.json").read_text()
    )
    if plan.get("engram_band_context_model") != catalog["context_model"]:
        raise ValueError("code catalog requires complete continuous Engram bands")
    images = catalog["images"]
    slot = plan["hardware"]["memory_plan"]["per_core_code_image_bytes"]
    if any((image["text_bytes"] + 63) // 64 * 64 > slot for image in images.values()):
        raise ValueError("Engram executable does not fit its code slot")
    backings = {
        (card, int(count)): row
        for (card, count), row in place_images(memory, "engram", images).items()
    }

    operations = plan["operations"]
    original_count = len(operations)
    contexts = defaultdict(list)
    successors = defaultdict(list)
    acquires = {
        op["id"] for op in operations if op["name"] == "engram.wkv.stage_acquire"
    }
    for op in operations:
        if op["name"].startswith("engram.wkv"):
            contexts[op["request"], op["step"], op["layer"], op["card"]].append(op)
        for parent in op["deps"]:
            if parent in acquires:
                successors[parent].append(op)
    mappings = []
    payload = 0
    for key, nodes in sorted(contexts.items()):
        request, step, layer, card = key
        (reserve,) = (op for op in nodes if op["kind"] == "reserve")
        (release,) = (op for op in nodes if op["kind"] == "release")
        if reserve["cores"] != 136 or reserve["core"] != 0:
            raise ValueError("Engram collective allocation must cover its 136 cores")
        bands = defaultdict(list)
        for op in nodes:
            if op["kind"] == "engram_project_panel":
                bands[op["core"], op["cores"]].append(op)
        covered = set()
        visible, launches = [], []
        previous_delivery = None
        reserve["allocation_claims"] = [
            {
                "pool": pool,
                "core": 0,
                "cores": 136,
                "bytes_per_core": amount,
            }
            for pool, amount in (
                ("staging", reserve["reservation_bytes_per_core"]),
                ("code", slot),
            )
        ]

        def add(
            kind,
            name,
            parents,
            core=0,
            *,
            _context=key,
            _buffer=reserve["buffer_id"],
            **fields,
        ):
            index = len(operations)
            operations.append(
                {
                    "id": index,
                    "name": name,
                    "kind": kind,
                    "deps": parents,
                    "request": _context[0],
                    "step": _context[1],
                    "layer": _context[2],
                    "card": _context[3],
                    "core": core,
                    "cores": 1,
                    "buffer_id": _buffer,
                    **fields,
                }
            )
            return index

        for (first, width), panels in sorted(bands.items()):
            count = len(panels)
            if str(count) not in images or [op["panel_index"] for op in panels] != list(
                range(count)
            ):
                raise ValueError("Engram code catalog does not cover actual band")
            image = images[str(count)]
            backing = backings[card, count]
            for core in range(first, first + width):
                if core in covered:
                    raise ValueError("overlapping Engram band placement")
                covered.add(core)
                fields = {
                    "bytes": backing["bytes"],
                    "code_image_sha256": image["elf_sha256"],
                    "code_valid_bytes": image["text_bytes"],
                    "code_backing_offset": backing["offset"],
                    "code_slot_offset": 0,
                    "code_version": reserve["id"],
                }
                read = add(
                    "hbm",
                    "code.engram.read",
                    [reserve["id"]]
                    + ([] if previous_delivery is None else [previous_delivery]),
                    core,
                    port=0,
                    **fields,
                )
                flow = add(
                    "noc",
                    "code.engram.deliver",
                    [read],
                    core,
                    src=card * 160 + 36,
                    dst=card * 160 + core // 34 * 40 + core % 34,
                    **fields,
                )
                done = add("sram", "code.engram.visible", [flow], core, **fields)
                previous_delivery = flow
                visible.append(done)
                payload += backing["bytes"]
                launches.append(
                    {
                        "core": core,
                        "panels": count,
                        "image": backing["image"],
                        "read": read,
                        "flow": flow,
                        "visible": done,
                        "compute_ops": [op["id"] for op in panels],
                    }
                )
        if covered != set(range(136)):
            raise ValueError("Engram code coverage does not include all physical cores")
        barrier = add("barrier", "code.engram.ready", visible)
        reserve["code_ready_op"] = barrier
        for successor in successors[reserve["id"]]:
            successor["deps"] = [
                barrier if p == reserve["id"] else p for p in successor["deps"]
            ]
        mappings.append(
            {
                "request": request,
                "step": step,
                "layer": layer,
                "card": card,
                "acquire": reserve["id"],
                "ready": barrier,
                "release": release["id"],
                "launches": launches,
            }
        )
    if not mappings:
        raise ValueError("no complete Engram contexts found")
    report = {
        "model": MODEL,
        "coverage": "Engram WKV continuous bands only; other code residency pending",
        "all_core_programs_covered": False,
        "catalog": catalog,
        "backings": list(backings.values()),
        "contexts": mappings,
        "expected_code_payload_bytes": payload,
        "original_operation_count": original_count,
        "policy": "one full slot per core held from atomic staging+code admission through existing gathered-output release; one whole-image transfer in flight on HBM port0/router36 per card; next HBM service waits for previous network delivery; all 136 images visible before input broadcast",
        "return_path_scope": "conservative whole-image phased service with bounded in-flight count, not a physical controller FIFO capacity model",
    }
    plan["engram_code_residency"] = report
    memory["engram_code_residency"] = {
        "model": MODEL,
        "backings": report["backings"],
        "all_core_programs_covered": False,
    }
    return report
