"""Complete dense projection code slots with dynamic per-card load admission."""

from collections import defaultdict
import json
from pathlib import Path

from .code_layout import place_images
from .code_loader import append_load

MODEL = "wse-dense-cold-code-v1"


def headroom(plan, extra_buffers=()):
    """Bound pre-execution output holds; never count future layers together."""
    layer_holds = defaultdict(lambda: defaultdict(int))
    scratch = defaultdict(int)
    for op in plan["operations"]:
        if op["kind"] != "reserve":
            continue
        if op["name"].endswith((".output_reserve", ".shard_output_reserve")):
            group = layer_holds[op["request"], op["step"], op["layer"], op["card"]]
            for core in range(op["core"], op["core"] + op["cores"]):
                group[core] += op["reservation_bytes_per_core"]
        elif op["buffer_id"] in extra_buffers or (
            op["buffer_id"].startswith("dense/")
            and op["buffer_id"].endswith("/scratch")
        ):
            key = op["card"], op["core"]
            scratch[key] = max(scratch[key], op["reservation_bytes_per_core"])
    request_holds = defaultdict(int)
    for (request, _, _, card), values in layer_holds.items():
        for core, amount in values.items():
            key = request, card, core
            request_holds[key] = max(request_holds[key], amount)
    card_holds = defaultdict(int)
    for (_, card, core), amount in request_holds.items():
        card_holds[card, core] += amount
    budget = plan["hardware"]["memory_plan"]["per_core_staging_bytes"]
    rows = []
    for (card, core), amount in sorted(scratch.items()):
        retained = card_holds[card, core]
        if amount + retained > budget:
            raise ValueError(
                "dense output holds leave insufficient scratch headroom; limit concurrent request admission"
            )
        rows.append(
            {
                "card": card,
                "core": core,
                "retained_output_bound": retained,
                "largest_scratch": amount,
                "remaining_bytes": budget - amount - retained,
            }
        )
    return {
        "scope": "sum of each request's largest layer/step output holds, including non-dense outputs; per-request layers/steps are ordered by decode dependencies",
        "bounds": rows,
        "minimum_remaining_bytes": min(r["remaining_bytes"] for r in rows),
    }


def attach(plan, memory):
    if plan.get("dense_code_residency"):
        raise ValueError("dense code policy already applied")
    catalog = json.loads(Path(__file__).with_name("dense_code_images.json").read_text())
    if plan.get("dense_projection_model") != catalog["context_model"]:
        raise ValueError(
            "code catalog requires complete native dense projection profiles"
        )
    bound = headroom(plan)
    images = catalog["images"]
    slot = plan["hardware"]["memory_plan"]["per_core_code_image_bytes"]
    if any((row["text_bytes"] + 63) // 64 * 64 > slot for row in images.values()):
        raise ValueError("dense executable does not fit code slot")
    backings = place_images(memory, "dense", images)
    operations = plan["operations"]
    original_count = len(operations)
    acquires = {op["buffer_id"]: op for op in operations if op["kind"] == "reserve"}
    releases = {op["buffer_id"]: op for op in operations if op["kind"] == "release"}
    kernels = [op for op in operations if op["kind"] == "dense_projection"]
    wanted = set()
    contexts = []
    for kernel in kernels:
        reader = operations[kernel["deps"][0]]
        store = operations[reader["deps"][0]]
        acquire = acquires[store["buffer_id"]]
        release = releases[store["buffer_id"]]
        writer = operations[release["deps"][0]]
        if writer["deps"] != [kernel["id"]] or acquire["cores"] != 1:
            raise ValueError(
                "dense code lifetime is not a complete single-core program"
            )
        contexts.append((kernel, acquire, release))
        wanted.add(acquire["id"])
    successors = defaultdict(list)
    for op in operations:
        for parent in op["deps"]:
            if parent in wanted:
                successors[parent].append(op)
    mappings, payload = [], 0
    for kernel, acquire, release in contexts:
        key = kernel["native_opcode"]
        image = images[key]
        if any(
            kernel[field] != value
            for field, value in image["operation_signature"].items()
        ):
            raise ValueError("dense program geometry differs from the compiled image")
        card, core = kernel["card"], kernel["core"]
        backing = backings[card, key]
        acquire["allocation_claims"] = [
            {"pool": pool, "core": core, "cores": 1, "bytes_per_core": amount}
            for pool, amount in (
                ("staging", acquire["reservation_bytes_per_core"]),
                ("code", slot),
            )
        ]
        admission, read, flow, visible, finished = append_load(
            operations, kernel, acquire, image, backing, "dense"
        )
        acquire["code_ready_op"] = finished
        for successor in successors[acquire["id"]]:
            successor["deps"] = [
                finished if p == acquire["id"] else p for p in successor["deps"]
            ]
        payload += backing["bytes"]
        mappings.append(
            {
                "compute": kernel["id"],
                "configuration": key,
                "card": card,
                "core": core,
                "acquire": acquire["id"],
                "release": release["id"],
                "transfer_acquire": admission,
                "read": read,
                "flow": flow,
                "visible": visible,
                "transfer_release": finished,
                "image": image["elf_sha256"],
            }
        )
    if not mappings:
        raise ValueError("no dense executable contexts found")
    report = {
        "model": MODEL,
        "coverage": "complete dense projection shards only; other code residency reported separately",
        "all_core_programs_covered": False,
        "catalog": catalog,
        "backings": list(backings.values()),
        "contexts": mappings,
        "headroom": bound,
        "expected_code_payload_bytes": payload,
        "original_operation_count": original_count,
        "policy": "scratch and full code slot acquired together; dynamic one-slot code-transfer semaphore per card, acquired after code/data; held through SRAM visibility; native output write completes before scratch/code release; output buffers retain independent lifetimes",
    }
    plan["dense_code_residency"] = report
    memory["dense_code_residency"] = {
        "model": MODEL,
        "backings": report["backings"],
        "all_core_programs_covered": False,
    }
    return report
