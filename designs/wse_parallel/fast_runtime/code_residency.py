"""Cold code overlays around closed, single-core executable programs.

The complete program holds one code slot and its data arena atomically. Its
internal phases are unchanged. Exporters must identify whole executable
contexts before calling this helper; arbitrary stages are not program bounds.
"""

from copy import deepcopy


MODEL = "wse-cold-code-overlay-v1"


def append_program(
    plan,
    body,
    *,
    image,
    backing_offset,
    card,
    core,
    staging_bytes,
    dependencies=(),
    release_tick=0,
):
    budget = plan["hardware"]["memory_plan"]
    slot = budget["per_core_code_image_bytes"]
    valid = image["text_bytes"]
    transfer_bytes = (valid + 63) // 64 * 64
    hbm_capacity = plan["hardware"]["hbm_bytes_per_card"]
    if isinstance(hbm_capacity, dict):
        hbm_capacity = hbm_capacity["value"]
    if (
        valid <= 0
        or transfer_bytes > slot
        or not 0 < staging_bytes <= budget["per_core_staging_bytes"]
        or backing_offset < 0
        or backing_offset % 64
        or backing_offset + transfer_bytes > hbm_capacity
        or not 0 <= core < 136
        or not 0 <= card < 8
    ):
        raise ValueError("invalid or oversized code/data placement")
    identifiers = {op["id"] for op in body}
    if not body or len(identifiers) != len(body):
        raise ValueError("empty program or duplicate body operation")
    if any(
        op["kind"] in ("reserve", "release", "hbm", "noc", "network", "su")
        or op.get("cores", 1) != 1
        or any(parent not in identifiers for parent in op.get("deps", ()))
        for op in body
    ):
        raise ValueError("overlay requires a closed single-core local program")
    if len({(op.get("card", 0), op.get("core", 0)) for op in body}) != 1:
        raise ValueError("a complete single-core program cannot span physical cores")
    remaining = {op["id"]: len(op.get("deps", ())) for op in body}
    children = {key: [] for key in identifiers}
    for op in body:
        if len(op.get("deps", ())) != len(set(op.get("deps", ()))):
            raise ValueError("duplicate program dependency")
        for parent in op.get("deps", ()):
            children[parent].append(op["id"])
    ready = [key for key, count in remaining.items() if count == 0]
    visited = 0
    while ready:
        visited += 1
        for child in children[ready.pop()]:
            remaining[child] -= 1
            if remaining[child] == 0:
                ready.append(child)
    if visited != len(body):
        raise ValueError("cyclic local program")
    operations = plan["operations"]
    if plan.get("code_residency_model", MODEL) != MODEL:
        raise ValueError("incompatible code residency policy")
    if any(op["id"] != index for index, op in enumerate(operations)):
        raise ValueError("program append requires contiguous existing operation IDs")
    if release_tick < 0 or any(
        not 0 <= parent < len(operations) for parent in dependencies
    ):
        raise ValueError("invalid program release dependency")
    placement = {
        "card": card,
        "offset": backing_offset,
        "bytes": transfer_bytes,
        "image": image["elf_sha256"],
    }
    backings = plan.get("code_backings", [])
    for previous in backings:
        if (
            previous["card"] == card
            and max(previous["offset"], backing_offset)
            < min(
                previous["offset"] + previous["bytes"], backing_offset + transfer_bytes
            )
            and previous != placement
        ):
            raise ValueError("overlapping code images in HBM")
    if placement not in backings:
        plan.setdefault("code_backings", []).append(placement)
    plan["code_residency_model"] = MODEL
    token = f"code-program/{len(operations)}"

    def add(kind, name, parents, **fields):
        index = len(operations)
        operations.append(
            {
                "id": index,
                "kind": kind,
                "name": name,
                "deps": list(parents),
                "card": card,
                "core": core,
                "cores": 1,
                "buffer_id": token,
                **fields,
            }
        )
        return index

    acquire = add(
        "reserve",
        "code.acquire",
        dependencies,
        release_tick=release_tick,
        allocation_claims=[
            {"pool": "code", "core": core, "cores": 1, "bytes_per_core": slot},
            {
                "pool": "staging",
                "core": core,
                "cores": 1,
                "bytes_per_core": staging_bytes,
            },
        ],
    )
    metadata = {
        "code_image_sha256": image["elf_sha256"],
        "code_valid_bytes": valid,
        "code_backing_offset": backing_offset,
        "code_slot_offset": 0,
        "code_version": acquire,
        "bytes": transfer_bytes,
    }
    read = add("hbm", "code.read", [acquire], port=core // 34 * 2, **metadata)
    # One of the die's two documented controller-router positions. Choosing
    # router 36 is a target assumption; the whole-card HBM budget remains shared.
    router = card * 160 + core // 34 * 40
    delivery = add(
        "noc",
        "code.deliver",
        [read],
        src=router + 36,
        dst=router + core % 34,
        **metadata,
    )
    visible = add("sram", "code.visible", [delivery], **metadata)
    mapped = {op["id"]: len(operations) + i for i, op in enumerate(body)}
    for original in body:
        op = deepcopy(original)
        op.update(
            id=mapped[original["id"]],
            deps=[mapped[p] for p in original.get("deps", ())] or [visible],
            card=card,
            core=core,
            cores=1,
            buffer_id=token,
            code_image_sha256=image["elf_sha256"],
            code_version=acquire,
        )
        operations.append(op)
    consumed = {p for op in body for p in op.get("deps", ())}
    release = add(
        "release", "code.release", [mapped[p] for p in sorted(identifiers - consumed)]
    )
    return {
        "model": MODEL,
        "acquire": acquire,
        "visible": visible,
        "body": list(mapped.values()),
        "release": release,
        "image": image["elf_sha256"],
        "valid_bytes": valid,
        "transfer_bytes": transfer_bytes,
    }
