"""Shared finite whole-image loading; callers own complete program lifetimes."""


def append_load(operations, kernel, acquire, image, backing, family, *, group=False):
    if kernel["cores"] != 1 or (not group and acquire["cores"] != 1):
        raise ValueError("shared code loader requires a complete single-core program")
    card, core = kernel["card"], kernel["core"]
    if group and (
        acquire["card"] != card
        or not any(
            c["pool"] == "code"
            and c["core"] <= core < c["core"] + c["cores"]
            and c["bytes_per_core"] >= backing["bytes"]
            for c in acquire["allocation_claims"]
        )
    ):
        raise ValueError("target image has no owning group code claim")
    transfer_token = (
        acquire["buffer_id"] + "/code-transfer" + (f"/{core}" if group else "")
    )

    def add(
        kind,
        name,
        parents,
        *,
        _kernel=kernel,
        _buffer=acquire["buffer_id"],
        **fields,
    ):
        index = len(operations)
        operations.append(
            {
                "id": index,
                "kind": kind,
                "name": name,
                "deps": parents,
                **{
                    k: _kernel[k]
                    for k in ("request", "step", "layer", "card", "core", "cores")
                },
                "buffer_id": _buffer,
                **fields,
            }
        )
        return index

    admission = add(
        "reserve",
        f"code.{family}.transfer_acquire",
        [acquire["id"]],
        buffer_id=transfer_token,
        core=0,
        allocation_claims=[
            {"pool": "code_transfer", "core": 0, "cores": 1, "slots": 1}
        ],
    )
    fields = {
        "bytes": backing["bytes"],
        "code_image_sha256": image["elf_sha256"],
        "code_valid_bytes": image["text_bytes"],
        "code_backing_offset": backing["offset"],
        "code_slot_offset": 0,
        "code_version": acquire["id"],
    }
    read = add("hbm", f"code.{family}.read", [admission], port=0, **fields)
    flow = add(
        "noc",
        f"code.{family}.deliver",
        [read],
        src=card * 160 + 36,
        dst=card * 160 + core // 34 * 40 + core % 34,
        **fields,
    )
    visible = add("sram", f"code.{family}.visible", [flow], **fields)
    finished = add(
        "release",
        f"code.{family}.transfer_release",
        [visible],
        buffer_id=transfer_token,
        core=0,
    )
    return admission, read, flow, visible, finished
