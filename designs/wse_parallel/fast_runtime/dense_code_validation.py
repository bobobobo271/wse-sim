"""Validate complete dense image placement and dynamic loader dependencies."""

from collections import defaultdict

from .code_layout import validate_backings
from .dense_code import MODEL, headroom


def inspect(plan, memory):
    report = plan.get("dense_code_residency")
    if report is None:
        if any(
            "code_ready_op" in op and op["buffer_id"].startswith("dense/")
            for op in plan["operations"]
        ):
            raise ValueError("unregistered dense code readiness")
        return {"covered_contexts": 0}
    if report["model"] != MODEL or report["all_core_programs_covered"]:
        raise ValueError("unknown or overstated dense residency scope")
    validate_backings(memory)
    if headroom(plan) != report["headroom"]:
        raise ValueError("dense pre-execution output headroom differs")
    ops, images = plan["operations"], report["catalog"]["images"]
    slot = plan["hardware"]["memory_plan"]["per_core_code_image_bytes"]
    backings = {(row["card"], row["image"]): row for row in report["backings"]}
    acquire_ids = {row["acquire"] for row in report["contexts"]}
    successors = defaultdict(list)
    for op in ops:
        for parent in op["deps"]:
            if parent in acquire_ids:
                successors[parent].append(op["id"])
    kernels, checked, payload = set(), set(), 0
    for context in report["contexts"]:
        kernel = ops[context["compute"]]
        if kernel["id"] in kernels:
            raise ValueError("duplicate dense code context")
        kernels.add(kernel["id"])
        acquire, release, admission, read, flow, visible, finished = (
            ops[context[k]]
            for k in (
                "acquire",
                "release",
                "transfer_acquire",
                "read",
                "flow",
                "visible",
                "transfer_release",
            )
        )
        card, core = kernel["card"], kernel["core"]
        image = images[context["configuration"]]
        backing = backings[card, image["elf_sha256"]]
        size = (image["text_bytes"] + 63) // 64 * 64
        # The complete native input path must be gated by code visibility.
        # Checking the metadata alone would miss a wrongly rewired successor.
        reader = ops[kernel["deps"][0]]
        store = ops[reader["deps"][0]]
        activation = ops[store["deps"][0]]
        if (
            kernel["deps"] != [reader["id"]]
            or reader["deps"] != [store["id"]]
            or activation["deps"] != [finished["id"]]
            or successors[acquire["id"]] != [admission["id"]]
        ):
            raise ValueError("dense execution bypasses completed code visibility")
        if any(kernel[k] != value for k, value in image["operation_signature"].items()):
            raise ValueError("dense code image geometry differs")
        if acquire["allocation_claims"] != [
            {"pool": pool, "core": core, "cores": 1, "bytes_per_core": amount}
            for pool, amount in (
                ("staging", acquire["reservation_bytes_per_core"]),
                ("code", slot),
            )
        ] or admission["allocation_claims"] != [
            {"pool": "code_transfer", "core": 0, "cores": 1, "slots": 1}
        ]:
            raise ValueError("dense resource claims or transfer units differ")
        if (
            acquire["code_ready_op"] != finished["id"]
            or admission["kind"] != "reserve"
            or finished["kind"] != "release"
            or admission["buffer_id"] != finished["buffer_id"]
            or admission["deps"] != [acquire["id"]]
            or read["deps"] != [admission["id"]]
            or flow["deps"] != [read["id"]]
            or visible["deps"] != [flow["id"]]
            or finished["deps"] != [visible["id"]]
            or ops[release["deps"][0]]["deps"] != [kernel["id"]]
            or acquire["buffer_id"] != release["buffer_id"]
            or read["kind"] != "hbm"
            or read["port"] != 0
            or flow["kind"] != "noc"
            or visible["kind"] != "sram"
            or flow["src"] != card * 160 + 36
            or flow["dst"] != card * 160 + core // 34 * 40 + core % 34
            or size > slot
            or size != backing["bytes"]
        ):
            raise ValueError("dense code visibility, release or physical route differs")
        for node in (read, flow, visible):
            if any(
                node[k] != kernel[k]
                for k in ("request", "step", "layer", "card", "core", "cores")
            ) or (
                node["bytes"] != size
                or node["code_image_sha256"] != image["elf_sha256"]
                or node["code_backing_offset"] != backing["offset"]
                or node["code_version"] != acquire["id"]
                or node["buffer_id"] != acquire["buffer_id"]
            ):
                raise ValueError("dense code identity or bytes differ")
        checked.update(
            node["id"] for node in (admission, read, flow, visible, finished)
        )
        payload += size
    if kernels != {op["id"] for op in ops if op["kind"] == "dense_projection"}:
        raise ValueError("uncovered dense executable")
    if checked != {op["id"] for op in ops if op["name"].startswith("code.dense.")}:
        raise ValueError("unregistered dense loader operation")
    if payload != report["expected_code_payload_bytes"]:
        raise ValueError("dense code byte conservation differs")
    return {
        "covered_contexts": len(kernels),
        "code_payload_bytes": payload,
        "headroom_minimum_bytes": report["headroom"]["minimum_remaining_bytes"],
    }
