"""Complete single-core programs sharing finite code and scratch pools."""

import json
from pathlib import Path

from .code_layout import place_images, validate_backings
from .code_loader import append_load
from .dense_code import headroom

KINDS = {"activation_pack", "query_norm", "output_norm"}
MODEL = "wse-owner-cold-code-v1"


def selected(kernel, family):
    if family == "owner":
        return kernel["kind"] in KINDS
    if family == "mhc_owner":
        return kernel["kind"] == "mhc_stream" and kernel.get("native_opcode") in (
            "mhc-pre",
            "mhc-post",
        )
    raise ValueError("unknown single-core code family")


def gamma_path(ops, kernel, reserve, inputs):
    """The pre program has exactly one additional producer: its gamma delivery."""
    if kernel.get("native_opcode") != "mhc-pre":
        if len(inputs["deps"]) != 1:
            raise ValueError("unexpected extra single-core input producer")
        return []
    if len(inputs["deps"]) != 2:
        raise ValueError("mHC pre must wait for gamma delivery")
    move = ops[inputs["deps"][1]]
    if len(move["deps"]) != 1:
        raise ValueError("mHC gamma delivery has ambiguous source")
    weight = ops[move["deps"][0]]
    if (
        move["kind"] != "noc"
        or weight["kind"] != "sram"
        or move["name"] != kernel["name"] + ".gamma_delivery"
        or weight["name"] != kernel["name"] + ".gamma_read"
        or weight["deps"] != [reserve["id"]]
        or any(
            n[k] != kernel[k]
            for n in (move, weight)
            for k in ("card", "request", "step", "layer")
        )
    ):
        raise ValueError("mHC gamma producer path differs")
    return [weight["id"]]


def contexts(plan, family="owner"):

    ops = plan["operations"]
    reserves = {op["buffer_id"]: op for op in ops if op["kind"] == "reserve"}
    releases = {op["buffer_id"]: op for op in ops if op["kind"] == "release"}
    for kernel in ops:
        if not selected(kernel, family):
            continue
        reader = ops[kernel["deps"][0]]
        inputs = ops[reader["deps"][0]]
        reserve = reserves[inputs["buffer_id"]]
        release = releases[inputs["buffer_id"]]
        writer = ops[release["deps"][0]]
        chain = (reserve, inputs, reader, kernel, writer, release)
        if (
            any(
                n["deps"] != [p["id"]]
                for p, n in zip(chain[1:-1], chain[2:], strict=True)
            )
            or inputs["deps"][0] != reserve.get("code_ready_op", reserve["id"])
            or [n["kind"] for n in chain]
            != ["reserve", "sram", "sram", kernel["kind"], "sram", "release"]
            or any(
                (n["card"], n["core"], n["cores"]) != (kernel["card"], 0, 1)
                for n in chain
            )
            or any(
                n["buffer_id"] != reserve["buffer_id"]
                for n in (inputs, reader, writer, release)
            )
        ):
            raise ValueError(
                "owner executable is not a closed complete single-core chain"
            )
        gamma_path(ops, kernel, reserve, inputs)
        yield kernel, reserve, release, inputs


def attach(plan, memory, family="owner"):
    if plan.get(f"{family}_code_residency"):
        raise ValueError("owner code policy already applied")
    catalog = json.loads(
        Path(__file__).with_name(f"{family}_code_images.json").read_text()
    )
    images = catalog["images"]
    programs = list(contexts(plan, family))
    bound = headroom(plan, {r["buffer_id"] for _, r, _, _ in programs})
    slot = plan["hardware"]["memory_plan"]["per_core_code_image_bytes"]
    if any((i["text_bytes"] + 63) // 64 * 64 > slot for i in images.values()):
        raise ValueError("owner executable exceeds code slot")
    backings = place_images(memory, family, images)
    mappings, payload = [], 0
    original_count = len(plan["operations"])
    for kernel, reserve, release, inputs in programs:
        matching = [
            key
            for key, i in images.items()
            if all(kernel.get(k) == v for k, v in i["operation_signature"].items())
        ]
        if len(matching) != 1:
            raise ValueError("owner program has no unique complete native image")
        key = matching[0]
        image, backing = images[key], backings[kernel["card"], key]
        reserve["allocation_claims"] = [
            {"pool": pool, "core": 0, "cores": 1, "bytes_per_core": amount}
            for pool, amount in (
                ("staging", reserve["reservation_bytes_per_core"]),
                ("code", slot),
            )
        ]
        admission, read, flow, visible, finished = append_load(
            plan["operations"], kernel, reserve, image, backing, family
        )
        reserve["code_ready_op"] = finished
        inputs["deps"][0] = finished
        mappings.append(
            {
                "compute": kernel["id"],
                "configuration": key,
                "acquire": reserve["id"],
                "release": release["id"],
                "transfer_acquire": admission,
                "read": read,
                "flow": flow,
                "visible": visible,
                "transfer_release": finished,
            }
        )
        payload += backing["bytes"]
    if not mappings:
        raise ValueError("no owner executable contexts found")
    report = {
        "model": MODEL if family == "owner" else "wse-mhc-owner-cold-code-v1",
        "catalog": catalog,
        "contexts": mappings,
        "headroom": bound,
        "backings": list(backings.values()),
        "original_operation_count": original_count,
        "expected_code_payload_bytes": payload,
        "all_core_programs_covered": False,
        "coverage": (
            "complete activation_pack, query_norm and output_norm programs"
            if family == "owner"
            else "complete mHC pre and post programs"
        ),
    }
    plan[f"{family}_code_residency"] = report
    memory[f"{family}_code_residency"] = {
        "model": MODEL if family == "owner" else "wse-mhc-owner-cold-code-v1",
        "backings": report["backings"],
        "all_core_programs_covered": False,
    }
    return report


def inspect(plan, memory, family="owner"):
    report = plan.get(f"{family}_code_residency")
    programs = list(contexts(plan, family))
    if report is None:
        if any("code_ready_op" in r for _, r, _, _ in programs):
            raise ValueError("unregistered owner code readiness")
        return {"covered_contexts": 0}
    if (
        report["model"]
        != (MODEL if family == "owner" else "wse-mhc-owner-cold-code-v1")
        or report["all_core_programs_covered"]
    ):
        raise ValueError("unknown or overstated owner code residency")
    catalog = json.loads(
        Path(__file__).with_name(f"{family}_code_images.json").read_text()
    )
    if report["catalog"] != catalog:
        raise ValueError("single-core code catalog differs from native images")
    validate_backings(memory)
    if (
        headroom(plan, {r["buffer_id"] for _, r, _, _ in programs})
        != report["headroom"]
    ):
        raise ValueError("owner program workspace headroom differs")
    ops, images = plan["operations"], report["catalog"]["images"]
    by_kernel = {k["id"]: (k, r, e, i) for k, r, e, i in programs}
    slot = plan["hardware"]["memory_plan"]["per_core_code_image_bytes"]
    backings = {(r["card"], r["image"]): r for r in report["backings"]}
    wanted = {r["id"] for _, r, _, _ in programs}
    successors = {i: [] for i in wanted}
    for op in ops:
        for p in op["deps"]:
            if p in wanted:
                successors[p].append(op["id"])
    checked, seen, payload = set(), set(), 0
    for c in report["contexts"]:
        kernel, reserve, release, inputs = by_kernel[c["compute"]]
        if c["compute"] in seen:
            raise ValueError("duplicate owner code context")
        seen.add(c["compute"])
        matching = [
            key
            for key, i in images.items()
            if all(kernel.get(k) == v for k, v in i["operation_signature"].items())
        ]
        if matching != [c["configuration"]]:
            raise ValueError("owner image signature is not unique or differs")
        image = images[c["configuration"]]
        backing = backings[kernel["card"], image["elf_sha256"]]
        admission, read, flow, visible, finished = (
            ops[c[k]]
            for k in ("transfer_acquire", "read", "flow", "visible", "transfer_release")
        )
        chain = (reserve, admission, read, flow, visible, finished, inputs)
        if (
            c["acquire"] != reserve["id"]
            or c["release"] != release["id"]
            or any(
                n["deps"] != [p["id"]]
                for p, n in zip(chain[:-2], chain[1:-1], strict=True)
            )
            or set(successors[reserve["id"]])
            != {admission["id"], *gamma_path(ops, kernel, reserve, inputs)}
            or reserve["code_ready_op"] != finished["id"]
            or [n["kind"] for n in chain[1:-1]]
            != ["reserve", "hbm", "noc", "sram", "release"]
            or admission["buffer_id"] != reserve["buffer_id"] + "/code-transfer"
            or finished["buffer_id"] != admission["buffer_id"]
            or any(
                (n["card"], n["core"], n["cores"]) != (kernel["card"], 0, 1)
                for n in chain
            )
            or reserve["allocation_claims"]
            != [
                {"pool": p, "core": 0, "cores": 1, "bytes_per_core": b}
                for p, b in (
                    ("staging", reserve["reservation_bytes_per_core"]),
                    ("code", slot),
                )
            ]
            or admission["allocation_claims"]
            != [{"pool": "code_transfer", "core": 0, "cores": 1, "slots": 1}]
            or read["port"] != 0
            or flow["src"] != kernel["card"] * 160 + 36
            or flow["dst"] != kernel["card"] * 160
            or backing["bytes"] != (image["text_bytes"] + 63) // 64 * 64
            or backing["bytes"] > slot
        ):
            raise ValueError("owner code lifetime, resource claim or route differs")
        for n in (read, flow, visible):
            if any(n[k] != kernel[k] for k in ("request", "step", "layer")) or any(
                n[k] != v
                for k, v in {
                    "buffer_id": reserve["buffer_id"],
                    "bytes": backing["bytes"],
                    "code_image_sha256": image["elf_sha256"],
                    "code_valid_bytes": image["text_bytes"],
                    "code_backing_offset": backing["offset"],
                    "code_slot_offset": 0,
                    "code_version": reserve["id"],
                }.items()
            ):
                raise ValueError("owner code image identity or byte accounting differs")
        checked.update(n["id"] for n in chain[1:-1])
        payload += backing["bytes"]
    if (
        seen != by_kernel.keys()
        or checked
        != {op["id"] for op in ops if op["name"].startswith(f"code.{family}.")}
        or payload != report["expected_code_payload_bytes"]
    ):
        raise ValueError("owner code coverage or byte conservation differs")
    return {
        "covered_contexts": len(seen),
        "code_payload_bytes": payload,
        "headroom_minimum_bytes": report["headroom"]["minimum_remaining_bytes"],
    }
