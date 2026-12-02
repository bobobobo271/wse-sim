"""Check code images, physical placement and dependency edges in sealed plans."""

from .engram_code import MODEL
from .code_layout import validate_backings


def inspect(plan, memory):
    report = plan.get("engram_code_residency")
    if report is None:
        if any(
            "code_ready_op" in op and op["name"] == "engram.wkv.stage_acquire"
            for op in plan["operations"]
        ):
            raise ValueError("unregistered code readiness dependency")
        return {"covered_contexts": 0}
    if report["model"] != MODEL or report["all_core_programs_covered"]:
        raise ValueError("unknown or overstated code residency scope")
    ops = plan["operations"]
    images = report["catalog"]["images"]
    slot = plan["hardware"]["memory_plan"]["per_core_code_image_bytes"]
    backings = {(row["card"], row["image"]): row for row in report["backings"]}
    if len(backings) != 16:
        raise ValueError("expected two code images per card")
    validate_backings(memory, report["backings"])
    checked, contexts, payload = set(), set(), 0
    for context in report["contexts"]:
        acquire, ready, release = (
            ops[context[k]] for k in ("acquire", "ready", "release")
        )
        card = context["card"]
        if acquire["id"] in contexts:
            raise ValueError("duplicate code lifecycle")
        contexts.add(acquire["id"])
        claims = acquire["allocation_claims"]
        if (
            claims
            != [
                {"pool": pool, "core": 0, "cores": 136, "bytes_per_core": amount}
                for pool, amount in (
                    ("staging", acquire["reservation_bytes_per_core"]),
                    ("code", slot),
                )
            ]
            or release["buffer_id"] != acquire["buffer_id"]
        ):
            raise ValueError("code/data admission is not one atomic context")
        if (
            acquire["name"] != "engram.wkv.stage_acquire"
            or release["name"] != "engram.wkv.stage_release"
            or ready["name"] != "code.engram.ready"
            or acquire["code_ready_op"] != ready["id"]
            or ready["deps"] != [row["visible"] for row in context["launches"]]
            or sorted(row["core"] for row in context["launches"]) != list(range(136))
        ):
            raise ValueError("incomplete Engram code context")
        checked.add(ready["id"])
        previous_delivery = None
        for launch in context["launches"]:
            core, count = launch["core"], launch["panels"]
            image = images[str(count)]
            backing = backings[card, image["elf_sha256"]]
            size = (image["text_bytes"] + 63) // 64 * 64
            read, flow, visible = (ops[launch[k]] for k in ("read", "flow", "visible"))
            if (
                size > slot
                or size != backing["bytes"]
                or read["deps"]
                != [acquire["id"]]
                + ([] if previous_delivery is None else [previous_delivery])
                or flow["deps"] != [read["id"]]
                or visible["deps"] != [flow["id"]]
                or read["kind"] != "hbm"
                or read["port"] != 0
                or flow["kind"] != "noc"
                or visible["kind"] != "sram"
                or flow["src"] != card * 160 + 36
                or flow["dst"] != card * 160 + core // 34 * 40 + core % 34
            ):
                raise ValueError("code transport path, size or visibility differs")
            for node in (read, flow, visible):
                if any(
                    node[k] != context[k] for k in ("request", "step", "layer", "card")
                ) or (
                    node["core"] != core
                    or node["cores"] != 1
                    or node["bytes"] != size
                    or node["code_image_sha256"] != image["elf_sha256"]
                    or node["code_backing_offset"] != backing["offset"]
                    or node["code_version"] != acquire["id"]
                    or node["buffer_id"] != acquire["buffer_id"]
                ):
                    raise ValueError(
                        "code identity, byte count or physical core differs"
                    )
                checked.add(node["id"])
            panels = [ops[i] for i in launch["compute_ops"]]
            if len(panels) != count or [p["panel_index"] for p in panels] != list(
                range(count)
            ):
                raise ValueError("code image does not match complete panel sequence")
            if any(
                p["kind"] != "engram_project_panel"
                or not p["core"] <= core < p["core"] + p["cores"]
                for p in panels
            ):
                raise ValueError("code image mapped to the wrong compute lane")
            payload += size
            previous_delivery = flow["id"]
    if contexts != {op["id"] for op in ops if op["name"] == "engram.wkv.stage_acquire"}:
        raise ValueError("uncovered Engram acquisition")
    if checked != {op["id"] for op in ops if op["name"].startswith("code.engram.")}:
        raise ValueError("unregistered or missing code service")
    if payload != report["expected_code_payload_bytes"]:
        raise ValueError("code payload conservation failed")
    return {
        "covered_contexts": len(contexts),
        "code_loads": len(contexts) * 136,
        "code_payload_bytes": payload,
    }
