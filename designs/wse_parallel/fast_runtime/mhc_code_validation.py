"""Validate mHC whole-program leases against the physical plan and native catalog."""

import json
from pathlib import Path

from .code_layout import validate_backings
from .mhc_code import (
    MODEL,
    REQUEST_BYTES,
    accesses,
    contexts,
    nested_bounds,
    workspace_bases,
)


def inspect(plan, memory, placements):
    report = plan.get("mhc_code_residency")
    if report is None:
        return {"covered_contexts": 0}
    if report["model"] != MODEL or report["all_core_programs_covered"]:
        raise ValueError("unknown or overstated mHC code policy")
    catalog = json.loads(Path(__file__).with_name("mhc_code_images.json").read_text())
    if report["catalog"] != catalog:
        raise ValueError("mHC code catalog differs from verified native images")
    validate_backings(memory)
    bases = workspace_bases(memory, plan["hardware"])
    if plan["persistent_workspace_bases"] != bases:
        raise ValueError(
            "persistent workspace absolute bases differ from physical layout"
        )
    ops = plan["operations"]
    programs = list(contexts(plan, placements))
    by_end = {c["end"]["id"]: c for c in programs}
    if (
        len(programs) != 80 * plan["batch_size"] * plan["decode_steps"]
        or nested_bounds(programs, plan, catalog)
        != report["nested_staging_bound_bytes"]
    ):
        raise ValueError("mHC full-program coverage or nested staging bound differs")
    leases = {int(k): v for k, v in report["workspace_leases"].items()}
    if set(leases) != set(range(plan["batch_size"])):
        raise ValueError("missing request workspace lease")
    expected_accesses, added, payload = {}, set(), 0
    final_tokens = {
        o["request"]: o
        for o in ops
        if o["name"] == "token.select" and o["step"] == plan["decode_steps"] - 1
    }
    for request, row in leases.items():
        a, e = (ops[row[k]] for k in ("acquire", "release"))
        offset = request // 8 * REQUEST_BYTES
        card = request % 8
        if (a["kind"], e["kind"], a["deps"], e["deps"]) != (
            "reserve",
            "release",
            [],
            [final_tokens[request]["id"]],
        ) or any(
            (o["card"], o["core"], o["cores"], o["request"], o["buffer_id"])
            != (card, 0, 1, request, f"mhc-state/{request}")
            for o in (a, e)
        ):
            raise ValueError("mHC persistent request lifetime differs")
        if a["persistent_layout"] != {
            "workspace_offset": offset,
            "bytes": REQUEST_BYTES,
            "address": bases[f"{card}.0"] + offset,
        } or a["allocation_claims"] != [
            {
                "pool": "workspace",
                "core": 0,
                "cores": 1,
                "bytes_per_core": REQUEST_BYTES,
            }
        ]:
            raise ValueError("mHC persistent request physical address or claim differs")
        if (
            offset + REQUEST_BYTES
            > plan["hardware"]["memory_plan"]["per_core_workspace_bytes"]
        ):
            raise ValueError("mHC persistent request outside workspace")
        added.update((a["id"], e["id"]))
    backings = {(r["card"], r["image"]): r for r in report["backings"]}
    actual_backings = {
        (r["card"], r["image"]): r
        for r in memory["code_backings"]
        if r["family"] == "mhc"
    }
    if backings != actual_backings:
        raise ValueError("mHC image backing differs from HBM placement")
    slot = plan["hardware"]["memory_plan"]["per_core_code_image_bytes"]
    seen = set()
    gate_successors = defaultdict_list(ops, {r["acquire"] for r in report["contexts"]})
    for row in report["contexts"]:
        c = by_end[row["writer"]]
        if (
            row["writer"] in seen
            or row["owner_role"] != c["role"]
            or row["first_lane"] != c["first"]
            or row["source"] != c["source"]["id"]
        ):
            raise ValueError("mHC native configuration or context mapping differs")
        seen.add(row["writer"])
        a, e, ready = (ops[row[k]] for k in ("acquire", "release", "ready"))
        if any(
            node[key] != c["end"][key]
            for node in (a, e, ready)
            for key in ("card", "core", "cores", "request", "step", "layer")
        ):
            raise ValueError("mHC outer lease context or physical ownership differs")
        variant = catalog["owner_roles"][c["role"]]
        lease = ops[leases[c["end"]["request"]]["acquire"]]
        claims = [
            {"pool": "code", "core": core, "cores": 1, "bytes_per_core": slot}
            for core in c["physical"]
        ]
        claims.append(
            {
                "pool": "staging",
                "core": 0,
                "cores": 1,
                "bytes_per_core": variant["sinkhorn_temporary_bytes"],
            }
        )
        if (
            a["allocation_claims"] != claims
            or a["deps"] != [*row["source_original_deps"], lease["id"]]
            or e["deps"] != [c["end"]["id"]]
            or c["source"]["deps"] != [*row["source_original_deps"], ready["id"]]
            or ready["deps"] != [load["transfer_release"] for load in row["loads"]]
        ):
            raise ValueError(
                "mHC whole-program admission, visibility or release differs"
            )
        if (
            (a["kind"], e["kind"], ready["kind"]) != ("reserve", "release", "barrier")
            or a["buffer_id"] != e["buffer_id"]
            or a["buffer_id"] != f"mhc-code/{c['end']['id']}"
        ):
            raise ValueError("mHC code lease identity differs")
        if gate_successors[a["id"]] != [
            load["transfer_acquire"] for load in row["loads"]
        ]:
            raise ValueError("mHC code admission bypasses full-image visibility")
        added.update((a["id"], e["id"], ready["id"]))
        if len(row["loads"]) != len(variant["images"]):
            raise ValueError("missing mHC physical core image")
        for load, item in zip(row["loads"], variant["images"], strict=True):
            core = c["physical"][item["native_core"]]
            card = c["end"]["card"]
            if load["core"] != core or load["image"] != item["image"]:
                raise ValueError("wrong physical core/ELF mHC mapping")
            image, backing = (
                catalog["images"][item["image"]],
                backings[card, item["image"]],
            )
            chain = [
                ops[load[k]]
                for k in (
                    "transfer_acquire",
                    "read",
                    "flow",
                    "visible",
                    "transfer_release",
                )
            ]
            if [o["kind"] for o in chain] != [
                "reserve",
                "hbm",
                "noc",
                "sram",
                "release",
            ] or any(
                n["deps"] != [p["id"]]
                for p, n in zip([a, *chain[:-1]], chain, strict=True)
            ):
                raise ValueError("mHC image transfer dependency chain differs")
            token = a["buffer_id"] + f"/code-transfer/{core}"
            if chain[0]["allocation_claims"] != [
                {"pool": "code_transfer", "core": 0, "cores": 1, "slots": 1}
            ] or any(
                (o["buffer_id"], o["card"], o["core"], o["cores"])
                != (token, card, 0, 1)
                for o in (chain[0], chain[-1])
            ):
                raise ValueError("mHC code loader has no finite per-card ownership")
            for o in chain[1:-1]:
                expected = {
                    "card": card,
                    "core": core,
                    "cores": 1,
                    "buffer_id": a["buffer_id"],
                    "bytes": backing["bytes"],
                    "code_image_sha256": item["image"],
                    "code_valid_bytes": image["text_bytes"],
                    "code_backing_offset": backing["offset"],
                    "code_slot_offset": 0,
                    "code_version": a["id"],
                }
                if any(o[k] != v for k, v in expected.items()):
                    raise ValueError(
                        "mHC code transfer image, bytes or destination differs"
                    )
            if (
                chain[1]["port"] != 0
                or chain[2]["src"] != card * 160 + 36
                or chain[2]["dst"] != card * 160 + core // 34 * 40 + core % 34
                or backing["bytes"] != (image["text_bytes"] + 63) // 64 * 64
                or backing["bytes"] > slot
            ):
                raise ValueError("mHC image route or legal code-slot size differs")
            added.update(o["id"] for o in chain)
            payload += backing["bytes"]
        for op, access in accesses(
            c, lease["buffer_id"], lease["persistent_layout"]["address"]
        ):
            if (
                op["id"] in expected_accesses
                or op.get("persistent_accesses") != [access]
                or access["bytes"] > op["bytes"]
                or (op["kind"], op["card"], op["core"], op["cores"])
                != ("sram", c["end"]["card"], 0, 1)
            ):
                raise ValueError("mHC persistent field access/version differs")
            expected_accesses[op["id"]] = access
    if (
        seen != by_end.keys()
        or payload != report["expected_code_payload_bytes"]
        or added
        != {o["id"] for o in ops if o["name"].startswith(("code.mhc.", "state.mhc."))}
        or expected_accesses.keys()
        != {o["id"] for o in ops if "persistent_accesses" in o}
    ):
        raise ValueError("mHC full code/state coverage or byte conservation differs")
    return {
        "covered_contexts": len(seen),
        "code_payload_bytes": payload,
        "persistent_accesses": len(expected_accesses),
        "persistent_bytes_per_request": REQUEST_BYTES,
        "nested_staging_bound_bytes": report["nested_staging_bound_bytes"],
    }


def defaultdict_list(ops, wanted):
    result = {i: [] for i in wanted}
    for op in ops:
        for parent in op["deps"]:
            if parent in result:
                result[parent].append(op["id"])
    return result
