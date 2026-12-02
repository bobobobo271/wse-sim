"""Validate SWA ownership, packed bytes, commit visibility and live storage."""

from . import window
from .router_core import beat_bytes


def memory(report, batch, placements):
    """Check persistent ring ranges independently of transient reservation events."""
    cores = {
        (row["card"], row["logical_core"] % 136): row for row in report["per_core"]
    }
    expected, sizes = [], dict.fromkeys(cores, 0)
    for card in range(8):
        for request in range(card, batch, 8):
            for layer in range(40):
                core, offset = window.location(request, layer)
                expected.append(
                    {
                        "request": request,
                        "layer": layer,
                        "card": card,
                        "core": core,
                        "state_offset_bytes": offset,
                        "code_bytes": 65536,
                        "scale_bytes": 2048,
                        "scale_offset_bytes": offset + 65536,
                        "bytes": window.STATE_BYTES,
                    }
                )
                sizes[card, core] += window.STATE_BYTES
                row = cores[card, core]
                if (
                    row["swa_base_offset_bytes"]
                    != row["weight_bytes"] + row["reserved_bytes"]
                    or row["swa_base_offset_bytes"] + offset + window.STATE_BYTES
                    > row["capacity_bytes"]
                ):
                    raise ValueError("SWA persistent state exceeds physical SRAM")
                gamma = placements[f"layers.{layer}.attn.kv_norm.weight"]
                if (
                    gamma["owner_offset"] < 0
                    or gamma["owner_offset"] + window.GAMMA_BYTES
                    > cores[card, 0]["weight_bytes"]
                ):
                    raise ValueError("window gamma exceeds resident weight range")
    if report["swa_packed_states"] != expected or any(
        row["swa_packed_bytes"] != sizes[key] or row["swa_bf16_bytes"]
        for key, row in cores.items()
    ):
        raise ValueError("SWA packed codes or scale placement differs")


def check(rows, ops, request, layer, position, step, gamma, constants, previous_read):
    core, offset = window.location(request, layer)
    owner, slot = request % 8, position % 128

    def one(name):
        (node,) = rows[name]
        return node

    def router(c):
        return owner * 160 + c // 34 * 40 + c % 34

    for role, c, resident in (
        ("pack", 0, 1024),
        (f"append{slot}", core, window.STATE_BYTES),
        ("unpack", 0, 0),
    ):
        name = window.NAMES["append" if role.startswith("append") else role]
        room, stored, reader, stage, writer = (
            one(name + s)
            for s in (".reserve", ".input_store", ".sram_read", "", ".sram_write")
        )
        rd, wr, _, capacity = window.PROFILES[role]
        if (
            room["bytes"] != capacity - resident
            or room["reservation_bytes_per_core"] != capacity - resident
            or any(
                (n["card"], n["core"], n["cores"]) != (owner, c, 1)
                for n in (room, stored, reader, stage, writer)
            )
            or any(
                child["deps"] != [parent["id"]]
                for parent, child in (
                    (stored, reader),
                    (reader, stage),
                    (stage, writer),
                )
            )
            or stage["kind"] != "window"
            or stage["shape"] != window.shape(role)
            or stage["native_opcode"] != role
            or stage["local_witness"] != window.witness(role)
            or stage["dtype"] != ("bf16" if role == "pack" else "fp8")
            or stage["output_dtype"] != ("bf16" if role == "unpack" else "fp8+e8m0")
            or stage["layout"] != "contiguous"
            or any(
                n["bytes"] != beat_bytes(beats)
                or n["sram_beats"] != [list(v) for v in beats]
                or n["segments"] != 1
                for n, beats in ((reader, rd), (writer, wr))
            )
            or stored["buffer_id"] != room["buffer_id"]
        ):
            raise ValueError("window native phase, lane or workspace differs")
    name = window.NAMES["pack"]
    room = one(name + ".reserve")
    projection = one("attention.window_kv")
    if room["deps"] != [projection["id"]] or projection.get(
        "output_column_partition"
    ) != (
        "owner-contiguous"
        if projection.get("output_on_owner")
        else "balanced-contiguous-136"
    ):
        raise ValueError("window projection partition differs")
    reads, deliveries = (
        rows[name + ".projection_read"],
        rows[name + ".projection_delivery"],
    )
    if (len(reads), len(deliveries)) != (
        (1, 0) if projection.get("output_on_owner") else (136, 135)
    ):
        raise ValueError("window projection lost a source")
    arrivals = []
    for source, read in enumerate(reads):
        lo, hi = (
            (0, 512)
            if projection.get("output_on_owner")
            else (512 * source // 136, 512 * (source + 1) // 136)
        )
        if (
            read["core"],
            read["bytes"],
            read["column_begin"],
            read["column_end"],
            read["deps"],
        ) != (source, 2 * (hi - lo), lo, hi, [room["id"]]):
            raise ValueError("window projection bytes differ")
        arrival = read
        if source:
            arrival = deliveries[source - 1]
            if (arrival["src"], arrival["dst"], arrival["bytes"], arrival["deps"]) != (
                router(source),
                router(0),
                read["bytes"],
                [read["id"]],
            ):
                raise ValueError("window projection delivery differs")
        arrivals.append(arrival["id"])
    frequency = one(name + ".frequency_read")
    inputs = one(name + ".input_store")
    reader = one(name + ".sram_read")
    if (
        frequency["deps"] != [room["id"]]
        or frequency["bytes"] != 256
        or frequency["constant_offset"]
        != constants["offset"] + (step * 2 + int(layer >= 2)) * 256
        or inputs["deps"] != [*arrivals, frequency["id"]]
        or inputs["bytes"] != 1280
        or reader["tensor"] != gamma["tensor_id"]
        or reader["gamma_offset"] != gamma["owner_offset"]
        or (
            gamma["mapping"],
            gamma["planned_bytes"],
            gamma["owner_core"],
            gamma["storage_dtype"],
        )
        != (window.GAMMA_LAYOUT, 1024, 0, "BF16")
        or one(name + ".sram_write")["packed_outputs"]
        != [{"dtype": "FP8E4M3FN", "bytes": 512}, {"dtype": "E8M0", "bytes": 16}]
    ):
        raise ValueError("window pack input, gamma or scale layout differs")
    publish = one(name + ".publish_read")
    if publish["deps"] != [one(name + ".sram_write")["id"]] or publish["bytes"] != 528:
        raise ValueError("window pack published incomplete data")
    arrival = publish
    if core:
        arrival = one(name + ".ring_delivery")
        if (arrival["src"], arrival["dst"], arrival["bytes"], arrival["deps"]) != (
            router(0),
            router(core),
            528,
            [publish["id"]],
        ):
            raise ValueError("window ring delivery differs")
    room = one("swa.append.reserve")
    stored, writer, stage = (
        one("swa.append.input_store"),
        one("swa.append.sram_write"),
        one("swa.append"),
    )
    if (
        room["deps"]
        != [arrival["id"], *([previous_read] if previous_read is not None else [])]
        or stored["deps"] != [room["id"]]
        or stored["bytes"] != 528
        or one(name + ".ready")["deps"] != [stored["id"]]
        or one(name + ".ready")["buffer_id"] != one(name + ".reserve")["buffer_id"]
        or (
            stage["ring_position"],
            stage["version"],
            stage["valid_length"],
            stage["state_offset_bytes"],
            stage["state_scale_offset_bytes"],
        )
        != (slot, position + 1, 128, offset, offset + 65536)
    ):
        raise ValueError("SWA append bypassed a read, version or producer")
    committed, read = one("swa.append.ready"), one("swa.read")
    if (
        committed["deps"] != [writer["id"]]
        or committed["buffer_id"] != room["buffer_id"]
        or read["deps"] != [committed["id"]]
        or (
            read["core"],
            read["bytes"],
            read["version"],
            read["valid_length"],
            read["state_offset_bytes"],
        )
        != (core, window.STATE_BYTES, position + 1, 128, offset)
    ):
        raise ValueError("SWA read occurs before the correct version commits")
    arrival = read
    if core:
        arrival = one("swa.packed_delivery")
        if (arrival["src"], arrival["dst"], arrival["bytes"], arrival["deps"]) != (
            router(core),
            router(0),
            window.STATE_BYTES,
            [read["id"]],
        ):
            raise ValueError("SWA packed gather differs")
    name = window.NAMES["unpack"]
    room, stored, done = (one(name + s) for s in (".reserve", ".input_store", ".ready"))
    if (
        room["deps"] != [arrival["id"]]
        or stored["deps"] != [room["id"]]
        or stored["bytes"] != window.STATE_BYTES
        or done["deps"] != one("attention.rope.ready")["deps"]
        or done["buffer_id"] != room["buffer_id"]
    ):
        raise ValueError("SWA decoded data lifetime differs")
    return read["id"]
