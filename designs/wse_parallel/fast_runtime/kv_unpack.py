"""Full selected long-KV decode using native FP4/E4M3 row configurations."""

MODEL = "ssm-selected-kv-fp4-e4m3-v1"
PROFILES = {
    64: (((64, 222, 0), (128, 3267, 0)), ((128, 0, 7168),), 34198, 485376),
    65: (((64, 233, 0), (128, 3317, 0)), ((128, 0, 7312),), 34417, 494080),
    128: (((64, 418, 0), (128, 6551, 0)), ((128, 0, 14464),), 69675, 970752),
    129: (((64, 440, 0), (128, 6602, 0)), ((128, 0, 14608),), 69846, 979456),
    130: (((64, 442, 0), (128, 6655, 0)), ((128, 0, 14720),), 72599, 986880),
}


def witness(rows):
    return f"selected_kv_{rows}"


def pipeline(gather, rows, owner, add, access, ops):
    from .router_core import beat_bytes

    reads, writes, _, capacity = PROFILES[rows]
    lanes = {"core": 0, "cores": 1, "buffer_id": f"selected-kv/{gather}"}
    arrival = gather
    receiver = ops[gather]["dst"]
    if receiver != owner * 160:
        arrival = add(
            "noc",
            "kv.unpack.owner_delivery",
            [gather],
            bytes=rows * 288,
            src=receiver,
            dst=owner * 160,
            core=0,
            cores=1,
        )
    output = add(
        "reserve",
        "kv.unpack.output_reserve",
        [arrival],
        bytes=rows * 1024,
        reservation_bytes_per_core=rows * 1024,
        **lanes,
    )
    scratch = {**lanes, "buffer_id": lanes["buffer_id"] + "/scratch"}
    room = add(
        "reserve",
        "kv.unpack.reserve",
        [output],
        bytes=capacity - rows * 1024,
        reservation_bytes_per_core=capacity - rows * 1024,
        **scratch,
    )
    stored = access("kv.unpack.input_store", [room], rows * 288, **lanes)
    read = access(
        "kv.unpack.sram_read",
        [stored],
        beat_bytes(reads),
        sram_beats=reads,
        segments=1,
        sram_traffic_class="kv_unpack",
        core=0,
        cores=1,
    )
    core = add(
        "kv_unpack",
        "kv.unpack",
        [read],
        shape=[rows, 512],
        dtype="fp4",
        output_dtype="bf16",
        layout="contiguous",
        scale_dtype="FP8E4M3FN",
        quant_block=16,
        native_opcode=str(rows),
        local_witness=witness(rows),
        core=0,
        cores=1,
    )
    written = access(
        "kv.unpack.sram_write",
        [core],
        beat_bytes(writes),
        sram_beats=writes,
        segments=1,
        sram_traffic_class="kv_unpack",
        core=0,
        cores=1,
    )
    add("release", "kv.unpack.scratch_release", [written], **scratch)
    return written, lanes


def check(group, ops, selected, owner):
    from .router_core import beat_bytes

    rows = len(selected)

    def one(name):
        (node,) = group[name]
        return node

    gather, room, stored, read, core, written, done = (
        one(name)
        for name in (
            "kv.selected",
            "kv.unpack.reserve",
            "kv.unpack.input_store",
            "kv.unpack.sram_read",
            "kv.unpack",
            "kv.unpack.sram_write",
            "kv.unpack.ready",
        )
    )
    output, released = one("kv.unpack.output_reserve"), one("kv.unpack.scratch_release")
    (arrival,) = [n for n in group["hbm.read_data"] if n["deps"] == [gather["id"]]]
    if (
        gather["bytes"] != rows * 288
        or gather["segments"] != rows
        or gather["geometry"] != "gather"
    ):
        raise ValueError("selected KV packed bytes or gather geometry differs")
    if not any(ops[i]["name"] == "attention.q_norm.ready" for i in gather["deps"]):
        raise ValueError("selected KV expanded before its layer became active")
    if arrival["dst"] != owner * 160:
        delivered = one("kv.unpack.owner_delivery")
        if (
            delivered["deps"],
            delivered["src"],
            delivered["dst"],
            delivered["bytes"],
        ) != ([arrival["id"]], arrival["dst"], owner * 160, rows * 288):
            raise ValueError("selected KV missed owner delivery")
        arrival = delivered
    rd, wr, _, capacity = PROFILES[rows]
    if (
        output["deps"] != [arrival["id"]]
        or output["bytes"] != rows * 1024
        or output["reservation_bytes_per_core"] != rows * 1024
        or room["deps"] != [output["id"]]
        or room["bytes"] != capacity - rows * 1024
        or room["reservation_bytes_per_core"] != capacity - rows * 1024
        or released["deps"] != [written["id"]]
        or released["buffer_id"] != room["buffer_id"]
        or any(
            (v["card"], v["core"], v["cores"]) != (owner, 0, 1)
            for v in (output, room, stored, read, core, written, done, released)
        )
        or any(
            b["deps"] != [a["id"]]
            for a, b in ((room, stored), (stored, read), (read, core), (core, written))
        )
        or any(
            n["bytes"] != beat_bytes(beats)
            or n["sram_beats"] != [list(v) for v in beats]
            or n["segments"] != 1
            for n, beats in ((read, rd), (written, wr))
        )
        or stored["bytes"] != rows * 288
        or any(v["buffer_id"] != output["buffer_id"] for v in (stored, done))
        or (
            core["kind"],
            core["shape"],
            core["dtype"],
            core["output_dtype"],
            core["layout"],
            core["scale_dtype"],
            core["quant_block"],
            core["native_opcode"],
            core["local_witness"],
        )
        != (
            "kv_unpack",
            [rows, 512],
            "fp4",
            "bf16",
            "contiguous",
            "FP8E4M3FN",
            16,
            str(rows),
            witness(rows),
        )
        or done["deps"] != one("attention.rope.ready")["deps"]
    ):
        raise ValueError("selected KV native phase, data lifetime or workspace differs")
