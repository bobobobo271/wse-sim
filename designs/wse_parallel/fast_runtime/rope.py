"""Native per-head query rotation and inverse rotation plus FP8 roundtrip."""

MODEL = "ssm-rope-adjacent-bf16-512x64-v1"
NAMES = {"query": "attention.rope", "inverse": "attention.inverse_rope_quant"}
PROFILES = {
    "query": (((64, 116, 0), (128, 12, 0)), ((128, 0, 60),), 1378, 7168),
    "inverse": (((64, 420, 0), (128, 88, 0)), ((128, 0, 533),), 9885, 58368),
}
HEADS, WIDTH, ROTARY = 64, 512, 64
FREQUENCY_BYTES = 256


def witness(role):
    return f"rope_{role}_512_64"


def query_segments(on_owner=False):
    """Balanced contiguous projection columns on 136 cores to 64 head cores."""
    if on_owner:
        for head in range(HEADS):
            yield 0, head, head * WIDTH, (head + 1) * WIDTH
        return
    total = HEADS * WIDTH
    for core in range(136):
        begin, end = total * core // 136, total * (core + 1) // 136
        for head in range(begin // WIDTH, (end - 1) // WIDTH + 1):
            lo, hi = max(begin, head * WIDTH), min(end, (head + 1) * WIDTH)
            yield core, head, lo, hi


def append(
    role,
    parent,
    add,
    access,
    owner,
    step,
    compressed,
    constant_offset,
    projection_on_owner=False,
):
    from .router_core import beat_bytes

    name = NAMES[role]
    reads, writes, _, scratch = PROFILES[role]
    lanes = {"cores": HEADS, "buffer_id": f"{name}/{parent}"}
    room = add(
        "reserve",
        name + ".reserve",
        [parent],
        bytes=scratch * HEADS,
        reservation_bytes_per_core=scratch,
        **lanes,
    )

    def router(core):
        return owner * 160 + core // 34 * 40 + core % 34

    data = []
    if role == "query":
        for core, head, lo, hi in query_segments(projection_on_owner):
            size = 2 * (hi - lo)
            read = access(
                name + ".projection_read",
                [room],
                size,
                core=core,
                cores=1,
                column_begin=lo,
                column_end=hi,
                destination_core=head,
            )
            if core != head:
                read = add(
                    "noc",
                    name + ".head_delivery",
                    [read],
                    bytes=size,
                    core=core,
                    cores=1,
                    src=router(core),
                    dst=router(head),
                    column_begin=lo,
                    column_end=hi,
                )
            data.append(read)
    else:
        data.append(
            access(
                name + ".head_read", [room], 2 * WIDTH * HEADS, segments=HEADS, **lanes
            )
        )
    frequencies = access(
        name + ".frequency_read",
        [room],
        FREQUENCY_BYTES * HEADS,
        segments=HEADS,
        constant_offset=constant_offset
        + (step * 2 + int(compressed)) * FREQUENCY_BYTES,
        constant_bytes_per_core=FREQUENCY_BYTES,
        **lanes,
    )
    ready = access(
        name + ".input_store",
        [*data, frequencies],
        (2 * WIDTH + FREQUENCY_BYTES) * HEADS,
        segments=HEADS,
        **lanes,
    )
    read = access(
        name + ".sram_read",
        [ready],
        beat_bytes(reads) * HEADS,
        segments=HEADS,
        sram_beats=reads,
        sram_traffic_class="rope",
        **lanes,
    )
    stage = add(
        "rope",
        name,
        [read],
        shape=[1, WIDTH],
        dtype="bf16",
        output_dtype="bf16",
        layout="contiguous",
        per_core_work=True,
        native_opcode=role,
        local_witness=witness(role),
        **lanes,
    )
    write = access(
        name + ".sram_write",
        [stage],
        beat_bytes(writes) * HEADS,
        segments=HEADS,
        sram_beats=writes,
        sram_traffic_class="rope",
        **lanes,
    )
    return write, lanes


def output_gather(parent, lanes, add, access, owner):
    """Eight disjoint output groups, 17 output-column TP cores per group."""
    name = NAMES["inverse"]
    size = 8 * WIDTH * 2
    output = {"cores": 136, "buffer_id": f"rope-woa/{parent}"}
    room = add(
        "reserve",
        name + ".output_reserve",
        [parent],
        bytes=136 * size,
        reservation_bytes_per_core=size,
        **output,
    )

    def router(core):
        return owner * 160 + core // 34 * 40 + core % 34

    arrivals = []
    for head in range(HEADS):
        targets = list(range(head // 8 * 17, (head // 8 + 1) * 17))
        read = access(
            name + ".result_read",
            [room],
            WIDTH * 2,
            core=head,
            cores=1,
            buffer_id=lanes["buffer_id"],
            head=head,
        )
        send = add(
            "noc",
            name + ".group_multicast",
            [read],
            bytes=WIDTH * 2,
            core=head,
            cores=1,
            src=router(head),
            head=head,
            destinations=[router(c) for c in targets if c != head],
            priority="collective",
        )
        arrivals.append(
            access(
                name + ".group_store",
                [read, send],
                WIDTH * 2 * 17,
                core=targets[0],
                cores=17,
                segments=17,
                head=head,
                buffer_id=output["buffer_id"],
            )
        )
    release = add("release", name + ".ready", arrivals, **lanes)
    ready = access(name + ".group_read", [release], size * 136, segments=136, **output)
    return ready, output


def check(rows, ops, owner, step, compressed, constants):
    from .router_core import beat_bytes

    def one(name):
        (node,) = rows[name]
        return node

    def router(core):
        return owner * 160 + core // 34 * 40 + core % 34

    for role, name in NAMES.items():
        room, frequency, inputs, read, stage, write = (
            one(name + suffix)
            for suffix in (
                ".reserve",
                ".frequency_read",
                ".input_store",
                ".sram_read",
                "",
                ".sram_write",
            )
        )
        rd, wr, _, size = PROFILES[role]
        parent = one("attention.q_b" if role == "query" else "attention.rope.ready")
        if (
            room["deps"] != [parent["id"]]
            or room["bytes"] != HEADS * size
            or room["reservation_bytes_per_core"] != size
            or any(
                (v["card"], v["core"], v["cores"], v["buffer_id"])
                != (owner, 0, HEADS, room["buffer_id"])
                for v in (frequency, inputs, read, stage, write)
            )
            or any(
                c["deps"] != [p["id"]]
                for p, c in (
                    (room, frequency),
                    (inputs, read),
                    (read, stage),
                    (stage, write),
                )
            )
            or frequency["constant_offset"]
            != constants["offset"] + (2 * step + int(compressed)) * FREQUENCY_BYTES
            or frequency["bytes"] != HEADS * FREQUENCY_BYTES
            or inputs["bytes"] != HEADS * (2 * WIDTH + FREQUENCY_BYTES)
            or (
                stage["kind"],
                stage["shape"],
                stage["dtype"],
                stage["output_dtype"],
                stage["native_opcode"],
                stage["local_witness"],
                stage["layout"],
                stage["per_core_work"],
            )
            != (
                "rope",
                [1, WIDTH],
                "bf16",
                "bf16",
                role,
                witness(role),
                "contiguous",
                True,
            )
            or any(
                v["bytes"] != HEADS * beat_bytes(beats)
                or v["segments"] != HEADS
                or v["sram_beats"] != [list(b) for b in beats]
                for v, beats in ((read, rd), (write, wr))
            )
        ):
            raise ValueError("RoPE phase geometry, storage or dependency differs")
        if role == "query":
            if parent.get("output_column_partition") != (
                "owner-contiguous"
                if parent.get("output_on_owner")
                else "balanced-contiguous-136"
            ):
                raise ValueError("RoPE query projection partition differs")
            sources = rows[name + ".projection_read"]
            flows = {
                (v["column_begin"], v["column_end"]): v
                for v in rows[name + ".head_delivery"]
            }
            parts = list(query_segments(parent.get("output_on_owner", False)))
            expected_inputs = [frequency["id"]]
            if len(sources) != len(parts) or len(flows) != sum(
                c != h for c, h, _, _ in parts
            ):
                raise ValueError("RoPE head redistribution lost or duplicated columns")
            for source, (core, head, lo, hi) in zip(sources, parts, strict=True):
                if (
                    source["core"],
                    source["cores"],
                    source["column_begin"],
                    source["column_end"],
                    source["bytes"],
                    source["deps"],
                    source["destination_core"],
                ) != (core, 1, lo, hi, 2 * (hi - lo), [room["id"]], head):
                    raise ValueError("RoPE projection columns differ")
                arrival = source
                if core != head:
                    arrival = flows[lo, hi]
                    if (
                        arrival["src"],
                        arrival["dst"],
                        arrival["bytes"],
                        arrival["deps"],
                    ) != (router(core), router(head), source["bytes"], [source["id"]]):
                        raise ValueError("RoPE head transfer differs")
                expected_inputs.append(arrival["id"])
        else:
            source = one(name + ".head_read")
            expected_inputs = [source["id"], frequency["id"]]
            if source["deps"] != [room["id"]] or (
                source["bytes"],
                source["cores"],
                source["segments"],
            ) != (HEADS * WIDTH * 2, HEADS, HEADS):
                raise ValueError("inverse RoPE input differs")
        if sorted(inputs["deps"]) != sorted(expected_inputs):
            raise ValueError("RoPE consumes incomplete input columns or frequencies")
    name = NAMES["inverse"]
    space, end, ready = (
        one(name + s) for s in (".output_reserve", ".ready", ".group_read")
    )
    sources, flows, stores = (
        rows[name + s] for s in (".result_read", ".group_multicast", ".group_store")
    )
    if not len(sources) == len(flows) == len(stores) == HEADS:
        raise ValueError("inverse RoPE output group lost a head")
    for head, (source, flow, store) in enumerate(
        zip(sources, flows, stores, strict=True)
    ):
        first = head // 8 * 17
        targets = [router(c) for c in range(first, first + 17) if c != head]
        if (
            (source["head"], source["core"], source["bytes"], source["deps"])
            != (head, head, WIDTH * 2, [space["id"]])
            or (flow["src"], flow["destinations"], flow["bytes"], flow["deps"])
            != (router(head), targets, WIDTH * 2, [source["id"]])
            or (
                store["core"],
                store["cores"],
                store["bytes"],
                store["deps"],
                store["buffer_id"],
            )
            != (
                first,
                17,
                WIDTH * 2 * 17,
                [source["id"], flow["id"]],
                space["buffer_id"],
            )
        ):
            raise ValueError("inverse RoPE group fanout or storage differs")
    if (
        space["deps"] != [one(name + ".sram_write")["id"]]
        or space["reservation_bytes_per_core"] != 8 * WIDTH * 2
        or space["bytes"] != 136 * 8 * WIDTH * 2
        or end["deps"] != [v["id"] for v in stores]
        or end["buffer_id"] != one(name + ".reserve")["buffer_id"]
        or one("attention.rope.ready")["buffer_id"]
        != one("attention.rope.reserve")["buffer_id"]
        or ready["deps"] != [end["id"]]
        or ready["bytes"] != space["bytes"]
        or ready["buffer_id"] != space["buffer_id"]
        or one(
            "attention.o_a.output_reserve"
            if one("attention.o_a").get("dense_projection")
            else "attention.o_a.operand"
        )["deps"]
        != [ready["id"]]
        or one(name + ".output_release")["deps"]
        != [
            one(
                "attention.o_a"
                if one("attention.o_a").get("dense_projection")
                else "attention.o_a.tp_join"
            )["id"]
        ]
        or one(name + ".output_release")["buffer_id"] != space["buffer_id"]
    ):
        raise ValueError("inverse RoPE output lifetime or consumer differs")
