"""Native full index query packing and compressed source packing on owner core zero."""

MODEL = "ssm-index-source-pack-v1"
GAMMA_BYTES = 256
GAMMA_LAYOUT = "replicated per card, BF16 index-key normalization on core zero"
NAMES = {"query": "index.q_rope_quant", "source": "kv.index_rotate_pack"}
PROFILES = {
    "query": (((64, 10813, 0), (128, 2795, 0)), ((128, 0, 9977),), 204520, 969472),
    "source": (((64, 578, 0), (128, 125, 0)), ((128, 0, 629),), 11841, 68608),
}


def witness(role):
    return "index_pack_" + role


def shape(role):
    return [32, 128] if role == "query" else [1, 640]


def output_layout(role):
    return (
        [{"dtype": "FP4", "bytes": 2048}, {"dtype": "E8M0", "bytes": 128}]
        if role == "query"
        else [
            {"dtype": "FP4", "bytes": 256},
            {"dtype": "FP8E4M3FN", "bytes": 32},
            {"dtype": "FP4", "bytes": 64},
            {"dtype": "E8M0", "bytes": 4},
        ]
    )


def pipeline(
    role,
    projection,
    latent,
    gamma,
    owner,
    step,
    position,
    ratio,
    hardware,
    add,
    access,
    ops,
):
    from .router_core import beat_bytes

    name = NAMES[role]
    rd, wr, _, capacity = PROFILES[role]
    resident = GAMMA_BYTES if role == "source" else 0
    lanes = {"core": 0, "cores": 1, "buffer_id": f"{name}/{projection}"}
    parents = [projection] if role == "query" else [projection, latent]
    room = add(
        "reserve",
        name + ".reserve",
        parents,
        bytes=capacity - resident,
        reservation_bytes_per_core=capacity - resident,
        **lanes,
    )
    inputs = []
    if role == "query":
        parts = (
            [(0, 0, 4096)]
            if ops[projection].get("output_on_owner")
            else [(c, 4096 * c // 136, 4096 * (c + 1) // 136) for c in range(136)]
        )
        for core, lo, hi in parts:
            ready = access(
                name + ".projection_read",
                [room],
                (hi - lo) * 2,
                column_begin=lo,
                column_end=hi,
                core=core,
                cores=1,
            )
            if core:
                ready = add(
                    "noc",
                    name + ".projection_delivery",
                    [ready],
                    bytes=(hi - lo) * 2,
                    src=owner * 160 + core // 34 * 40 + core % 34,
                    dst=owner * 160,
                    core=core,
                    cores=1,
                )
            inputs.append(ready)
    else:
        inputs.append(
            access(name + ".input_read", [room], 2 * (512 + 128), core=0, cores=1)
        )
    compressed_start = role == "source" and ratio == 2
    offset = (
        hardware["source_rope_constants"]["offset"] + step * 256
        if compressed_start
        else hardware["rope_constants"]["offset"] + (step * 2 + 1) * 256
    )
    frequency = access(
        name + ".frequency_read",
        [room],
        256,
        constant_offset=offset,
        frequency_position=position + 1 - ratio if role == "source" else position,
        core=0,
        cores=1,
    )
    stored = access(
        name + ".input_store",
        [*inputs, frequency],
        2 * (4096 if role == "query" else 640) + 256,
        **lanes,
    )
    read = access(
        name + ".sram_read",
        [stored],
        beat_bytes(rd),
        sram_beats=rd,
        segments=1,
        sram_traffic_class="index_pack",
        core=0,
        cores=1,
    )
    if role == "source":
        ops[read].update(tensor=gamma["tensor_id"], gamma_offset=gamma["owner_offset"])
    core = add(
        "index_pack",
        name,
        [read],
        native_opcode=role,
        shape=shape(role),
        dtype="bf16",
        output_dtype="fp4+e8m0" if role == "query" else "fp4+e4m3+e8m0",
        layout="contiguous",
        local_witness=witness(role),
        core=0,
        cores=1,
    )
    written = access(
        name + ".sram_write",
        [core],
        beat_bytes(wr),
        sram_beats=wr,
        segments=1,
        sram_traffic_class="index_pack",
        packed_outputs=output_layout(role),
        core=0,
        cores=1,
    )
    return written, lanes


def source_publication(written, lanes, owner, request, layer, add, access):
    name = NAMES["source"]
    ready = access(name + ".publish_read", [written], 356, **lanes)
    port = (request + layer) % 8
    if port // 2:
        ready = add(
            "noc",
            name + ".port_delivery",
            [ready],
            bytes=356,
            src=owner * 160,
            dst=owner * 160 + port // 2 * 40,
            core=0,
            cores=1,
        )
    return ready
