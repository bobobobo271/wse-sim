"""Packed SWA state and complete native local kernel service contracts."""

MODEL = "ssm-swa-packed-128x512-v1"
WIDTH, ROWS, ROW_BYTES = 512, 128, 528
STATE_BYTES = ROWS * ROW_BYTES
GAMMA_BYTES = 1024
GAMMA_LAYOUT = "replicated per card, window BF16 normalization on core zero"
NAMES = {
    "pack": "attention.kv_norm_rope_quant",
    "unpack": "attention.swa_unpack",
    "append": "swa.append",
}
PROFILES = {
    "pack": (((64, 419, 0), (128, 104, 0)), ((128, 0, 612),), 11343, 63488),
    "append127": (((64, 29, 0), (128, 5, 0)), ((128, 0, 5),), 190, 68352),
    "unpack": (((64, 2281, 0), (128, 8784, 0)), ((128, 0, 20608),), 126756, 1468416),
}
# The body is two fixed-width copies. Distinct slots retain distinct IR witnesses
# and must have their own native evidence in the full-configuration inventory.
PROFILES.update({f"append{slot}": PROFILES["append127"] for slot in range(128)})


def location(request, layer):
    number = request // 8 * 40 + layer
    return number % 136, number // 136 * STATE_BYTES


def witness(role):
    return "window_" + role


def shape(role):
    return [128, 512] if role == "unpack" else [1, 512]


def phase(role, parent, core, add, access, extra=None):
    from .router_core import beat_bytes

    name = NAMES["append" if role.startswith("append") else role]
    reads, writes, _, _ = PROFILES[role]
    lanes = {"core": core, "cores": 1}
    read = access(
        name + ".sram_read",
        [parent],
        beat_bytes(reads),
        segments=1,
        sram_beats=reads,
        sram_traffic_class="window",
        **lanes,
    )
    stage = add(
        "window",
        name,
        [read],
        shape=shape(role),
        dtype="bf16" if role == "pack" else "fp8",
        output_dtype="bf16" if role == "unpack" else "fp8+e8m0",
        layout="contiguous",
        native_opcode=role,
        local_witness=witness(role),
        **lanes,
        **(extra or {}),
    )
    write = access(
        name + ".sram_write",
        [stage],
        beat_bytes(writes),
        segments=1,
        sram_beats=writes,
        sram_traffic_class="window",
        **lanes,
    )
    return write, read


def pipeline(
    projection,
    gamma,
    request,
    layer,
    position,
    step,
    constant_offset,
    previous_read,
    add,
    access,
    ops,
):
    """Core-zero pack, distributed persistent ring, core-zero full-window decode."""
    owner = request % 8
    core, offset = location(request, layer)
    slot = position % ROWS

    def router(c):
        return owner * 160 + c // 34 * 40 + c % 34

    def reserve(role, parents, c, resident=0):
        name = NAMES["append" if role.startswith("append") else role]
        size = PROFILES[role][3] - resident
        lanes = {"core": c, "cores": 1, "buffer_id": f"window/{name}/{projection}"}
        room = add(
            "reserve",
            name + ".reserve",
            parents,
            bytes=size,
            reservation_bytes_per_core=size,
            **lanes,
        )
        return room, lanes

    name = NAMES["pack"]
    room, pack_lanes = reserve("pack", [projection], 0, GAMMA_BYTES)
    inputs = []
    parts = (
        [(0, 0, WIDTH)]
        if ops[projection].get("output_on_owner")
        else [(c, WIDTH * c // 136, WIDTH * (c + 1) // 136) for c in range(136)]
    )
    for source, lo, hi in parts:
        size = 2 * (hi - lo)
        read = access(
            name + ".projection_read",
            [room],
            size,
            core=source,
            cores=1,
            column_begin=lo,
            column_end=hi,
        )
        if source:
            read = add(
                "noc",
                name + ".projection_delivery",
                [read],
                bytes=size,
                src=router(source),
                dst=router(0),
                core=source,
                cores=1,
            )
        inputs.append(read)
    frequency = access(
        name + ".frequency_read",
        [room],
        256,
        constant_offset=constant_offset + (step * 2 + int(layer >= 2)) * 256,
        **pack_lanes,
    )
    store = access(
        name + ".input_store", [*inputs, frequency], 2 * WIDTH + 256, **pack_lanes
    )
    written, reader = phase("pack", store, 0, add, access)
    ops[reader].update(tensor=gamma["tensor_id"], gamma_offset=gamma["owner_offset"])
    ops[written]["packed_outputs"] = [
        {"dtype": "FP8E4M3FN", "bytes": 512},
        {"dtype": "E8M0", "bytes": 16},
    ]
    packed = access(name + ".publish_read", [written], ROW_BYTES, **pack_lanes)
    parents = [packed]
    if core:
        parents = [
            add(
                "noc",
                name + ".ring_delivery",
                parents,
                bytes=ROW_BYTES,
                src=router(0),
                dst=router(core),
                cores=1,
            )
        ]
    if previous_read is not None:
        parents.append(previous_read)
    opcode = f"append{slot}"
    room, append_lanes = reserve(opcode, parents, core, STATE_BYTES)
    store = access("swa.append.input_store", [room], ROW_BYTES, **append_lanes)
    add("release", name + ".ready", [store], **pack_lanes)
    written, _ = phase(
        opcode,
        store,
        core,
        add,
        access,
        {
            "ring_position": slot,
            "version": position + 1,
            "valid_length": ROWS,
            "state_offset_bytes": offset,
            "state_scale_offset_bytes": offset + ROWS * WIDTH,
        },
    )
    committed = add("release", "swa.append.ready", [written], **append_lanes)
    source = access(
        "swa.read",
        [committed],
        STATE_BYTES,
        core=core,
        cores=1,
        state_offset_bytes=offset,
        version=position + 1,
        valid_length=ROWS,
    )
    arrival = source
    if core:
        arrival = add(
            "noc",
            "swa.packed_delivery",
            [source],
            bytes=STATE_BYTES,
            src=router(core),
            dst=router(0),
            core=core,
            cores=1,
        )
    room, decode_lanes = reserve("unpack", [arrival], 0)
    store = access(
        "attention.swa_unpack.input_store", [room], STATE_BYTES, **decode_lanes
    )
    written, _ = phase("unpack", store, 0, add, access)
    return written, decode_lanes, source
