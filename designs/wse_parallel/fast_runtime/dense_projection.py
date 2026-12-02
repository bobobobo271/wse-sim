"""Checkpoint dense projections on physical output shards with finite storage."""

MODEL = "ssm-dense-k32-scaled-shards-v1"
LAYOUT = "replicated per card, contiguous output shards with explicit core rotation"
WEIGHT_LAYOUT = "K-major packed codes; per-output replicated checkpoint block scales"
ROLES = {
    "attention.q_a": ("attn.wq_a", 5120, 1280, "fp8", 1),
    "attention.q_b": ("attn.wq_b", 1280, 32768, "fp8", 1),
    "attention.window_kv": ("attn.wkv", 5120, 512, "fp8", 1),
    "attention.o_a": ("attn.wo_a", 4096, 1024, "bf16", 8),
    "attention.o_b": ("attn.wo_b", 8192, 5120, "fp8", 1),
    "index.q_projection": ("attn.indexer.wq_b", 1280, 4096, "fp8", 1),
}


def tensor_id(name, layer, part="weight"):
    return f"layers.{layer}.{ROLES[name][0]}.{part}"


def shards(n, groups=1, first_core=0):
    width = 136 // groups
    for group in range(groups):
        for logical in range(width):
            lo, hi = n * logical // width, n * (logical + 1) // width
            core = (group * width + logical + first_core) % 136
            yield core, group, lo, hi


def configuration(precision, k, n):
    return f"{precision}-k{k}-n{n}"


def witness(precision, k, n):
    return "dense_" + configuration(precision, k, n).replace("-", "_")


def placement(name, tensor, size, row, dense, layouts, expansions, cursors, hbm):
    role = next(
        key
        for key, geometry in ROLES.items()
        if name.endswith(geometry[0] + ".weight")
        or name.endswith(geometry[0] + ".scale")
    )
    _, k, n, precision, groups = ROLES[role]
    prefix, part = name.rsplit(".", 1)
    is_scale = part == "scale"
    if tensor["shape"] != (
        [groups * n // 32, k // 32] if is_scale else [groups * n, k]
    ):
        raise ValueError("dense checkpoint projection geometry differs")
    if prefix not in layouts:

        def score(first):
            used = dense.copy()
            rowbytes = 2 * k if precision == "bf16" else k
            for core, _, lo, hi in shards(n, groups, first):
                used[core] += (hi - lo) * rowbytes
            return max(used), sum(x * x for x in used), first

        layouts[prefix] = 0 if groups == 8 else min(range(136), key=score)
    first = layouts[prefix]
    rowbytes = (
        (0 if precision == "bf16" else k // 32)
        if is_scale
        else k * (2 if precision == "bf16" else 1)
    )
    planned = groups * n * rowbytes
    expansions[
        (
            "dense_scale_replicas_extra"
            if is_scale and precision == "fp8"
            else "dense_woa_bf16_extra"
        )
    ] += (planned - size)
    row.update(
        tier="SRAM",
        mapping=LAYOUT,
        allocated=True,
        planned_bytes=planned,
        first_core=first,
        local_weight_layout=WEIGHT_LAYOUT,
        planned_storage_dtype=(
            "BF16" if precision == "bf16" and not is_scale else tensor["dtype"]
        ),
        row_bytes=rowbytes,
        core_offsets=[0] * 136,
        core_row_counts=[0] * 136,
        initialization="transpose assigned output rows to K-major; duplicate each checkpoint scale only across its own output rows",
    )
    if is_scale and precision == "fp8":
        row.update(
            tier="HBM",
            card_offsets=[],
            initialization="replicated per card; expand checkpoint scale rows into K-block-major per-core backing with zero-padded 64-byte aligned shard slots",
        )
        offset = 0
        for core, _, lo, hi in sorted(shards(n, groups, first)):
            row["core_offsets"][core] = offset
            row["core_row_counts"][core] = hi - lo
            offset += ((hi - lo) * rowbytes + 63) // 64 * 64
        row["valid_bytes"] = planned
        row["planned_bytes"] = offset
        expansions["dense_scale_replicas_extra"] += offset - planned
        planned = offset
        for card in range(8):
            offset = (cursors[card] + 63) // 64 * 64
            row["card_offsets"].append(offset)
            cursors[card] = offset + planned
            hbm[card] = cursors[card]
        return
    for core, _, lo, hi in shards(n, groups, first):
        offset = (dense[core] + 63) // 64 * 64
        row["core_offsets"][core] = offset
        row["core_row_counts"][core] = hi - lo
        dense[core] = offset + (hi - lo) * rowbytes


def pipeline(
    name,
    parents,
    owner,
    layer,
    resident,
    pack_activation,
    add,
    access,
    ops,
    ir_key,
    profiles,
):
    from .router_core import beat_bytes

    _, k, n, precision, groups = ROLES[name]
    weight = resident[tensor_id(name, layer)]
    root = owner * 160
    active = parents
    activation_buffer = None
    if precision == "fp8":
        ready, activation_buffer = pack_activation(name, parents, k)
        active = [ready]
    output_buffer = f"dense-output/{name}/{len(ops)}"
    output_room = add(
        "reserve",
        name + ".output_reserve",
        active,
        bytes=2 * n * groups,
        reservation_bytes_per_core=2 * n * groups,
        core=0,
        cores=1,
        buffer_id=output_buffer,
    )
    returned, shard_map = [], []
    for core, group, lo, hi in shards(n, groups, weight["first_core"]):
        columns = hi - lo
        key = configuration(precision, k, columns)
        reads, writes, _, capacity = profiles[key]
        lanes = {"core": core, "cores": 1, "buffer_id": f"dense/{name}/{len(ops)}"}
        # Every native output is a padded 256-element BF16 local tensor.
        result = add(
            "reserve",
            name + ".shard_output_reserve",
            [output_room],
            bytes=512,
            reservation_bytes_per_core=512,
            **lanes,
        )
        scratch = {**lanes, "buffer_id": lanes["buffer_id"] + "/scratch"}
        room = add(
            "reserve",
            name + ".reserve",
            [result],
            bytes=capacity - k * columns * (2 if precision == "bf16" else 1) - 512,
            reservation_bytes_per_core=capacity
            - k * columns * (2 if precision == "bf16" else 1)
            - 512,
            **scratch,
        )
        inputs = []
        if precision == "fp8":
            scale = resident[tensor_id(name, layer, "scale")]
            amount = k // 32 * columns
            arrival = access(
                name + ".scale_fetch",
                [room],
                amount,
                "hbm",
                tensor=scale["tensor_id"],
                offset=scale["card_offsets"][owner] + scale["core_offsets"][core],
                port=core // 34 * 2 + core % 2,
                core=core,
                cores=1,
            )
            destination = root + core // 34 * 40 + core % 34
            if ops[arrival]["dst"] != destination:
                arrival = add(
                    "noc",
                    name + ".scale_delivery",
                    [arrival],
                    bytes=amount,
                    src=ops[arrival]["dst"],
                    dst=destination,
                    core=core,
                    cores=1,
                )
            inputs.append(arrival)
        size = 2 * k if precision == "bf16" else k + k // 32
        activation_read = access(
            name + ".activation_read", [room], size, core=core, cores=1
        )
        store = access(
            name + ".input_store",
            [activation_read, *inputs],
            size + (k // 32 * columns if precision == "fp8" else 0),
            **scratch,
        )
        reader = access(
            name + ".sram_read",
            [store],
            beat_bytes(reads),
            sram_beats=reads,
            segments=1,
            sram_traffic_class="dense_projection",
            core=core,
            cores=1,
            resident_reads={
                "tensor": weight["tensor_id"],
                "offset": weight["core_offsets"][core],
                "bytes": k * columns * (2 if precision == "bf16" else 1),
            },
        )
        product = add(
            "dense_projection",
            name + ".shard",
            [reader],
            shape=[1, k, columns],
            dtype=precision,
            output_dtype="bf16",
            layout="K-major",
            native_opcode=key,
            local_witness=witness(precision, k, columns),
            core=core,
            cores=1,
        )
        written = access(
            name + ".sram_write",
            [product],
            beat_bytes(writes),
            sram_beats=writes,
            segments=1,
            sram_traffic_class="dense_projection",
            core=core,
            cores=1,
        )
        add("release", name + ".scratch_release", [written], **scratch)
        read = access(
            name + ".result_read",
            [written],
            2 * columns,
            column_begin=group * n + lo,
            column_end=group * n + hi,
            **lanes,
        )
        arrival = read
        if core:
            arrival = add(
                "noc",
                name + ".result_delivery",
                [read],
                bytes=2 * columns,
                src=root + core // 34 * 40 + core % 34,
                dst=root,
                core=core,
                cores=1,
            )
        stored = access(
            name + ".result_store",
            [arrival],
            2 * columns,
            column_begin=group * n + lo,
            column_end=group * n + hi,
            core=0,
            cores=1,
            buffer_id=output_buffer,
        )
        add("release", name + ".shard_output_release", [stored], **lanes)
        returned.append(stored)
        shard_map.append(
            {"core": core, "group": group, "begin": lo, "end": hi, "producer": product}
        )
    joined = add(
        "barrier",
        name,
        returned,
        shape=[1, k, n],
        groups=groups,
        ir_key=ir_key,
        dense_projection=True,
        output_on_owner=True,
        output_dtype="bf16",
        output_buffer_id=output_buffer,
        shards=shard_map,
        core=0,
        cores=1,
    )
    if activation_buffer:
        add(
            "release",
            name + ".activation_quant.output_release",
            [joined],
            buffer_id=activation_buffer,
        )
    return joined, output_buffer


# Full native 10 ns calibration windows; separate held-out inputs and latency sweeps.
PROFILES = {
    "bf16-k4096-n60": (
        ((64, 646, 0), (128, 19342, 0)),
        ((128, 0, 33000),),
        142542,
        1599232,
    ),
    "bf16-k4096-n61": (
        ((64, 648, 0), (128, 19530, 0)),
        ((128, 0, 33256),),
        143201,
        1623808,
    ),
    "fp8-k1280-n240": (
        ((64, 10601, 0), (128, 33733, 0)),
        ((128, 0, 82036),),
        448004,
        5797888,
    ),
    "fp8-k1280-n241": (
        ((64, 10655, 0), (128, 34219, 0)),
        ((128, 0, 83193),),
        451761,
        5865216,
    ),
    "fp8-k1280-n30": (
        ((64, 2771, 0), (128, 2610, 0)),
        ((128, 0, 11317),),
        85058,
        847872,
    ),
    "fp8-k1280-n31": (
        ((64, 2800, 0), (128, 2755, 0)),
        ((128, 0, 11409),),
        85422,
        864000,
    ),
    "fp8-k5120-n10": (
        ((64, 7053, 0), (128, 6465, 0)),
        ((128, 0, 22539),),
        222738,
        1753856,
    ),
    "fp8-k5120-n3": (
        ((64, 6032, 0), (128, 2968, 0)),
        ((128, 0, 11484),),
        165099,
        1008640,
    ),
    "fp8-k5120-n4": (
        ((64, 5607, 0), (128, 2095, 0)),
        ((128, 0, 10368),),
        136367,
        921856,
    ),
    "fp8-k5120-n9": (
        ((64, 6908, 0), (128, 6039, 0)),
        ((128, 0, 22033),),
        215809,
        1717760,
    ),
    "fp8-k8192-n37": (
        ((64, 16958, 0), (128, 42151, 0)),
        ((128, 0, 104752),),
        654902,
        7206144,
    ),
    "fp8-k8192-n38": (
        ((64, 17184, 0), (128, 42965, 0)),
        ((128, 0, 105546),),
        661545,
        7275008,
    ),
}
