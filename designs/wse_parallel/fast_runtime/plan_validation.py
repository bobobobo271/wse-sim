"""Verify exported semantic boundaries independently of the event scheduler."""

from collections import Counter, defaultdict
import hashlib
import json
import sys
from pathlib import Path

from . import (
    activation_pack,
    index_projection,
    kv_unpack,
    index_pack,
    index_pack_validation,
    dense_projection,
    dense_projection_validation,
    query_norm,
    rope,
    window,
    window_validation,
)
from .tp import (
    ROUTER_BIAS_MAPPING,
    ROUTER_CORES,
    ROUTER_MAPPING,
    ROUTER_MODEL,
    cyclic_runs,
    resident_layout,
    router_first_core,
    router_staging,
)
from .packed import (
    LOCAL_PACKED_ARENA,
    LOCAL_PACKED_MODEL,
    LOCAL_PACKED_SHAPES,
    LOCAL_PHASES,
    local_packed_service,
    K_TILE,
    SRAM_MODEL,
    column_runs,
    engram_staging,
    fp4_sram_beats,
    packed_bytes,
    staging_per_core,
    N_TILE,
)
from .attention import (
    BLOCK,
    MODEL as ATTENTION_MODEL,
    SRAM_MODEL as ATTENTION_SRAM_MODEL,
    STREAMED_MODEL as STREAMED_ATTENTION_MODEL,
    STREAMED_WIDTHS as STREAMED_ATTENTION_WIDTHS,
    streamed_service as attention_streamed_service,
    local_service as attention_local_service,
    phases as attention_phases,
    profile_supported as attention_profile_supported,
    profile_workspace,
    tail_cube_cycles,
)
from .bf16_cast import CAST_MODEL, SINGLE_WRITE, SSM_REFERENCE, cast_beats
from .router_core import (
    ROUTER_CORE_MODEL,
    SSM_LOCAL,
    beat_bytes,
    local_cast_beats,
    local_panel_beats,
    owner_local_beats,
)
from .router_panel import PANEL_MODEL, panel_beats
from .router_rank import OWNER_SCRATCH_BYTES, ROUTER_OWNER_MODEL, owner_beats
from .wse_parameters import SRAM_FIRST_TICKS
from .local_operators import (
    CONTINUOUS_MODEL,
    CONTINUOUS_PREFETCH_BEATS,
    MODEL as LOCAL_CORE_MODEL,
    PROFILES as LOCAL_CORE_PROFILES,
    SRAM_DATA_BYTES as LOCAL_CORE_DATA_BYTES,
    bucket_primes,
    hash_multipliers,
    hash_rows,
)
from .swiglu import LANES as SWIGLU_LANES, SWIGLU_MODEL
from . import compressor_native, compressor_validation, index_native, index_validation
from . import (
    engram_gate,
    engram_panel,
    engram_unpack,
    lm_head,
    mhc_streams,
    moe_combine,
    token_selection as greedy,
)


def check_online_attention(
    rows,
    ops,
    selected,
    position,
    params,
    workspace,
    profile,
    stream_model=None,
    rope_model=None,
    window_model=None,
    kv_unpack_model=None,
):
    width = min(position + 1, 128) + len(selected)
    heads, dim = params["n_heads"], params["head_dim"]
    parts = sorted(
        (op for group in rows.values() for op in group if "attention_phase" in op),
        key=lambda op: op["id"],
    )
    expected = list(attention_phases(1, dim, width))
    profiled = profile and attention_profile_supported(dim, width)
    streamed = (
        stream_model == STREAMED_ATTENTION_MODEL
        and profiled
        and width in STREAMED_ATTENTION_WIDTHS
    )
    witness_prefix = "streamed_attention" if streamed else "sparse_attention"
    if len(parts) != len(expected):
        raise ValueError("missing online attention phase")
    # Decoded resident KV at the owner, one input block and its FP32
    # expansion, query and running accumulators, scores and probabilities.
    scratch = 2 * width * dim + 6 * min(width, BLOCK) * dim + 32 * dim + 16 * BLOCK
    if profiled:
        scratch = max(scratch, profile_workspace(width))
    if scratch > workspace:
        raise ValueError("online attention scratch exceeds the per-core workspace")
    commits = {
        item["deps"][0]: item
        for name, items in rows.items()
        if name.startswith("attention.online.") and name.endswith(".sram_write")
        for item in items
    }
    service_count = 0
    prior = None
    for op, (phase, offset, shape) in zip(parts, expected, strict=True):
        if (
            op["attention_phase"] != phase
            or op["attention_offset"] != offset
            or op["attention_length"] != width
            or op["attention_witness"] != f"{witness_prefix}_{width}"
            or tuple(op["shape"]) != shape
            or op["core"] != 0
            or op["cores"] != heads
            or not op["attention_per_core"]
        ):
            raise ValueError("invalid online attention shape, tiling or placement")
        deps = op["deps"]
        commit = op
        if profiled:
            (control,) = (ops[i] for i in deps)
            reads, writes, cycles = (
                attention_streamed_service(phase, offset, width)
                if streamed
                else attention_local_service(phase, offset, shape)
            )
            commit = commits[op["id"]]
            ports = [(commit, ".sram_write", writes)]
            deps = control["deps"]
            if reads:
                (reader,) = (ops[i] for i in deps)
                ports.append((reader, ".sram_read", reads))
                deps = reader["deps"]
            for node, suffix, beats in ports:
                if (
                    node["kind"] != "sram"
                    or node["name"] != op["name"] + suffix
                    or node["sram_traffic_class"] != "attention"
                    or node["segments"] != heads
                    or node["sram_beats"] != [list(beat) for beat in beats]
                    or node["bytes"]
                    != heads * sum(size * (r + w) for size, r, w in beats)
                    or (node["card"], node["core"], node["cores"])
                    != (op["card"], 0, heads)
                ):
                    raise ValueError(
                        "attention SRAM transfer differs from the service profile"
                    )
            service_count += len(ports) + 1
            if (
                control["kind"] != "attention_control"
                or control["name"] != op["name"] + ".control"
                or control["shape"] != list(shape)
                or control["native_opcode"]
                != (f"{phase}:{cycles}" if streamed else phase)
                or bool(control.get("attention_streamed_control")) != streamed
                or control["dtype"] != "fp32"
                or not control["per_core_work"]
                or (control["card"], control["core"], control["cores"])
                != (op["card"], 0, heads)
                or commit["deps"] != [op["id"]]
            ):
                raise ValueError(
                    "profiled attention phase lost an SRAM dependency or lane"
                )
            if phase in ("scores", "values") and op.get("native_opcode") != (
                f"attention_tail_{phase}" if tail_cube_cycles(phase, shape) else None
            ):
                raise ValueError("attention tail contraction uses the wrong lowering")
        if phase == "q_cast":
            parents = {ops[i]["name"] for i in deps}
            expected_inputs = {
                "attention.rope.sram_write" if rope_model else "attention.rope",
                (
                    "attention.swa_unpack.sram_write"
                    if window_model
                    else "attention.swa_unpack"
                ),
            }
            if selected:
                expected_inputs.add(
                    "kv.unpack.sram_write"
                    if kv_unpack_model and len(selected) in kv_unpack.PROFILES
                    else "kv.unpack"
                )
            if parents != expected_inputs:
                raise ValueError("attention input is missing a ready Q or KV source")
        elif phase == "kv_cast":
            (dep,) = deps
            source = ops[dep]
            size = shape[-1] * dim * 2
            if heads > 1:
                recv = source
                (flow,) = (ops[i] for i in recv["deps"])
                (source,) = (ops[i] for i in flow["deps"])
                base = op["card"] * 160
                remote = [base + i // 34 * 40 + i % 34 for i in range(1, heads)]
                if (
                    recv["name"] != "attention.kv_tile_receive"
                    or recv["core"] != 1
                    or recv["cores"] != heads - 1
                    or recv["segments"] != heads - 1
                    or recv["bytes"] != (heads - 1) * size
                    or flow["name"] != "attention.kv_tile_multicast"
                    or flow["src"] != base
                    # Existing bundles may include a zero-hop local consumer.
                    or flow["destinations"] not in (remote, [base, *remote])
                    or flow["bytes"] != size
                ):
                    raise ValueError("KV transfer placement or bytes differ")
            if (
                source["name"] != "attention.kv_tile_source"
                or source["bytes"] != size
                or source["deps"] != [prior]
            ):
                raise ValueError("KV block is not streamed after its predecessor")
        elif deps != [prior]:
            raise ValueError("online attention state updates out of order")
        prior = commit["id"]
    consumer = "attention.rope.ready" if rope_model else "attention.inverse_rope_quant"
    if rows[consumer][0]["deps"] != [prior]:
        raise ValueError("attention consumer bypassed the final running state")
    recorded_services = sum(
        len(items)
        for name, items in rows.items()
        if name.startswith("attention.online.")
        and name.endswith((".sram_read", ".sram_write", ".control"))
    )
    if recorded_services != service_count:
        raise ValueError("unexpected attention local service operations")
    return len(parts), scratch, len(parts) if profiled else 0


def check_resident_router(
    rows,
    placement,
    weight_limits,
    hidden,
    experts,
    layer,
    cast_model,
    panel_model,
    owner_model,
    reference_sram,
    local=False,
    sram_first_ticks=SRAM_FIRST_TICKS,
):
    width = ROUTER_CORES
    cols = experts // width
    first = router_first_core(layer)
    peers = list(range(max(1, first), first + width))

    def one(name):
        (node,) = rows["router." + name]
        return node

    reserve = one("stage_acquire")
    card = reserve["card"]
    base = card * 160
    for part, node_name, mapping, dtype, per_core, count in (
        ("weight", "weight_bf16", ROUTER_MAPPING, "BF16", 2 * hidden * cols, width),
        ("bias", "bias_fp32", ROUTER_BIAS_MAPPING, "F32", 4 * experts, 1),
    ):
        node = None if local and part == "bias" else one(node_name)
        tensor = f"layers.{layer}.ffn.gate.{part}"
        layout = placement[tensor]
        leader = first if part == "weight" else 0
        producer = (
            one("activation_fp32_write")
            if part == "weight" and (reference_sram or local)
            else reserve
        )
        if (
            layout["mapping"] != mapping
            or layout["tier"] != "SRAM"
            or layout["storage_dtype"] != dtype
            or layout["planned_bytes"] != per_core * count
            or layout["first_core"] != leader
            or layout["core_row_counts"]
            != [0] * leader + [experts // count] * count + [0] * (136 - count - leader)
            or node is not None
            and (
                node["core"] != leader
                or node["cores"] != count
                or node["card"] != card
                or node["deps"] != [producer["id"]]
                or node["tensor"] != tensor
                or node["bytes"]
                != (
                    width * beat_bytes(local_cast_beats("weight")[0])
                    if local and part == "weight"
                    else per_core * count
                )
            )
            or any(
                layout["core_offsets"][core] + per_core > weight_limits[card, core]
                for core in range(leader, leader + count)
            )
        ):
            raise ValueError("router operand disagrees with resident BF16/FP32 layout")
    if (
        reserve["deps"]
        != [(rows.get("ffn.hc_pre_rms.ready") or rows["ffn.hc_pre_rms"])[0]["id"]]
        or reserve["bytes"]
        != width * router_staging(hidden, experts, bool(panel_model))
        or reserve["reservation_bytes_per_core"]
        != router_staging(hidden, experts, bool(panel_model))
        or reserve["core"] != first
        or reserve["cores"] != width
    ):
        raise ValueError("router lacks its bounded FP32 workspace")
    send, recv = one("input_multicast"), one("input_receive")
    if (
        send["src"] != base
        or send["destinations"] != [base + c // 34 * 40 + c % 34 for c in peers]
        or send["bytes"] != 2 * hidden
        or send["deps"] != [one("input_source")["id"]]
        or recv["bytes"] != 2 * hidden * len(peers)
        or recv["core"] != peers[0]
        or recv["cores"] != len(peers)
        or recv["deps"] != [send["id"]]
        or one("input_read")["deps"] != [one("input_source")["id"], recv["id"]]
    ):
        raise ValueError("resident router activation fan-out differs")
    converted, panel, write = one("expand_fp32"), one("panel"), one("panel_write")
    decoded_bytes = 4 * hidden * (cols + 1) * width
    weight_write = one("fp32_write")
    cast_inputs = {one("weight_bf16")["id"]}
    ready = [weight_write["id"]]
    write_bytes = decoded_bytes
    if cast_model:
        control, activate, activated = (
            one("activation_transport"),
            one("activation_fp32"),
            one("activation_fp32_write"),
        )
        reads, writes = cast_beats(hidden)
        weight_reads, weight_writes = cast_beats(
            hidden * cols, spill_dirty_weight=reference_sram
        )
        if local:
            reads, writes = local_cast_beats("activation")
            weight_reads, weight_writes = local_cast_beats("weight")
        weight_control = one("weight_transport")
        if local and (
            control.get("native_opcode"),
            weight_control.get("native_opcode"),
        ) != ("activation", "weight"):
            raise ValueError("local router lost a cast calibration")
        for node, geometry, traffic in (
            (one("input_read"), reads, "router_activation"),
            (activated, writes, "router_activation"),
            (one("weight_bf16"), weight_reads, "router_weight"),
            (weight_write, weight_writes, "router_weight"),
        ):
            if (
                node.get("sram_beats") != [list(beat) for beat in geometry]
                or node.get("sram_traffic_class") != traffic
                or node["bytes"]
                != width * sum(size * (r + w) for size, r, w in geometry)
                or (node["core"], node["cores"], node["card"]) != (first, width, card)
            ):
                raise ValueError("BF16 widening changed its local SRAM demand")
        for node, kind, elements, parent in (
            (control, "bf16_widen_transport", hidden, one("input_read")["id"]),
            (activate, "bf16_widen", hidden, control["id"]),
            (
                weight_control,
                "bf16_widen_transport",
                hidden * cols,
                one("weight_bf16")["id"],
            ),
            (converted, "bf16_widen", hidden * cols, weight_control["id"]),
        ):
            if (
                node["deps"] != [parent]
                or node["kind"] != kind
                or node["shape"] != [elements]
                or node["dtype"] != "fp32"
                or node["ir_key"] != "resident_router_panel"
                or not node["per_core_work"]
                or (node["core"], node["cores"], node["card"]) != (first, width, card)
            ):
                raise ValueError("conversion lost its PyPTO layout or producer")
        if activated["deps"] != [activate["id"]]:
            raise ValueError("activation SRAM write precedes conversion")
        ready.insert(0, activated["id"])
        write_bytes = width * sum(size * writes for size, _, writes in weight_writes)
        cast_inputs = {weight_control["id"]}
    else:
        cast_inputs.add(one("input_read")["id"])
    last_panel = panel
    panel_producer = one("fp32_read")
    panel_read_bytes = decoded_bytes
    if local:
        control = one("panel_control")
        if (
            control["kind"] != "router_panel_control"
            or control["deps"] != [panel_producer["id"]]
            or any(
                control[k] != panel[k]
                for k in (
                    "shape",
                    "dtype",
                    "per_core_work",
                    "ir_key",
                    "card",
                    "core",
                    "cores",
                )
            )
        ):
            raise ValueError("local router lost panel control cycles")
        panel_producer = control
    if panel_model:
        inputs, scratch, result = panel_beats(
            hidden, cols, drain_dirty_weight=reference_sram
        )
        if local:
            inputs, scratch, result = local_panel_beats()
            panel_read_bytes = width * beat_bytes(inputs)
        stores = [(one("fp32_read"), inputs), (write, result)]
        if scratch:
            stage, reduce = one("panel_scratch"), one("panel_reduce")
            if (
                stage["deps"] != [panel["id"]]
                or reduce["deps"] != [stage["id"]]
                or reduce["kind"] != "router_panel_reduce"
                or any(
                    reduce[k] != panel[k]
                    for k in (
                        "shape",
                        "dtype",
                        "per_core_work",
                        "ir_key",
                        "card",
                        "core",
                        "cores",
                    )
                )
            ):
                raise ValueError("router K reduction lost its panel data or placement")
            stores.append((stage, scratch))
            last_panel = reduce
        for node, beats in stores:
            if (
                node["kind"] != "sram"
                or node.get("sram_beats") != [list(beat) for beat in beats]
                or node.get("sram_traffic_class") != "router_panel"
                or node["bytes"] != width * sum(size * (r + w) for size, r, w in beats)
                or (node["core"], node["cores"], node["card"]) != (first, width, card)
            ):
                raise ValueError("router panel SRAM footprint differs from lowering")
    if (
        set(converted["deps"]) != cast_inputs
        or converted["conversion"] != "bf16-to-fp32"
        or weight_write["deps"] != [converted["id"]]
        or weight_write["bytes"] != write_bytes
        or one("fp32_read")["deps"] != ready
        or one("fp32_read")["bytes"] != panel_read_bytes
        or panel["deps"] != [panel_producer["id"]]
        or panel["shape"] != [1, hidden, cols]
        or panel["core"] != first
        or panel["cores"] != width
        or panel["dtype"] != "fp32"
        or panel["ir_key"] != "resident_router_panel"
        or not panel["per_core_work"]
        or panel["kind"] != ("router_panel_cube" if panel_model else "gemm")
        or write["deps"] != [last_panel["id"]]
    ):
        raise ValueError("router panel missing explicit precision or data dependency")
    gather, receipts = one("logits"), [write["id"]] if first == 0 else []
    owner_storage = one("owner_acquire") if owner_model else None
    for core, read, flow, receive in zip(
        peers,
        rows["router.panel_read"],
        rows["router.logits_return"],
        rows["router.logits_receive"],
        strict=True,
    ):
        if (
            read["core"] != core
            or read["deps"] != [write["id"]]
            or flow["src"] != base + core // 34 * 40 + core % 34
            or flow["dst"] != base
            or flow["output_row_offset"] != cols * (core - first)
            or flow["deps"] != [read["id"]]
            or flow["bytes"] != 4 * cols
            or receive["deps"]
            != [flow["id"], *([owner_storage["id"]] if owner_storage else [])]
            or (
                owner_storage and receive.get("buffer_id") != owner_storage["buffer_id"]
            )
            or receive["bytes"] != 4 * cols
            or receive["core"] != 0
            or receive["cores"] != 1
        ):
            raise ValueError("logit panel returns to the wrong router or offset")
        receipts.append(receive["id"])
    score, top, release = (
        one("sqrt_softplus_bias"),
        one("top6_normalize"),
        one("stage_release"),
    )
    score_deps = {gather["id"]}
    if not local:
        score_deps.add(one("bias_fp32")["id"])
    last = top
    if owner_model:
        owner_release = one("owner_release")
        if (
            owner_storage["kind"] != "reserve"
            or owner_storage["deps"] != [reserve["id"]]
            or owner_storage["bytes"] != OWNER_SCRATCH_BYTES
            or owner_storage["reservation_bytes_per_core"] != OWNER_SCRATCH_BYTES
            or (owner_storage["card"], owner_storage["core"], owner_storage["cores"])
            != (card, 0, 1)
            or owner_release["kind"] != "release"
            or owner_release["deps"] != [top["id"]]
            or owner_release["buffer_id"] != owner_storage["buffer_id"]
            or (owner_release["card"], owner_release["core"], owner_release["cores"])
            != (card, 0, 1)
        ):
            raise ValueError(
                "owner SRAM workspace does not cover the full router window"
            )
        last = owner_release
        for node, phase, parents in (
            (gather, "join", set(receipts)),
            (score, "score", score_deps),
            (top, "rank", {score["id"]}),
        ):
            service = one(node["name"].removeprefix("router.") + "_sram")
            beats = (
                owner_local_beats(phase, sram_first_ticks)
                if local
                else owner_beats(phase, probe_gates=reference_sram)
            )
            if (
                node["deps"] != [service["id"]]
                or node["kind"] != "router_owner"
                or node["native_opcode"] != (f"local:{phase}" if local else phase)
                or node["dtype"] != "fp32"
                or node["shape"] != [384]
                or node["ir_key"] != ("resident_router_owner" if local else "router")
                or set(service["deps"]) != parents
                or service["kind"] != "sram"
                or service["sram_beats"] != [list(v) for v in beats]
                or service["sram_traffic_class"] != "router_owner"
                or service.get("router_owner_phase") != (phase if local else None)
                or service.get("buffer_id") != owner_storage["buffer_id"]
                or service["bytes"] != sum(size * (r + w) for size, r, w in beats)
                or (service["card"], service["core"], service["cores"]) != (card, 0, 1)
                or (node["card"], node["core"], node["cores"]) != (card, 0, 1)
            ):
                raise ValueError("router owner service lost its local lane or input")
    elif (
        gather["deps"] != receipts
        or gather["bytes"] != 4 * experts
        or set(score["deps"]) != score_deps
        or top["deps"] != [score["id"]]
    ):
        raise ValueError("router owner consumed an unfinished shard or score")
    if (
        len(receipts) != width
        or score["cores"] != 1
        or top["cores"] != 1
        or release["deps"] != [last["id"]]
        or release["buffer_id"] != reserve["buffer_id"]
        or any(node["deps"] != [release["id"]] for node in rows["ep.dispatch"])
    ):
        raise ValueError("routing decisions precede a logit shard or outlive staging")


def check_local_packed_shard(
    group, join, ops, bindings, lane, end, acquire, previous_gate
):
    """Check the local SRAM/compute chain of one packed-projection lane group."""
    lo, count, cols = lane
    _, k, _ = join["packed_logical_shape"]
    role, dtype = join["packed_role"], join["packed_dtype"]
    nodes = {
        op["name"].removeprefix(role + "."): op for op in group if op["core"] == lo
    }
    token = acquire["buffer_id"]
    weight = packed_bytes(k, cols, dtype) * count
    staged = nodes.pop("packed_write") if dtype == "fp4" else None
    if staged and (
        staged["bytes"] != weight
        or staged["buffer_id"] != token
        or staged["segments"] != count
        or staged["kind"] != "sram"
        or not staged["deps"]
        or any(
            ops[dep]["name"] != "hbm.read_data" or ops[dep]["card"] != join["card"]
            for dep in staged["deps"]
        )
    ):
        raise ValueError("packed kernel lost its completed FP4 prefetch")
    previous = None
    profiled_bytes = requests = transfers = 0
    for phase in LOCAL_PHASES:
        arithmetic = nodes.pop(phase)
        control = nodes.pop(phase + ".control")
        witness = f"packed_shard_{dtype}_{k}_{cols}"
        if (
            (arithmetic["packed_phase"], arithmetic["packed_witness"])
            != (phase, witness)
            or control["kind"] != "packed_control"
            or control["dtype"] != dtype
            or arithmetic["deps"] != [control["id"]]
            or any(
                op.get("packed_local_profile") != LOCAL_PACKED_MODEL
                or op["shape"] != [1, k, cols]
                or op["tile"] != [1, K_TILE, N_TILE]
                or op["packed_lane_allocation_bytes"] != LOCAL_PACKED_ARENA[dtype]
                for op in (arithmetic, control)
            )
            or witness not in bindings["catalog"]
            or witness not in bindings["bindings"][arithmetic["name"]]["templates"]
            or (phase == "matmul" and arithmetic["dtype"] != "fp32")
        ):
            raise ValueError("packed kernel loses its full-shape executable phase")
        reads, writes, _ = local_packed_service(dtype, k, cols, phase)
        reader = nodes.pop(phase + ".sram_read")
        writer = nodes.pop(phase + ".sram_write")
        if previous is None:
            if role.endswith(".w2"):
                (joined,) = (ops[dep] for dep in reader["deps"])
                if joined["name"] != role.rsplit(".", 1)[0] + ".activation.tp_join":
                    raise ValueError("packed down projection bypasses SwiGLU gather")
                (gate_output,) = {tuple(ops[dep]["deps"]) for dep in joined["deps"]}
                (gate,) = gate_output
                gate_inputs = ops[gate]["deps"]
                if ops[gate]["kind"] == "sram":
                    (compute,) = gate_inputs
                    (load,) = ops[compute]["deps"]
                    gate_inputs = ops[load]["deps"]
                if set(gate_inputs) != set(previous_gate):
                    raise ValueError("packed down projection bypasses gate/up")
            elif reader["deps"] != [acquire["id"], *previous_gate]:
                raise ValueError("packed gate/up does not reuse one reserved arena")
        elif reader["deps"] != [
            previous,
            *([staged["id"]] if phase == "decode" and staged else []),
        ]:
            raise ValueError("packed phase input releases before its producer")
        for row, beats in ((reader, reads), (writer, writes)):
            size = count * sum(bytes_ * (r + w) for bytes_, r, w in beats)
            if (
                row["kind"] != "sram"
                or row["buffer_id"] != token
                or row["segments"] != count
                or row["bytes"] != size
                or row["sram_beats"] != [list(beat) for beat in beats]
                or row["sram_traffic_class"] != "packed_local"
            ):
                raise ValueError("packed SRAM batch differs from its phase profile")
            profiled_bytes += size
            requests += count * sum(r + w for _, r, w in beats)
            transfers += 1
        if control["deps"] != [reader["id"]] or writer["deps"] != [arithmetic["id"]]:
            raise ValueError("packed result released before local store")
        previous = writer["id"]
    if nodes or previous != end:
        raise ValueError("packed output join misses a lane or final store")
    return weight, profiled_bytes, requests, transfers


def check_packed_experts(plan, ops, bindings, placements, weight_limits):
    phases = defaultdict(list)
    for op in ops.values():
        if "packed_projection" in op:
            phases[op["packed_projection"]].append(op)
    peak_reservation = 0
    total_reads = total_decoded_io = total_prefetch_writes = 0
    profiled_bytes = profiled_requests = profiled_nodes = 0
    sram_profile = plan.get("packed_expert_sram_model")
    if sram_profile not in (None, SRAM_MODEL):
        raise ValueError("unknown packed expert SRAM service model")
    acquires = {}
    releases = {}
    for op in ops.values():
        if (
            op["kind"] == "reserve"
            and "reservation_bytes_per_core" in op
            and op["name"]
            in (
                "expert.stage_acquire",
                "shared.stage_acquire",
                "engram.wkv.stage_acquire",
            )
        ):
            token = op["buffer_id"]
            acquires[token] = op
        elif op["kind"] == "release":
            releases[op["buffer_id"]] = op
    used = defaultdict(list)
    wkv_count = 0
    wkv_staging = 0
    for nodes in phases.values():
        (join,) = (op for op in nodes if "packed_logical_shape" in op)
        _, k, n = join["packed_logical_shape"]
        dtype, role = join["packed_dtype"], join["packed_role"]
        wkv = role == "engram.wkv"
        wkv_count += int(wkv)
        possible = list(column_runs(n))
        local_group = plan.get("packed_local_model")
        if local_group not in (None, LOCAL_PACKED_MODEL):
            raise ValueError("unknown local packed shard model")
        if (
            local_group
            and not wkv
            and all((k, cols) in LOCAL_PACKED_SHAPES for _, _, cols in possible)
        ):
            local_nodes = [op for op in nodes if op is not join]
            by_lane = defaultdict(list)
            for op in local_nodes:
                by_lane[op["core"]].append(op)
            if (
                join["kind"] != "barrier"
                or len(join["deps"]) != len(possible)
                or set(by_lane) != {lo for lo, _, _ in possible}
            ):
                raise ValueError("local packed projection lost a lane")
            token = next(
                node["buffer_id"] for node in local_nodes if node["kind"] == "sram"
            )
            previous_gate = used[token]
            for lane, end in zip(possible, join["deps"], strict=True):
                lo, width, _ = lane
                shard = by_lane[lo]
                if any(
                    (op["cores"], op["card"], op["packed_role"], op["packed_dtype"])
                    != (width, join["card"], role, dtype)
                    for op in shard
                ):
                    raise ValueError("local packed shard mapping differs across phases")
                weight, amount, requests, transfers = check_local_packed_shard(
                    shard,
                    join,
                    ops,
                    bindings,
                    lane,
                    end,
                    acquires[token],
                    previous_gate,
                )
                total_reads += weight
                total_prefetch_writes += weight if dtype == "fp4" else 0
                profiled_bytes += amount
                profiled_requests += requests
                profiled_nodes += transfers
            used[token].append(join["id"])
            continue
        profiled = sram_profile == SRAM_MODEL and dtype == "fp4" and k % K_TILE == 0
        per_shard = 10 if profiled else 8 if dtype == "fp4" else 7
        if join["kind"] != "barrier" or len(nodes) != per_shard * len(possible) + 1:
            raise ValueError("incorrect packed projection topology")
        if len(join["deps"]) != len(possible):
            raise ValueError("packed projection lost an output shard")
        for (lo, count, cols), end in zip(possible, join["deps"], strict=True):
            epi = ops[end]
            if profiled:
                output_service = epi
                (epi,) = (ops[i] for i in output_service["deps"])
            (gemm,) = (ops[i] for i in epi["deps"])
            activation, read = (ops[i] for i in gemm["deps"])
            if profiled:
                store = ops[read["deps"][0]]
                if read["deps"] != [store["id"], activation["id"]]:
                    raise ValueError("profiled matmul bypasses ready operands")
                (activation_service,) = (ops[i] for i in activation["deps"])
            else:
                (store,) = (ops[i] for i in read["deps"])
            (decode,) = (ops[i] for i in store["deps"])
            (operand,) = (ops[i] for i in decode["deps"])
            chain = (activation, operand, decode, store, read, gemm, epi)
            if profiled:
                chain = (*chain, activation_service, output_service)
            if dtype == "fp4":
                (staged,) = (ops[i] for i in operand["deps"])
                chain = (*chain, staged)
            if any(
                (row["core"], row["cores"], row["card"]) != (lo, count, join["card"])
                or row["packed_projection"] != join["packed_projection"]
                or row["packed_role"] != role
                or row["packed_dtype"] != dtype
                for row in chain
            ):
                raise ValueError("packed shard mapping differs across stages")
            for stage, row in zip(
                ("activation", "decode", "matmul", "epilogue"),
                (activation, decode, gemm, epi),
                strict=True,
            ):
                witness = row["packed_witness"]
                if (
                    row["packed_phase"] != stage
                    or row["shape"] != [1, k, cols]
                    or witness not in bindings["catalog"]
                    or witness not in bindings["bindings"][row["name"]]["templates"]
                ):
                    raise ValueError(
                        "packed compute stage differs from its PyPTO witness"
                    )
            if gemm["dtype"] != "fp32" or gemm["native_opcode"] != "packed_panel":
                raise ValueError("packed projection did not lower to FP32 CUBE")
            weight = packed_bytes(k, cols, dtype) * count
            decoded = 4 * k * cols * count
            token = operand["buffer_id"]
            memory = [("operand", weight, operand)]
            if profiled:
                (activation_input,) = activation_service["deps"]
                if role == "expert.w2":
                    joined = ops[activation_input]
                    (producer,) = {tuple(ops[i]["deps"]) for i in joined["deps"]}
                    (swi_glu,) = producer
                    gate_up = set(used[token]) - {join["id"]}
                    parents = ops[swi_glu]["deps"]
                    if plan.get("swiglu_lane_model"):
                        (arithmetic,) = parents
                        (activation_read,) = ops[arithmetic]["deps"]
                        parents = ops[activation_read]["deps"]
                    if (
                        joined["name"] != "expert.activation.tp_join"
                        or len(gate_up) != 2
                        or set(parents) != gate_up
                    ):
                        raise ValueError("profiled down projection bypasses gate/up")
                elif activation_input != acquires[token]["id"]:
                    raise ValueError("profiled activation is outside its reservation")
                for phase, row in (
                    ("activation", activation_service),
                    ("decode", store),
                    ("matmul", read),
                    ("epilogue", output_service),
                ):
                    beats = fp4_sram_beats(k, cols, phase)
                    if row.get("sram_beats") != [list(beat) for beat in beats]:
                        raise ValueError("packed SRAM phase differs from its profile")
                    amount = count * sum(b * (r + w) for b, r, w in beats)
                    memory.append((phase + "_sram", amount, row))
                    profiled_bytes += amount
                    profiled_requests += count * sum(r + w for _, r, w in beats)
                    profiled_nodes += 1
            else:
                memory.extend(
                    [("decoded_write", decoded, store), ("decoded_read", decoded, read)]
                )
                total_decoded_io += 2 * decoded
            if dtype == "fp4":
                memory.append(("packed_write", weight, staged))
                total_prefetch_writes += weight
            for name, amount, row in memory:
                if (
                    row["name"] != f"{role}.{name}"
                    or row["kind"] != "sram"
                    or row["bytes"] != amount
                    or row["segments"] != count
                    or row["buffer_id"] != token
                ):
                    raise ValueError("incorrect packed or decoded SRAM service")
            if token not in acquires or acquires[token]["id"] >= operand["id"]:
                raise ValueError("packed read before staging reservation")
            if wkv:
                refs = operand["resident_reads"]
                for part, ref in zip(("weight", "scale"), refs, strict=True):
                    name = f"layers.{join['layer']}.engram.wkv.{part}"
                    layout = placements[name]
                    shape = [n, k] if part == "weight" else [n // 32, k // 32]
                    storage = "F8_E4M3" if part == "weight" else "F8_E8M0"
                    size = cols * k if part == "weight" else cols * k // 1024
                    offsets = layout["core_offsets"][lo : lo + count]
                    if (
                        ref
                        != {"tensor": name, "offsets": offsets, "bytes_per_core": size}
                        or layout["shape"] != shape
                        or layout["storage_dtype"] != storage
                        or layout["core_panel_counts"][lo : lo + count]
                        != [cols // 32] * count
                        or any(
                            offset + size > weight_limits[join["card"], core]
                            for core, offset in enumerate(offsets, lo)
                        )
                    ):
                        raise ValueError(
                            "Engram packed operand differs from resident panels"
                        )
                if (
                    dtype != "fp8"
                    or sum(ref["bytes_per_core"] for ref in refs) * count != weight
                    or operand["deps"] != [acquires[token]["id"]]
                ):
                    raise ValueError("invalid Engram weight and scale service")
            used[token].append(join["id"])
            total_reads += weight
    params = plan["parameter_shapes"]
    limit = plan["hardware"]["memory_plan"]["per_core_staging_bytes"]
    native_panels = plan.get("engram_panel_model")
    panel_nodes = panel_bytes = panel_requests = 0
    if native_panels:
        batches = [
            node
            for node in ops.values()
            if node.get("sram_traffic_class") == "engram_panel"
        ]
        panel_nodes = len(batches)
        panel_bytes = sum(node["bytes"] for node in batches)
        panel_requests = sum(
            node["cores"]
            * sum(reads + writes for _, reads, writes in node["sram_beats"])
            for node in batches
        )
        total_reads += sum(
            node["cores"]
            * sum(ref["bytes_per_core"] for ref in node.get("resident_reads", ()))
            for node in batches
        )
    for token, first in acquires.items():
        if first["name"] == "engram.wkv.stage_acquire" and native_panels:
            wkv_count += 1
            wkv_staging = engram_panel.LANE_ARENA_BYTES
            if (
                first["reservation_bytes_per_core"] != wkv_staging
                or wkv_staging > limit
            ):
                raise ValueError("Engram panel scratch exceeds physical staging")
            continue
        is_routed = first["name"].startswith("expert.")
        bound = staging_per_core(
            params["dim"],
            params["moe_inter_dim"],
            "fp4" if is_routed else "fp8",
            is_routed,
        )
        last = releases[token]
        projection_ids = set(used[token])
        if plan.get("packed_local_model") and first["name"] in (
            "expert.stage_acquire",
            "shared.stage_acquire",
        ):
            hidden, inter = params["dim"], params["moe_inter_dim"]
            if all(
                (rank, cols) in LOCAL_PACKED_SHAPES
                for rank, out in ((hidden, inter), (inter, hidden))
                for _, _, cols in column_runs(out)
            ):
                bound = LOCAL_PACKED_ARENA["fp4" if is_routed else "fp8"]
        if first["name"] == "engram.wkv.stage_acquire":
            (projection,) = projection_ids
            _, rank, outputs = ops[projection]["packed_logical_shape"]
            bound = engram_staging(rank, outputs)
            (gathered,) = (ops[i] for i in last["deps"])
            if (
                first["reservation_bytes_per_core"] != bound
                or bound > limit
                or gathered["name"] != "engram.wkv.gather_read"
                or projection not in gathered["deps"]
                or last["card"] != first["card"]
            ):
                raise ValueError("invalid Engram temporary buffer lifetime")
            wkv_staging = max(wkv_staging, bound)
            continue
        if (
            first["reservation_bytes_per_core"] != bound
            or bound > limit
            or len(projection_ids) != 3
            or last["deps"] != [max(projection_ids)]
            or last["card"] != first["card"]
        ):
            raise ValueError("invalid packed expert staging lifetime")
        peak_reservation = max(peak_reservation, bound)
    return {
        "packed_projections": len(phases),
        "engram_wkv_projections": wkv_count,
        "engram_wkv_staging_bound_per_core_bytes": wkv_staging,
        "packed_staging_per_expert_core_bound_bytes": peak_reservation,
        "packed_operand_payload_bytes": total_reads,
        "decoded_operand_sram_payload_bytes": total_decoded_io,
        "packed_prefetch_write_payload_bytes": total_prefetch_writes,
        "profiled_fp4_sram_payload_bytes": profiled_bytes,
        "profiled_fp4_sram_requests": profiled_requests,
        "profiled_fp4_sram_batches": profiled_nodes,
        "profiled_engram_panel_sram_batches": panel_nodes,
        "profiled_engram_panel_sram_payload_bytes": panel_bytes,
        "profiled_engram_panel_sram_requests": panel_requests,
    }


def check_mhc_phase(ops, release, writer, opcode, user_counts):
    (stage,) = (ops[i] for i in writer["deps"])
    (reader,) = (ops[i] for i in stage["deps"])
    (store,) = (ops[i] for i in reader["deps"])
    room = ops[store["deps"][0]]
    if room["name"] == "code.mhc_owner.transfer_release":
        ready = room["id"]
        for kind in ("sram", "noc", "hbm", "reserve", "reserve"):
            if len(room["deps"]) != 1:
                raise ValueError("mHC code load chain has ambiguous predecessor")
            room = ops[room["deps"][0]]
            if room["kind"] != kind:
                raise ValueError("mHC code load chain differs")
        if room.get("code_ready_op") != ready:
            raise ValueError("mHC code readiness belongs to a different acquire")
    count = stage["cores"]
    name = stage["name"]
    if (
        stage["kind"] != "mhc_stream"
        or stage["native_opcode"] != opcode
        or stage["local_witness"] != mhc_streams.witness(opcode)
        or user_counts[stage["id"]] != 1
        or release["name"] != name + ".ready"
        or room["name"] != name + ".reserve"
        or room["bytes"] != count * mhc_streams.workspace(opcode)
        or room["reservation_bytes_per_core"] != mhc_streams.workspace(opcode)
        or any(
            (op["card"], op["core"], op["cores"], op["buffer_id"])
            != (stage["card"], stage["core"], count, stage["buffer_id"])
            for op in (reader, writer, store, room, release)
        )
    ):
        raise ValueError(
            "mHC execution window and placement differ from the native profile"
        )
    for node, suffix, beats in zip(
        (reader, writer),
        (".sram_read", ".sram_write"),
        mhc_streams.PROFILES[opcode][:2],
        strict=True,
    ):
        if (
            node["kind"] != "sram"
            or node["name"] != name + suffix
            or node["segments"] != count
            or node["sram_beats"] != [list(beat) for beat in beats]
            or node["bytes"] != count * beat_bytes(beats)
        ):
            raise ValueError("mHC SRAM window differs from the native profile")
    return stage, reader, store, room


def check_mhc_projection(join, ops, layout, limits, user_counts):
    name, root = join["name"], join["card"] * 160

    def router(core):
        return root + core // 34 * 40 + core % 34

    pairs, shards, fanouts = [], set(), set()
    for release_id in join["deps"]:
        release = ops[release_id]
        count, first = release["cores"], release["core"]
        writes = set()
        for core, gather_id in zip(
            range(first, first + count), release["deps"], strict=True
        ):
            gather = ops[gather_id]
            slot = (core - layout["first_core"]) % 136
            if (
                gather["name"] != name + ".gather_store"
                or (gather["source_core"], gather["coefficient_index"]) != (core, slot)
                or (gather["bytes"], gather["core"], gather["card"])
                != (4, 0, join["card"])
            ):
                raise ValueError("mHC gather changed a coefficient slot")
            (upstream,) = (ops[i] for i in gather["deps"])
            if core:
                if upstream["name"] != name + ".delivery" or (
                    upstream["src"],
                    upstream["dst"],
                    upstream["bytes"],
                ) != (router(core), root, 4):
                    raise ValueError("mHC coefficient returned to the wrong core")
                (upstream,) = (ops[i] for i in upstream["deps"])
            writes.add(upstream["id"])
        (write_id,) = writes
        stage, read, store, room = check_mhc_phase(
            ops, release, ops[write_id], "mhc-coeff-shard", user_counts
        )
        fanouts.add(room["deps"][-1])
        if (
            read["tensor"] != join["tp_tensor"]
            or store["bytes"] != count * mhc_streams.RESIDUAL_BYTES
            or stage["tp_columns_per_core"] != 1
            or any(
                layout["core_offsets"][core] + mhc_streams.WEIGHT_BYTES
                > limits[join["card"], core]
                for core in range(first, first + count)
            )
        ):
            raise ValueError("mHC coefficient lane exceeds its audited placement")
        pairs.append((first, count, 1))
        shards.add(stage["id"])
    (fanout_id,) = fanouts
    fanout = ops[fanout_id]
    (source,) = (ops[i] for i in fanout["deps"])
    if (
        pairs != list(cyclic_runs(24, layout["first_core"]))
        or fanout["name"] != name + ".activation_multicast"
        or fanout["src"] != root
        or source["name"] != name + ".activation_read"
        or source["bytes"] != fanout["bytes"]
        or fanout["bytes"] != mhc_streams.RESIDUAL_BYTES
        or fanout["destinations"]
        != [
            router(core)
            for first, count, _ in pairs
            for core in range(max(first, 1), first + count)
        ]
    ):
        raise ValueError("mHC multicast differs from the physical TP shard layout")
    return shards


def check_mhc_owner(ops, streams, placements, limits, user_counts, *, continuous=False):
    fields = {
        "attention.hc_pre_rms": "mhc-pre",
        "ffn.hc_pre_rms": "mhc-pre",
        "mhc.attention.post": "mhc-post",
        "mhc.ffn.post": "mhc-post",
        "mhc.attention.coefficient_rms": "mhc-coeff-rms",
        "mhc.ffn.coefficient_rms": "mhc-coeff-rms",
    }
    for (request, step, layer), rows in streams.items():
        if not 0 <= layer < 40:
            continue
        for name, opcode in fields.items():
            (release,) = rows[name + ".ready"]
            (write_id,) = release["deps"]
            stage, read, store, room = check_mhc_phase(
                ops, release, ops[write_id], opcode, user_counts
            )
            parents = [ops[i] for i in room["deps"]]
            parent_names = [op["name"] for op in parents]
            if stage["core"] != 0 or stage["cores"] != 1:
                raise ValueError("mHC owner operation misplaced")
            if opcode == "mhc-pre":
                branch = "attn" if name.startswith("attention.") else "ffn"
                gamma = placements[f"layers.{layer}.{branch}_norm.weight"]
                core = gamma["owner_core"]
                root = stage["card"] * 160
                _, move_id = store["deps"]
                move = ops[move_id]
                (weight,) = (ops[i] for i in move["deps"])
                if (
                    read["tensor"] != gamma["tensor_id"]
                    or weight["tensor"] != gamma["tensor_id"]
                    or weight["gamma_offset"] != gamma["owner_offset"]
                    or weight["core"] != core
                    or gamma["mapping"] != mhc_streams.GAMMA_LAYOUT
                    or weight["bytes"] != move["bytes"]
                    or move["bytes"] != mhc_streams.GAMMA_BYTES
                    or (move["src"], move["dst"])
                    != (root + core // 34 * 40 + core % 34, root)
                    or gamma["owner_offset"] + weight["bytes"]
                    > limits[stage["card"], core]
                    or store["bytes"]
                    != mhc_streams.RESIDUAL_BYTES + 16 + mhc_streams.GAMMA_BYTES
                    or store["identity_pre"] != (layer == 0 and branch == "attn")
                ):
                    raise ValueError(
                        "mHC pre norm uses a different BF16 gamma or initial mix"
                    )
                if branch == "ffn" and parent_names != [
                    "mhc.attention.post.ready",
                    "mhc.attention.sinkhorn.sram_write",
                ]:
                    raise ValueError(
                        "mHC FFN inherited the wrong residual or pre coefficients"
                    )
                if (
                    branch == "attn"
                    and layer
                    and parents[-1]["id"]
                    != (
                        streams[request, step, layer - 1][
                            "mhc.ffn.sinkhorn.sram_write"
                        ][0]["id"]
                    )
                ):
                    raise ValueError(
                        "mHC attention did not inherit previous FFN coefficients"
                    )
            else:
                (source,) = rows[
                    name.rsplit(".", 1)[0] + ".coefficients.activation_read"
                ]
                residual = source["deps"][0]
                if opcode == "mhc-post":
                    expected_size = (
                        mhc_streams.RESIDUAL_BYTES + 2 * mhc_streams.HIDDEN + 80
                    )
                    if parent_names[-1] != name.replace(
                        ".post", ".sinkhorn.sram_write"
                    ):
                        raise ValueError("mHC post used gates from the wrong branch")
                else:
                    expected_size = mhc_streams.RESIDUAL_BYTES + 96
                    projection_parent = parents[-1]
                    if continuous:
                        if (
                            projection_parent["name"]
                            != name.replace(
                                ".coefficient_rms", ".sinkhorn.code_prefetch"
                            )
                            or projection_parent["kind"] != "sram"
                            or projection_parent["sram_traffic_class"]
                            != CONTINUOUS_MODEL
                            or projection_parent["sram_beats"]
                            != [list(beat) for beat in CONTINUOUS_PREFETCH_BEATS]
                            or projection_parent["bytes"]
                            != beat_bytes(CONTINUOUS_PREFETCH_BEATS)
                            or projection_parent["core"] != 0
                            or projection_parent["cores"] != 1
                            or projection_parent["card"] != stage["card"]
                        ):
                            raise ValueError("mHC lost its earlier IFU SRAM service")
                        (projection_parent,) = (
                            ops[i] for i in projection_parent["deps"]
                        )
                    if projection_parent["name"] != name.replace(
                        ".coefficient_rms", ".coefficients"
                    ):
                        raise ValueError(
                            "mHC coefficient norm used a different projection"
                        )
                if room["deps"][0] != residual or store["bytes"] != expected_size:
                    raise ValueError("mHC stage lost the original BF16 residual")


def check_local_operators(plan, ops, decisions, bindings):
    enabled = plan.get("local_mhc_engram_model")
    local = [stage for stage in ops.values() if stage["kind"] == "local_core"]
    if not enabled and not local:
        return 0
    calls = 80 + (2 if plan.get("engram_endpoint_transport") else 0)
    continuous = plan.get("mhc_continuous_model")
    if continuous not in (None, CONTINUOUS_MODEL) or (
        continuous
        and sum(op.get("native_opcode") == "sinkhorn-after-rms" for op in local)
        != 80 * plan["batch_size"] * plan["decode_steps"]
    ):
        raise ValueError("incomplete continuous mHC profile coverage")
    if (
        enabled != LOCAL_CORE_MODEL
        or len(local) != calls * plan["batch_size"] * plan["decode_steps"]
    ):
        raise ValueError("local core kernel coverage differs from the issued plan")
    cfg = plan["parameter_shapes"]
    if (
        max(LOCAL_CORE_DATA_BYTES.values())
        > plan["hardware"]["memory_plan"]["per_core_workspace_bytes"]
    ):
        raise ValueError("insufficient workspace for the native local operators")
    primes = bucket_primes(cfg)
    if {
        str(layer): [list(gram) for gram in table] for layer, table in primes.items()
    } != plan["engram_hash_primes"]:
        raise ValueError("Engram bucket configuration differs from the checkpoint")
    stages = {
        op["id"]: op
        for op in ops.values()
        if op.get("sram_traffic_class") in LOCAL_CORE_PROFILES
    }
    consumers = {
        node["deps"][0]: node
        for node in stages.values()
        if node["name"].endswith(".sram_write")
    }
    uses = Counter(
        parent
        for node in ops.values()
        for parent in node["deps"]
        if parent in consumers
    )
    for op in local:
        if uses[op["id"]] != 1:
            raise ValueError("local result was consumed before its writeback")
        read_profile, write_profile, _, shape, dtype = LOCAL_CORE_PROFILES[
            op["native_opcode"]
        ]
        (reader,) = (stages[parent] for parent in op["deps"])
        writer = consumers[op["id"]]
        if (
            op["shape"] != list(shape)
            or op["dtype"] != dtype
            or op["tile"] != list(shape)
            or op["layout"] != "contiguous"
            or op["cores"] != 1
            or op["local_witness"] not in bindings[op["name"]]["templates"]
        ):
            raise ValueError("local operation and native PyPTO witness disagree")
        for node, expected, suffix in (
            (reader, read_profile, ".sram_read"),
            (writer, write_profile, ".sram_write"),
        ):
            if (
                node["name"] != op["name"] + suffix
                or node["card"] != op["card"]
                or node["core"] != op["core"]
                or node["cores"] != 1
                or node["segments"] != 1
                or node["bytes"] != sum(size * (r + w) for size, r, w in expected)
                or [tuple(beat) for beat in node["sram_beats"]] != list(expected)
            ):
                raise ValueError(
                    "local operation SRAM window disagrees with its profile"
                )
        if op["native_opcode"] in ("sinkhorn", "sinkhorn-after-rms"):
            if op["native_opcode"] == "sinkhorn-after-rms" and not plan.get(
                "mhc_stream_model"
            ):
                raise ValueError("continuous Sinkhorn needs the native D5120 RMS path")
            if (op["native_opcode"] == "sinkhorn-after-rms") != bool(continuous):
                raise ValueError("Sinkhorn entry context differs from the sealed model")
            (corrected,) = (ops[parent] for parent in reader["deps"])
            prefix = op["name"].replace(".sinkhorn", ".coefficient_rms")
            if corrected["name"] != prefix + (
                ".ready" if plan.get("mhc_stream_model") else ""
            ):
                raise ValueError(
                    "mHC gates need their current RMS-corrected projection"
                )
        if op["name"] == "engram.hash" and decisions["mode"] == "synthetic":
            row = decisions["layers_by_key"][op["request"], op["step"], op["layer"]]
            layer = op["layer"]
            tokens = row["engram_compressed_tokens"]
            current = (
                decisions["tokens"][op["request"]][op["step"] - 1]
                if op["step"]
                else decisions["initial_tokens"][op["request"]]
            )
            vocab = cfg["engram_compressed_vocab_size"]
            multipliers = hash_multipliers(layer, cfg["engram_max_ngram_size"], vocab)
            if (
                op["hash_layer"] != layer
                or len(tokens) != cfg["engram_max_ngram_size"]
                or not all(0 <= value < vocab for value in tokens)
                or tokens[0] != current % vocab
                or (
                    op["step"]
                    and tokens[1:]
                    != decisions["layers_by_key"][op["request"], op["step"] - 1, layer][
                        "engram_compressed_tokens"
                    ][:-1]
                )
                or list(multipliers) != row["engram_multipliers"]
                or hash_rows(tokens, multipliers, primes[layer]) != row["engram_rows"]
            ):
                raise ValueError(
                    "Engram decisions differ from the declared hash input state"
                )
    return len(local)


def check_engram(
    rows, ops, decision, placed, columns, workspace, unpack_profile, limits
):
    selected = decision["engram_rows"]
    owner = decision["request_id"] % 8
    layer = decision["layer"]
    each = columns + columns // 32
    (hashed,) = rows[
        (
            "engram.hash.sram_write"
            if rows["engram.hash"][0]["kind"] == "local_core"
            else "engram.hash"
        )
    ]
    (packed,) = rows["engram.packed_read"]
    (unpack,) = rows["engram.rows_unpack"]
    (stored,) = rows["engram.decoded_write"]
    (decoded,) = rows["engram.decoded_read"]
    request_ready = [hashed["id"]]
    visible = stored
    if unpack_profile:
        (reserve,) = rows["engram.unpack.reserve"]
        (visible,) = rows["engram.unpack.release"]
        token = reserve["buffer_id"]
        request_ready.append(reserve["id"])
        if (
            reserve["kind"] != "reserve"
            or reserve["deps"] != [hashed["id"]]
            or reserve["bytes"] != engram_unpack.SCRATCH_BYTES
            or reserve["reservation_bytes_per_core"] != engram_unpack.SCRATCH_BYTES
            or visible["kind"] != "release"
            or visible["deps"] != [stored["id"]]
            or any(op["buffer_id"] != token for op in (packed, stored, visible))
            or any(
                (op["card"], op["core"], op["cores"]) != (owner, 0, 1)
                for op in (reserve, visible, packed, stored, decoded, unpack)
            )
            or unpack["kind"] != "engram_unpack"
            or unpack["shape"] != list(engram_unpack.SHAPE)
            or unpack["layout"] != "contiguous"
            or unpack["dtype"] != "bf16"
            or unpack["packed_dtype"] != "fp8e4m3fn"
            or unpack["scale_dtype"] != "e8m0-u8"
            or unpack["quant_block"] != engram_unpack.QUANT_BLOCK
            or unpack["local_witness"] != "engram_fp8_rows"
        ):
            raise ValueError("Engram unpack layout or bounded scratch differs")
        for node, beats in (
            (packed, engram_unpack.READS),
            (stored, engram_unpack.WRITES),
        ):
            if (
                node["kind"] != "sram"
                or node["segments"] != 1
                or node["sram_traffic_class"] != "engram_unpack"
                or node["bytes"] != beat_bytes(beats)
                or node["sram_beats"] != [list(row) for row in beats]
            ):
                raise ValueError("Engram unpack native SRAM service differs")
        slot_by_row = {row: slot for slot, row in enumerate(selected)}
    writes = [ops[i] for i in packed["deps"]]
    returned = Counter()
    visited = set()
    packed_bytes = 0
    for write in writes:
        (reply,) = (ops[i] for i in write["deps"])
        weight, scale = (ops[i] for i in reply["deps"])
        (req,) = (ops[i] for i in weight["deps"])
        ids = req["row_ids"]
        port, card = weight["port"], weight["card"]
        router = card * 160 + port // 2 * 40 + 36 + port % 2
        if (
            not ids
            or (card, port) in visited
            or any((row % 8, row // 8 % 8) != (card, port) for row in ids)
            or req["name"] != "engram.request"
            or req["deps"] != request_ready
            or req["src"] != owner * 160
            or req["dst"] != router
            or req["bytes"] != 8 * len(ids)
            or reply["name"] != "engram.return"
            or reply["row_ids"] != ids
            or reply["src"] != router
            or reply["dst"] != owner * 160
            or reply["bytes"] != each * len(ids)
            or write["name"] != "engram.packed_write"
            or write["card"] != owner
            or write["bytes"] != reply["bytes"]
            or (
                unpack_profile
                and (
                    write["buffer_id"] != token
                    or write["lookup_slots"] != [slot_by_row[row] for row in ids]
                )
            )
        ):
            raise ValueError("incorrect Engram request, controller or response")
        for read, name, part, size in (
            (weight, "engram.rows", "weight", columns),
            (scale, "engram.scales", "scale", columns // 32),
        ):
            tensor = f"layers.{layer}.engram.embed.{part}"
            layout = placed[tensor]
            stride = layout["row_bytes"]
            offsets = [layout["card_offsets"][card] + r // 8 * stride for r in ids]
            if (
                read["kind"] != "hbm"
                or read["name"] != name
                or read["tensor"] != tensor
                or layout["tier"] != "HBM"
                or layout["mapping"] != "row modulo 8"
                or read["deps"] != [req["id"]]
                or read["row_ids"] != ids
                or read["row_offsets"] != offsets
                or read["segments"] != len(ids)
                or read["card"] != card
                or read["port"] != port
                or read["bytes"] != len(ids) * size
                or stride < size
                or any(not 0 <= r < layout["shape"][0] for r in ids)
            ):
                raise ValueError("Engram row or scale differs from audited backing")
        visited.add((card, port))
        returned.update(ids)
        packed_bytes += write["bytes"]
    elems = len(selected) * columns
    (projected,) = rows["engram.wkv"]
    (gate,) = (
        rows.get("engram.normalized_gate.reserve") or rows["engram.normalized_gate"]
    )
    if "packed_logical_shape" in projected:
        check_engram_projection(rows, ops, decoded, projected, gate, placed, limits)
    else:
        (operand,) = rows["engram.wkv.operand"]
        if operand["deps"] != [decoded["id"]] or projected["id"] not in gate["deps"]:
            raise ValueError("Engram gate bypassed projection")
    if (
        returned != Counter(selected)
        or (
            not unpack_profile
            and (
                packed["bytes"] != packed_bytes
                or unpack["shape"] != [elems]
                or unpack["kind"] != "dequant"
                or stored["bytes"] != 2 * elems
            )
        )
        or unpack["deps"] != [packed["id"]]
        or stored["deps"] != [unpack["id"]]
        or decoded["deps"] != [visible["id"]]
        or decoded["bytes"] != 2 * elems
        or packed_bytes + 2 * elems > workspace
        or any(
            op["card"] != owner or op["cores"] != 1
            for op in (packed, unpack, stored, decoded)
        )
    ):
        raise ValueError("Engram unpack or consumer differs from selected rows")
    return len(visited)


def check_engram_gate(rows, ops, gate, owner, layer, placed, limits):
    name = gate["name"]
    (reserve,) = rows[name + ".reserve"]
    (inputs,) = rows[name + ".input_store"]
    (reader,) = rows[name + ".sram_read"]
    (writer,) = rows[name + ".sram_write"]
    (published,) = rows[name + ".ready"]
    bound = engram_gate.SCRATCH_BYTES + engram_gate.OUTPUT_BYTES
    ids = [f"layers.{layer}.engram.{part}_weight" for part in ("q", "k")]
    if (
        gate["kind"] != "engram_gate"
        or gate["shape"] != list(engram_gate.SHAPE)
        or gate["projected_shape"] != [1, 5 * engram_gate.HIDDEN]
        or gate["local_witness"] != "engram_normalized_gate"
        or reserve["bytes"] != bound
        or reserve["reservation_bytes_per_core"] != bound
        or inputs["bytes"] != engram_gate.INPUT_BYTES
        or any(
            (node["card"], node["core"], node["cores"], node["buffer_id"])
            != (owner, 0, 1, reserve["buffer_id"])
            for node in (reserve, inputs, reader, gate, writer, published)
        )
    ):
        raise ValueError("Engram gate layout differs from native owner window")
    for node, previous in zip(
        (inputs, reader, gate, writer, published),
        (reserve, inputs, reader, gate, writer),
        strict=True,
    ):
        if node["deps"] != [previous["id"]]:
            raise ValueError("Engram gate consumed a value before its local writeback")
    for node, beats in ((reader, engram_gate.READS), (writer, engram_gate.WRITES)):
        if (
            node["kind"] != "sram"
            or node["segments"] != 1
            or node["sram_traffic_class"] != "engram_gate"
            or node["sram_beats"] != [list(beat) for beat in beats]
            or node["bytes"] != beat_bytes(beats)
        ):
            raise ValueError("Engram gate SRAM service differs from native profile")
    for ref, name in zip(reader["resident_reads"], ids, strict=True):
        weight = placed[name]
        if (
            weight["mapping"] != engram_gate.WEIGHT_LAYOUT
            or weight["storage_dtype"] != "BF16"
            or weight["owner_core"] != 0
            or ref
            != {
                "tensor": name,
                "offset": weight["owner_offset"],
                "bytes": engram_gate.WEIGHT_BYTES,
            }
            or ref["offset"] + ref["bytes"] > limits[owner, 0]
        ):
            raise ValueError(
                "Engram gate reads weights from a different resident region"
            )
    downstream = rows.get("mhc.attention.coefficients.activation_read")
    if downstream:
        parents = downstream[0]["deps"]
        if (
            not parents
            or parents[0] != published["id"]
            or any(ops[i]["name"] != "code.mhc.ready" for i in parents[1:])
        ):
            raise ValueError("mHC coefficient projection bypassed new Engram residual")


def check_engram_band(
    ops, begin, end, lane, acquire, weights, limits, *, continuous=False
):
    first, count, columns = lane
    token = acquire["buffer_id"]
    card = acquire["card"]
    current = end
    for index in reversed(range(columns // engram_panel.N)):
        writer = ops[current]
        (kernel,) = (ops[i] for i in writer["deps"])
        (reader,) = (ops[i] for i in kernel["deps"])
        opcode = engram_panel.context(index) if continuous else None
        reads, writes, _ = engram_panel.profile(opcode)
        if (
            kernel["kind"] != "engram_project_panel"
            or kernel.get("native_opcode") != opcode
            or kernel["panel_index"] != index
            or kernel["shape"] != list(engram_panel.SHAPE)
            or kernel["tile"] != list(engram_panel.TILE)
            or (kernel["dtype"], kernel["output_dtype"]) != ("fp8", "bf16")
            or kernel["local_witness"] != engram_panel.WITNESS
            or writer["panel_output_offset_bytes"] != index * 2 * engram_panel.N
            or writer["logical_output_bytes"] != count * 2 * engram_panel.N
            or not kernel["per_core_work"]
            or any(
                (node["card"], node["core"], node["cores"], node["buffer_id"])
                != (card, first, count, token)
                for node in (kernel, reader, writer)
            )
        ):
            raise ValueError("Engram band did not execute every native panel in order")
        for node, beats in (
            (reader, reads),
            (writer, writes),
        ):
            if (
                node["kind"] != "sram"
                or node["segments"] != count
                or node["bytes"] != count * beat_bytes(beats)
                or node["sram_beats"] != [list(row) for row in beats]
                or node["sram_traffic_class"] != "engram_panel"
            ):
                raise ValueError(
                    "Engram band SRAM batch differs from its native kernel"
                )
        for ref, (weight, dtype, bytes_) in zip(
            reader["resident_reads"], weights, strict=True
        ):
            offsets = [
                start + index * bytes_
                for start in weight["core_offsets"][first : first + count]
            ]
            if (
                weight["storage_dtype"] != dtype
                or weight["panel_bytes"] != bytes_
                or weight["local_panel_layout"] != engram_panel.WEIGHT_LAYOUT
                or weight["core_panel_counts"][first : first + count]
                != [columns // engram_panel.N] * count
                or ref
                != {
                    "tensor": weight["tensor_id"],
                    "offsets": offsets,
                    "bytes_per_core": bytes_,
                }
                or any(
                    offset + bytes_ > limits[card, core]
                    for core, offset in enumerate(offsets, first)
                )
            ):
                raise ValueError(
                    "Engram panel weight and scale offsets differ from placement"
                )
        (current,) = reader["deps"]
    if current != begin:
        raise ValueError("Engram band panel issue bypasses its activation input")


def check_engram_projection(rows, ops, decoded, projected, gate, placed, limits):
    _, rank, outputs = projected["packed_logical_shape"]
    owner = decoded["card"]
    routers = [owner * 160 + i // 34 * 40 + i % 34 for i in range(136)]
    (reserve,) = rows["engram.wkv.stage_acquire"]
    input_ready = reserve.get("code_ready_op", reserve["id"])
    (broadcast,) = rows["engram.wkv.broadcast"]
    (gather,) = rows["engram.wkv.gather_read"]
    (release,) = rows["engram.wkv.stage_release"]
    if (
        reserve["deps"] != [decoded["id"]]
        or broadcast["deps"] != [input_ready]
        or broadcast["src"] != routers[0]
        or broadcast["destinations"] != routers[1:]
        or broadcast["bytes"] != 2 * rank
        or gather["bytes"] != 2 * outputs
        or release["deps"] != [gather["id"]]
        or release["id"] not in gate["deps"]
        or gate["cores"] != 1
    ):
        raise ValueError("Engram owner interchange lost a dependency")
    pieces = [projected["id"]]
    gather_edges = iter(rows["engram.wkv.gather_rows"])
    gather_stores = iter(rows["engram.wkv.gather_write"])
    result_reads = iter(rows["engram.wkv.output_read"])
    row = 0
    for (first, count, cols), epi, read, store in zip(
        column_runs(outputs),
        projected["deps"],
        rows["engram.wkv.input_read"],
        rows["engram.wkv.output_write"],
        strict=True,
    ):
        if projected.get("native_engram_bands"):
            weights = [
                (placed[f"layers.{projected['layer']}.engram.wkv.{part}"], dtype, size)
                for part, dtype, size in (
                    ("weight", "F8_E4M3", engram_panel.WEIGHT_BYTES),
                    ("scale", "F8_E8M0", engram_panel.SCALE_BYTES),
                )
            ]
            check_engram_band(
                ops,
                read["id"],
                epi,
                (first, count, cols),
                reserve,
                weights,
                limits,
                continuous=bool(projected.get("native_engram_context")),
            )
        else:
            (gemm,) = (ops[i] for i in ops[epi]["deps"])
            activation = ops[gemm["deps"][0]]
            if activation["deps"] != [read["id"]]:
                raise ValueError("Engram activation read bypassed its input")
        if (
            read["bytes"] != 2 * rank * count
            or store["deps"] != [epi]
            or store["bytes"] != 2 * cols * count
        ):
            raise ValueError("Engram band memory size or lineage differs")
        candidates = [ops[i] for i in read["deps"] if i != input_ready]
        (replica,) = candidates
        copies = count - int(first == 0)
        if (
            replica["deps"] != [broadcast["id"]]
            or replica["bytes"] != 2 * rank * copies
            or replica["core"] != max(1, first)
            or replica["cores"] != copies
        ):
            raise ValueError("Engram input multicast lost a receiver")
        for core in range(first, first + count):
            local = next(result_reads)
            if (
                local["core"] != core
                or local["deps"] != [store["id"]]
                or local["bytes"] != 2 * cols
            ):
                raise ValueError("Engram output band read differs from resident shard")
            if core:
                flow = next(gather_edges)
                output = next(gather_stores)
                if (
                    flow["src"] != routers[core]
                    or flow["dst"] != routers[0]
                    or flow["output_row_offset"] != row
                    or flow["bytes"] != 2 * cols
                    or flow["deps"] != [local["id"]]
                    or output["deps"] != [flow["id"]]
                    or output["bytes"] != 2 * cols
                    or output["buffer_id"] != reserve["buffer_id"]
                ):
                    raise ValueError("Engram output band placed at wrong row or core")
                local = output
            pieces.append(local["id"])
            row += cols
    if (
        gather["deps"] != pieces
        or row != outputs
        or gather["buffer_id"] != reserve["buffer_id"]
    ):
        raise ValueError("Engram gather omitted or duplicated a band")


def check_swiglu_lanes(ops, enabled):
    acts = [op for op in ops.values() if op["name"].endswith(".clamp_swiglu_weight")]
    if not enabled:
        if any(op["kind"] == "swiglu" for op in acts):
            raise ValueError("undeclared SwiGLU lane model")
        return 0
    successors = defaultdict(list)
    for op in ops.values():
        for parent in op["deps"]:
            successors[parent].append(op)
    for stage in acts:
        role = stage["name"].split(".")[0]
        (read,) = (ops[i] for i in stage["deps"])
        (write,) = successors[stage["id"]]
        if (
            stage["kind"] != "swiglu"
            or stage["native_opcode"] != role
            or stage["shape"] != [1, 32]
            or stage["dtype"] != "bf16"
            or stage["tile"] != [1, 32]
            or not stage["per_core_work"]
            or (stage["core"], stage["cores"]) != (0, 72)
            or {ops[i]["name"] for i in read["deps"]} != {f"{role}.w1", f"{role}.w3"}
            or not successors[write["id"]]
            or any(
                op["name"] != f"{role}.activation.tp_allgather"
                for op in successors[write["id"]]
            )
        ):
            raise ValueError("SwiGLU lost a gate/up producer, lane or output consumer")
        for node, suffix, beats in zip(
            (read, write),
            (".sram_read", ".sram_write"),
            SWIGLU_LANES[role][:2],
            strict=True,
        ):
            if (
                node["name"] != stage["name"] + suffix
                or node["kind"] != "sram"
                or node["sram_traffic_class"] != "swiglu"
                or node["sram_beats"] != [list(r) for r in beats]
                or node["bytes"] != 72 * sum(b * (r + w) for b, r, w in beats)
                or (node["card"], node["core"], node["cores"], node["segments"])
                != (stage["card"], 0, 72, 72)
            ):
                raise ValueError("SwiGLU SRAM service disagrees with active lanes")
    return len(acts)


def check_moe_combine(rows, ops, combine, expected_experts, owner):
    (shared,) = rows["shared.w2"]
    returns = sorted(rows["ep.combine_return"], key=lambda op: op["expert_id"])
    if [op["expert_id"] for op in returns] != sorted(expected_experts) or any(
        op["src_card"] != op["expert_id"] % 8
        or op["dst_card"] != owner
        or op["bytes"] != moe_combine.TENSOR_BYTES
        for op in returns
    ):
        raise ValueError("combine return experts, endpoints or dtype differ")
    dispatches = {op["expert_id"]: op["id"] for op in rows["ep.dispatch"]}
    acquires = {op["buffer_id"]: op for op in rows["expert.stage_acquire"]}
    for returned in returns:
        (producer,) = (ops[i] for i in returned["deps"])
        if (
            producer["name"] != "expert.stage_release"
            or producer["card"] != returned["src_card"]
            or acquires[producer["buffer_id"]]["deps"]
            != [dispatches[returned["expert_id"]]]
        ):
            raise ValueError("combine return fetched a different expert's output")
    (reserve,) = rows["moe.combine.reserve"]
    (reader,) = rows["moe.combine.sram_read"]
    (writer,) = rows["moe.combine.sram_write"]
    (release,) = rows["moe.combine.release"]
    (consumer,) = rows.get("mhc.ffn.post.reserve") or rows["mhc.ffn.post"]
    stores = sorted(rows["moe.combine.input_store"], key=lambda op: op["input_slot"])
    ordered = [op["id"] for op in (*returns, shared)]
    buffer = reserve["buffer_id"]
    if (
        reserve["kind"] != "reserve"
        or reserve["deps"] != ordered
        or reserve["bytes"] != moe_combine.SCRATCH_BYTES
        or reserve["reservation_bytes_per_core"] != moe_combine.SCRATCH_BYTES
        or [op["input_slot"] for op in stores] != list(range(moe_combine.INPUTS))
        or reader["deps"] != [op["id"] for op in stores]
        or combine["deps"] != [reader["id"]]
        or writer["deps"] != [combine["id"]]
        or combine["kind"] != "moe_combine"
        or combine["shape"] != [1, moe_combine.HIDDEN]
        or (combine["dtype"], combine["accumulation_dtype"], combine["layout"])
        != ("bf16", "fp32", "contiguous")
        or combine["local_witness"] != "moe_owner_combine"
        or release["kind"] != "release"
        or release["deps"] != [writer["id"]]
        or release["id"] not in consumer["deps"]
        or combine["id"] in consumer["deps"]
        or any(
            (op["card"], op["core"], op["cores"]) != (owner, 0, 1)
            for op in (reserve, *stores, reader, combine, writer, release)
        )
        or any(op["buffer_id"] != buffer for op in (*stores, reader, writer, release))
    ):
        raise ValueError("combine lost an owner input, workspace or writeback")
    for slot, (op, parent) in enumerate(zip(stores, ordered, strict=True)):
        if (
            op["kind"] != "sram"
            or op["bytes"] != moe_combine.TENSOR_BYTES
            or op["input_offset_bytes"] != slot * moe_combine.TENSOR_BYTES
            or op["deps"] != [parent, reserve["id"]]
        ):
            raise ValueError("combine BF16 input is in the wrong owner slot")
    for op, beats in ((reader, moe_combine.READS), (writer, moe_combine.WRITES)):
        if (
            op["kind"] != "sram"
            or op["segments"] != 1
            or op["sram_traffic_class"] != "moe_combine"
            or op["sram_beats"] != [list(row) for row in beats]
            or op["bytes"] != beat_bytes(beats)
        ):
            raise ValueError("combine SRAM service differs from the native profile")


def check_lm_head(join, ops, layout, weight_limits):
    owner = join["card"]
    k, vocab = join["shape"][1:]
    if (
        (k, vocab) != (lm_head.HIDDEN, greedy.VOCAB)
        or layout.get("local_weight_layout") != lm_head.WEIGHT_LAYOUT
        or join["ir_key"] != "lm_head_logical"
    ):
        raise ValueError("LM head lost its initialization layout")
    seen, fanouts = set(), set()
    runs = list(cyclic_runs(vocab, layout["first_core"]))
    for ready_id, (first, count, cols) in zip(join["deps"], runs, strict=True):
        ready = ops[ready_id]
        (writer,) = (ops[i] for i in ready["deps"])
        (stage,) = (ops[i] for i in writer["deps"])
        (reader,) = (ops[i] for i in stage["deps"])
        (activation,) = (ops[i] for i in reader["deps"])
        (reserve,) = (ops[i] for i in activation["deps"])
        (fanout,) = (ops[i] for i in reserve["deps"])
        buffer = reserve["buffer_id"]
        bound = lm_head.workspace(cols)
        if (
            (reserve["kind"], ready["kind"]) != ("reserve", "release")
            or ready["name"] != "lm_head.shard.ready"
            or ready["tp_columns_per_core_ready"] != cols
            or reserve["reservation_bytes_per_core"] != bound
            or reserve["bytes"] != bound * count
            or any(
                node["buffer_id"] != buffer
                for node in (activation, reader, writer, ready)
            )
            or any(
                (n["card"], n["core"], n["cores"]) != (owner, first, count)
                for n in (reserve, activation, reader, stage, writer, ready)
            )
            or activation["kind"] != "sram"
            or activation["name"] != "lm_head.activation_store"
            or activation["dtype"] != "fp32"
            or activation["segments"] != count
            or activation["bytes"] != 4 * k * count
            or stage["kind"] != "lm_head_project"
            or stage["name"] != "lm_head.shard"
            or stage["shape"] != [1, k, cols]
            or stage["tp_columns_per_core"] != cols
            or not stage["per_core_work"]
            or stage["dtype"] != "fp32"
            or stage["weight_storage_dtype"] != "bf16"
            or stage["layout"] != lm_head.WEIGHT_LAYOUT
            or stage["tile"] != [1, lm_head.K_TILE, lm_head.N_TILE]
            or stage["local_witness"] != f"lm_head_{cols}"
            or reader["tensor"] != "head.weight"
            or writer["logical_output_bytes"] != 4 * cols * count
            or any(
                layout["core_offsets"][core] + cols * layout["row_bytes"]
                > weight_limits[owner, core]
                for core in range(first, first + count)
            )
        ):
            raise ValueError("LM head shard layout, precision or lifetime differs")
        for node, beats in zip(
            (reader, writer), lm_head.PROFILES[cols][:2], strict=True
        ):
            if (
                node["kind"] != "sram"
                or node["segments"] != count
                or node["sram_beats"] != [list(row) for row in beats]
                or node["bytes"] != count * beat_bytes(beats)
                or node["sram_traffic_class"] != "lm_head"
            ):
                raise ValueError("LM head SRAM service differs from the native kernel")
        fanouts.add(fanout["id"])
        seen.add(stage["id"])
    (ident,) = fanouts
    flow = ops[ident]
    (src,) = (ops[i] for i in flow["deps"])
    (norm,) = (ops[i] for i in src["deps"])
    root = owner * 160
    if (
        flow["name"] != "lm_head.activation_multicast"
        or flow["kind"] != "noc"
        or flow["src"] != root
        or flow["priority"] != "collective"
        or flow["destinations"] != [root + i // 34 * 40 + i % 34 for i in range(1, 136)]
        or src["name"] != "lm_head.activation_read"
        or src["kind"] != "sram"
        or (src["card"], src["core"], src["cores"]) != (owner, 0, 1)
        or src["dtype"] != "fp32"
        or src["bytes"] != 4 * k
        or flow["bytes"] != 4 * k
        or norm["name"] not in ("output.hc_pre_norm", "output.hc_pre_norm.ready")
    ):
        raise ValueError("LM head activation was not published to all resident shards")
    return seen


def check_owner_norm(
    rows, ops, placement, weight_limits, owner, name, packed_consumers=False
):
    is_query = name == "attention.q_norm"
    if is_query:
        profile, kind, shape = query_norm.PROFILE, "query_norm", [1, query_norm.WIDTH]
        witness, output_dtype = "query_rms", "bf16"
        size = gamma_bytes = query_norm.GAMMA_BYTES
    else:
        profile, kind, shape = lm_head.NORM, "output_norm", [4, lm_head.HIDDEN]
        witness, output_dtype = "output_head_norm", "fp32"
        size, gamma_bytes = 8 * lm_head.HIDDEN + 16, lm_head.GAMMA_BYTES
    workspace = profile[3] - gamma_bytes
    (finished,) = rows[name + ".ready"]
    (writer,) = (ops[i] for i in finished["deps"])
    (stage,) = (ops[i] for i in writer["deps"])
    (reader,) = (ops[i] for i in stage["deps"])
    (inputs,) = (ops[i] for i in reader["deps"])
    (room,) = rows[name + ".reserve"]
    if is_query:
        (projected,) = (
            rows["attention.q_a"]
            if rows["attention.q_a"][0].get("dense_projection")
            else rows["attention.q_a.tp_join"]
        )
        if room["deps"] != [projected["id"]]:
            raise ValueError("query normalization lost its gathered input")
        if not packed_consumers:
            (publish_read,) = rows[name + ".publish_read"]
            (publish,) = rows[name + ".multicast"]
            root = owner * 160
            if (
                publish_read["deps"] != [finished["id"]]
                or publish_read["bytes"] != size
                or publish["deps"] != [publish_read["id"]]
                or publish["bytes"] != size
                or publish["src"] != root
                or publish["destinations"]
                != [root + i // 34 * 40 + i % 34 for i in range(1, 136)]
                or any(
                    op["deps"] != [publish["id"]]
                    for family in (
                        "attention.q_b.operand",
                        "index.q_projection.operand",
                    )
                    for op in rows.get(family, ())
                )
            ):
                raise ValueError(
                    "query normalization lost its gathered input or its publication"
                )
    else:
        residual, mix = (ops[i] for i in room["deps"])
        if (
            residual["name"] not in ("mhc.ffn.post", "mhc.ffn.post.ready")
            or residual["layer"] != 39
            or mix["name"] not in ("mhc.ffn.sinkhorn", "mhc.ffn.sinkhorn.sram_write")
            or mix["layer"] != 39
        ):
            raise ValueError("output normalization lost its final-layer input streams")
    if (
        placement["mapping"] != lm_head.GAMMA_LAYOUT
        or placement["planned_bytes"] != gamma_bytes
        or placement["storage_dtype"] != "BF16"
        or placement["owner_core"] != 0
        or placement["owner_offset"] + gamma_bytes > weight_limits[owner, 0]
        or reader["tensor"] != placement["tensor_id"]
        or reader["gamma_offset"] != placement["owner_offset"]
        or stage["kind"] != kind
        or stage["name"] != name
        or stage["shape"] != shape
        or stage["dtype"] != "bf16"
        or stage["output_dtype"] != output_dtype
        or stage["layout"] != "contiguous"
        or stage["local_witness"] != witness
        or inputs["name"] != name + ".input_store"
        or inputs["kind"] != "sram"
        or inputs["bytes"] != size
        or inputs["deps"] != [room.get("code_ready_op", room["id"])]
        or room["kind"] != "reserve"
        or finished["kind"] != "release"
        or room["bytes"] != workspace
        or room["reservation_bytes_per_core"] != workspace
        or any(
            op["buffer_id"] != room["buffer_id"]
            for op in (inputs, reader, writer, finished)
        )
        or any(
            (op["card"], op["core"], op["cores"]) != (owner, 0, 1)
            for op in (room, inputs, reader, stage, writer, finished)
        )
    ):
        raise ValueError(f"{name} lost its inputs, gamma or writeback")
    for node, beats in zip((reader, writer), profile[:2], strict=True):
        if (
            node["kind"] != "sram"
            or node["segments"] != 1
            or node["sram_beats"] != [list(row) for row in beats]
            or node["bytes"] != beat_bytes(beats)
            or node["sram_traffic_class"] != kind
        ):
            raise ValueError(f"{name} lost its native SRAM service")


def check_token_selection(rows, ops, layout, bindings, owner):
    (lm,) = rows["lm_head"]
    (final,) = rows["token.select"]
    (root,) = rows["token.select.merge.reserve"]
    (merge,) = rows["token.select.merge"]
    (written,) = rows["token.select.merge.sram_write"]
    stores = rows["token.select.candidate_store"]
    scope = (owner, 0, 1)
    if (
        lm.get("tp_tensor") != "head.weight"
        or root["deps"] != [lm["id"]]
        or final["deps"] != [written["id"]]
        or final["kind"] != "release"
        or [
            node["candidate_slot"]
            for node in sorted(stores, key=lambda op: op["candidate_slot"])
        ]
        != list(range(greedy.LANES))
        or any(
            (node["card"], node["core"], node["cores"]) != scope
            for node in (root, merge, *stores, final)
        )
        or len(rows["token.select.pair_read"]) != greedy.LANES
        or len(rows["token.select.pair_send"]) != greedy.LANES - 1
    ):
        raise ValueError(
            "token selection lost an LM shard, candidate or publication dependency"
        )

    def check_kernel(
        hold, read, stage, write, release, width, first, count, witness, dtype
    ):
        rd, wr, _, scratch = greedy.PROFILES[width]
        buffer = hold["buffer_id"]
        if (
            hold["kind"] != "reserve"
            or hold["bytes"] != scratch * count
            or hold["reservation_bytes_per_core"] != scratch
            or stage["kind"] != "token_argmax"
            or stage["shape"] != [1, width]
            or stage["dtype"] != "fp32"
            or stage["output_dtype"] != dtype
            or stage["layout"] != "contiguous"
            or not stage["per_core_work"]
            or stage["local_witness"] != witness
            or witness not in bindings[stage["name"]]["templates"]
            or stage["deps"] != [read["id"]]
            or write["deps"] != [stage["id"]]
            or release["deps"] != [write["id"]]
            or release["kind"] != "release"
            or any(
                (node["card"], node["core"], node["cores"]) != (owner, first, count)
                for node in (hold, read, stage, write, release)
            )
            or any(node["buffer_id"] != buffer for node in (read, write, release))
        ):
            raise ValueError("token kernel window differs from its certified layout")
        for op, beats in ((read, rd), (write, wr)):
            if (
                op["kind"] != "sram"
                or op["segments"] != count
                or op["sram_beats"] != [list(row) for row in beats]
                or op["bytes"] != count * beat_bytes(beats)
                or op["sram_traffic_class"] != "token_selection"
            ):
                raise ValueError("token kernel did not charge its local SRAM service")

    for shard_id, stage, written_pair, done in zip(
        lm["deps"],
        rows["token.select.shard"],
        rows["token.select.shard.sram_write"],
        rows["token.select.shard.release"],
        strict=True,
    ):
        lm_shard = ops[shard_id]
        first, count = lm_shard["core"], lm_shard["cores"]
        (reader,) = (ops[i] for i in stage["deps"])
        (published,) = (ops[i] for i in reader["deps"])
        if lm["ir_key"] == "lm_head_logical":
            width = lm_shard["tp_columns_per_core_ready"]
            room = published
        else:
            width = lm_shard["tp_columns_per_core"]
            (room,) = (ops[i] for i in published["deps"])
            if (
                published["kind"] != "sram"
                or published["name"] != "token.select.logits_write"
                or (published["card"], published["core"], published["cores"])
                != (owner, first, count)
                or published["buffer_id"] != room["buffer_id"]
                or published["dtype"] != "fp32"
                or published["bytes"] != width * count * 4
                or published["segments"] != count
            ):
                raise ValueError("token shard consumed a mismapped LM logits vector")
        if room["deps"] != [shard_id]:
            raise ValueError("token shard started before LM logits were ready")
        check_kernel(
            room,
            reader,
            stage,
            written_pair,
            done,
            width,
            first,
            count,
            f"token_shard_{width}",
            "fp32_pair",
        )
    root_router = owner * 160
    for store in stores:
        core = store["candidate_slot"]
        wire, reserve = (ops[i] for i in store["deps"])
        if core:
            if (
                wire["kind"] != "noc"
                or wire["name"] != "token.select.pair_send"
                or wire["bytes"] != greedy.PAIR_BYTES
                or wire["core"] != core
                or wire["src"] != root_router + (core // 34) * 40 + core % 34
                or wire["dst"] != root_router
            ):
                raise ValueError("token candidate followed the wrong NoC path")
            (fetch,) = (ops[i] for i in wire["deps"])
        else:
            fetch = wire
        (done,) = (ops[i] for i in fetch["deps"])
        if (
            reserve != root
            or store["buffer_id"] != root["buffer_id"]
            or store["kind"] != "sram"
            or store["bytes"] != greedy.PAIR_BYTES
            or store["segments"] != 2
            or store["source_core"] != core
            or store["first_token"] != (core - layout["first_core"]) % greedy.LANES
            or fetch["kind"] != "sram"
            or fetch["name"] != "token.select.pair_read"
            or fetch["bytes"] != greedy.PAIR_BYTES
            or (fetch["card"], fetch["core"], fetch["cores"]) != (owner, core, 1)
            or done["name"] != "token.select.shard.release"
            or done["card"] != owner
            or not done["core"] <= core < done["core"] + done["cores"]
        ):
            raise ValueError(
                "token candidate slot differs from its cyclic vocabulary ownership"
            )
    (reader,) = (ops[i] for i in merge["deps"])
    if reader["deps"] != [store["id"] for store in stores]:
        raise ValueError("token owner started without all candidates")
    check_kernel(
        root, reader, merge, written, final, greedy.LANES, 0, 1, "token_merge", "int32"
    )


def inspect(bundle, *, plan=None):
    from .driver import load

    bundle = Path(bundle)
    # Frequency-table helpers are standalone frontend modules. Verification in
    # a fresh process must not depend on export having installed their path.
    frontend = str(Path(__file__).resolve().parents[1] / "frontend")
    if frontend not in sys.path:
        sys.path.insert(0, frontend)
    # The all/verify driver has already loaded and authenticated this bundle.
    # Reuse its graph instead of retaining two full expanded decode plans.
    if plan is None:
        plan = load(bundle)
    from .engram_code_validation import inspect as inspect_code

    code_check = inspect_code(
        plan,
        (
            json.loads((bundle / "memory_report.json").read_text())
            if plan.get("engram_code_residency")
            else {}
        ),
    )
    from .dense_code_validation import inspect as inspect_dense_code

    dense_code_check = inspect_dense_code(
        plan,
        (
            json.loads((bundle / "memory_report.json").read_text())
            if plan.get("dense_code_residency")
            else {}
        ),
    )
    from .owner_code import inspect as inspect_owner_code

    owner_code_check = inspect_owner_code(
        plan,
        (
            json.loads((bundle / "memory_report.json").read_text())
            if plan.get("owner_code_residency")
            else {}
        ),
    )
    mhc_owner_code_check = inspect_owner_code(
        plan,
        (
            json.loads((bundle / "memory_report.json").read_text())
            if plan.get("mhc_owner_code_residency")
            else {}
        ),
        "mhc_owner",
    )
    from .mhc_code_validation import inspect as inspect_mhc_code

    mhc_code_check = inspect_mhc_code(
        plan,
        (
            json.loads((bundle / "memory_report.json").read_text())
            if plan.get("mhc_code_residency")
            else {}
        ),
        (
            {
                r["tensor_id"]: r
                for r in json.loads((bundle / "tensor_placement.json").read_text())
            }
            if plan.get("mhc_code_residency")
            else {}
        ),
    )
    decisions = json.loads((bundle / "decisions.json").read_text())
    if (
        hashlib.sha256((bundle / "decisions.json").read_bytes()).hexdigest()
        != plan["decision_sha256"]
    ):
        raise ValueError("plan refers to different decisions")
    d = {(e["request_id"], e["step"], e["layer"]): e for e in decisions["layers"]}
    streams = defaultdict(lambda: defaultdict(list))
    catalog = json.loads((bundle / "ir_catalog.json").read_text())
    ops = {op["id"]: op for op in plan["operations"]}
    swiglu_model = plan.get("swiglu_lane_model")
    if swiglu_model not in (None, SWIGLU_MODEL):
        raise ValueError("unknown SwiGLU lane model")
    lane_acts = check_swiglu_lanes(ops, swiglu_model)
    combine_model = plan.get("moe_combine_model")
    if combine_model not in (None, moe_combine.MODEL):
        raise ValueError("unknown expert combine model")
    token_model = plan.get("token_selection_model")
    if token_model not in (None, greedy.MODEL):
        raise ValueError("unknown cyclic token selection model")
    lm_model = plan.get("lm_head_model")
    if lm_model not in (None, lm_head.MODEL):
        raise ValueError("unknown LM head model")
    pack_model = plan.get("activation_pack_model")
    if pack_model not in (None, activation_pack.MODEL) or (
        pack_model and not plan.get("query_norm_model")
    ):
        raise ValueError("unknown or disconnected activation pack model")
    query_model = plan.get("query_norm_model")
    if query_model not in (None, query_norm.MODEL):
        raise ValueError("unknown query RMSNorm model")
    rope_model = plan.get("rope_model")
    if rope_model not in (None, rope.MODEL):
        raise ValueError("unknown RoPE model")
    window_model = plan.get("window_model")
    if window_model not in (None, window.MODEL) or window_model and not rope_model:
        raise ValueError("unknown or disconnected packed SWA model")
    window_reads = {}
    kv_unpack_model = plan.get("kv_unpack_model")
    if (
        kv_unpack_model not in (None, kv_unpack.MODEL)
        or kv_unpack_model
        and not window_model
    ):
        raise ValueError("unknown or disconnected selected KV decode model")
    index_pack_model = plan.get("index_pack_model")
    dense_model = plan.get("dense_projection_model")
    if (
        dense_model not in (None, dense_projection.MODEL)
        or dense_model
        and not index_pack_model
    ):
        raise ValueError("unknown or disconnected dense projection model")
    if (
        index_pack_model not in (None, index_pack.MODEL)
        or index_pack_model
        and not window_model
    ):
        raise ValueError("unknown or disconnected index/source pack model")
    if rope_model and plan["hardware"].get("source_rope_constants"):
        from index_pack_graph import source_frequency_table

        constants = plan["hardware"]["source_rope_constants"]
        if (
            constants["bytes_per_core"] != plan["decode_steps"] * 256
            or constants["offset"] + constants["bytes_per_core"]
            != plan["hardware"]["memory_plan"]["per_core_code_bytes"]
            or (bundle / constants["path"]).read_bytes()
            != source_frequency_table(
                plan["context_len"], plan["decode_steps"], plan["parameter_shapes"]
            )
        ):
            raise ValueError("compressed group frequency table or capacity differs")
    if rope_model:
        from rope_graph import frequency_table

        constants = plan["hardware"]["rope_constants"]
        size = 2 * plan["decode_steps"] * rope.FREQUENCY_BYTES
        if (
            constants["bytes_per_core"] != size
            or constants["offset"] + size
            != (
                plan["hardware"]["source_rope_constants"]["offset"]
                if plan["hardware"].get("source_rope_constants")
                else plan["hardware"]["memory_plan"]["per_core_code_bytes"]
            )
            or (bundle / constants["path"]).read_bytes()
            != frequency_table(
                plan["context_len"], plan["decode_steps"], plan["parameter_shapes"]
            )
        ):
            raise ValueError("RoPE precomputed constants or capacity differ")
    norm_model = plan.get("output_norm_model")
    if norm_model not in (None, lm_head.NORM_MODEL):
        raise ValueError("unknown output normalization model")
    mhc_model = plan.get("mhc_stream_model")
    if mhc_model not in (None, mhc_streams.MODEL) or (
        mhc_model and not plan.get("local_mhc_engram_model")
    ):
        raise ValueError("unknown or disconnected mHC stream profile")
    users = Counter(parent for op in ops.values() for parent in op["deps"])
    compressor_model = plan.get("compressor_native_model")
    if compressor_model not in (None, compressor_native.MODEL):
        raise ValueError("unknown compressor profile")
    projection_model = plan.get("index_projection_model")
    if projection_model not in (None, index_projection.MODEL) or (
        projection_model and not (compressor_model and plan.get("index_native_model"))
    ):
        raise ValueError("unknown or disconnected index projection profile")
    joins = [op for op in ops.values() if "tp_tensor" in op]
    router_model = plan.get("resident_router_model")
    if router_model not in (None, ROUTER_MODEL):
        raise ValueError("unknown resident router model")
    cast_model = plan.get("router_cast_service_model")
    if cast_model not in (None, CAST_MODEL) or (cast_model and not router_model):
        raise ValueError("unknown router widening service model")
    panel_model = plan.get("router_panel_service_model")
    if panel_model not in (None, PANEL_MODEL) or (panel_model and not cast_model):
        raise ValueError("unknown router split-panel service model")
    owner_model = plan.get("router_owner_service_model")
    if owner_model not in (None, ROUTER_OWNER_MODEL) or (
        owner_model and not panel_model
    ):
        raise ValueError("unknown router owner service model")
    router_memory = plan.get("router_memory_policy", SINGLE_WRITE)
    if (
        router_memory not in (SINGLE_WRITE, SSM_REFERENCE, SSM_LOCAL)
        or router_memory != plan["hardware"].get("router_memory_policy", SINGLE_WRITE)
        or (router_memory == SSM_REFERENCE and not owner_model)
        or (router_memory == SSM_LOCAL and router_model and not owner_model)
        or plan.get("router_local_model")
        != (ROUTER_CORE_MODEL if router_memory == SSM_LOCAL and owner_model else None)
    ):
        raise ValueError("sealed router memory policy disagrees with its configuration")
    placements = {}
    weight_limits = {}
    engram_plan = plan.get("engram_endpoint_transport")
    unpack_profile = plan.get("engram_unpack_model")
    if unpack_profile not in (None, engram_unpack.MODEL) or (
        unpack_profile and not engram_plan
    ):
        raise ValueError("unsupported or disconnected Engram unpack profile")
    packed_engram = plan.get("engram_packed_wkv")
    panel_model = plan.get("engram_panel_model")
    if panel_model not in (None, engram_panel.MODEL) or (
        panel_model and not packed_engram
    ):
        raise ValueError("unknown or disconnected Engram panel profile")
    if plan.get("engram_band_context_model") not in (
        None,
        engram_panel.CONTEXT_MODEL,
    ) or (plan.get("engram_band_context_model") and not panel_model):
        raise ValueError("unknown or disconnected continuous Engram profile")
    gate_model = plan.get("engram_gate_model")
    if gate_model not in (None, engram_gate.MODEL) or (
        gate_model and not packed_engram
    ):
        raise ValueError("unknown or disconnected Engram gate profile")
    if (
        joins
        or packed_engram
        or router_model
        or norm_model
        or query_model
        or window_model
    ):
        weight_limits = {
            (row["card"], row["logical_core"] % 136): row["weight_bytes"]
            for row in json.loads((bundle / "memory_report.json").read_text())[
                "per_core"
            ]
        }
    if (
        joins
        or engram_plan
        or router_model
        or norm_model
        or query_model
        or window_model
    ):
        keys = {op["tp_tensor"] for op in joins}
        if dense_model:
            keys.update(
                dense_projection.tensor_id(name, layer, part)
                for name in dense_projection.ROLES
                for layer in range(40)
                for part in ("weight", "scale")
            )
        if query_model:
            keys.update(f"layers.{i}.attn.q_norm.weight" for i in range(40))
        if index_pack_model:
            keys.update(
                f"layers.{i}.attn.indexer.k_norm.weight"
                for i in compressor_native.SOURCE_LAYERS
            )
        if window_model:
            keys.update(f"layers.{i}.attn.kv_norm.weight" for i in range(40))
        if norm_model:
            keys.add("norm.weight")
        if compressor_model:
            keys.update(
                f"layers.{source}.attn.compressor.norm.weight"
                for source in compressor_native.SOURCE_LAYERS
            )
        if mhc_model:
            keys.update(
                f"layers.{layer}.{branch}_norm.weight"
                for layer in range(40)
                for branch in ("attn", "ffn")
            )
        if router_model:
            keys.update(
                f"layers.{layer}.ffn.gate.{part}"
                for layer in range(40)
                for part in ("weight", "bias")
            )
        if engram_plan:
            keys.update(
                f"layers.{layer}.engram.embed.{part}"
                for layer in plan["parameter_shapes"]["engram_layer_ids"]
                for part in ("weight", "scale")
            )
        if gate_model:
            keys.update(
                f"layers.{layer}.engram.{part}_weight"
                for layer in plan["parameter_shapes"]["engram_layer_ids"]
                for part in ("q", "k")
            )
        if packed_engram:
            keys.update(
                f"layers.{layer}.engram.wkv.{part}"
                for layer in plan["parameter_shapes"]["engram_layer_ids"]
                for part in ("weight", "scale")
            )
        placements = {
            row["tensor_id"]: row
            for row in json.loads((bundle / "tensor_placement.json").read_text())
            if row["tensor_id"] in keys
        }
    if window_model:
        window_validation.memory(
            json.loads((bundle / "memory_report.json").read_text()),
            plan["batch_size"],
            placements,
        )
    shards_seen = set()
    matrix_count = 0
    for op in plan["operations"]:
        streams[op["request"], op["step"], op["layer"]][op["name"]].append(op)
        if "tp_tensor" in op or (
            op["kind"] in ("gemm", "router_panel_cube")
            and "tp_columns_per_core" not in op
        ):
            left, right = catalog[op["ir_key"]]["logical_input_shapes"]
            if left[1] != right[0] or op["shape"] != [left[0], left[1], right[1]]:
                raise ValueError("plan differs from parsed PyPTO contraction")
            matrix_count += 1
        if "tp_tensor" not in op:
            continue
        m, k, ncols = op["shape"]
        layout = resident_layout(
            placements,
            op["name"],
            op["layer"],
            op["shape"],
            op["dtype"],
            plan["cost_parameters"]["core_model"],
        )
        if (
            layout is None
            or op["tp_tensor"] != layout["tensor_id"]
            or op["kind"] != "barrier"
        ):
            raise ValueError("TP join has no matching resident matrix layout")
        if lm_model and op["name"] == "lm_head":
            shards_seen.update(check_lm_head(op, ops, layout, weight_limits))
            continue
        if mhc_model and op.get("native_mhc_projection"):
            shards_seen.update(
                check_mhc_projection(op, ops, layout, weight_limits, users)
            )
            continue
        if (compressor_model and op.get("native_compressor_projection")) or (
            projection_model and op.get("native_index_projection")
        ):
            shards_seen.update(
                compressor_validation.projection(op, ops, layout, weight_limits)
            )
            continue
        if projection_model and op["name"] in index_projection.ROLES:
            raise ValueError("indexer projection lacks its native lane and publication")
        ranges = []
        upstream = None
        for shard_id in op["deps"]:
            shard = ops[shard_id]
            count = shard["cores"]
            cols = shard["tp_columns_per_core"]
            (read_id,) = shard["deps"]
            load = ops[read_id]
            if (
                shard_id in shards_seen
                or shard["kind"] != "gemm"
                or shard["shape"] != [m, k, cols]
                or shard["card"] != op["card"]
                or shard["dtype"] != op["dtype"]
                or load["kind"] != "sram"
                or load["tensor"] != op["tp_tensor"]
                or load["card"] != shard["card"]
                or load["core"] != shard["core"]
                or load["cores"] != count
                or load["segments"] != count
                or load["bytes"] != count * cols * layout["row_bytes"]
            ):
                raise ValueError("TP shard placement or operand dependency differs")
            if any(
                layout["core_offsets"][core] + cols * layout["row_bytes"]
                > weight_limits[shard["card"], core]
                for core in range(shard["core"], shard["core"] + count)
            ):
                raise ValueError("TP weight read exceeds resident per-core allocation")
            if upstream is not None and upstream != load["deps"]:
                raise ValueError("TP shards use different activation predecessors")
            upstream = load["deps"]
            shards_seen.add(shard_id)
            ranges.append((shard["core"], count, cols))
        if ranges != list(cyclic_runs(ncols, layout["first_core"])):
            raise ValueError("TP splits differ from audited cyclic output rows")
    if shards_seen != {op["id"] for op in ops.values() if "tp_columns_per_core" in op}:
        raise ValueError("unjoined TP shard")
    if mhc_model:
        check_mhc_owner(
            ops,
            streams,
            placements,
            weight_limits,
            users,
            continuous=bool(plan.get("mhc_continuous_model")),
        )
    if compressor_model:
        memory = json.loads((bundle / "memory_report.json").read_text())
        capacities = {
            row["card"]: row["compressor_state_bytes"]
            for row in memory["per_core"]
            if row["logical_core"] % 136 == 0
        }
        compressor_validation.state(
            plan, ops, streams, placements, weight_limits, capacities
        )
    index_model = plan.get("index_native_model")
    if index_model not in (None, index_native.MODEL):
        raise ValueError("unknown index native profile")
    if index_model:
        memory = json.loads((bundle / "memory_report.json").read_text())
        index_capacities = {
            row["card"]: row["index_candidate_state_bytes"]
            for row in memory["per_core"]
            if row["logical_core"] % 136 == 0
        }
        index_validation.inspect(plan, ops, streams, d, placements, index_capacities)
    attention_count = 0
    attention_profiled = 0
    attention_scratch = 0
    online = plan.get("online_attention_model") == ATTENTION_MODEL
    attention_sram = plan.get("online_attention_sram_model")
    if attention_sram not in (None, ATTENTION_SRAM_MODEL) or (
        attention_sram
        and (not online or not plan["hardware"].get("attention_sram_service"))
    ):
        raise ValueError("unknown or disabled attention SRAM profile")
    stream_model = plan.get("streamed_attention_model")
    if stream_model not in (None, STREAMED_ATTENTION_MODEL) or (
        stream_model and not attention_sram
    ):
        raise ValueError("unknown or disabled streamed attention profile")
    packed_stats = {}
    if (
        online
        or engram_plan
        or plan.get("packed_expert_model")
        or plan.get("local_mhc_engram_model")
        or token_model
        or lm_model
        or norm_model
    ):
        bindings = json.loads((bundle / "composites/bindings.json").read_text())
    local_core_count = check_local_operators(
        plan,
        ops,
        {**decisions, "layers_by_key": d},
        bindings["bindings"] if plan.get("local_mhc_engram_model") else {},
    )
    if lm_model and set(bindings["bindings"]["lm_head.shard"]["templates"]) != {
        f"lm_head_{width}" for width in lm_head.PROFILES
    }:
        raise ValueError("LM head lacks a native PyPTO witness for a vocabulary width")
    if combine_model and (
        "moe_owner_combine" not in bindings["bindings"]["moe.combine"]["templates"]
        or moe_combine.OUTPUT_BYTES
        > plan["hardware"]["memory_plan"]["per_core_workspace_bytes"]
    ):
        raise ValueError("combine has no IR binding or output workspace")
    if plan.get("packed_expert_model") or packed_engram:
        packed_stats = check_packed_experts(
            plan, ops, bindings, placements, weight_limits
        )
    if (
        engram_plan
        and "engram_fp8_rows"
        not in bindings["bindings"]["engram.rows_unpack"]["templates"]
    ):
        raise ValueError("Engram unpack has no PyPTO witness")
    if online:
        for op in ops.values():
            if "attention_phase" in op and (
                op["attention_witness"] not in bindings["catalog"]
                or op["attention_witness"]
                not in bindings["bindings"][op["name"]]["templates"]
            ):
                raise ValueError("online attention phase has no matching PyPTO witness")
    n = 0
    engram_ports = 0
    for r in range(plan["batch_size"]):
        prior = None
        for s in range(plan["decode_steps"]):
            pos = plan["context_len"] + s
            (emb,) = streams[r, s, -1]["embedding"]
            token = (
                decisions["initial_tokens"][r]
                if s == 0
                else decisions["tokens"][r][s - 1]
            )
            if (
                emb["deps"] != ([] if prior is None else [prior])
                or emb["token"] != token
            ):
                raise ValueError("token feedback mismatch")
            selected = []
            for layer in range(40):
                rows = streams[r, s, layer]
                if dense_model:
                    dense_projection_validation.check(
                        rows, ops, plan, r, layer, placements, weight_limits
                    )
                if index_pack_model:
                    index_pack_validation.check(
                        rows, ops, plan, r, s, layer, placements, weight_limits
                    )
                if window_model:
                    window_reads[r, layer] = window_validation.check(
                        rows,
                        ops,
                        r,
                        layer,
                        pos,
                        s,
                        placements[f"layers.{layer}.attn.kv_norm.weight"],
                        plan["hardware"]["rope_constants"],
                        window_reads.get((r, layer)),
                    )
                if rope_model:
                    rope.check(
                        rows,
                        ops,
                        r % 8,
                        s,
                        layer >= 2,
                        plan["hardware"]["rope_constants"],
                    )
                if pack_model:
                    ratio = plan["parameter_shapes"]["compress_ratios"][layer]
                    indexed = (
                        layer in plan["parameter_shapes"]["index_source_layers"]
                        and (pos + 1) // max(1, ratio) > 0
                    )
                    activation_pack.check(rows, ops, r % 8, indexed)
                if query_model:
                    check_owner_norm(
                        rows,
                        ops,
                        placements[f"layers.{layer}.attn.q_norm.weight"],
                        weight_limits,
                        r % 8,
                        "attention.q_norm",
                        packed_consumers=bool(pack_model),
                    )
                source = next((v for v in (20, 14, 8, 2) if v <= layer), None)
                decision = d[r, s, layer]
                if router_model:
                    check_resident_router(
                        rows,
                        placements,
                        weight_limits,
                        plan["parameter_shapes"]["dim"],
                        plan["parameter_shapes"]["n_routed_experts"],
                        layer,
                        cast_model,
                        panel_model,
                        owner_model,
                        router_memory == SSM_REFERENCE,
                        router_memory == SSM_LOCAL,
                        plan["hardware"].get("sram_first_ticks", SRAM_FIRST_TICKS),
                    )
                if (
                    engram_plan
                    and layer in plan["parameter_shapes"]["engram_layer_ids"]
                ):
                    engram_ports += check_engram(
                        rows,
                        ops,
                        decision,
                        placements,
                        plan["parameter_shapes"]["engram_head_dim"],
                        plan["hardware"]["memory_plan"]["per_core_workspace_bytes"],
                        unpack_profile,
                        weight_limits,
                    )
                    (wkv,) = rows["engram.wkv"]
                    if bool(wkv.get("native_engram_bands")) != bool(panel_model):
                        raise ValueError(
                            "Engram projection band differs from the sealed profile"
                        )
                    if wkv.get("native_engram_context") != plan.get(
                        "engram_band_context_model"
                    ):
                        raise ValueError(
                            "Engram band entry context differs from the sealed profile"
                        )
                    if gate_model:
                        (acquire,) = rows["engram.normalized_gate.reserve"]
                        previous = streams[r, s, layer - 1]
                        (residual,) = (
                            previous.get("mhc.ffn.post.ready")
                            or previous["mhc.ffn.post"]
                        )
                        (projection,) = rows["engram.wkv.stage_release"]
                        if acquire["deps"] != [residual["id"], projection["id"]]:
                            raise ValueError(
                                "Engram gate lost the current residual or projection"
                            )
                        (stage,) = rows["engram.normalized_gate"]
                        check_engram_gate(
                            rows, ops, stage, r % 8, layer, placements, weight_limits
                        )
                ratio = 0 if source is None else 1 if source == 20 else 2
                valid = (pos + 1) // ratio if ratio else 0
                for field, expected in (
                    ("kv_valid", valid),
                    ("kv_version", valid),
                    ("kv_source", source),
                    ("ring_position", pos % 128),
                ):
                    if decision.get(field, expected) != expected:
                        raise ValueError("KV source/version differs")
                if layer in (2, 8, 14, 20, 24, 28, 32, 36):
                    selected = decision["selected_kv"]
                elif selected != decision["selected_kv"]:
                    raise ValueError("KV selection differs from source")
                written = rows["kv.append"]
                if bool(written) != (layer == source and (pos + 1) % ratio == 0):
                    raise ValueError("compressed append boundary")
                if written and (
                    written[0]["version"] != valid or written[0]["source"] != source
                ):
                    raise ValueError("wrong compressed version or source")
                if len(rows["index.full_scan"]) != int(
                    valid > 0 and layer in (2, 8, 14, 20, 24, 28, 32, 36)
                ):
                    raise ValueError("index source repeated or missing")
                if rows["swa.append"][0]["ring_position"] != pos % 128:
                    raise ValueError("SWA ring index")
                if online:
                    if (
                        kv_unpack_model
                        and selected
                        and len(selected) in kv_unpack.PROFILES
                    ):
                        kv_unpack.check(rows, ops, selected, r % 8)
                    count, scratch, profiled = check_online_attention(
                        rows,
                        ops,
                        selected,
                        pos,
                        plan["parameter_shapes"],
                        plan["hardware"]["memory_plan"]["per_core_workspace_bytes"],
                        attention_sram,
                        stream_model,
                        rope_model,
                        window_model,
                        kv_unpack_model,
                    )
                    attention_count += count
                    attention_profiled += profiled
                    attention_scratch = max(attention_scratch, scratch)
                ranks = sorted(rows["ep.dispatch"], key=lambda op: op["rank"])
                if [o["rank"] for o in ranks] != list(range(6)) or [
                    o["expert_id"] for o in ranks
                ] != decision["experts"]:
                    raise ValueError("EP dispatch ranks or IDs")
                if any(
                    o["weight"] != w or o["dst_card"] != o["expert_id"] % 8
                    for o, w in zip(ranks, decision["weights"], strict=True)
                ):
                    raise ValueError("EP owner/weight")
                if len(rows["ep.combine_return"]) != 6 or len(rows["shared.w2"]) != 1:
                    raise ValueError("expert return count")
                (combine,) = rows["moe.combine"]
                if combine_model:
                    check_moe_combine(rows, ops, combine, decision["experts"], r % 8)
                elif combine["kind"] != "reduction" or {
                    e["id"] for e in rows["ep.combine_return"] + rows["shared.w2"]
                } != set(combine["deps"]):
                    raise ValueError("combine contributions differ")
                n += 1
            (last,) = streams[r, s, 40]["token.select"]
            if norm_model:
                check_owner_norm(
                    streams[r, s, 40],
                    ops,
                    placements["norm.weight"],
                    weight_limits,
                    r % 8,
                    "output.hc_pre_norm",
                )
            if token_model:
                check_token_selection(
                    streams[r, s, 40],
                    ops,
                    placements["head.weight"],
                    bindings["bindings"],
                    r % 8,
                )
            elif last["kind"] != "topk":
                raise ValueError("token selection changed without a declared profile")
            if last["token"] != decisions["tokens"][r][s]:
                raise ValueError("wrong next token")
            prior = last["id"]
    return {
        "requests": plan["batch_size"],
        "steps": plan["decode_steps"],
        "layer_instances": n,
        "dispatch_contributions": 6 * n,
        "matmul_shapes_from_ir": matrix_count,
        "resident_tp_joins": len(joins),
        "resident_tp_shards": len(shards_seen),
        "resident_router_instances": n if router_model else 0,
        "calibrated_router_cast_instances": n if cast_model else 0,
        "calibrated_router_panel_instances": n if panel_model else 0,
        "calibrated_router_owner_instances": n if owner_model else 0,
        "router_memory_policy": router_memory,
        **packed_stats,
        "online_attention_phases": attention_count,
        "profiled_online_attention_phases": attention_profiled,
        "profiled_swiglu_lane_groups": lane_acts,
        "profiled_moe_combine_instances": n if combine_model else 0,
        "profiled_token_selection_instances": (
            plan["batch_size"] * plan["decode_steps"] if token_model else 0
        ),
        "profiled_compressor_native_groups": sum(
            op["kind"] == "compressor_core" for op in ops.values()
        ),
        "profiled_engram_unpack_instances": (
            2 * plan["batch_size"] * plan["decode_steps"] if unpack_profile else 0
        ),
        "profiled_local_mhc_engram_instances": local_core_count,
        "online_attention_scratch_bound_per_core_bytes": attention_scratch,
        "engram_controller_requests": engram_ports,
        **({"code_residency": code_check} if plan.get("engram_code_residency") else {}),
        **(
            {"mhc_code_residency": mhc_code_check}
            if plan.get("mhc_code_residency")
            else {}
        ),
        **(
            {"dense_code_residency": dense_code_check}
            if plan.get("dense_code_residency")
            else {}
        ),
        **(
            {"mhc_owner_code_residency": mhc_owner_code_check}
            if plan.get("mhc_owner_code_residency")
            else {}
        ),
        **(
            {"owner_code_residency": owner_code_check}
            if plan.get("owner_code_residency")
            else {}
        ),
        "checked": "IR matrix shapes, gated token feedback, KV source/versions, SWA ring, source-only index, EP ranks/weights/owner and combine inputs",
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = inspect(args.bundle)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
