"""Intrinsic stage costs. All time is in ticks of 1/66 ns; no queue wait in cache."""

from functools import lru_cache
from math import prod, ceil, log2
from typing import NamedTuple

from . import (
    activation_pack,
    index_pack,
    dense_projection,
    index_projection,
    kv_unpack,
    query_norm,
    rope,
    window,
)
from .attention import local_service, tail_cube_cycles, vector_cycles
from .bf16_cast import cast_geometry, tcvt_cycles, transport_cycles
from .packed import N_TILE, k_tiles, vector_cycles as packed_vector_cycles
from .packed import LOCAL_PACKED_MODEL, local_packed_service
from .router_core import LOCAL_ROUTER_CALIBRATION, ROUTER_CORE_MODEL
from .router_panel import PANEL_CUBE_CYCLES_PER_K, panel_tiles
from .router_rank import OWNER_PHASES
from .swiglu import LANES
from . import (
    compressor_native,
    engram_gate,
    engram_panel,
    engram_unpack,
    index_native,
    lm_head,
    mhc_streams,
    moe_combine,
    token_selection,
)
from .local_operators import (
    CONTINUOUS_MODEL,
    MODEL as LOCAL_CORE_MODEL,
    PROFILES as LOCAL_CORE_PROFILES,
)


def div(n, d):
    return (n + d - 1) // d


DEFAULT = {
    "tile_m": 16,
    "tile_n": 16,
    "tile_k": 16,
    "cube_setup": 12,
    "cube_tail": 4,
    "cube_ii": 1,
    "fp8_k_multiplier": 2,
    "fp8_n_multiplier": 2,
    "fp4_k_multiplier": 4,
    "fp4_n_multiplier": 2,
    "fp32_ii": 2,
    "vec_width": 32,
    "vec_latency": 6,
    "vec_ii": 1,
    "core_period": 40,
}


SSM_MODEL = "ssm-single-pe-v1"
SSM_K_TILE = {"fp32": 8, "bf16": 16, "fp8": 32}


class Cost(NamedTuple):
    unit: str
    logical: int
    padded: int
    duration: int
    issue: int
    basis: str = "analytic"


def round_power2(d):
    return 1 << (d - 1).bit_length()


def cube_block(m, k, n, k_tile):
    """CUBE TMATMUL with a CELL output, in core cycles."""
    nt, kt = div(n, 4), div(k, k_tile)
    uops = div(m, 16) * nt * kt
    if m <= 16:
        cycles = 55 + 2 * uops + 4 * (kt - 1) + (nt == 1 and kt > 1)
        return cycles, max(1, cycles - 56)
    if kt == 1:
        return 58 + 2 * uops - (k < k_tile), uops
    cycles = 51 + 2 * uops + 8 * kt - 2 * nt
    return cycles, cycles - 60


def panel_sizes(length, limit):
    """Return at most two (physical dimension, count) pairs."""
    full, tail = divmod(length, limit)
    panels = [(limit, full)] if full else []
    if tail:
        panels.append((round_power2(tail), 1))
    return panels


def ssm_cube(shape, dtype, cores, groups, cycle):
    m, k, n = shape
    kt = SSM_K_TILE[dtype]
    kp, np = round_power2(k), round_power2(n)
    # Each native block has one PE and 32 KiB for its RHS tile here.
    if (
        cores == groups == 1
        and m <= 32
        and kp <= 256
        and np <= 128
        and kp * np <= 1024 * kt
    ):
        cycles, issue = cube_block(m, kp, np, kt)
        padded = div(m, 16) * 16 * div(kp, kt) * kt * div(np, 4) * 4
        return Cost(
            "CUBE", m * k * n, padded, cycles * cycle, issue * cycle, "ssm_cube"
        )

    # Compose bounded blocks for the slowest output shard. Shards keep K local
    # and use the exporter's 16-column TP alignment. No cross-block overlap
    # is assumed in this composed cost. External services remain plan events.
    row_groups = div(m, 32) * groups
    n_shards = min(div(n, 16), max(1, cores // row_groups))
    shard = min(n, div(div(n, 16), n_shards) * 16)
    # The native tiled lowering uses full K128 panels and a binary
    # decomposition of the K tail. N instead has a zero-padded final panel.
    full_k, tail_k = divmod(k, 128)
    ks = [(128, full_k)] if full_k else []
    ks.extend(
        (1 << bit, 1) for bit in range(tail_k.bit_length()) if tail_k & (1 << bit)
    )
    ns = panel_sizes(shard, 64)

    def row_panel_cycles(rows):
        return sum(
            kc * nc * cube_block(rows, kb, nb, kt)[0] for kb, kc in ks for nb, nc in ns
        )

    if cores == 1:
        full_m, tail_m = divmod(m, 32)
        cycles = groups * (
            full_m * row_panel_cycles(32) + (row_panel_cycles(tail_m) if tail_m else 0)
        )
    else:
        cycles = div(row_groups, cores) * row_panel_cycles(min(32, m))
    padded = (
        div(m, 16)
        * 16
        * groups
        * sum(count * div(dim, kt) * kt for dim, count in ks)
        * sum(count * div(dim, 4) * 4 for dim, count in panel_sizes(n, min(shard, 64)))
    )
    return Cost(
        "CUBE",
        m * k * n * groups,
        padded,
        cycles * cycle,
        cycles * cycle,
        "ssm_cube_composed",
    )


def ssm_vector(opcode, shape, cycle):
    if len(shape) != 2:
        return None
    rows, cols = shape
    waves = div(rows * cols, 32)
    if opcode in {"add", "mul"} and rows <= 16 and waves <= 33:
        issue = waves + (opcode == "mul" and waves >= 16)
        latency = 11 + issue
    elif (
        opcode in {"row_sum", "row_max"}
        and rows <= 16
        and 8 <= cols <= 256
        and cols & (cols - 1) == 0
    ):
        latency = 18 + div(35 * cols, 32)
        issue = latency - 11
    elif opcode == "exp" and rows <= 4 and waves <= 16:
        latency = 28 + 3 * waves
        issue = max(1, latency - 22)
    else:
        return None
    return Cost(
        "VEC", rows * cols, 32 * waves, cycle * latency, cycle * issue, "ssm_vector"
    )


@lru_cache(maxsize=8192)
def predict(
    kind, shape, dtype, cores, groups, k, layout, repeats, profile, opcode=None
):
    """Return intrinsic arithmetic work and timing for the selected profile."""
    p = dict(profile)
    cycle = p["core_period"]
    if kind == "barrier":
        return Cost("SYNC", 1, 1, cycle, cycle)
    if kind == "mhc_stream":
        shard = opcode == "mhc-coeff-shard"
        expected = (
            ((1, 4 * mhc_streams.HIDDEN, 1), "fp32", mhc_streams.SHARD_LAYOUT)
            if shard
            else ((4, mhc_streams.HIDDEN), "bf16", mhc_streams.LAYOUT)
        )
        if (shape, dtype, layout) != expected or (cores, groups) != (1, 1):
            raise ValueError("mHC lane differs from its SuperScalarModel profile")
        ticks = mhc_streams.PROFILES[opcode][2] * cycle
        work = prod(shape)
        return Cost(
            "CUBE" if shard else "VEC", work, work, ticks, ticks, mhc_streams.MODEL
        )
    if kind == "activation_pack":
        if (shape[:1], len(shape), dtype, cores, groups, layout) != (
            (1,),
            2,
            "bf16",
            1,
            1,
            "contiguous",
        ):
            raise ValueError(
                "FP8 activation pack geometry differs from native reference"
            )
        width = shape[1]
        ticks = activation_pack.PROFILES[width][2] * cycle
        return Cost("VEC", width, width, ticks, ticks, activation_pack.MODEL)
    if kind == "dense_projection":
        if (len(shape), shape[0], dtype, cores, groups, layout) != (
            3,
            1,
            opcode.split("-")[0],
            1,
            1,
            "K-major",
        ) or opcode != dense_projection.configuration(dtype, shape[1], shape[2]):
            raise ValueError("dense projection geometry differs from native reference")
        ticks = dense_projection.PROFILES[opcode][2] * cycle
        return Cost(
            "CORE", prod(shape), prod(shape), ticks, ticks, dense_projection.MODEL
        )
    if kind == "index_pack":
        if (shape, dtype, cores, groups, layout) != (
            tuple(index_pack.shape(opcode)),
            "bf16",
            1,
            1,
            "contiguous",
        ):
            raise ValueError("index/source pack geometry differs from native reference")
        ticks = index_pack.PROFILES[opcode][2] * cycle
        return Cost("VEC", prod(shape), prod(shape), ticks, ticks, index_pack.MODEL)
    if kind == "kv_unpack":
        rows = int(opcode)
        if (shape, dtype, cores, groups, layout) != (
            (rows, 512),
            "fp4",
            1,
            1,
            "contiguous",
        ):
            raise ValueError(
                "selected KV decode geometry differs from native reference"
            )
        ticks = kv_unpack.PROFILES[rows][2] * cycle
        return Cost("VEC", rows * 512, rows * 512, ticks, ticks, kv_unpack.MODEL)
    if kind == "window":
        if (shape, dtype, cores, groups, layout) != (
            tuple(window.shape(opcode)),
            "bf16" if opcode == "pack" else "fp8",
            1,
            1,
            "contiguous",
        ):
            raise ValueError("SWA kernel geometry differs from native reference")
        ticks = window.PROFILES[opcode][2] * cycle
        return Cost(
            "SPE" if opcode.startswith("append") else "VEC",
            prod(shape),
            prod(shape),
            ticks,
            ticks,
            window.MODEL,
        )
    if kind == "rope":
        if (shape, dtype, cores, groups, layout) != (
            (1, 512),
            "bf16",
            1,
            1,
            "contiguous",
        ):
            raise ValueError("RoPE geometry differs from the native head")
        ticks = rope.PROFILES[opcode][2] * cycle
        return Cost("VEC", 512, 512, ticks, ticks, rope.MODEL)
    if kind == "query_norm":
        if (shape, dtype, cores, groups, layout) != (
            (1, query_norm.WIDTH),
            "bf16",
            1,
            1,
            "contiguous",
        ):
            raise ValueError("query RMSNorm differs from the native profile")
        ticks = query_norm.PROFILE[2] * cycle
        return Cost("VEC", prod(shape), prod(shape), ticks, ticks, query_norm.MODEL)
    if kind == "output_norm":
        if (shape, dtype, cores, groups, layout) != (
            (4, lm_head.HIDDEN),
            "bf16",
            1,
            1,
            "contiguous",
        ):
            raise ValueError("output normalization differs from the native profile")
        ticks = lm_head.NORM[2] * cycle
        work = prod(shape)
        return Cost("VEC", work, work, ticks, ticks, lm_head.NORM_MODEL)
    if kind == "lm_head_project":
        if (
            len(shape) != 3
            or shape[:2] != (1, lm_head.HIDDEN)
            or shape[2] not in lm_head.PROFILES
            or (dtype, cores, groups, layout) != ("fp32", 1, 1, lm_head.WEIGHT_LAYOUT)
        ):
            raise ValueError("LM head differs from the measured resident shard")
        width = shape[2]
        ticks = lm_head.PROFILES[width][2] * cycle
        padded_columns = div(width, lm_head.N_TILE) * lm_head.N_TILE
        return Cost(
            "CUBE",
            shape[1] * width,
            shape[1] * padded_columns,
            ticks,
            ticks,
            lm_head.MODEL,
        )
    if kind == "token_argmax":
        if shape not in tuple((1, width) for width in token_selection.PROFILES) or (
            dtype,
            cores,
            groups,
            layout,
        ) != ("fp32", 1, 1, "contiguous"):
            raise ValueError(
                "token kernel configuration differs from the native profile"
            )
        width = shape[1]
        cycles = token_selection.PROFILES[width][2]
        return Cost(
            "VEC", width, width, cycles * cycle, cycles * cycle, token_selection.MODEL
        )
    if kind == "index_core":
        width = shape[-1]
        expected = index_native.shape(opcode, width)
        if (
            shape != expected
            or dtype
            != (
                "fp4"
                if opcode == "dot"
                else "bf16" if opcode != "select-all" else "int32"
            )
            or (cores, groups, layout) != (1, 1, "contiguous")
        ):
            raise ValueError("index kernel differs from native local geometry")
        ticks = index_native.PROFILES[opcode, width][2] * cycle
        work = prod(shape)
        return Cost(
            "CUBE" if opcode == "dot" else "VEC",
            work,
            work,
            ticks,
            ticks,
            index_native.MODEL,
        )
    if kind == "index_project":
        k, _, _ = index_projection.GEOMETRY[opcode]
        if (shape, layout, dtype, cores, groups) != (
            (1, k, 1),
            index_projection.PANEL_LAYOUT,
            "bf16",
            1,
            1,
        ):
            raise ValueError("index projection differs from its native resident lane")
        ticks = index_projection.PROFILES[opcode][2] * cycle
        return Cost("CUBE", k, k, ticks, ticks, index_projection.MODEL)
    if kind == "compressor_core":
        projection = opcode.startswith("proj-")
        if projection:
            _, columns, _ = opcode.split("-")
            expected = (
                1,
                compressor_native.HIDDEN,
                int(columns),
            ), compressor_native.PANEL_LAYOUT
        else:
            expected = (int(opcode[-1]), compressor_native.WIDTH), "contiguous"
        if (shape, layout) != expected or (dtype, cores, groups) != ("bf16", 1, 1):
            raise ValueError("compressor kernel differs from native operand layout")
        ticks = compressor_native.PROFILES[opcode][2] * cycle
        return Cost(
            "CUBE" if projection else "VEC",
            prod(shape),
            prod(shape),
            ticks,
            ticks,
            compressor_native.MODEL,
        )
    if kind == "engram_project_panel":
        if (shape, dtype, cores, groups, layout) != (
            engram_panel.SHAPE,
            "fp8",
            1,
            1,
            engram_panel.WEIGHT_LAYOUT,
        ):
            raise ValueError("Engram panel differs from the resident executable")
        ticks = engram_panel.profile(opcode)[2] * cycle
        return Cost(
            "CORE" if opcode else "CUBE",
            engram_panel.K * engram_panel.N,
            prod(shape),
            ticks,
            ticks,
            engram_panel.CONTEXT_MODEL if opcode else engram_panel.MODEL,
        )
    if kind in ("moe_combine", "engram_unpack", "engram_gate"):
        owner_model = {
            "moe_combine": moe_combine,
            "engram_unpack": engram_unpack,
            "engram_gate": engram_gate,
        }[kind]
        if (shape, dtype, cores, groups, layout) != (
            owner_model.SHAPE,
            "bf16",
            1,
            1,
            "contiguous",
        ):
            raise ValueError(
                "owner kernel shape, precision or layout differs from the reference"
            )
        ticks = owner_model.RESIDUAL_CYCLES * cycle
        work = prod(shape) * (moe_combine.INPUTS if kind == "moe_combine" else 1)
        return Cost("VEC", work, work, ticks, ticks, owner_model.MODEL)
    if kind == "local_core":
        _, _, cycles, kernel_shape, storage_dtype = LOCAL_CORE_PROFILES[opcode]
        if (shape, dtype, cores, groups, layout) != (
            kernel_shape,
            storage_dtype,
            1,
            1,
            "contiguous",
        ):
            raise ValueError(
                "shape, dtype or layout differs from native local core profile"
            )
        ticks = cycles * cycle
        unit = "SPE" if opcode == "engram_hash24" else "VEC"
        model = CONTINUOUS_MODEL if opcode == "sinkhorn-after-rms" else LOCAL_CORE_MODEL
        return Cost(unit, shape[-1], shape[-1], ticks, ticks, model)
    if kind == "swiglu":
        if shape != (1, 32) or dtype != "bf16" or cores != 1 or groups != 1:
            raise ValueError(
                "native SwiGLU profile requires an individual BF16 N32 lane"
            )
        ticks = LANES[opcode][2] * cycle
        return Cost("VEC", 32, 32, ticks, ticks, "ssm_swiglu_local")
    if kind == "attention_control":
        if cores != 1 or groups != 1 or dtype != "fp32":
            raise ValueError("attention control requires FP32 single-head work")
        opcode, measured_cycles = opcode.split(":") if ":" in opcode else (opcode, None)
        non_sram_cycles = (
            int(measured_cycles)
            if measured_cycles is not None
            else local_service(opcode, 0, shape)[2]
        )
        if opcode in {"scores", "values"}:
            body = (
                tail_cube_cycles(opcode, shape)
                or ssm_cube(shape, dtype, 1, 1, cycle).duration // cycle
            )
        else:
            body, _ = vector_cycles(opcode, shape)
        ticks = max(1, non_sram_cycles - body) * cycle
        return Cost("SPE", 1, 1, ticks, ticks, "ssm_attention_local_control")
    if kind == "attention":
        cycles, elements = vector_cycles(opcode, shape)
        return Cost(
            "VEC",
            elements,
            div(elements, 32) * 32,
            cycles * cycle,
            cycles * cycle,
            "ssm_online_attention_vec",
        )
    precision = dtype.lower()
    if kind == "gemm" and opcode in ("attention_tail_scores", "attention_tail_values"):
        m, k_tail, n = shape
        cycles = tail_cube_cycles(opcode.removeprefix("attention_tail_"), shape)
        if cycles is None or precision != "fp32" or cores != 1 or groups != 1:
            raise ValueError("invalid native attention tail contraction shape")
        return Cost(
            "CUBE",
            m * k_tail * n,
            16 * div(k_tail, 8) * 8 * div(n, 4) * 4,
            cycles * cycle,
            max(1, cycles - 56) * cycle,
            "ssm_attention_tail_cube",
        )
    if kind == "router_owner":
        if shape != (384,) or cores != 1 or groups != 1 or precision != "fp32":
            raise ValueError("owner router requires 384 FP32 logits and one lane")
        if opcode.startswith("local:"):
            phase = opcode.removeprefix("local:")
            cycles = max(1, LOCAL_ROUTER_CALIBRATION[phase][1])
        else:
            _, cycles, _ = OWNER_PHASES[opcode]
        return Cost(
            "SPE",
            384,
            384,
            cycles * cycle,
            cycles * cycle,
            f"ssm_router_owner_{opcode}",
        )
    if kind == "router_panel_control":
        if shape != (1, 5120, 48) or dtype != "fp32" or cores != 1 or groups != 1:
            raise ValueError("local router panel needs one K5120/N48 core")
        units = sum(
            predict(unit, shape, dtype, 1, 1, 1, layout, 1, profile).duration
            for unit in ("router_panel_cube", "router_panel_reduce")
        )
        ticks = max(cycle, cycle * LOCAL_ROUTER_CALIBRATION["projection"][1] - units)
        return Cost("SPE", 1, 1, ticks, ticks, ROUTER_CORE_MODEL)
    if kind in ("router_panel_cube", "router_panel_reduce"):
        m, hidden, columns = shape
        if m != 1 or cores != 1 or groups != 1 or precision != "fp32":
            raise ValueError("router panel needs a per-lane FP32 contraction")
        tiles = panel_tiles(hidden, columns)
        if kind == "router_panel_reduce":
            adds = tiles - 1
            if not adds:
                raise ValueError("a single K tile does not need reduction")
            cost = ssm_vector("add", (1, columns), cycle)
            ticks = adds * cost.duration
            return Cost("VEC", adds * columns, adds * cost.padded, ticks, ticks, kind)
        ticks = tiles * PANEL_CUBE_CYCLES_PER_K * cycle
        return Cost("CUBE", hidden * columns, 16 * hidden * columns, ticks, ticks, kind)
    if kind in ("bf16_widen", "bf16_widen_transport"):
        (elements,) = shape
        if cores != 1 or groups != 1 or precision != "fp32":
            raise ValueError("BF16 widening is a per-lane FP32 result")
        vec = kind == "bf16_widen"
        cycles = tcvt_cycles(elements) if vec else transport_cycles(elements)
        if not vec and opcode in ("activation", "weight"):
            cycles = LOCAL_ROUTER_CALIBRATION[opcode][1] - tcvt_cycles(elements)
        return Cost(
            "VEC" if vec else "TMA",
            elements,
            cast_geometry(elements)[0],
            cycles * cycle,
            cycles * cycle,
            "ssm_bf16_widen_vec" if vec else "ssm_bf16_widen_transport",
        )
    if kind == "packed_control":
        _, k, n = shape
        _, _, cycles = local_packed_service(precision, k, n, opcode)
        if opcode == "matmul":
            body = predict(
                "gemm", shape, "fp32", 1, 1, 1, layout, 1, profile, "packed_panel"
            ).duration
        else:
            body = cycle * packed_vector_cycles(opcode, k, n, precision)[0]
        ticks = max(cycle, cycle * cycles - body)
        return Cost("SPE", 1, 1, ticks, ticks, LOCAL_PACKED_MODEL)
    if kind == "packed":
        m, rank, n = shape
        if m != 1 or n % N_TILE:
            raise ValueError(
                "packed projection requires one token and full output panels"
            )
        cycles, elements = packed_vector_cycles(opcode, rank, n, precision)
        return Cost(
            "VEC", elements, elements, cycle * cycles, cycle * cycles, "ssm_packed_vec"
        )
    if kind == "gemm" and opcode == "packed_panel":
        m, rank, n = shape
        if m != 1 or n % N_TILE or precision != "fp32":
            raise ValueError("packed panel requires an FP32 one-token contraction")
        panels = n // N_TILE
        blocks = [
            (count, ssm_cube((m, width, N_TILE), precision, 1, 1, cycle))
            for width, count in k_tiles(rank)
        ]
        ticks = panels * sum(count * block.duration for count, block in blocks)
        padded = panels * sum(count * block.padded for count, block in blocks)
        return Cost("CUBE", rank * n, padded, ticks, ticks, "ssm_packed_cube")
    if p.get("core_model") == SSM_MODEL:
        if (
            kind == "gemm"
            and precision in SSM_K_TILE
            and (precision != "fp8" or opcode == "matmul")
        ):
            return ssm_cube(shape, precision, cores, groups, cycle)
        if (
            kind in ("vector", "reduction")
            and precision == "fp32"
            and cores == groups == repeats == 1
        ):
            calibrated = ssm_vector(opcode, shape, cycle)
            if calibrated is not None:
                return calibrated
    if kind in ("gemm", "gemv"):
        m, rank, n = shape
        tm, tk, tn = (p[q] for q in ("tile_m", "tile_k", "tile_n"))
        # Equivalent aggregate MAC geometry from WSE whitepaper, lines 175-177.
        # Setup/tail/FP32 issue costs are explicit uncalibrated assumptions.
        tk *= p.get(precision + "_k_multiplier", 1)
        tn *= p.get(precision + "_n_multiplier", 1)
        tiles = div(m, tm) * div(rank, tk) * div(n, tn) * groups
        # One core owns a complete output tile, including its K accumulation.
        waves = div(div(m, tm) * div(n, tn) * groups, cores)
        body = waves * div(rank, tk) * p.get(precision + "_ii", p["cube_ii"])
        return Cost(
            "CUBE",
            m * n * rank * groups,
            tiles * tm * tk * tn,
            cycle * (p["cube_setup"] + body + p["cube_tail"]),
            cycle * max(1, body),
        )
    if kind not in {"vector", "hash", "topk", "reduction", "quant", "dequant"}:
        raise ValueError(f"unknown compute stage {kind}")
    elements = prod(shape) * groups
    width = p["vec_width"]
    waves = div(div(elements, width), cores)
    per_pass = {
        "hash": 5,
        "topk": max(1, ceil(log2(k + 1))),
        "reduction": 1,
        "quant": 3,
        "dequant": 2,
    }.get(kind, 1)
    depth = ceil(log2(max(1, min(elements, width)))) if kind == "reduction" else 0
    body = max(1, waves * per_pass * repeats * p["vec_ii"])
    return Cost(
        "VEC",
        elements,
        div(elements, width) * width,
        cycle * (p["vec_latency"] + body - 1 + depth),
        cycle * body,
    )


def coverage(core_model=None):
    """Describe both the selected timing model and its fallback."""
    description = {
        "version": "wse-component-v1",
        "kernel_compute": {
            "status": "analytic",
            "domain": "dense output tiles, independent grouped matmuls, nonnegative integer ceil to target geometry",
            "source": "WSE whitepaper aggregate MAC geometries. FP16/BF16 16x16x16; FP8 16x32x32; FP4 16x64x32. BF16 equivalence and FP32 II=2 assumed.",
            "pipeline": "Four in-flight stages per lane and separate issue occupancy. Latency includes one setup and one tail.",
            "accumulation": "FP32 accumulator assumed; functional tensor dtype belongs to value provider",
        },
        "vector": {
            "status": "assumed",
            "domain": "vector, hash, reduction, top-k and quantization passes",
            "formula": "startup + repeat_count * issue_interval + reduction depth; partial top-k logarithmic in k",
            "limitation": "composite passes approximate vector traffic; compute launch setup is not calibrated",
        },
        "memory": {
            "status": "analytic",
            "domain": "aligned burst service, optional separate sparse segments and eight striped controllers",
            "source": "locked WSE capacity/bandwidth profile, assumed isolated startup and finite outstanding limits",
            "service": "logical bytes expanded per segment and serviced through card cap and shared controller; compute reads have explicit dependencies",
            "limitation": "region demand streams; no dynamic expert page reuse or cacheline simulation",
        },
        "network": {
            "status": "analytic",
            "model": "wse-cut-through-fluid-v2",
            "domain": "directed column-6 comb tree, cross-die and cross-card line; multicast wire charged once per tree edge",
            "batcher": "Two Batcher ports per die at 34/35. An endpoint maps by parity; TX/RX share each 128 GB/s raw port and four streaming flow reservations, both assumed/configurable.",
            "resources": "endpoints and path links held during serialization; equal share among top-priority eligible flows per physical resource",
            "boundaries": "arrival, response, capacity release, per-hop Calendar phase on the batch head and tail, analytical SU credit reuse, optional capped service quantum",
            "approximation": "SU turnover budget is shared across active flows and Calendar classes. Shared route reservations and fluid arbitration approximate individual flit queueing and therefore may move per-flow completion times under incast.",
        },
        "clock": "integer ticks of 1/66 ns; ceil service to first visible tick",
        "profile_parameters": DEFAULT,
        "accuracy": "uncalibrated analytic defaults; measured window errors reported separately",
    }
    if core_model == SSM_MODEL:
        description["version"] = SSM_MODEL
        description["ssm_core"] = {
            "reference": "SSM e3e9511f3f875a55af245ca791b9a2be5a93d0c6, coupled cycle scheduler, one PE",
            "ssm_cube": "single CELL TMATMUL with FP32, BF16 or explicitly declared native FP8",
            "ssm_vector": "isolated FP32 add/mul/row_sum/row_max/exp with an explicit opcode within validated dimensions",
            "ssm_cube_composed": "bounded CUBE tiles composed for the slowest output shard; single-PE CUBE occupancy sampled, sharded runtime and accumulation unverified",
            "analytic": "packed MX, composite vector kernels and unsupported native execution shapes use the analytic fallback",
        }
        description["accuracy"] = (
            "10% gate for tested isolated native blocks; composed and analytic stages are outside the gate"
        )
    return description
