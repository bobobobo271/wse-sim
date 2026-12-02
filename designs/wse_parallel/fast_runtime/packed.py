"""Bounded packed expert projection geometry and native phase profiles."""

from itertools import groupby
from functools import lru_cache

K_TILE = 128
N_TILE = 32
MODEL = "packed-expert-k128-n32-v1"
ENGRAM_MODEL = "engram-fp8-wkv-panels-v1"
SRAM_MODEL = "fp4-ssm-sram-beats-v1"
FP4_SRAM_TRAINING_SHAPE = (1024, 64)

# SRAM requests from native K1024/N64, grouped as (beat bytes, reads, writes).
# Reads include instruction fetches. Boot, HBM and diagnostic doorbells are
# outside the sample.
FP4_SRAM_REFERENCE = {
    "activation": ((64, 3218, 0), (128, 680, 2337)),
    "decode": ((64, 16549, 0), (128, 2624, 28879)),
    "matmul": ((64, 44, 0), (128, 64, 96)),
    "accumulate": ((64, 36, 0), (128, 14, 42)),
    "finish": ((64, 8, 0), (128, 14, 70)),
}


@lru_cache(maxsize=64)
def fp4_sram_beats(k, n, phase):
    """Per-core byte-size histogram for fully aligned K128/N32 tiles."""
    if min(k, n) <= 0 or k % K_TILE or n % N_TILE:
        raise ValueError("FP4 SRAM calibration requires full K128/N32 tiles")
    kt, nt = k // K_TILE, n // N_TILE
    ref_k, ref_n = FP4_SRAM_TRAINING_SHAPE
    ref_kt, ref_nt = ref_k // K_TILE, ref_n // N_TILE
    copies = {
        "activation": (kt, ref_kt),
        "decode": (kt * nt, ref_kt * ref_nt),
        "matmul": (kt * nt, ref_kt * ref_nt),
        "accumulate": ((kt - 1) * nt, (ref_kt - 1) * ref_nt),
        "finish": (nt, ref_nt),
    }
    phases = ("accumulate", "finish") if phase == "epilogue" else (phase,)
    counts = {}
    for name in phases:
        num, den = copies[name]
        for size, reads, writes in FP4_SRAM_REFERENCE[name]:
            old_r, old_w = counts.get(size, (0, 0))
            counts[size] = (
                old_r + round(reads * num / den),
                old_w + round(writes * num / den),
            )
    return tuple((size, r, w) for size, (r, w) in sorted(counts.items()) if r or w)


def k_tiles(k):
    full, tail = divmod(k, K_TILE)
    if k <= 0 or k % 32:
        raise ValueError("packed K requires complete groups of 32")
    if full:
        yield K_TILE, full
    if tail:
        yield tail, 1


def column_runs(n):
    """Distribute whole 32-column output panels over the 136 WSE cores."""
    if n <= 0 or n % N_TILE:
        raise ValueError("packed output requires complete 32-column panels")
    q, r = divmod(n // N_TILE, 136)
    start = 0
    for panels, rows in groupby(q + (i < r) for i in range(136)):
        count = sum(1 for _ in rows)
        if panels:
            yield start, count, panels * N_TILE
        start += count


def packed_bytes(k, n, precision):
    if precision == "fp4":
        return k * n * 17 // 32
    if precision == "fp8":
        return k * n + (k // 32) * (n // 32)
    raise ValueError(f"invalid packed precision {precision}")


# SSM one-PE VEC allocation-window unions for PyPTO linear(), M=1/N=32,
# K=32,64,96,128. These are intrinsic phase costs, never service timestamps
# or whole-projection durations. Both weight types use FP8 activation.
ACTIVATION = {32: 1092, 64: 1100, 96: 1109, 128: 1117}
DECODE = {
    "fp4": {32: 863, 64: 1482, 96: 2104, 128: 2721},
    "fp8": {32: 105, 64: 180, 96: 255, 128: 330},
}


def vector_cycles(phase, k, n, precision):
    tiles = tuple(k_tiles(k))
    panels = n // N_TILE
    if phase == "activation":
        return sum(count * ACTIVATION[width] for width, count in tiles), k
    if phase == "decode":
        return (
            panels * sum(count * DECODE[precision][width] for width, count in tiles),
            k * n,
        )
    if phase == "epilogue":
        # One FP32 add per extra K panel, then BF16 rounding and conversion
        # back to the FP32 carrier of the current PyPTO reference.
        return panels * (12 * (sum(count for _, count in tiles) - 1) + 40), n
    raise ValueError(f"unknown packed projection phase {phase!r}")


def staging_per_core(hidden, inter, dtype, routed):
    up = max(cols for _, _, cols in column_runs(inter))
    down = max(cols for _, _, cols in column_runs(hidden))
    decoded = 4 * (2 * hidden * up + inter * down)
    packed = (
        2 * packed_bytes(hidden, up, dtype) + packed_bytes(inter, down, dtype)
        if routed
        else 0
    )
    partials = 4 * (
        2 * up * sum(n for _, n in k_tiles(hidden))
        + down * sum(n for _, n in k_tiles(inter))
    )
    # Per-core upper bound with distinct buffers for gate/up/down. Four
    # decoded-tile equivalents cover scratch for unpack/scale/relayout.
    tile_scratch = 4 * K_TILE * N_TILE * 4
    return decoded + packed + partials + tile_scratch + 4 * (2 * hidden + inter)


def engram_staging(k, n):
    """FP32 tiles and partials, BF16 activation copies and output staging."""
    cols = max(cols for _, _, cols in column_runs(n))
    return (
        4 * k * cols
        + 4 * cols * sum(count for _, count in k_tiles(k))
        + 16 * K_TILE * N_TILE
        + 4 * k
        + 4 * cols
        + 2 * n
    )


LOCAL_PACKED_MODEL = "ssm-local-packed-k128-n32-v1"
LOCAL_PHASES = ("activation", "decode", "matmul", "epilogue")
LOCAL_PACKED_SHAPES = ((2304, 32), (2304, 64), (5120, 32))

# One local K1024/N64 shard, seed 1017 at 10 ns. Entries store
# ((beat bytes, reads, writes), ...) and residual cycles after the
# completed SRAM service and diagnostic exit doorbells are removed.
LOCAL_PACKED_CALIBRATION = {
    "fp4": {
        "activation": (((64, 2382, 0), (128, 688, 2403)), 46463),
        "decode": (((64, 14768, 0), (128, 2912, 28877)), 193987),
        "matmul": (((64, 47, 0), (128, 64, 96)), 10104),
        "accumulate": (((64, 43, 0), (128, 14, 42)), 1402),
        "finish": (((64, 8, 0), (128, 14, 70)), 608),
    },
    "fp8": {
        "activation": (((64, 2382, 0), (128, 688, 2403)), 46369),
        "decode": (((4, 192, 128), (64, 7170, 0), (128, 3230, 24999)), 73726),
        "matmul": (((64, 45, 0), (128, 92, 69)), 10032),
        "accumulate": (((64, 44, 0), (128, 14, 27)), 1463),
        "finish": (((64, 8, 0), (128, 14, 60)), 630),
    },
}


@lru_cache(maxsize=32)
def local_packed_service(dtype, k, n, phase):
    """Scale local SRAM transactions and non-service time by actual panel counts."""
    if (k, n) not in LOCAL_PACKED_SHAPES or phase not in LOCAL_PHASES:
        raise ValueError("packed shard lacks a local phase profile")
    kt, nt = k // K_TILE, n // N_TILE
    scale = {
        "activation": (kt, 8),
        "decode": (kt * nt, 16),
        "matmul": (kt * nt, 16),
        "accumulate": ((kt - 1) * nt, 14),
        "finish": (nt, 2),
    }
    counts, cycles = {}, 0.0
    for name in ("accumulate", "finish") if phase == "epilogue" else (phase,):
        num, den = scale[name]
        beats, residual = LOCAL_PACKED_CALIBRATION[dtype][name]
        cycles += residual * num / den
        for size, read, write in beats:
            old_read, old_write = counts.get(size, (0, 0))
            counts[size] = (
                old_read + round(read * num / den),
                old_write + round(write * num / den),
            )
    reads = tuple((size, r, 0) for size, (r, _) in sorted(counts.items()) if r)
    writes = tuple((size, 0, w) for size, (_, w) in sorted(counts.items()) if w)
    return reads, writes, round(cycles)


# Upper bound for the largest isolated native shard and packed buffers still
# live from the other two projections. Gate/up/down reuse one arena in order.
LOCAL_PACKED_ARENA = {"fp4": 6_600_000, "fp8": 5_900_000}
