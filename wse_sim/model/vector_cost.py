"""SSM-calibrated resident Vector tiles, with conservative whole-core admission."""
from functools import lru_cache
from math import ceil


def vector_rate(h):
    """Aggregate FP32-equivalent bytes/s of arithmetic, independent of SRAM."""
    return h.get('vec_bytes_per_cycle', 256) * h['core_hz'] * h['vec_efficiency']


def vector_ticks(operations, rate):
    """Uncalibrated Vec service, mirrored by NativeReservations.stage.

    One lane operation counts as four FP32-equivalent bytes regardless of
    operand count. SRAM services and register issue are booked separately.
    """
    return 320 + ceil(operations * 4 * 66e9 / rate)


@lru_cache(maxsize=128)
def worker_ticks(hz, pes, tile_elements, fp4_cycles, fp8_cycles, cast_cycles,
                 first, second, recipe, native_fp4_cycles=0, native_fp8_cycles=0):
    """Return serial work assigned to each PE, converted from core cycles.

    The SSM probe measures conversion, multiplication and BF16 casting with
    scales already in the Tile registers. Scale preparation is separately
    estimated in 32-lane arithmetic equivalents, with a full broadcast pass.
    The E8M0 proxy charges 50 elementary operations per encoded scale for
    the compare/select sequence in read_mx. A native measured chain includes
    E8M0 conversion, row broadcast multiply and the final cast. E4M3 keeps
    its separate conversion costs.
    """
    cycles = [0]*pes
    if recipe == "cast":
        parts = ((first, cast_cycles, 0, 0),)
    elif recipe == "expert":
        parts = ((first, native_fp4_cycles, 0, 0),) if native_fp4_cycles else ((first, fp4_cycles, 32, 50),)
    else:
        swa = (second, native_fp8_cycles, 0, 0) if native_fp8_cycles else (second, fp8_cycles, 32, 50)
        parts = ((first, fp4_cycles, 16, 1), swa)
    for elements, per_tile, block, scale_ops in parts:
        full, tail = divmod(elements, tile_elements)
        for pe in range(pes):
            tiles = (full + pes - 1 - pe)//pes
            local = tiles*tile_elements + (tail if pe==full%pes else 0)
            if not local:
                continue
            cycles[pe] += (tiles + (pe==full%pes and bool(tail)))*per_tile
            if block:
                scales = (local+block-1)//block
                cycles[pe] += (scale_ops*scales + local + 31)//32
    return tuple((count*66_000_000_000+hz-1)//hz for count in cycles)


def vector_workers(hardware, recipe, first, second=0):
    """Convert a PE work assignment to the scheduler's physical time ticks."""
    if recipe=='cast' and hardware.get('ssm_vector_templates'):
        from .ssm_ops import cast_workers
        return cast_workers(first)
    cfg = hardware["ssm_vector"]
    return worker_ticks(hardware["core_hz"], cfg["pes"], cfg["tile_elements"],
                        cfg["fp4_cycles"], cfg["fp8_cycles"], cfg["cast_cycles"],
                        first, second, recipe, cfg.get('native_fp4_e8m0_cycles',0),
                        cfg.get('native_fp8_e8m0_cycles',0))
