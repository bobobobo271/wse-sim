"""Calibrated local BF16-to-FP32 router conversion on one SSM lane."""

CAST_MODEL = "ssm-router-bf16-widen-v1"
CAST_BEAT = 128
SINGLE_WRITE = "single-write"
SSM_REFERENCE = "ssm-reference"
SSM_DIRTY_CAST_TAIL_BEATS = 3 * 64


def cast_geometry(elements):
    # Restricted lowering pads to the CELL geometry and emits one
    # TLOAD/TCVT/TSTORE chain for each at most 4096-element chunk.
    padded = ((elements + 255) // 256) * 256
    return padded, (padded + 4095) // 4096


def tcvt_cycles(elements):
    padded, chunks = cast_geometry(elements)
    return 12 * chunks + padded // 32


def transport_cycles(elements):
    # Least-squares fit to data window minus measured SRAM service and
    # TCVT residency at K=256/1024/2048/4096, 10/20 ns. Rounded slope is
    # 13 ticks per padded element, intercept 1,177 ticks per chunk on the
    # 40-tick core. This excludes SoC service and the SYS launch ABI.
    padded, chunks = cast_geometry(elements)
    return (13 * padded + 1177 * chunks + 39) // 40


def cast_beats(elements, spill_dirty_weight=False):
    padded, _ = cast_geometry(elements)
    writes = 4 * padded // CAST_BEAT
    if spill_dirty_weight:
        # The native write-through path also writes back displaced dirty
        # lines. Three ways can still retain the tail when the cast exits.
        writes += max(0, writes - SSM_DIRTY_CAST_TAIL_BEATS)
    return (
        ((CAST_BEAT, 2 * padded // CAST_BEAT, 0),),
        ((CAST_BEAT, 0, writes),),
    )
