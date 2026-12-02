"""Local SRAM ledger for the contiguous FP32 48-column router lowering."""

from .bf16_cast import CAST_BEAT, SSM_DIRTY_CAST_TAIL_BEATS

PANEL_MODEL = "ssm-router-split-panel-v1"
PANEL_K = 128
PANEL_N = 48
PANEL_SCRATCH_BYTES = 512
# CUBE block residence for the direct strided N32 and N16 bodies, measured
# on the isolated K1024 router panel at both SRAM response settings.
PANEL_CUBE_CYCLES_PER_K = 435 + 253


def panel_tiles(hidden, columns):
    if hidden <= 0 or hidden % PANEL_K or columns != PANEL_N:
        raise ValueError("router panel needs complete K128 x N48 tiles")
    return hidden // PANEL_K


def panel_beats(hidden, columns, drain_dirty_weight=False):
    tiles = panel_tiles(hidden, columns)
    # Both CUBE subpanels read from the same contiguous operands. The native
    # cache coalesces shared 128-byte lines across the two subpanels.
    operands = ((128, 4 * hidden * (1 + columns) // 128, 0),)
    # Accumulator and partial each occupy two lines. Charge the bounded
    # load/store footprint for every reduction; native cache hits may remove
    # some of the scratch reads. Diagnostic dirty re-evictions are separate.
    reduce_beats = 4 * (tiles - 1)
    dirty = (
        min(SSM_DIRTY_CAST_TAIL_BEATS, 4 * hidden * columns // CAST_BEAT)
        if drain_dirty_weight
        else 0
    )
    scratch = (
        ((CAST_BEAT, reduce_beats, reduce_beats + dirty),)
        if reduce_beats or dirty
        else ()
    )
    return operands, scratch, ((128, 0, 2),)
