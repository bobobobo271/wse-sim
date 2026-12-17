"""Four-PE standalone SSM kernels with scratch spills, in core cycles.

These service times include layout-specific TLSU queuing at latency 30.
They cannot replace the SRAM service of a WSE decode or an on-chip
register-resident panel. Execution spans include gaps between instructions.
"""
from typing import NamedTuple
from fast_runtime.costs import cube_block


class StreamCost(NamedTuple):
    cycles: int
    spans: tuple[int, ...]
    cube: int  # sum of BUF reservations per thread
    vector: int  # sum of SLOT reservations per thread
    products: int  # matmuls per thread


def attention(length, block=64, *, heads=8, dim=512, output=512, pes=4):
    """M32 BF16, tail mask, four 128-column shards, checkpoint every block."""
    if ((heads, dim, output, pes) != (8, 512, 512, 4) or block not in (32, 64)
            or not 131 <= length <= 644 or length % block == 0):
        raise ValueError('requires calibrated masked FA geometry')
    count = (length + block - 1) // block
    # Endpoint measurements for 131 and 643. The first block skips reloading
    # the online state. Thread starts are staggered by shared load service.
    first, period, startup, vec, drain = (
        (28815, 31090, 19700, 690, 150) if block == 32 else
        (47550, 43510, 33700, 995, 210))
    total = first + (count - 1) * period
    cube = cube_block(32, dim, block, 16)[0] + cube_block(32, block, 128, 16)[0]
    return StreamCost(total, tuple(total-startup-7600*i for i in range(pes)),
                      cube*count, vec*count-drain, 2*count)


def expert_panel(k, *, stage='chain'):
    """M32 MX E4M3. Gate/Up use 512-wide K panels, standalone Down uses 256."""
    if stage == 'down' and k == 2304:
        # One measured standalone 128-column group. Reuse across weights only.
        return StreamCost(52327, (52038,)*4, 9*363, 72*19+8*43, 9)
    if (stage == 'gate' and k != 5120) or stage not in ('chain', 'gate'):
        raise ValueError('unsupported projection')
    if k not in (32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 5120):
        raise ValueError('unsupported K')
    panels = max(1, k//512)
    # Per-32x32 conversion and per-panel accumulation. MX includes scale fetch.
    tail = int(stage == 'chain')
    cube = 2*panels*(cube_block(32, min(k,512), 32, 32)[0] + 8) + 98*tail
    vec = 19*(2*k//32+1) + 720 + 86*(panels-1)
    # Above K512 a gate checkpoint is required and the steady-state changes.
    total = max(1900, 53*k-290) if panels == 1 else round(44.6*k+3800)
    total -= (1-tail)*540
    return StreamCost(total, (total-300,)*4, cube, vec, 2*panels+tail)


def serial_expert_cycles():
    """Sum of 18 gate groups and 40 down groups, excluding host reassembly."""
    return (18*expert_panel(5120, stage='gate').cycles
            + 40*expert_panel(2304, stage='down').cycles)
