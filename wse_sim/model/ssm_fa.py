"""One register-resident BF16 online-attention output panel per active PE.

Q and all K/V panels are loaded before issue. The native scheduler keeps the
QK issue stream ahead of PV, with the dependent vector work on separate lanes.
This kernel has no score spill. Do not use its cost for split-score attention.
"""
from math import ceil
from wse_sim.model.cube import cube_block


def geometry(rows, d, n, v, blocks, pes):
    if (rows not in (8,32) or d not in (64,128,256,512) or n not in (16,32,64)
            or v not in (32,64,128) or not 1 <= pes <= 4 or not 1 <= blocks <= 4):
        raise ValueError('unsupported M32 panel')
    inputs = 2*(32*d + blocks*n*(d+v))
    # Conservative working set: two FP32 score panels, exponent, probability,
    # running and temporary outputs and eight FP32 row scalars per row.
    live = inputs + 32*(14*n + 12*v + 32)
    if live > 256*1024:
        raise ValueError('panel exceeds per-PE CellReg')
    return inputs*pes, 32*v*4*pes, live


def reference_io(d,n,v,blocks,pes):
    """Effective gfsim layout-21 Q and layout-23 K,V service, in core cycles.

    The address stride is 1 MiB. This fit includes the barrier and queueing
    of transposed loads. Never apply the reference rate to WSE SRAM.
    """
    key = d*n*n/1024
    if d >= 256:
        key *= 1.5 if n == 32 else 2
    value = n*v*v/1024
    return round(35+pes*(8*d+blocks*(key+value+9))), round(35+v+15*(pes-1))


def schedule(s, prefix, deps, *, rows, d, n, v, blocks, pes, standalone=False):
    """Book one fused panel; return (last write, input ready, last compute)."""
    if s.pe_mode != 'ssm' or s.hw['core_hz'] != 1650000000:
        raise ValueError('requires SSM PE profile')
    nb_in, nb_out, live = geometry(rows,d,n,v,blocks,pes)
    if standalone:
        rd,wr = (40*t for t in reference_io(d,n,v,blocks,pes))
    else:
        bw = s.hw['sram_Bps_per_core']
        rd = s.hw['sram_first_ticks'] + ceil(nb_in*66_000_000_000/bw)
        wr = 40 + ceil(nb_out*66_000_000_000/bw)
    read = s.event('fa.preload',prefix+'SRAM',deps,ticks=rd,nbytes=nb_in,
                   fa_live_bytes_per_pe=live,fa_valid_rows=rows)

    def issue(name, parents, cycles, work, unit='Vec'):
        # The PE scheduler adds 5 shared issue/register cycles.
        dt = 40*(cycles-5)
        return s.event('fa.'+name,prefix+unit,parents,ticks=dt,flops=pes*work,
                       vec_worker_ticks=(dt,)*pes+(0,)*(4-pes))

    qk = cube_block(32,d,n,16)[0]
    pv = cube_block(32,n,v,16)[0]
    # BUF occupancy overlaps the following QK. Keep the final pipeline drain.
    interval = min(qk,max(200,qk-52))
    scores = [issue('qk',[read],interval if i+1 < blocks else qk,
                    2*32*d*n,'Cube') for i in range(blocks)]
    prev = None
    state = None
    for i,score in enumerate(scores):
        parents = [score] if state is None else [score,state]
        # Scale, row maximum, shifted exp2, sum and BF16 conversion.
        # The previous-denominator rescale runs alongside the current block.
        state = issue('online_softmax',parents,round(70+6.16*n)+(12 if i else 0),
                      32*(n*8+(5 if i else 0)))
        value = issue('pv',[state],pv,2*32*n*v,'Cube')
        if prev is not None:
            old = issue('rescale',[prev,state],v+16,32*v)
            value = issue('merge',[old,value],v+11,32*v)
        prev = value
    final = issue('normalize',[prev,state],v+18,32*(v+1))
    write = s.event('fa.writeback',prefix+'SRAM',[final],ticks=wr,nbytes=nb_out)
    return write,read,final
