"""Fused, register-resident M32 vector templates. Not an off-chip bandwidth model.

The vector window extends from the first VECTOR_SLOT issue to the last
completion, so these costs must never be multiplied by vec_efficiency.
The separate gfsim endpoint model is ONLY for comparison with its standalone
fourpe configuration. WSE always books real bytes on its own SRAM calendar.
"""
from functools import lru_cache
from math import ceil

OPS=('add','mul','sum','cast','fp4_fp8','swiglu','softmax','rmsnorm')
# Intercept plus service per 32-element column. Includes intra-tile hazards.
# Fit on 8,32,64-column probes. The two conversions have different throughput.
PARAMS=dict(add=(11,1),mul=(11,1),sum=(18,1.12),cast=(13,1),
            fp4_fp8=(11,.26),swiglu=(94,8),softmax=(121,8.28),rmsnorm=(75,3.13))


def physical_width(op,n):
    if op not in OPS or not 1<=n<=128:
        raise ValueError((op,n))
    n=max(4,n)
    if op in ('cast','mul') and n>64:
        return 2*((n+1)//2)
    if op in ('cast','mul','fp4_fp8'):
        return 4*((n+3)//4)
    return 1<<(n-1).bit_length()


@lru_cache(512)
def execution_cycles(op,n):
    cols=physical_width(op,n)
    # Narrow reductions finish within one reduction group. Conversion
    # latency is bounded by pipeline fill rather than the number of lanes.
    if op=='sum' and cols==4:
        return 19
    if op=='cast' and cols==4:
        return 19
    start,slope=PARAMS[op]
    return round(start+slope*cols)


def reference_transport(op,n,pes):
    """Effective service of isolated gfsim, no SoC, deterministic 30-cycle latency.

    The M32 transpose shows a change in slope at a 128-byte FP32 row.
    Model the load train and the exposed store tail; earlier stores overlap.
    This depends on the probe's layout, operand count and private addresses.
    """
    if not 1<=pes<=4:
        raise ValueError(pes)
    c=physical_width(op,n)
    if op=='fp4_fp8':
        # 4-bit M32 rows advance in groups of eight columns.
        w=((c+7)//8)*8
        payload=min(w*w/128,2*w)
        if w>64:
            # Once a packed row exceeds 32 bytes, the input service
            # saturates its startup allowance and stores queue behind reads.
            read=max(15+payload,45+.70*payload)+(pes-1)*(payload+4)
            store=15+.31*c+max(0,pes-2)*.38*c
            return round(read),round(store)
        return round(44+min(22,2+payload)+(pes-1)*(3+1.14*payload)),round(15+.31*c)
    loads=2 if op in ('add','mul','swiglu') else 1
    payload=min(c*c/2,16*c)
    # Empirical midpoint for wide M32 rows not aligned to a 32-byte
    # boundary. Applies only to the standalone endpoint, not WSE SRAM.
    if c>64 and c%8:
        payload*=1.075
    requests=pes*loads
    if c==4:
        read=41+requests*11
    elif c==8:
        read=round(30+requests*36)
    else:
        read=round(14+requests*(payload+3))
    store=17 if op=='sum' else 15+c*(.625 if op in ('softmax','cast','swiglu') else 1.35)
    if op in ('add','mul') and c>=16:
        store+=1.08*(pes-1)*c
    return read,round(store)


@lru_cache(4096)
def tile_workers(op,n,pes):
    if not 1<=pes<=4:
        raise ValueError(pes)
    return (40*execution_cycles(op,n),)*pes+(0,)*(4-pes)


@lru_cache(4096)
def cast_workers(elements):
    """Existing round-robin 1024 element scheduling, with a sized last tile."""
    if elements<0:
        raise ValueError(elements)
    tiles,tail=divmod(elements,1024)
    full=execution_cycles('cast',32)
    return tuple(40*(((tiles+3-i)//4)*full+
                     (execution_cycles('cast',ceil(tail/32)) if tail and i==tiles%4 else 0))
                 for i in range(4))


@lru_cache(4096)
def swiglu_workers(elements):
    """Split independent elements over four PEs. No reduction axis is split."""
    def cost(count):
        tiles,tail=divmod(count,2048)
        cycles=tiles*execution_cycles('swiglu',64)
        if tail:
            cycles+=execution_cycles('swiglu',ceil(tail/32))
        return 40*cycles
    return tuple(cost((elements+3-i)//4) for i in range(4))


def timed_template(s,op,n,pes,*,standalone=False,legacy=False):
    """One isolated vector tile on the real event scheduler (ticks)."""
    if s.pe_mode!='ssm' or s.hw['core_hz']!=1650000000:
        raise ValueError('SSM PE profile required')
    c=physical_width(op,n)
    count=32*c*pes
    nb_in=count*(8 if op in ('add','mul','swiglu') else 4)
    if op=='fp4_fp8':
        nb_in=count//2
    nb_out=count*dict(cast=2,fp4_fp8=1,softmax=2,swiglu=2).get(op,4)
    if op=='sum':
        nb_out=pes*32*4
    prefix='System/Cards/Card 0/Die 0/Core 0/'
    work=count*dict(softmax=12,rmsnorm=12,swiglu=18).get(op,1)
    if standalone:
        load,store=reference_transport(op,n,pes)
        # Core booking adds five cycles. Three are the observed inter-stage
        # gaps. Charge the other two against transport, not vector execution.
        rd,wr=40*(load-1),40*(store-1)
    else:
        bw=s.hw['sram_Bps_per_core']
        rd=s.hw['sram_first_ticks']+ceil(nb_in*66e9/bw)
        wr=40+ceil(nb_out*66e9/bw)
    if legacy:
        cost=320+ceil(max(nb_in,work*4)*40/(s.hw['vec_bytes_per_cycle']*s.hw['vec_efficiency']))
        if op in ('cast','fp4_fp8'):
            cost=40*(45 if op=='cast' else 19)*ceil(c/32)
        workers=(cost,)*pes+(0,)*(4-pes)
    else:
        workers=tile_workers(op,n,pes)
    read=s.event(op+'.read',prefix+'SRAM',ticks=rd,nbytes=nb_in)
    job=s.event(op,prefix+'Vec',[read],ticks=max(workers),flops=work,vec_worker_ticks=workers)
    return s.event(op+'.writeback',prefix+'SRAM',[job],ticks=wr,nbytes=nb_out)

