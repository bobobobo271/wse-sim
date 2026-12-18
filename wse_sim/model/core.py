"""Four PE model for no-HBM directed EP64. One tick is 1/40 core cycle."""
from functools import lru_cache

SHARED = ('FrontEnd', 'TLSU.Load', 'TLSU.Store')
PRIVATE = ('Cube', 'Vec.FMA', 'Vec.INT', 'Vec.LNEXP', 'CellReg')
PE_PEAK = dict(bf16=2048, fp8=4096, fp4=16384, fp32=1024)


def configure(h, mode):
    if (mode not in ('split','ssm') or not h.get('no_hbm') or h['core_hz'] != 1650000000
            or not h.get('routed_expert_fp8') or h['ssm_vector']['pes'] != 4):
        raise ValueError('PE4 needs no-HBM, 1.65 GHz and four-worker FP8 expert panels')
    if mode == 'ssm':
        h['cube_flops_per_s_per_core'] = {k:v*4*h['core_hz'] for k,v in PE_PEAK.items()}
        h['vec_bytes_per_cycle'] = 4*32*4
        h['ssm_vector_templates'] = dict(version=1,layout='M32',clock_hz=h['core_hz'],
            calibrated=['expert.swiglu','shared.swiglu','expert.output_cast','expert.m16_acc_add',
                        'expert.fp4_to_fp8'],transport='WSE SRAM',reduction_fallback=True)
        h['status']=dict(h.get('status',{}),peaks='SSM PE peak profile x4',
                         fp32='1024 FLOPs per cycle per PE')
        if isinstance(h['routed_expert_fp8'],dict):
            h['routed_expert_fp8']=dict(h['routed_expert_fp8'],
                cube_model='PE M16 K128 FP8 buffer cycles times instruction count, no global derating')
    h.update(pe_model=mode, pes_per_core=4, cellreg_bytes_per_pe=256*1024,
             pe_cube_flops_per_cycle={k:v/(4*h['core_hz']) for k,v in h['cube_flops_per_s_per_core'].items()},
             pe_vec_fp32_lanes=h['vec_bytes_per_cycle']//16,
             pe_issue_model='one cycle per shared issue and PE register access, SRAM service booked separately',
             pe_cost_model='SSM K128 panel BUF cycles' if mode=='ssm' else 'legacy aggregate throughput',
             pe_vector_model='dominant execution unit per op, analytical fallback for non-probed ops')


@lru_cache(2048)
def vector_kind(name):
    name=name.lower()
    if name in ('rmsnorm','softmax'):
        return 3
    if name=='fp4_fp8':
        return 2
    if name.endswith('.m16_acc_add'):
        return 4  # one FP32 tile on PE0
    if any(x in name for x in ('unpack','cast','_to_fp8','pack','topk','top_k','sort','index_select','quant','gather')):
        return 2
    if any(x in name for x in ('softmax','exp2','lnexp','silu','sigmoid','rmsnorm','rms_norm','rsqrt')):
        return 3
    return 1


@lru_cache(None)
def panel_ticks(m, width, instructions):
    # Partition N over four PEs for M16, M and N over 2x2 PEs for M32.
    from wse_sim.model.cube import cube_block
    if m not in (16,32) or width % 16:
        raise ValueError((m,width))
    n = width * (m//16) // 4
    if 16*128 + 128*n + 16*n*4 > 256*1024:
        raise ValueError('panel operands exceed CellReg')
    return 40*instructions*cube_block(16,128,n,32)[0]


def emit(s, rows, name, deps, logical_id, meta):
    # Only the final shared store represents completion of the logical event.
    ids = [d.id for d in deps if d is not None and d.id >= 0]
    base = (1<<48) + logical_id*32
    ends = []
    for i,(path,start,end,ready,work,pe) in enumerate(rows):
        last = i==len(rows)-1
        eid = logical_id if last else base+i
        if last:
            src = ends
        elif i==0:
            src = ids
        elif pe>=0 and path.endswith('/CellReg') and (i-2)%3==0:
            src = [base+1]
        else:
            src = [eid-1]
        if pe>=0 and (i-2)%3==2:
            ends.append(eid)
        unit = path.rsplit('/',1)[1]
        op = name if unit in PRIVATE[:4] else name+'.'+unit
        if s.compact_sink:
            s.compact_sink(path,op,start,end,ready,eid,0,work,src,(),meta.get('selected_kv_engram_alias'))
        else:
            event = {**s.context, **meta, 'resource':path, 'op_name':op, 'event_id':eid,
                     'start_tick':start,'end_tick':end,'ready_tick':ready,'active_ticks':end-start,
                     'bytes':0,'FLOPs':work,'dependency_ids':src,'pe_id':pe,'vec_worker_ticks':()}
            if s.sink:
                s.sink(event,s)
            else:
                s.events.append(event)
