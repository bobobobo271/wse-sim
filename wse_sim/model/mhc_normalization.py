"""Compute the mHC residual norm on the existing hidden-state shards."""

from wse_sim.engine.topology import router

from .mapping import AUX, GROUPS, MAIN, align


COEFF_ROW_BYTES = 24*4
MHC_CORES = MAIN[::8]
MHC_WAVE_ROWS = 32


def allocate_coefficients(w):
    """Reserve one attention and one FFN coefficient table per card."""
    role_stride = align(w.b*4*COEFF_ROW_BYTES)
    size = 2*role_stride
    bases = {}
    for core in MAIN:
        row = w.memory['per_core'][core]
        base = align(row['total'])
        end = base+size
        if end > w.h['sram_bytes_per_core']:
            raise ValueError(f'mHC coefficient retention exceeds Core {core} SRAM')
        bases[core] = base
        w.allocations.append(dict(core=core,tensor='mhc_coefficients',category='reserved',
                                  offset=base,valid_bytes=size,allocated_bytes=size))
        w.memory['per_card_sram_bytes'] += end-row['total']
        row['total'] = end
    if not w.h.get('no_hbm'):
        w.memory['init_minimum_seconds'] = w.memory['per_card_sram_bytes']/w.h['hbm_Bps_per_card']
    return dict(bases=bases,role_stride=role_stride,bytes_per_core=size,row_bytes=COEFF_ROW_BYTES)


def allocate_branch_scratch(w):
    """Keep the pipelined coefficient arm disjoint from Attention and FFN."""
    rows = MHC_WAVE_ROWS
    local_k = 4*5120//len(MHC_CORES)
    result = rows*COEFF_ROW_BYTES
    projection = align(rows*local_k*2+(local_k//128+1)*result)
    norm_root = align(rows*4*(len(MAIN)+1)+result)
    layout = {}
    for core in (*MAIN,*AUX):
        row = w.memory['per_core'][core]
        base = align(row['total'])
        projection_bytes = projection if core in MHC_CORES else 0
        norm_stride = norm_root if core==MAIN[0] else align(result)
        size = projection_bytes+2*norm_stride
        end = base+size
        if end > w.h['sram_bytes_per_core']:
            raise ValueError(f'mHC overlap scratch exceeds Core {core} SRAM')
        layout[core] = dict(projection_base=base,projection_bytes=projection_bytes,
                            norm_base=base+projection_bytes,norm_stride=norm_stride)
        w.allocations.append(dict(core=core,tensor='mhc_overlap_scratch',category='reserved',
                                  offset=base,valid_bytes=size,allocated_bytes=size))
        w.memory['per_card_sram_bytes'] += end-row['total']
        row['total'] = end
    if not w.h.get('no_hbm'):
        w.memory['init_minimum_seconds'] = w.memory['per_card_sram_bytes']/w.h['hbm_Bps_per_card']
    return layout


def norm_scratch(w, core, bank):
    scratch = w.mhc_overlap_scratch[core]
    return scratch['norm_base']+bank*scratch['norm_stride']


def coefficient_row_offset(layout, name, first, rows):
    start = first*COEFF_ROW_BYTES
    if start+rows*COEFF_ROW_BYTES > layout['role_stride']:
        raise ValueError('mHC coefficient row exceeds the request partition')
    return start+(layout['role_stride'] if 'ffn' in name else 0)


def residual_rsqrt(w, card, dep, rows, name):
    s = w.s
    bank = s.context['attention_buffer_bank']
    field = w.attention_layout['fields']['projection_input_bf16']
    base = bank*w.attention_layout['bank_stride_bytes']+field['offset']
    part_bytes = rows*4
    scratch_end = base+part_bytes*(len(MAIN)+1)+2*rows*24*4
    if scratch_end > base+field['bytes']:
        raise ValueError('mHC normalization scratch exceeds the projection input field')
    root, *peers = MAIN
    bases = {c:base for c in MAIN}
    if w.h.get('mhc_carried_mix'):
        bases = {c:norm_scratch(w,c,bank) for c in MAIN}
        base = bases[root]
    columns = 4*5120//len(MAIN)
    partial = w.stage(card,name+'.norm_shard',[dep],rows*len(MAIN)*(3*columns-1),
                      rows*len(MAIN)*columns*2,cores=MAIN,output_bytes=part_bytes*len(MAIN),
                      staging_output_offsets=bases,accumulator_dtype='fp32')
    reads = [s.memory(card,part_bytes,[partial],name+'.norm_shard_read',hbm=False,core=core,
                      staging_offset_bytes=bases[core]) for core in peers]
    moved = s.tree([(router(card,core),router(card,root),part_bytes) for core in peers],
                   reads,name+'.norm_gather',collective=True)
    committed = s.memory(card,part_bytes*len(peers),[moved],name+'.norm_shards_write',
                         hbm=False,core=root,staging_offset_bytes=base+part_bytes)
    scale_offset = base+part_bytes*len(MAIN)
    rsqrt = w.stage(card,name+'.norm_reduce',[partial,committed],rows*(len(peers)+3),
                    part_bytes*len(MAIN),cores=(root,),output_bytes=part_bytes,
                    staging_input_offset_bytes=base,staging_output_offset_bytes=scale_offset,
                    accumulator_dtype='fp32')
    return rsqrt,scale_offset


def normalize_coefficients(w, card, rows, name, coeff, norm, scale_offset):
    s = w.s
    root = GROUPS[0][0]
    full_bytes = rows*COEFF_ROW_BYTES
    coeff_offset = scale_offset+rows*4
    scaled = w.stage(card,name+'.scale_coefficients',[coeff,norm],rows*24,full_bytes+rows*4,
                     cores=(root,),output_bytes=full_bytes,scale_offset_bytes=scale_offset,
                     staging_output_offset_bytes=coeff_offset)
    send = s.memory(card,full_bytes,[scaled],name+'.coefficient_source_read',
                    hbm=False,core=root,staging_offset_bytes=coeff_offset)
    parts = [rows//len(AUX)+(lane<rows%len(AUX)) for lane in range(len(AUX))]
    assigned = [(core,count*COEFF_ROW_BYTES) for core,count in zip(AUX,parts) if count]
    delivered = s.tree([(router(card,root),router(card,core),amount) for core,amount in assigned],
                       [send],name+'.coefficient_delivery')
    bank = s.context['attention_buffer_bank']
    scratch = bank*w.attention_layout['bank_stride_bytes']+w.attention_layout['fields']['projection_input_bf16']['offset']
    bases = {c:norm_scratch(w,c,bank) if w.h.get('mhc_carried_mix') else scratch for c in AUX}
    placed = [s.memory(card,amount,[delivered],name+'.coefficient_destination_write',
                       hbm=False,core=core,staging_offset_bytes=bases[core]) for core,amount in assigned]
    sinkhorn = w.stage(card,name+'.sinkhorn_norm',placed,0,0,cores=AUX,
                       per_core=[(count*20*16*12,count*24*4) for count in parts],
                       outputs=[count*COEFF_ROW_BYTES for count in parts],
                       staging_input_offsets=bases,staging_output_offsets=bases)
    reads = [s.memory(card,amount,[sinkhorn],name+'.mix_coefficients_read',hbm=False,core=core,
                      staging_offset_bytes=bases[core])
             for core,amount in assigned]
    arrived = s.tree([(router(card,core),router(card,dst),amount)
                      for core,amount in assigned for dst in MAIN],reads,
                     name+'.mix_coefficients_multicast',broadcast=True,distinct_sources=True)
    layout = w.mhc_coefficient_layout
    offset = coefficient_row_offset(layout,name,s.context['query_tile']*32,rows)
    writes = [s.memory(card,full_bytes,[arrived],name+'.mix_coefficients_commit',hbm=False,core=core,
                       staging_offset_bytes=layout['bases'][core]+offset) for core in MAIN]
    return s.join(name+'.mix_coefficients_visible',writes), scaled
