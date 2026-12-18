"""Die-local input-dimension shards for the ratio-two KV projections."""
from wse_sim.engine.topology import router
from .mapping import GROUPS, MAIN


COMPRESSION_DIE_CORES = tuple(GROUPS[2*die] for die in range(4))


def compression_split_enabled(hw, model, layer):
    return (hw.get('kv_compression_split_k', False) and layer in (2,8,14,20)
            and model['compress_ratios'][layer] == 2)


def split_compression_projections(w, card, layer, rows, hidden):
    s = w.s
    bank = s.context['attention_buffer_bank']
    layout = w.attention_layout
    field = layout['fields']['projection_input_bf16']
    base = bank*layout['bank_stride_bytes']+field['offset']
    groups = COMPRESSION_DIE_CORES
    parts = len(groups)
    in_bytes = rows*1280*2
    out_bytes = rows*64*4
    comp_base = base+in_bytes
    gate_base = comp_base+parts*out_bytes
    if in_bytes+2*parts*out_bytes > field['bytes']:
        raise ValueError('split KV compression exceeds projection staging')

    input_shard = rows*40*2
    reads = [s.memory(card,input_shard,[hidden],'kv.compression.input_read',hbm=False,
                      core=core,hidden_column_offset=i*40) for i,core in enumerate(MAIN)]
    moved = s.tree([(router(card,src),router(card,dst),input_shard)
                    for i,src in enumerate(MAIN) for dst in groups[i//32]],
                   reads,'kv.compression.input_multicast',broadcast=True,collective=True,distinct_sources=True)
    owners = groups[0][:8]
    transfers, sources, incoming = [], [], []
    own_comp = None
    for part,group in enumerate(groups):
        for offsets,name,key,region in ((group[:8],'kv.compression','compress',comp_base),
                                        (group[8:],'kv.compression_gate','compress_gate',gate_base)):
            inputs = [s.memory(card,in_bytes,[moved],name+'.input_write',hbm=False,
                               core=core,staging_offset_bytes=base,k_offset=part*1280)
                      for core in offsets]
            done = w.gemm(card,name,f'{layer}.{key}_k{part}',rows,inputs,result_bytes=4)
            if part==0 and key=='compress':
                own_comp = done
                continue
            for source,destination in zip(offsets,owners):
                sources.append(s.memory(card,out_bytes,[done],name+'.partial_read',hbm=False,
                                        core=source,staging_offset_bytes=comp_base))
                transfers.append((router(card,source),router(card,destination),out_bytes))
                incoming.append((name,destination,region+part*out_bytes))
    delivered = s.tree(transfers,sources,'kv.compression.partial_exchange',collective=True)
    visible = [
        s.memory(card,out_bytes,[delivered],name+'.partial_write',hbm=False,core=core,
                 staging_offset_bytes=offset) for name,core,offset in incoming
    ]
    reduced = []
    for name,region in (('kv.compression',comp_base),('kv.compression_gate',gate_base)):
        reduced.append(w.stage(
            card,name+'.partial_reduce',[own_comp,*visible],rows*512*(parts-1),rows*512*4*parts,
            cores=owners,output_bytes=rows*512*4,accumulator_dtype='fp32',output_offset_bytes=region))
    return tuple(reduced)
