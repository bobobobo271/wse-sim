"""Shard the target MoE router input dimension over fixed core groups."""
from wse_sim.engine.topology import router
from .mapping import AUX, MAIN, router_k_cores


def split_router_logits(w, card, layer, rows, norm):
    s = w.s
    bank = s.context['attention_buffer_bank']
    layout = w.attention_layout
    field = layout['fields']['projection_input_bf16']
    base = bank*layout['bank_stride_bytes']+field['offset']
    placement = router_k_cores(w.h)
    k, n = 5120//len(placement), 384
    owners_per_slice = len(MAIN)//len(placement)
    input_bytes, partial_bytes = rows*k*2, rows*64*4
    if input_bytes+len(placement)*partial_bytes > field['bytes'] or rows*n*4 > field['bytes']:
        raise ValueError('split router operands exceed the projection staging field')

    # Each normalized hidden row has equal contiguous 40-column BF16
    # shards on MAIN. Send each input shard only to its K-slice owners.
    lane_bytes = rows*40*2
    reads = [s.memory(card,lane_bytes,[norm],'moe.router.input_shard_read',hbm=False,
                      core=core,hidden_column_offset=i*40) for i,core in enumerate(MAIN)]
    arrived = s.tree([(router(card,core),router(card,dest),lane_bytes)
                     for i,core in enumerate(MAIN) for dest in placement[i//owners_per_slice]],
                     reads,'moe.router.input_half_multicast',broadcast=True,collective=True,
                     distinct_sources=True)

    partials = []
    for part, cores in enumerate(placement):
        inputs = [s.memory(card,input_bytes,[arrived],'moe.router.input_half_write',hbm=False,
                           core=core,staging_offset_bytes=base,k_offset=part*k) for core in cores]
        s.context['router_k_offset'] = part*k
        s.context['router_operand_offset_bytes'] = base
        s.context['router_local_partial_offset_bytes'] = base+input_bytes
        try:
            done = w.router_gemm(card,layer,f'{layer}.router_k{part}',rows,norm,inputs,result_bytes=4)
        finally:
            for field in ('router_k_offset','router_operand_offset_bytes','router_local_partial_offset_bytes'):
                s.context.pop(field)
        partials.append(done)

    first, peers = placement[0], placement[1:]
    reads = [s.memory(card,partial_bytes,[done],'moe.router.partial_read',
                      hbm=False,core=core,staging_offset_bytes=base+input_bytes)
             for cores,done in zip(peers,partials[1:]) for core in cores]
    moved = s.tree([(router(card,src),router(card,dst),partial_bytes)
                    for cores in peers for src,dst in zip(cores,first)],
                   reads,'moe.router.partial_to_owner',collective=True)
    writes = [s.memory(card,partial_bytes,[moved],'moe.router.partial_write',hbm=False,
                       core=core,staging_offset_bytes=base+input_bytes+part*partial_bytes)
              for part in range(1,len(placement)) for core in first]
    logits = w.stage(card,'moe.router.partial_reduce',[partials[0],*writes],rows*n*len(peers),
                     rows*n*4*len(placement),
                     cores=first,output_bytes=rows*n*4,accumulator_dtype='fp32',
                     output_offset_bytes=base+input_bytes)
    sends = [s.memory(card,partial_bytes,[logits],'moe.router.logits_source_read',hbm=False,
                      core=core,staging_offset_bytes=base+input_bytes) for core in first]
    owners = [(aux, rows//len(AUX) + (i<rows%len(AUX))) for i,aux in enumerate(AUX)]
    distributed = s.tree([(router(card,src),router(card,dst),count*64*4)
                          for src in first for dst,count in owners],sends,
                          'moe.router.logits_to_topk',collective=True)
    output = [s.memory(card,count*n*4,[distributed],'moe.router.topk_input_write',
                       hbm=False,core=dst,staging_offset_bytes=base) for dst,count in owners if count]
    return s.join('moe.router.fp32_logits_visible',output)
