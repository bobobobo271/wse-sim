"""Finite M32/N64/K128 index scoring with selectable immutable key reuse."""
from math import ceil

from comparison.topology import router
from .mapping import AUX, MAIN
from comparison.scheduler import split
from .vector_cost import vector_workers


TILE = 64
HEADS = 32
HEAD_DIM = 128
WINDOW = 8
MX_QUERY_WINDOW = 4
QUERY_KEY_WINDOW = 2
MX_QUERY_KEY_WINDOW = 3
CELLREG_PER_PE_BYTES = 256*1024
SCORE_BYTES = HEADS*TILE*4
TICKS_PER_SECOND = 66_000_000_000
MX_KEY_BYTES = HEAD_DIM+HEAD_DIM//32
# Native M32 x K128 x N64 MX dot: 524288 FLOPs in 128 active
# Cube cycles on one PE. Aggregate admission keeps the existing efficiency.
MX_FLOPS_PER_PE_CYCLE = 4096


def prefetch_immutable_prefix(w, card, prefix, acquired, layout):
    """Move and widen the shared historical prefix without waiting for query projection."""
    s = w.s
    packed = layout['packed_prefix_staging']
    pieces = [split(prefix,len(MAIN),i)*68 for i in range(len(MAIN))]
    assert max(pieces) <= packed['bytes']
    reads = [s.memory(card,sum(pieces[i*16:(i+1)*16]),[acquired],
                      'index.prefix_source_read',hbm=False,core=AUX[i]) for i in range(len(AUX))]
    delivered = s.tree([(router(card,AUX[i//16]),router(card,core),pieces[i])
                        for i,core in enumerate(MAIN)],reads,'index.prefix_cache_delivery')
    staged = [s.memory(card,size,[delivered],'index.prefix_staging_write',
                       hbm=False,core=core,workspace_offset_bytes=packed['offset'])
              for core,size in zip(MAIN,pieces)]
    if 'query_mx' in layout['bank_fields']:
        shared = prefix//len(MAIN)
        complete = shared//TILE*TILE
        mx_size = complete*MX_KEY_BYTES
        tail = shared-complete
        mx_tail = 'query' not in layout['bank_fields']
        tail_stride = MX_KEY_BYTES if mx_tail else HEAD_DIM*2
        assert mx_size+tail*tail_stride <= layout['immutable_prefix_per_core']
        mx = w.stage(card,'index.prefix_fp4_widen',staged,complete*len(MAIN)*HEAD_DIM*3,
                     complete*len(MAIN)*68,cores=MAIN,output_bytes=mx_size*len(MAIN),
                     input_offset_bytes=packed['offset'],workspace_offset_bytes=0,
                     scale_offset_bytes=complete*HEAD_DIM,value_dtype='fp8_e4m3',scale_dtype='e8m0')
        if mx_tail:
            tail_mx = w.stage(card,'index.prefix_tail_fp4_widen',staged,tail*len(MAIN)*HEAD_DIM*3,
                              tail*len(MAIN)*68,cores=MAIN,output_bytes=tail*MX_KEY_BYTES*len(MAIN),
                              input_offset_bytes=packed['offset']+complete*68,workspace_offset_bytes=mx_size,
                              value_dtype='fp8_e4m3',scale_dtype='e8m0')
            return mx,tail_mx
        bf16 = w.stage(card,'index.query_key_dequant',staged,tail*len(MAIN)*HEAD_DIM*2,
                       tail*len(MAIN)*68,cores=MAIN,output_bytes=tail*len(MAIN)*HEAD_DIM*2,
                       input_offset_bytes=packed['offset']+complete*68,workspace_offset_bytes=mx_size,
                       index_key_scope='immutable_prefix_bf16_tail')
        return mx,bf16
    return w.stage(card,'index.query_key_dequant',staged,prefix*128*2,prefix*68,cores=MAIN,
                   output_bytes=prefix*256,index_key_scope='immutable_prefix',workspace_offset_bytes=0)


def shard_panels(positions, prefix, shards=len(MAIN)):
    """An N64 tail containing any private key is query-dependent."""
    width, rem = divmod(positions,shards)
    shared, prefix_rem = divmod(prefix,shards)
    if rem or prefix_rem or not 0 < shared <= width or width % TILE:
        raise ValueError('tiled index score requires equal whole N64 key shards')
    return tuple(start+TILE <= shared for start in range(0,width,TILE))


def score_index_span(w, card, rows, layout, positions, first, count, deps, scope):
    """Score a per-core tile range into its columns of the existing row-major score bank."""
    s = w.s
    width, tail = divmod(positions,len(MAIN))
    assert not tail and first%TILE==count%TILE==0 and 0<count<=width-first
    region = layout['bank_fields']['scores']
    stride = width*4
    assert rows*stride<=region['valid_bytes']
    offset = s.context['attention_buffer_bank']*w.attention_layout['bank_stride_bytes']+region['offset']
    n = count*len(MAIN)
    traffic = rows*n*HEAD_DIM*2
    operand_reads = {}
    fields = layout['bank_fields']
    mx_tail = scope=='private_tail_tiles' and 'query_mx' in fields and 'query' not in fields
    mx = mx_tail or (scope=='immutable_prefix_tiles' and 'query_mx' in fields)
    key_stride = MX_KEY_BYTES if mx else HEAD_DIM*2
    peak = None
    query_window = WINDOW
    cube_launches = 1
    if mx:
        query_window = w.h.get('index_mx_query_window',MX_QUERY_WINDOW)
        peak = MX_FLOPS_PER_PE_CYCLE*w.h['ssm_vector']['pes']
        cube_launches = ceil(rows/(query_window*w.h['ssm_vector']['pes']))
        operand_reads.update(index_native_cube_cycles_per_pe_tile=128,
                             index_value_dtype='e4m3',index_scale_dtype='e8m0',index_scale_block=32,
                             index_queries_per_pe_window=query_window)
    if scope == 'immutable_prefix_tiles' and w.h.get('index_keep_prefix_tile'):
        # The native Cube chain retains one N64 key tile for up to eight queries.
        # Each query still loads its own M32×K128 operand for each key tile.
        key_loads = ceil(rows/query_window)
        key_bytes = key_loads*n*key_stride
        query_bytes = rows*HEADS*key_stride*(n//TILE)
        if w.h.get('index_keep_query_pairs'):
            window = MX_QUERY_KEY_WINDOW if mx else QUERY_KEY_WINDOW
            query_loads = ceil(count/(window*TILE))
            retained = rows*HEADS*key_stride*query_loads*len(MAIN)
            cellreg = (query_window*HEADS*key_stride+window*TILE*key_stride
                       +window*query_window*SCORE_BYTES)
            assert cellreg<=CELLREG_PER_PE_BYTES
            w.index_score_bytes['retained_query_sram_saved'] += query_bytes-retained
            query_bytes = retained
            operand_reads.update(index_query_loads=query_loads,index_query_key_window=window,
                                 index_query_cellreg_bytes=cellreg)
        traffic = key_bytes + query_bytes
        operand_reads.update(index_key_loads_per_tile=key_loads,
                             index_key_bytes_per_core=key_bytes//len(MAIN),
                             index_query_bytes_per_core=query_bytes//len(MAIN))
    if mx_tail:
        traffic = rows*n*key_stride+rows*HEADS*key_stride*(n//TILE)
    elif scope=='private_tail_tiles' and 'query_mx' in layout['bank_fields']:
        traffic += rows*HEADS*HEAD_DIM*2*(n//TILE)
    return w.stage(card,'index.score',deps,2*rows*HEADS*HEAD_DIM*n,traffic,
                   unit='Cube',dtype='mxfp8' if mx else 'bf16',cores=MAIN,shape=[rows,HEADS,HEAD_DIM,n],
                   cube_flops_per_cycle=peak,cube_launches=cube_launches,
                   output_bytes=rows*n*4,index_score_scope=scope,index_key_first_per_core=first,
                   index_key_count_per_core=count,staging_output_offset_bytes=offset+first*4,
                   score_row_stride_bytes=stride,**operand_reads)


def distribute_mx_query(w, card, layer, rows, query, layout):
    """Rotate and FP4-quantize projection shards, then distribute same-value MX operands."""
    s = w.s
    region = layout['bank_fields']['query_mx']
    bank_base = s.context['attention_buffer_bank']*w.attention_layout['bank_stride_bytes']
    offset = bank_base+region['offset']
    total = rows*HEADS*MX_KEY_BYTES
    assert total<=region['valid_bytes']
    shards = [(entry['core'],entry['columns']) for entry in w.weights[f'{layer}.index_q']['shards']
              if entry['columns']]
    root = shards[0][0]
    parts, sizes = [], []
    for _, tiles in shards:
        assert all(start%TILE==0 and valid==pad==TILE for start,valid,pad in tiles)
        elements = rows*TILE*len(tiles)
        rotated = rows*TILE*sum(start%HEAD_DIM==TILE for start,_,_ in tiles)
        # Estimate absmax, scale, normalization, clipping and casts. RoPE
        # adds real/imaginary multiply-add and sin/cos reads on its half.
        parts.append((elements*12+rotated*3,elements*2+rotated*2))
        sizes.append(elements+elements//32)
    assert sum(sizes)==total
    prepared = w.stage(card,'index.query_rope_fp4_to_mx',[query],0,0,
                       cores=tuple(c for c,_ in shards),per_core=parts,outputs=sizes,
                       staging_output_offset_bytes=offset,quant_block=32,scale_dtype='e8m0',
                       output_columns_by_lane=[tiles for _,tiles in shards])
    if w.h.get('nohbm_index_query_multicast'):
        # The N64 shards are disjoint even when adjacent shards of one head
        # have different producers. Preserve their original offsets at every
        # scanner and charge each source once per shared multicast edge.
        sources = tuple((core,size) for (core,_),size in zip(shards,sizes,strict=True))
        moves = [(core,target,size) for core,size in sources for target in MAIN]
        return w.direct_hbm.copy(
            card,moves,[prepared],'index.mx_query_multicast','index_query',
            multicast=True,copy_local=True,staging_offset_bytes=offset,
            output_columns_by_source=tuple((core,tiles) for core,tiles in shards),
            output_layout='query, head, dimension')
    fragments = [(core,size) for (core,_),size in zip(shards,sizes) if core!=root]
    reads = [s.memory(card,size,[prepared],'index.mx_query_fragment_read',hbm=False,core=core,
                      staging_offset_bytes=offset) for core,size in fragments]
    gathered = s.tree([(router(card,c),router(card,root),size) for c,size in fragments],
                      [prepared,*reads],'index.mx_query_gather',collective=True)
    packed = s.memory(card,total-sizes[0],[gathered],'index.mx_query_pack',hbm=False,core=root,
                      staging_offset_bytes=offset+sizes[0])
    source = s.memory(card,total,[packed],'index.mx_query_broadcast_read',hbm=False,core=root,
                      staging_offset_bytes=offset)
    transfer = s.tree([(router(card,root),router(card,c),total) for c in MAIN if c!=root],
                      [source],'index.mx_query_broadcast',broadcast=True,collective=True)
    destinations = [s.memory(card,total,[transfer],'index.mx_query_delivery',hbm=False,core=c,
                             staging_offset_bytes=offset) for c in MAIN if c!=root]
    return s.join('index.mx_queries_visible',[source,*destinations])


def decode_mx_query_tail(w, card, rows, query, layout):
    s = w.s
    offset = (s.context['attention_buffer_bank']*w.attention_layout['bank_stride_bytes']
              +layout['bank_fields']['query']['offset'])
    elements = rows*HEADS*HEAD_DIM*len(MAIN)
    return w.stage(card,'index.query_mx_to_bf16',[query],elements*4,rows*HEADS*MX_KEY_BYTES*len(MAIN),
                   cores=MAIN,output_bytes=elements*2,staging_output_offset_bytes=offset)


def distribute_query(w, card, layer, rows, query, weights):
    s = w.s
    shards = w.weights[f'{layer}.index_q']['shards']
    root = shards[0]['core']
    sources = [(entry['core'], rows*2*sum(valid for _,valid,_ in entry['columns']))
               for entry in shards]
    assert sum(size for _,size in sources) == rows*HEADS*HEAD_DIM*2
    assert {x['core'] for x in w.weights[f'{layer}.index_weight']['shards'] if x['bytes']} == {root}
    reads = [s.memory(card,size,[query],'index.score_query_shard_read',hbm=False,core=core)
             for core,size in sources if core != root and size]
    paths = [(router(card,core),router(card,root),size) for core,size in sources if core != root and size]
    gathered = s.tree(paths,[query,*reads],'index.score_query_gather',collective=True)
    pack = s.memory(card,sum(size for core,size in sources if core != root),[gathered],
                    'index.score_query_pack',hbm=False,core=root)
    scale = w.stage(card,'index.score_scale_weights',[weights],rows*HEADS,rows*HEADS*2,
                    cores=(root,),output_bytes=rows*HEADS*4)
    size = rows*HEADS*(HEAD_DIM*2+4)
    source = s.memory(card,size,[pack,scale],'index.score_query_broadcast_read',hbm=False,core=root)
    paths = [(router(card,root),router(card,core),size) for core in MAIN if core != root]
    arrived = s.tree(paths,[source],'index.score_query_broadcast',broadcast=True,collective=True)
    ends = [s.memory(card,size,[arrived],'index.score_query_delivery',hbm=False,core=core)
            for core in MAIN if core != root]
    return s.join('index.score_queries_visible',[source,*ends])


def tiled_index_scores(w, card, layer, rows, positions, prefix, query, weights, keys):
    s,h = w.s,w.h
    keep = h['index_score_keys']=='resident'
    panels = shard_panels(positions,prefix)
    layout = w.full_scan_layouts[layer]
    region = layout['bank_fields']['score_tile']
    assert 2*WINDOW*SCORE_BYTES <= region['valid_bytes']
    query_ready = distribute_query(w,card,layer,rows,query,weights)
    cube_rate = h['cube_flops_per_s_per_core']['bf16']*h['cube_efficiency']
    vec_rate = h['vec_bytes_per_cycle']*h['core_hz']*h['vec_efficiency']
    completed = []
    for core in MAIN:
        base = f'System/Cards/Card {card}/Die {core//34}/Core {core}'
        slots = [None,None]
        wave = 0
        prior_cube = None
        for panel, shared in enumerate(panels):
            for first in range(0,rows,WINDOW):
                count = min(WINDOW,rows-first)
                # All 32 heads run for each query. A B tile that mixes the tail
                # of the prefix and private keys is reloaded for each query.
                loads = int(first==0) if shared and keep else count
                key_bytes = loads*TILE*HEAD_DIM*2
                query_bytes = count*HEADS*HEAD_DIM*2
                output = count*TILE*4
                dense = count*SCORE_BYTES
                flops = count*2*HEADS*HEAD_DIM*TILE
                head_ops = count*TILE*(HEADS*2+HEADS-1)
                slot = wave % 2
                scope = dict(score_queries=count, query_offset=first, key_panel=panel,
                             shared_prefix=shared, key_loads=loads,
                             score_buffer_offset=region['offset']+slot*WINDOW*SCORE_BYTES)
                # Advance the local A/B stream with the previous Cube window;
                # only one user's N64 key tile remains live across that fence.
                operands = s.memory(card,query_bytes+key_bytes,[keys,query_ready,prior_cube],
                                    'index.score_operand_read',hbm=False,core=core,**scope)
                cube = s.event('index.score',base+'/Cube',[operands,slots[slot]],
                               ticks=640*count+ceil(flops*TICKS_PER_SECOND/cube_rate),flops=flops,**scope)
                prior_cube = cube
                spilled = s.event('index.score_tile_write',base+'/MEM',[cube],
                                  ticks=40+ceil(dense*TICKS_PER_SECOND/h['sram_Bps_per_core']),
                                  nbytes=dense,**scope)
                head_io = dense+count*HEADS*4
                head_input = s.memory(card,head_io,[spilled],'index.score_head_read',
                                      hbm=False,core=core,**scope)
                casts = vector_workers(h,'cast',count*HEADS*TILE)
                final_cast = vector_workers(h,'cast',count*TILE)
                # Two BF16 round trips and one final round plus widening. This
                # is an estimated Vec cost using the resident conversion probe.
                vec = s.event('index.score_head_reduce',base+'/Vec',[head_input],
                              ticks=320+4*max(casts)+2*max(final_cast)
                              +ceil(max(head_io,head_ops*4)*TICKS_PER_SECOND/vec_rate),
                              flops=head_ops,**scope)
                slots[slot] = vec
                completed.append(s.event('index.score_shard_write',base+'/MEM',[vec],
                                 ticks=40+ceil(output*TICKS_PER_SECOND/h['sram_Bps_per_core']),
                                 nbytes=output,**scope))
                for name,work,size in [('index.score',flops,query_bytes+key_bytes),
                                       ('index.score_head_reduce',head_ops,head_io)]:
                    w.ledger[name]['FLOPs'] += work
                    w.ledger[name]['logical_bytes'] += size
                    w.ledger[name]['calls'] += 1
                w.index_score_bytes['key_sram_read'] += key_bytes
                w.index_score_bytes['query_sram_read'] += query_bytes
                w.index_score_bytes['score_sram_roundtrip'] += dense*2
                w.index_score_bytes['reduced_score_bytes'] += output
                wave += 1
    return s.join('index.score_complete',completed)


def retain_candidate_ids(w,card,first,score,chosen):
    """L20 reduces groups of eight aligned scores before reusing the scanner bank."""
    from .nohbm import BANKS
    bank = w.s.context['attention_buffer_bank']
    layout = w.full_scan_layouts[20]
    base = bank*layout['bank_capacity']
    fields = layout['bank_fields']
    blocks = 32*16384
    assert fields['scores']['valid_bytes']==blocks*8*4//128
    assert fields['local_candidates']['valid_bytes']>=blocks*4//128
    scratch = base+fields['local_candidates']['offset']
    reduced = w.stage(card,'index.candidate_block_max',[score,chosen],blocks*7,blocks*8*4,
        cores=MAIN,output_bytes=blocks*4,staging_input_offset_bytes=base+fields['scores']['offset'],
        staging_output_offset_bytes=scratch)
    # Keep existing top-512 output and residual live. Use the upper 256 KiB
    # of each reducer's 512 KiB merge workspace after the merge completes.
    roots = tuple(MAIN[4*i] for i in range(32))
    dest = layout['workspace_bank_offsets'][bank]+32*5120*8+256*1024
    exchanged = w.direct_hbm.copy(card,[(src,dst,512) for src in MAIN for dst in roots],
        [reduced],'index.candidate_transpose','candidate_maxima',copy_local=True,
        staging_input_offset_bytes=scratch,workspace_output_offset_bytes=dest)
    # Same vector cost model as the other top-k stages. Preserve source
    # ordinals through selection and charge a second pass for sorting IDs.
    size = 32*2048*4
    selected = w.stage(card,'index.candidate_block_topk',[exchanged],blocks*12,blocks*4,
        cores=roots,output_bytes=size,workspace_input_offset_bytes=dest,
        workspace_output_offset_bytes=dest+65536)
    ordered = w.stage(card,'index.candidate_sort_ids',[selected],32*2048*11,size,
        cores=roots,output_bytes=size,workspace_input_offset_bytes=dest+65536,
        workspace_output_offset_bytes=dest+73728)
    stored = w.direct_hbm.copy(card,[(src,dst,512) for src in roots for dst in BANKS],
        [ordered],'index.candidate_id_store','candidate_ids',store=True,copy_local=True,
        workspace_input_offset_bytes=dest+73728,candidate_bank_offset_bytes=first*512)
    w.index_score_bytes['candidate_ids_written'] += size
    w.state[card,'candidate',first] = (w.iteration,stored)
    return stored


def load_candidate_keys(w,card,first,deps):
    layout = w.memory['candidate_layout']
    base = w.s.context['attention_buffer_bank']*w.attention_layout['bank_stride_bytes']
    def address(name):
        return base+layout['fields'][name]['offset']
    from .nohbm import BANKS
    version,stored = w.state[card,'candidate',first]
    assert version==w.iteration and 0<=first<=224 and first%32==0
    ids = w.direct_hbm.copy(card,[(BANKS[i//8],dst,32*16*4) for i,dst in enumerate(MAIN)],
        [stored,*deps],'index.private_candidate_ids','candidate_ids',copy_local=True,
        staging_offset_bytes=address('block_ids'),candidate_bank_offset_bytes=first*512)
    w.index_score_bytes['candidate_ids_read'] += 32*2048*4
    if w.h.get('candidate_replicas'):
        from .nohbm import gather_candidate_keys
        return ids,gather_candidate_keys(w,card,first,ids,address('packed'))
    loaded = w.fetch_to(card,len(MAIN)*32*128*68,[ids],
                        'index.private_or_candidate_read',MAIN,copy_local=True,
                        staging_offset_bytes=address('packed'))
    return ids,loaded


def candidate_scores(w,card,layer,query,weights,first,prefetched=None):
    """Process 128 keys per row and core, using one 64-key BF16 slice twice."""
    s = w.s
    layout = w.memory['candidate_layout']
    bank = s.context['attention_buffer_bank']
    def address(name):
        return bank*w.attention_layout['bank_stride_bytes']+layout['fields'][name]['offset']
    def multicast(key,token,field):
        entries = w.weights[f'{layer}.{key}']['shards']
        sources = [(a['core'],32*sum(n for _,n,_ in a['columns'])*2) for a in entries if a['bytes']]
        assert sum(n for _,n in sources)==layout['fields'][field]['bytes']
        return w.direct_hbm.copy(card,[(src,dst,n) for src,n in sources for dst in MAIN],
            [token],'index.candidate_'+field,'candidate_'+field,multicast=True,copy_local=True,
            staging_offset_bytes=address(field))
    q = multicast('index_q',query,'query')
    weight = multicast('index_weight',weights,'weight')
    ids,loaded = prefetched if prefetched is not None else load_candidate_keys(
        w,card,first,[query,weights])
    count = 32*64*len(MAIN)
    widened = bank*layout['workspace_stride']+layout['workspace']['widened']['offset']
    previous = loaded
    for half in (0,1):
        ready = w.stage(card,'index.query_key_dequant',[previous],count*128*2,count*68,
            cores=MAIN,output_bytes=count*256,workspace_offset_bytes=widened,
            staging_input_offset_bytes=address('packed')+half*64*68,key_row_stride=128*68)
        previous = w.stage(card,'index.score',[ready,q,weight],2*count*32*128,
            count*256+len(MAIN)*32*(32*128*2+32*2),unit='Cube',dtype='bf16',cores=MAIN,
            shape=[32,32,128,64],output_bytes=count*4,workspace_offset_bytes=widened,
            staging_output_offset_bytes=address('scores')+half*64*4,score_row_stride_bytes=128*4,
            index_key_count_per_core=64,index_key_first_per_core=half*64)
    # Each scanner retains all 128 records, with the original 12 ops/score.
    records = 2*count
    w.index_score_bytes['candidate_rows'] += records
    return w.stage(card,'index.local_topk',[previous,ids],records*12,records*4+records//8*4,
                   cores=MAIN,output_bytes=records*8,staging_input_offset_bytes=address('scores'),
                   position_block_offset_bytes=address('block_ids'),
                   staging_output_offset_bytes=address('local'))
