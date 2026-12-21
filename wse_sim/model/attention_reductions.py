"""Finite index and output-projection reductions for the attention dataflow."""

from functools import lru_cache
from wse_sim.engine.topology import router
from .mapping import GROUPS, MAIN, align, columns

INDEX_TOP_K = 512
INDEX_RECORD_BYTES = 8  # FP32 score and uint32 position
OUTPUT_WIDTH = 5120


def column_projection_layers(h):
    return h.get('nohbm_wo_b_column_shards') or ()

def uses_die_projection(h,layer):
    return (layer==2 and h.get('nohbm_wo_b_l2_die_k')) or layer in h.get('die_projection_layers',())

def die_projection_columns():
    # Exactly ten 16-column units per worker. The last 32 columns are
    # a real narrow tile and retain their K128 partial sums.
    return [[(160*i+j,width,width) for j,width in ((0,64),(64,64),(128,32))]
            for i in range(32)]

def die_projection_groups():
    return tuple(GROUPS[g]+GROUPS[g+1] for g in range(0,len(GROUPS),2))


def output_projection_column_workers():
    # Each die owns 1280 output columns (20 N64 tiles). Spread the
    # contributors across mesh rows while keeping each column on its die.
    return tuple(core for lane,core in enumerate(MAIN) if lane%8 in (0,2,3,5,6))


def index_merge_workspace(rows):
    """Largest per-reducer index allocation within one attention bank."""
    local_shards = len(MAIN) // 4
    retained_lists = local_shards + 4
    return rows * OUTPUT_WIDTH * 8 + retained_lists * INDEX_TOP_K * INDEX_RECORD_BYTES


def hierarchical_index_merge(w, card, rows, local, size, roots, *, implicit_positions=False,
                             score_spans=(), candidates_per_shard=INDEX_TOP_K):
    """Each Die reduces its exact local candidates before the final merge."""
    s = w.s
    die_lanes = len(MAIN) // 4
    row_bytes = INDEX_TOP_K * INDEX_RECORD_BYTES
    input_record_bytes = INDEX_RECORD_BYTES//2 if implicit_positions else INDEX_RECORD_BYTES
    if size != rows * len(MAIN) * candidates_per_shard * input_record_bytes:
        raise ValueError('hierarchical merge input size mismatch')
    buffered = candidates_per_shard==128 and w.h.get('candidate_banks')
    if candidates_per_shard == INDEX_TOP_K:
        placement = w.full_scan_layouts[s.context['layer_id']]
        bank0, bank1 = placement['workspace_bank_offsets']
        if index_merge_workspace(rows) > bank1 - bank0:
            raise ValueError('hierarchical merge exceeds the per-wave workspace')
    else:
        # Short re-index: retain explicit source IDs. Reserve the residual,
        # private keys, scores, local records, die inputs and final lists.
        if (candidates_per_shard!=128 or implicit_positions or score_spans
                or not w.h.get('nohbm_direct_index') or s.context['attention_buffer_bank'] not in ((0,1) if buffered else (0,))
                or rows!=32 or s.context['layer_id'] not in (24,28,32,36)):
            raise ValueError('short index needs one complete M32 bank and explicit IDs')
        workspace = (rows*OUTPUT_WIDTH*8 + rows*candidates_per_shard*(256+4+input_record_bytes)
                     + die_lanes*candidates_per_shard*input_record_bytes + 6*row_bytes)
        if buffered:
            layout = w.memory['candidate_layout']
            bank = s.context['attention_buffer_bank']
            base = bank*layout['workspace_stride']
            die_input = base+layout['workspace']['die']['offset']
            local_source = bank*w.attention_layout['bank_stride_bytes']+layout['fields']['local']['offset']
            output = base+layout['workspace']['lists']['offset']
            assert die_input+size//len(MAIN)<=output and output+6*row_bytes<=base+layout['workspace_stride']
        elif workspace > w.h['core_workspace_bytes']:
            raise ValueError('short index exceeds core workspace')
    workers = tuple(MAIN[die * die_lanes + i] for die in range(4) for i in range(rows))
    incremental = bool(score_spans and w.h.get('nohbm_index_incremental_topk'))
    per_score_ops = 13 if implicit_positions else 12
    local_topk = w.h.get('nohbm_index_topk_per_die',False)
    topk_by_worker = {}

    def reduce_die(cores, deps, nbytes):
        return w.stage(card,'index.die_merge_topk',deps,len(cores)*die_lanes*candidates_per_shard*per_score_ops,
                       nbytes,cores=cores,output_bytes=len(cores)*row_bytes,candidate_scope='one_die_per_row',
                       **(dict(workspace_input_offset_bytes=die_input,workspace_output_offset_bytes=output)
                          if buffered else {}),input_record_bytes=input_record_bytes,
                       positions='shard_start_plus_offset' if implicit_positions else 'explicit_uint32')

    die_topk = None
    if w.h.get('nohbm_direct_attention_reductions') or w.h.get('nohbm_direct_index'):
        # Score shards are already resident on the scanning die. Transpose
        # [position shard, query] to [query, position shard] within that die.
        bank = s.context['attention_buffer_bank']
        if score_spans:
            assert implicit_positions
            (prefix_first,prefix_rows,_),(tail_first,tail_rows,_) = score_spans
            assert prefix_first == 0 and tail_first == prefix_rows and tail_first+tail_rows == INDEX_TOP_K
            score_base = bank*placement['bank_capacity']+placement['bank_fields']['scores']['offset']
            candidate_base = placement['workspace_bank_offsets'][bank]+rows*OUTPUT_WIDTH*8
        copies = []
        by_die = [[] for _ in range(4)]
        prefix_topk = None
        for first,count,ready in score_spans or ((0,candidates_per_shard,local),):
            meta = dict(workspace_bank=bank)
            if buffered:
                meta.update(staging_source_offset_bytes=local_source,workspace_destination_offset_bytes=die_input)
            if score_spans:
                # Both writes target disjoint columns of the same reducer
                # input, in original [scanning core, position] order.
                meta.update(index_score_first=first, index_score_count=count,
                            staging_source_offset_bytes=score_base+first*input_record_bytes,
                            workspace_destination_offset_bytes=candidate_base+first*input_record_bytes,
                            score_shard_stride_bytes=INDEX_TOP_K*input_record_bytes,
                            destination_order='scanning_core_then_position')
            span_copies = []
            for die in range(4):
                start = die*die_lanes
                moves = [(source, reducer, count*input_record_bytes)
                         for source in MAIN[start:start+die_lanes]
                         for reducer in MAIN[start:start+rows]]
                span_copies.append(w.backing.copy(
                    card, moves, [ready], 'index.die_candidate_exchange', 'index_reduction',
                    copy_local=True, die=die, **meta))
            if not incremental:
                if local_topk:
                    for deps, ready in zip(by_die,span_copies,strict=True):
                        deps.append(ready)
                else:
                    copies.extend(span_copies)
                continue
            candidates = die_lanes*count
            output_bytes = len(workers)*row_bytes
            # Score slabs fill the original transposed input. Keep the
            # selected prefix list and the updated list in separate regions.
            state_offset = candidate_base+die_lanes*INDEX_TOP_K*input_record_bytes
            final_offset = state_offset+row_bytes
            assert final_offset+row_bytes <= placement['workspace_bank_offsets'][bank]+index_merge_workspace(rows)
            if first == 0:
                prefix_topk = w.stage(
                    card,'index.die_merge_prefix_topk',span_copies,
                    len(workers)*candidates*per_score_ops,len(workers)*candidates*input_record_bytes,
                    cores=workers,output_bytes=output_bytes,
                    staging_input_offset_bytes=candidate_base,staging_output_offset_bytes=state_offset,
                    candidates_per_query=candidates,score_shard_first=first,score_shard_count=count,
                    score_order='descending_score_ascending_position')
            else:
                assert prefix_topk is not None
                # Every excluded prefix candidate ranks behind at least K
                # retained ones. Consider those K plus every new score.
                die_topk = w.stage(
                    card,'index.die_merge_update_topk',[prefix_topk,*span_copies],
                    len(workers)*(candidates+INDEX_TOP_K)*per_score_ops,
                    len(workers)*(candidates*input_record_bytes+row_bytes),
                    cores=workers,output_bytes=output_bytes,
                    staging_input_offset_bytes=candidate_base+first*input_record_bytes,
                    retained_candidates_offset_bytes=state_offset,staging_output_offset_bytes=final_offset,
                    candidates_per_query=candidates+INDEX_TOP_K,score_shard_first=first,score_shard_count=count,
                    score_order='descending_score_ascending_position')
        if local_topk:
            completed = []
            for die,deps in enumerate(by_die):
                cores = workers[die*rows:(die+1)*rows]
                ready = reduce_die(cores,deps,size//4)
                topk_by_worker.update(dict.fromkeys(cores,ready))
                completed.append(ready)
            die_topk = s.join('index.die_topk_all_visible',completed)
        elif not incremental:
            inputs = s.join('index.die_candidates_visible', copies)
    else:
        inputs = w.candidate_spool(card, size, [local], workers)
    # A complete 512-position shard retains every score. The Die receiver
    # reconstructs each ordinal from the shard number and in-shard offset.
    if die_topk is None:
        assert not incremental
        die_topk = reduce_die(workers,[inputs],size)
    peers = [(src, roots[i % rows]) for i, src in enumerate(workers) if src != roots[i % rows]]
    reads = [s.memory(card, row_bytes, [topk_by_worker.get(src,die_topk)], 'index.die_topk_sram_read',
                      hbm=False, core=src, **({'staging_offset_bytes':final_offset} if incremental else {}))
             for src, _ in peers]
    arrived = s.tree([(router(card, src), router(card, dst), row_bytes) for src, dst in peers],
                     reads, 'index.die_topk_gather', collective=True)
    writes = [s.memory(card, sum(dst == root for _, dst in peers)*row_bytes,
                       [arrived], 'index.die_topk_sram_write', hbm=False, core=root,
                       **({'staging_offset_bytes':final_offset+row_bytes} if incremental else {}))
              for root in roots]
    final_meta = dict(staging_input_offset_bytes=final_offset,
                      staging_output_offset_bytes=final_offset+4*row_bytes) if incremental else {}
    if incremental:
        assert final_offset+5*row_bytes <= placement['workspace_bank_offsets'][bank]+index_merge_workspace(rows)
    if buffered:
        # Roots need not own the same row locally. Receive four records
        # after this core's own list, then place the merged output last.
        final_meta.update(workspace_offset_bytes=output,workspace_output_offset_bytes=output+5*row_bytes)
    return w.stage(card, 'index.final_merge_topk', [*writes, die_topk],
                   rows * 4 * INDEX_TOP_K * 12, rows*4*row_bytes, cores=roots,
                   output_bytes=rows*row_bytes, candidate_scope='four_dies_per_row',
                   score_order='descending_score_ascending_position',**final_meta)


def wo_b_spool_layout():
    wave_bytes = align(32 * OUTPUT_WIDTH * len(GROUPS) * 4)
    return dict(allocated_bytes=2*wave_bytes, bank_stride_bytes=wave_bytes,
                k_groups=8, k_per_group=1024, storage_dtype='fp32',
                order='bank, group, query row, output column')


@lru_cache(maxsize=32)
def output_partial_routes(shards, rows, owner_width):
    """Intersect the producer's N tiles with contiguous residual-owner ranges."""
    moves = []
    for source, spans in shards:
        for first, valid, _ in spans:
            end = first + valid
            for owner in range(first//owner_width, (end-1)//owner_width+1):
                overlap = min(end, (owner+1)*owner_width) - max(first, owner*owner_width)
                moves.append((source, MAIN[owner], rows*overlap*4))
    return tuple(moves)


def die_output_reduce_layout():
    partner = align(32 * max(sum(valid for _,valid,_ in tiles) for tiles in columns(OUTPUT_WIDTH)) * 4)
    final = align(32 * (OUTPUT_WIDTH//len(MAIN)) * 4 * (len(GROUPS)//2))
    reducers = {core for group in GROUPS[::2] for core in group}
    strides = {core:final + 2*partner*(core in reducers) for core in MAIN}
    return dict(partner_bytes=partner, exchange_bytes=final, stride_by_core=strides)


def die_output_reduction(w, card, layer, rows, parts, owners, meta):
    """Add paired K groups on each die before routing the four FP32 subtotals."""
    layout = w.memory['die_output_reduce']
    bank = w.s.context['attention_buffer_bank']
    bases = {core: base + bank*layout['stride_by_core'][core]
             for core,base in layout['base_by_core'].items()}
    partner_bytes = layout['partner_bytes']
    width = meta['owner_column_count']
    subtotals, routes, sum_offsets = [], [], {}
    for g in range(0,len(GROUPS),2):
        left = w.weights[f'{layer}.wo_b.{g}']['shards']
        right = w.weights[f'{layer}.wo_b.{g+1}']['shards']
        cores = tuple(shard['core'] for shard in left)
        assert cores == GROUPS[g] and tuple(shard['core'] for shard in right) == GROUPS[g+1]
        moves, elements = [], []
        for a,b in zip(left,right,strict=True):
            assert a['columns'] == b['columns']
            n = rows*sum(valid for _,valid,_ in a['columns'])
            assert 4*n <= partner_bytes
            elements.append(n)
            if n:
                moves.append((b['core'],a['core'],4*n))
        offsets = {core:bases[core] for core in cores}
        outputs = {core:offset+partner_bytes for core,offset in offsets.items()}
        sum_offsets.update(outputs)
        received = w.backing.copy(
            card,moves,[parts[g+1]],'attention.wo_b_die_partner','output_die_partner',
            die=g//2,destination_offsets=offsets,**meta)
        subtotals.append(w.stage(
            card,'attention.wo_b_die_sum',[parts[g],received],0,0,cores=cores,
            per_core=[(n,8*n) for n in elements],outputs=[4*n for n in elements],dtype='fp32',
            staging_input_offsets=offsets,staging_output_offsets=outputs,
            die=g//2,**meta))
        shards = tuple((a['core'],tuple(a['columns'])) for a in left)
        routes.extend(output_partial_routes(shards,rows,width))
    receivers = {core:bases[core]+layout['stride_by_core'][core]-layout['exchange_bytes']
                 for core,_ in owners}
    w.backing.stats['output_die_exchange_cross_die_payload_bytes'] += sum(
        size for source,target,size in routes if source//34 != target//34)
    available = w.backing.copy(
        card,routes,subtotals,'attention.wo_b_die_exchange','output_die_exchange',copy_local=True,
        source_offsets=sum_offsets,destination_offsets=receivers,**meta)
    groups = len(subtotals)
    assert rows*width*groups*4 <= layout['exchange_bytes']
    return w.stage(card,'attention.wo_b_partial_reduce',[available],
                   rows*OUTPUT_WIDTH*(groups-1),rows*OUTPUT_WIDTH*groups*4,
                   cores=tuple(core for core,_ in owners),output_bytes=rows*OUTPUT_WIDTH*2,
                   staging_input_offsets=receivers,dtype='fp32',**meta)


@lru_cache(maxsize=32)
def _projection_bytes(rows,width,packed):
    if packed:
        assert width%32==0
        return rows*(width+width//32)
    return rows*width*2


@lru_cache(maxsize=32)
def _projection_multicast(sources, workers, rows, packed=False):
    return tuple((core,dest,_projection_bytes(rows,width,packed)) for core,width in sources for dest in workers)


def column_sharded_output_projection(w, card, layer, rows, group_outputs):
    bank = w.s.context['attention_buffer_bank']
    layout = w.attention_layout
    base = bank*layout['bank_stride_bytes']
    fields = layout['fields']
    key = f'{layer}.wo_b'
    shards = tuple((shard['core'],tuple(shard['columns'])) for shard in w.weights[key]['shards'])
    workers = tuple(core for core,_ in shards)
    sources = tuple((shard['core'],sum(valid for _,valid,_ in shard['columns']))
                    for g in range(len(GROUPS)) for shard in w.weights[f'{layer}.wo_a.{g}']['shards'])
    packed = w.h.get('deepinfer_precision',False)
    moves = _projection_multicast(sources,workers,rows,packed)
    input_bytes = _projection_bytes(rows,8192,packed)
    assert input_bytes <= fields['projection_input_bf16']['bytes']
    assert sum(size for _,_,size in moves) == input_bytes*len(workers)
    shared = w.backing.copy(
        card,moves,group_outputs,'attention.wo_b_input_multicast','output_projection_input',
        multicast=True,copy_local=True,
        destination_offset_bytes=base+fields['projection_input_bf16']['offset'])
    result = w.gemm(card,'attention.wo_b',key,rows,[shared],result_bytes=2)
    routes = [(source,dest,size//2) for source,dest,size in
              output_partial_routes(shards,rows,OUTPUT_WIDTH//len(MAIN))]
    assert sum(size for _,_,size in routes) == rows*OUTPUT_WIDTH*2
    assert all(source//34 == dest//34 for source,dest,_ in routes)
    return w.backing.copy(
        card,routes,[result],'attention.wo_b_output_to_owner','output_projection_output',
        copy_local=True,destination_offset_bytes=base+fields['hidden_output_bf16']['offset'])


def sharded_output_projection(w, card, layer, rows, group_outputs):
    """Project eight input groups locally, then reduce FP32 output columns."""
    if layer in column_projection_layers(w.h):
        return column_sharded_output_projection(w,card,layer,rows,group_outputs)
    grouped = uses_die_projection(w.h,layer)
    if grouped:
        parts = []
        fields = w.attention_layout['fields']
        field = fields['projection_input_bf16']
        packed = w.h.get('deepinfer_precision',False)
        input_bytes = _projection_bytes(rows,2048,packed)
        # The other group's Wo_a may still read the bottom of its buffer.
        assert rows*4096*2+input_bytes <= field['bytes']
        offset = (w.s.context['attention_buffer_bank']*w.attention_layout['bank_stride_bytes']
                  +field['offset']+field['bytes']-input_bytes)
        for die, workers in enumerate(die_projection_groups()):
            inputs = group_outputs[2*die:2*die+2]
            moves = []
            for group in (2*die,2*die+1):
                for shard in w.weights[f'{layer}.wo_a.{group}']['shards']:
                    size = _projection_bytes(rows,sum(n for _,n,_ in shard['columns']),packed)
                    if size:
                        moves.extend((shard['core'],core,size) for core in workers)
            assert sum(n for _,_,n in moves)==len(workers)*input_bytes
            staged = w.backing.copy(
                card,moves,inputs,'attention.wo_b_die_k_input','output_die_k_input',
                multicast=True,copy_local=True,destination_offset_bytes=offset,die=die)
            parts.append(w.gemm(card,'attention.wo_b',f'{layer}.wo_b.{die}',rows,[staged],result_bytes=4))
    else:
        parts = [w.gemm(card, 'attention.wo_b', f'{layer}.wo_b.{g}', rows, [ready])
                 for g, ready in enumerate(group_outputs)]
    count = len(parts)
    sources = [(shard['core'], rows * sum(valid for _, valid, _ in shard['columns']) * 4)
               for g in range(count) for shard in w.weights[f'{layer}.wo_b.{g}']['shards']]
    owner_output = w.h.get('attention_owner_projection', False)
    if owner_output:
        # mHC post mixes the four residual streams at the same hidden column.
        # The HBM partial tensor already has every output column for each of
        # the eight K groups, so reduce directly at the existing residual owner.
        width, tail = divmod(OUTPUT_WIDTH, len(MAIN))
        assert not tail
        owners = [(core, width) for core in MAIN]
    else:
        owners = [(core, sum(valid for _, valid, _ in spans)) for core, spans in
                  zip(MAIN, columns(OUTPUT_WIDTH, len(MAIN))) if spans]
    payload = rows * OUTPUT_WIDTH * count * 4
    scratch = max(rows * width * (count*4 + 2) for _, width in owners)
    wave_bytes = w.wo_b_layout['bank_stride_bytes']
    if payload > wave_bytes or scratch > w.attention_layout['fields']['projection_input_bf16']['bytes']:
        raise ValueError('split-K output projection exceeds the reserved wave storage')
    meta = dict(tensor_id='attention.wo_b.partial', accumulator_dtype='fp32',
                buffer_offset_bytes=w.s.context['attention_buffer_bank'] * wave_bytes)
    if owner_output:
        meta.update(owner_column_count=width, owner_column_order='MAIN physical core order')
    if w.h.get('nohbm_die_output_reduce'):
        assert owner_output
        return die_output_reduction(w,card,layer,rows,parts,owners,meta)
    coalesced = w.h.get('nohbm_coalesced_output')
    if coalesced or w.h.get('nohbm_direct_attention_reductions'):
        assert owner_output
        routes = []
        for g in range(count):
            shards = tuple((shard['core'], tuple(shard['columns']))
                           for shard in w.weights[f'{layer}.wo_b.{g}']['shards'])
            routes.append(output_partial_routes(shards, rows, width))
        if coalesced:
            # Hold all eight independent FP32 partials in destination column
            # order. Submit their disjoint packets as one routed exchange.
            available = w.backing.copy(
                card, [move for group in routes for move in group], parts,
                'attention.wo_b_partial_exchange', 'output_reduction', copy_local=True, **meta)
        else:
            deliveries = [w.backing.copy(
                card, group, [parts[g]], 'attention.wo_b_partial_exchange', 'output_reduction',
                copy_local=True, k_group=g, **meta) for g, group in enumerate(routes)]
            available = w.s.join('attention.wo_b_partials_visible', deliveries)
    else:
        partial = w.store_from(card, payload, parts, 'attention.wo_b_partial_write', sources, **meta)
        available = w.s.direct_read(card, [(core, rows*width*count*4) for core, width in owners],
                                    [partial], 'attention.wo_b_partial_read', **meta)
    reduced = w.stage(card, 'attention.wo_b_partial_reduce', [available],
                      rows * OUTPUT_WIDTH * (count-1), payload,
                      cores=tuple(core for core, _ in owners), output_bytes=rows*OUTPUT_WIDTH*2, **meta)
    if owner_output:
        return reduced
    root = router(card, MAIN[0])
    gathered = w.s.tree([(router(card, core), root, rows*width*2) for core, width in owners],
                        [reduced], 'attention.hidden_allgather.gather', collective=True)
    return w.s.tree([(root, router(card, core), rows*OUTPUT_WIDTH*2) for core in MAIN],
                    [gathered], 'attention.hidden_allgather.broadcast',
                    broadcast=True, collective=True)
