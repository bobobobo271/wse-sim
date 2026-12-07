"""Finite M32/N64/K128 index scoring with selectable immutable key reuse."""
from math import ceil

from comparison.topology import router
from .mapping import MAIN
from .vector_cost import vector_workers


TILE = 64
HEADS = 32
HEAD_DIM = 128
WINDOW = 8
SCORE_BYTES = HEADS*TILE*4
TICKS_PER_SECOND = 66_000_000_000


def shard_panels(positions, prefix, shards=len(MAIN)):
    """An N64 tail containing any private key is query-dependent."""
    width, rem = divmod(positions,shards)
    shared, prefix_rem = divmod(prefix,shards)
    if rem or prefix_rem or not 0 < shared <= width or width % TILE:
        raise ValueError('tiled index score requires equal whole N64 key shards')
    return tuple(start+TILE <= shared for start in range(0,width,TILE))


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
