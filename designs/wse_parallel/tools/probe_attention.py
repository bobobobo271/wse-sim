"""Screen B64 operator variants on Card 0, preserving cache versions between layers."""
from collections import Counter
import json
import time
from comparison.scheduler import Done
from fixed_ep64.mapping import AUX, MAIN

def profile(w, output, sources):
    """Exclude routed MoE, sampling and inter-card traffic. Never estimate whole-step throughput here."""
    s = w.s
    s.capture = False
    s.context = dict(iteration_id=1,run_id='attention-probe')
    results = []
    for layer in (40,41,42,*range(40)):
        draft = layer >= 40
        q = 192 if draft else 256
        s.context['layer_id'] = layer
        ready = Done(-1,max(s.free.values(),default=0))
        s.advance_frontier(ready.end)
        if 0 < layer < 40:
            # Stand in only for the missing previous FFN's residual coefficients.
            for first in range(0,q,32):
                w.mhc_wave_coefficients[0,'ffn',first] = ((0,layer-1),ready)
        if layer in (0,40):
            ready = w.stage(0,'draft.embedding' if draft else 'target.embedding',
                            [ready],q*5120*2,q*5120*2,cores=AUX)
        if layer in (1,14):
            w.issue_engram(0,ready,q,consumer_layer=layer)
            w.prefetch_engram(0,ready,q,layer)
            ready = w.engram(0,ready,q,layer)
        # Do not let the Engram wave handoff move attention before this boundary.
        w.decode_owner_waves.pop(0,None)
        ready = Done(-1,max(ready.end,max(s.free.values(),default=0)))
        s.advance_frontier(ready.end)
        before = Counter(w.direct_hbm.stats)
        count = s.count
        visible = w.attention(0,ready,layer,q,draft)
        attn = Counter(w.direct_hbm.stats)-before
        if draft:
            norm = w.mhc(0,visible,q,'mHC.ffn_pre')
            source = w.hbm_store(0,q*5120*2,[norm],'shared.input_spool_write',
                                 [(core,q*80) for core in MAIN])
            shared = w.expert(0,7,q,[source],layer,True)
        else:
            shared = w.schedule_shared(0,q,layer,w.attention_waves[0])
        delta = Counter(w.direct_hbm.stats)-before
        end = max(shared.end,visible.end,max(s.free.values()))
        row = dict(layer=layer,attention_ticks=visible.end-ready.end,
                   drained_ticks=end-ready.end,events=s.count-count,
                   attention_weight_bytes=attn['dense_weights_read_bytes'],
                   total_weight_bytes=delta['dense_weights_read_bytes'],
                   traffic=dict(delta))
        results.append(row)
        print(layer,round(row['attention_ticks']/66000,2),round(row['drained_ticks']/66000,2),
              row['total_weight_bytes'],flush=True)
    result=dict(scope='Card 0 isolated attention + shared expert, drained between layers, '
                      'no routed MoE or inter-card traffic. Embedding and Engram excluded from timing.',
                layers=results,hardware=w.h,source_sha256=sources,
                peak_core_bytes=max(r['total'] for r in w.memory['per_core']),
                card_bytes=w.memory['per_card_sram_bytes'],kv=dict(w.kv_stats),
                ledger=dict(w.ledger),cache=w.selected_kv_cache.stats if w.selected_kv_cache else {})
    (output/'operators.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'sram_placement.json').write_text(json.dumps(w.allocations,separators=(',',':'))+'\n')


def profile_draft(w, output, sources, started):
    """Keep the real 64-card step up to and including draft sampling."""
    class DraftComplete(Exception):
        pass

    s = w.s
    s.capture = False
    bounds = []

    def before(layer, earliest):
        if layer==0:
            raise DraftComplete
        bounds.append(dict(layer=layer,ready_tick=earliest))

    def after(layer, end):
        assert bounds[-1]['layer']==layer
        bounds[-1].update(end_tick=end,events=s.count)
        print(layer,end/66e6,s.count,flush=True)

    try:
        w.run(before_layer=before,after_layer=after)
    except DraftComplete:
        if s.native is not None:
            s.native.publish()
    if [r['layer'] for r in bounds]!=[40,41,42]:
        raise RuntimeError('incomplete draft')
    expected = w.batch*3*3*3
    if (w.pipeline_stats['contribution_rows']!=expected
            or w.h.get('draft_panels') and w.panel_stats.get('draft_rows')!=expected):
        raise RuntimeError('draft expert contribution mismatch')
    if w.ledger['dspark.confidence_sample']['calls']!=64:
        raise RuntimeError('draft sampling mismatch')
    if w.h.get('draft_weight_prefetch'):
        storage = w.direct_hbm.stats
        if (not 0 < storage['dense_weights_prefetch_bytes']==storage['dense_weights_prefetch_used_bytes']
                or any(block['pending'] for block in w.layer_weights.blocks.values())):
            raise RuntimeError('incomplete draft weight prefetch')
    result = dict(scope='64 cards through draft sampling only, no target or state update',
                  stage_boundaries=bounds,host_seconds=time.perf_counter()-started,
                  phase_events=w.phase_events,source_sha256=sources,hardware=w.h,
                  card_bytes=w.memory['per_card_sram_bytes'],peak_core_bytes=max(
                      r['total'] for r in w.memory['per_core']),
                  traffic=dict(w.direct_hbm.stats),kv=dict(w.kv_stats),
                  expert_rows=expected,panels=w.panel_stats,ledger=dict(w.ledger))
    (output/'draft.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'sram_placement.json').write_text(json.dumps(w.allocations,separators=(',',':'))+'\n')


def profile_candidates(w, output, sources, started):
    """Cold entrance to L20, then retain all dependencies up to the first rescore."""
    s = w.s
    s.capture = False
    s.context = dict(iteration_id=1,run_id='candidate-probe')
    w.route_cursor = 3+20
    deps = [s.join('L19.output',[]) for _ in range(64)]
    for card,ready in enumerate(deps):
        for first in range(0,256,32):
            w.mhc_wave_coefficients[card,'ffn',first] = ((w.iteration,19),ready)
    stages = []
    for layer in range(20,25):
        frontier = w.decode_layer_frontier(deps,layer)
        s.advance_frontier(frontier)
        s.context['layer_id'] = layer
        attn = [w.attention(c,d,layer,256,False) for c,d in enumerate(deps)]
        deps = w.moe(attn,256,False)
        assert w.pipeline_stats['contribution_rows']==(layer-19)*64*256*6
        stages.append(dict(layer=layer,ready_tick=frontier,end_tick=max(d.end for d in deps),
                           attention_end_tick=max(d.end for d in attn),events=s.count))
        print(stages[-1],flush=True)
    if s.native is not None:
        s.native.publish()
    assert max(s.free.values())<=stages[-1]['end_tick']
    assert w.index_score_bytes['candidate_rows']==64*256*16384
    assert w.index_score_bytes['candidate_ids_written']==w.index_score_bytes['candidate_ids_read']==64*256*2048*4
    result = dict(scope='64 cards L20-L24 with L19 residuals ready at zero, no prior contention',
                  stage_boundaries=stages,host_seconds=time.perf_counter()-started,
                  source_sha256=sources,hardware=w.h,ledger=dict(w.ledger),
                  scores=dict(w.index_score_bytes),expert_rows=w.pipeline_stats['contribution_rows'],
                  traffic=dict(w.direct_hbm.stats),kv=dict(w.kv_stats),
                  card_bytes=w.memory['per_card_sram_bytes'],peak_core_bytes=max(
                      r['total'] for r in w.memory['per_core']))
    (output/'candidates.json').write_text(json.dumps(result,indent=2)+'\n')


def validate_window(start, last):
    if start not in (2,8,20):
        raise ValueError('start at layer 2, 8 or 20 to rebuild KV selections. Layers 24, 28, 32 and 36 need layer 20 candidate IDs')
    if last<start or last==13 or last>39:
        raise ValueError('end at or after the start and by layer 39. Include layer 14 to drain Engram prefetched at layer 13')


def profile_window(w, output, sources, started, start, last):
    """Continuous target layers. Start only where the original selection is rebuilt."""
    validate_window(start,last)
    s = w.s
    s.capture = False
    s.context = dict(iteration_id=1,run_id='target-window')
    w.weight_last_layer = w.index_prefix_prefetch_last_layer = last
    w.route_cursor = 3+start
    deps = [s.join('previous.output',[]) for _ in range(64)]
    for card,ready in enumerate(deps):
        for first in range(0,256,32):
            w.mhc_wave_coefficients[card,'ffn',first] = ((w.iteration,start-1),ready)
        if start==2 and w.h.get('nohbm_kv_reuse_engram_sram'):
            w.selected_kv_cache.engram_release[card] = ready
    stages = []
    for layer in range(start,last+1):
        frontier = w.decode_layer_frontier(deps,layer)
        s.advance_frontier(frontier)
        s.context['layer_id'] = layer
        if layer==14:
            deps = [w.engram(c,d,256,layer) for c,d in enumerate(deps)]
        attn = [w.attention(c,d,layer,256,False) for c,d in enumerate(deps)]
        deps = w.moe(attn,256,False)
        assert w.pipeline_stats['contribution_rows']==(layer-start+1)*64*256*6
        stages.append(dict(layer=layer,ready_tick=frontier,end_tick=max(d.end for d in deps),
                           attention_end_tick=max(d.end for d in attn),events=s.count))
        print(stages[-1],flush=True)
    if s.native is not None:
        s.native.publish()
    end = stages[-1]['end_tick']
    assert max(s.free.values())<=end
    storage = w.direct_hbm.stats
    assert storage['dense_weights_prefetch_used_bytes']==storage['dense_weights_prefetch_bytes']
    assert all(not block['pending'] for block in w.layer_weights.blocks.values())
    util = {unit:sum(v['busy_ticks'] for k,v in s.stats.items() if k.endswith('/'+unit))/(end*n*64)
            for unit,n in [('Cube',128),('Vec',136)]}
    result = dict(scope=f'64 cards L{start}-L{last} with prior residuals ready at zero, no prior contention',
                  stage_boundaries=stages,host_seconds=time.perf_counter()-started,
                  source_sha256=sources,hardware=w.h,ledger=dict(w.ledger),unit_busy=util,
                  scores=dict(w.index_score_bytes),expert_rows=w.pipeline_stats['contribution_rows'],
                  traffic=dict(storage),kv=dict(w.kv_stats),cache=w.selected_kv_cache.stats,
                  card_bytes=w.memory['per_card_sram_bytes'],peak_core_bytes=max(
                      r['total'] for r in w.memory['per_core']))
    (output/'window.json').write_text(json.dumps(result,indent=2)+'\n')
