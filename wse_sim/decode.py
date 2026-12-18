"""Decode execution, resource accounting and compressed event capture."""
from collections import Counter
import gzip
import hashlib
import json
import time

from .model.mapping import AUX
from .model.network import CARDS_PER_SERVER
from .model.panel_gemm import panel_sizes
from .model.dataflow import MXFP8_HIDDEN_ROW


def resource_utilization(scheduler, model_ticks):
    """Report directional wire-rate use and reserved link time separately."""
    links = {}
    from wse_sim.model.core import SHARED, PRIVATE
    pe = scheduler.hw.get('pe_model')
    unit_busy = dict.fromkeys(SHARED+PRIVATE if pe else ('Cube','Vec'),0)
    peak_unit = dict.fromkeys(unit_busy, (0, ''))
    for key, stat in scheduler.stats.items():
        unit = key.rsplit('/',1)[-1]
        if unit in unit_busy:
            unit_busy[unit] += stat['busy_ticks']
            peak_unit[unit] = max(peak_unit[unit], (stat['busy_ticks'], key))
        resource = scheduler.resources[key]
        if resource['kind'] != 'link' or not stat['bytes']:
            continue
        if 'Shared Port' in key:
            family = 'server_shared_port'
        elif '/Interdie/' in key:
            family = 'die_io' if ' IO R' in key else 'interdie'
        elif '/NoC/' in key:
            family = 'noc'
        elif '/Mesh/' in key:
            family = 'server_mesh'
        elif 'NIC Port' in key:
            family = 'card_nic'
        else:
            family = 'die_external'
        raw_rate = resource['raw_Bps']
        row = dict(path=key, wire_bytes=stat['bytes'], raw_Bps=raw_rate,
                   wire_utilization=stat['bytes']*66_000_000_000/(raw_rate*model_ticks),
                   reservation_fraction=stat['busy_ticks']/model_ticks)
        links.setdefault(family,[]).append(row)
    cards = scheduler.hw['cards']
    units = {'Cube':cards*128,'Vec':cards*136}
    if pe:
        units={k:cards*136*(4 if k in PRIVATE else 1) for k in unit_busy}
    shared_ports = links.get('server_shared_port', [])
    direction_bytes = Counter()
    for row in shared_ports:
        identity = row['path'].split('/')[2]
        direction_bytes[identity + ' ' + row['path'].rsplit(' ', 1)[1]] += row['wire_bytes']
    server_rate = scheduler.hw.get('server_uplink_wire_Bps')
    return dict(model_ticks=model_ticks,
                whole_system_unit_busy={k:dict(unit_count=units[k],busy_ticks=v,
                                             fraction=v/(units[k]*model_ticks),
                                             peak_unit_path=peak_unit[k][1],
                                             peak_unit_busy_ticks=peak_unit[k][0])
                                        for k,v in unit_busy.items()},
                server_wire_floor=dict(direction_bytes=dict(sorted(direction_bytes.items())),
                                       busiest_port_seconds=max((r['wire_bytes']/r['raw_Bps']
                                                                for r in shared_ports), default=0),
                                       busiest_server_direction_seconds=max(direction_bytes.values(), default=0)
                                       / server_rate if server_rate else None),
                link_families={k:dict(active_links=len(rows),
                                      busiest_by_wire_rate=sorted(rows,key=lambda r:(-r['wire_utilization'],r['path']))[:4])
                               for k,rows in links.items()})


def route_locality(w, cursor):
    """Count dispatched rows once before the matching layer consumes this route."""
    rows = dict(local_card=0, same_server=0, cross_server=0)
    for owner,buckets in w.routing[cursor].items():
        for bucket,count in buckets.items():
            card = bucket[0]
            if card == owner:
                rows['local_card'] += count
            elif card//CARDS_PER_SERVER == owner//CARDS_PER_SERVER:
                rows['same_server'] += count
            else:
                rows['cross_server'] += count
    assert sum(rows.values()) == int(w.route_totals[cursor].sum())
    return rows


def run_front5(w, h, raw, output, source_sha256, started):
    s = w.s
    case, num_layers = 'matmul', 5
    w.route_cursor = 3
    deps = [s.join('initial',[]) for _ in range(64)]
    s.context = {'iteration_id':1,'run_id':case}
    layers = []
    capture = Card0Capture(output/'front5_resource_capture')
    s.sink = capture.record
    s.capture_filter = capture.accepts
    s.capture_cards = (0,)
    if s.native is not None:
        s.compact_sink = capture.write_row
    for layer in range(num_layers):
        capture.start_layer(layer)
        s.advance_frontier(w.decode_layer_frontier(deps,layer))
        s.context['layer_id'] = layer
        if layer == 0:
            for c,d in enumerate(deps):
                w.issue_engram(c,d,256)
        if layer == 0:
            deps = [w.stage(c,'target.embedding',[d],256*5120*2,256*5120*2,cores=AUX)
                    for c,d in enumerate(deps)]
        if layer == 1:
            deps = [w.engram(c,d,256,layer) for c,d in enumerate(deps)]
        attn = [w.attention(c,d,layer,256,False) for c,d in enumerate(deps)]
        locality = route_locality(w,w.route_cursor)
        deps = w.moe(attn,256,False)
        assert w.pipeline_stats['contribution_rows']==(layer+1)*64*256*6
        layers.append(dict(layer=layer,end_tick=max(d.end for d in deps),events=s.count,routed_rows=locality,
                           panel=dict(w.panel_stats)))
        print(json.dumps({'case':case,**layers[-1],'end_ms':layers[-1]['end_tick']/66e6}),flush=True)
    if s.native is not None:
        s.native.publish()
    assert max(s.free.values())<=layers[-1]['end_tick']
    capture.close()
    result = dict(case=case,hardware=h,reference_sha256=hashlib.sha256(raw).hexdigest(),
                  scope='64 cards, B64 per owner, target L0–L4, resident history and manifest-pinned Engram rows',
                  layers=layers,model_ticks=layers[-1]['end_tick'],host_seconds=time.perf_counter()-started,
                  events=s.count,memory=w.memory,workload_ledger=dict(w.ledger),
                  phase_events=w.phase_events,all_services_drained=True,pipeline=w.pipeline_stats,
                  b_per_rank=w.b,batch_total=w.batch,warmup_iterations=h['warmup_iterations'],
                  communication=dict(w.direct_staging_stats),
                  comm_slots=w.comm_release.summary(),panel_layout_bytes=panel_sizes(packed_rhs=w.packed_expert_rhs),
                  expert_decoded_panel_layout=w.panel_cache_layout,
                  index_full_scan_layouts=w.full_scan_layouts,source_sha256=source_sha256)
    result['moe_peer_return'] = dict(w.moe_peer_return_stats)
    result['adaptive_return_paths'] = dict(s.adaptive_return_paths)
    result['adaptive_dispatch_paths'] = dict(s.adaptive_dispatch_paths)
    if w.wo_b_layout:
        result['attention_wo_b_layout'] = w.wo_b_layout
    if w.index_score_bytes:
        result['index_score_bytes'] = dict(w.index_score_bytes)
    if w.swa_reuse_stats:
        result['swa_reuse'] = dict(w.swa_reuse_stats)
    if w.selected_kv_cache:
        result['selected_kv_cache_stats'] = dict(w.selected_kv_cache.stats)
        result['engram_kv_release_ticks'] = {
            card:done.end for card,done in w.selected_kv_cache.engram_release.items()}
    result['wave_dispatch_profile'] = w.wave_dispatch_profile
    result['pinned_router_weight_bytes'] = w.pinned_router_weight_bytes
    if h.get('engram_prefetch'):
        result['engram_prefetch_profile'] = w.engram_prefetch_profile
    result['decode_wave_profile'] = w.decode_wave_profile
    result['server_dispatch_relay'] = dict(w.relay_dispatch_stats)
    result['resource_utilization'] = resource_utilization(s, result['model_ticks'])
    if s.tree_plan_cache is not None:
        result['host_tree_plan_cache'] = s.tree_plan_cache.cache_info()._asdict()
    assert not any('/HBM/' in resource for resource in s.stats)
    assert not any('/MEM' in resource for resource in s.stats)
    inbox = w.backing.expert_inbox_written
    for layer in range(num_layers):
        totals = w.route_totals[layer+3]
        assert all(inbox[1, layer, card, slot] == int(totals[card, slot])*MXFP8_HIDDEN_ROW
                   for card in range(64) for slot in range(7))
    result['no_hbm'] = dict(sram_backing=dict(w.backing.stats),
                            kv=dict(w.kv_stats), host_requests=w.backing.request_log)
    result['no_hbm']['engram_hot_waves'] = w.engram_hot_waves
    (output/'sram_placement.json').write_text(json.dumps(w.allocations, separators=(',', ':'))+'\n')
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    capture.finish(hashlib.sha256(summary.encode()).hexdigest())
    return result


def run_full_step(w, hardware, reference, output, capture_card0, source_sha256, started):
    scheduler = w.s
    capture = Card0Capture(output/'front5_resource_capture') if capture_card0 else None
    if capture is not None:
        scheduler.capture_filter = capture.accepts
        scheduler.capture_cards = (0,)
        if scheduler.native is not None:
            scheduler.compact_sink = capture.write_row
    bounds = []

    def before(layer, earliest):
        if capture is not None:
            capture.close()
            scheduler.capture = 0 <= layer < 5
            scheduler.sink = capture.record if scheduler.capture else None
            if scheduler.capture:
                capture.start_layer(layer)
        bounds.append(dict(layer=layer, ready_tick=earliest))

    def after(layer, end):
        record = bounds[-1]
        assert record['layer'] == layer
        record.update(end_tick=end, events=scheduler.count)
        print(json.dumps({**record, 'end_ms':end/66e6}), flush=True)

    result = w.run(before_layer=before, after_layer=after)
    if hardware.get('prefetch_weights') or hardware.get('draft_weight_prefetch'):
        if any(block['pending'] for block in w.layer_weights.blocks.values()):
            raise RuntimeError('full step ended with unconsumed weights')
    if scheduler.native is not None:
        scheduler.native.publish()
    expected = [40,41,42,*range(40),43]
    if [entry['layer'] for entry in bounds] != expected or not result['all_services_drained']:
        raise RuntimeError('full decode step did not complete and drain all stages')
    expected_rows = w.batch * (3*3*3 + 40*4*6)
    if result['pipeline_stats']['contribution_rows'] != expected_rows:
        raise RuntimeError('full decode expert contribution mismatch')
    step_ticks = result['model_ticks']
    tps = result['tau'] * 66e9 / step_ticks
    result.update(
        full_step=True, hardware=hardware,
        scope='64 cards, B64 per owner, 3 draft and 40 target layers, sampling and state update, no warmup',
        source_sha256=source_sha256, reference_sha256=hashlib.sha256(reference).hexdigest(),
        host_seconds=time.perf_counter()-started, phase_events=w.phase_events, stage_boundaries=bounds,
        layers=[row for row in bounds if 0<=row['layer']<40],
        front5_origin_tick=bounds[3]['ready_tick'],
        front5_end_tick=bounds[7]['end_tick'],
        T_step_seconds=step_ticks/66e9, X_tokens_s_user=tps, Y_tokens_s_card=w.b*tps,
    )
    if hardware.get('engram_prefetch'):
        result['engram_prefetch_profile'] = w.engram_prefetch_profile
    if hardware.get('engram_lookup_sram_slots'):
        result['engram_lookup_comm_slots'] = w.engram_comm_release.summary()
    if hardware.get('decode_layer_wave_handoff'):
        result['decode_wave_profile'] = w.decode_wave_profile
    if hardware.get('engram_prefetch') or hardware.get('moe_server_relay_dispatch'):
        result['resource_utilization'] = resource_utilization(scheduler, step_ticks)
    if hardware.get('moe_adaptive_return_path'):
        result['adaptive_return_paths'] = dict(scheduler.adaptive_return_paths)
    if hardware.get('moe_adaptive_dispatch_path'):
        result['adaptive_dispatch_paths'] = dict(scheduler.adaptive_dispatch_paths)
    if hardware.get('no_hbm'):
        if any('/HBM/' in path or path.endswith('/MEM') for path in scheduler.stats):
            raise RuntimeError('complete no-HBM step included legacy memory traffic')
        result['no_hbm'] = dict(sram_backing=dict(w.backing.stats),kv=dict(w.kv_stats),
                                host_requests=w.backing.request_log,engram_hot_waves=w.engram_hot_waves)
        (output/'sram_placement.json').write_text(json.dumps(w.allocations,separators=(',',':'))+'\n')
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    if capture is not None:
        capture.finish(hashlib.sha256(summary.encode()).hexdigest(),
                       scope='full decode step, target layers 0–4, Card 0 and associated external links')
    return result


class Card0Capture:
    def __init__(self,output,cards=()):
        self.output = output
        self.cards = cards
        self.output.mkdir()
        self.paths,self.ops = {},{}
        import os
        if os.environ.get('WSE_NATIVE_SCHEDULER')=='1':
            from wse_sim.engine._native import encode_trace
            self.encode_row = encode_trace
        else:
            encode = json.JSONEncoder(separators=(',',':')).encode
            self.encode_row = lambda row: (encode(row)+'\n').encode('ascii')
        self.pending = bytearray()
        self.counts,self.minima,self.maxima = [],[],[]
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.write(self.pending)
            self.pending.clear()
            self.stream.close()
            self.stream = None

    def start_layer(self,layer):
        self.close()
        assert layer==len(self.counts)
        self.card = self.cards[layer] if self.cards else 0
        self.card_path = f'System/Cards/Card {self.card}/'
        self.stream = gzip.open(self.output/f'layer_{layer}.jsonl.gz','wb',compresslevel=1)
        self.counts.append(0)
        self.minima.append(None)
        self.maxima.append(0)

    def accepts(self,path,context,meta):
        if not path:
            return False
        card = self.card
        return path.startswith(self.card_path) or (path.startswith('System/Interconnect/') and (
            meta.get('source_router',context.get('source_router',-160))//160==card
            or meta.get('target_router',context.get('target_router',-160))//160==card
            or any(r//160==card for r in meta.get('target_routers',()))))

    def record(self,e,_):
        path = e['resource']
        if not self.accepts(path,{},e):
            return
        self.write_row(path,e['op_name'],e['start_tick'],e['end_tick'],e['ready_tick'],
                       e['event_id'],e['bytes'],e['FLOPs'],e['dependency_ids'],
                       e.get('vec_worker_ticks',()),e.get('selected_kv_engram_alias'))

    def write_row(self,path,name,start,end,ready,event_id,nbytes,flops,ids,workers,alias):
        # Single-card native capture has already selected this resource.
        # Do not materialize the full event dictionary just to drop metadata.
        assert 0<=ready<=start<end
        if alias:
            name += '.engram_alias'
        op = self.ops.setdefault(name,len(self.ops))
        track = self.paths.setdefault(path,len(self.paths))
        self.pending.extend(self.encode_row((track,start,end,ready,op,event_id,nbytes,flops,ids)))
        self.counts[-1] += 1
        if workers:
            assert max(workers)==end-start and path.endswith('/Vec')
            core = path.removesuffix('/Vec')
            for pe,duration in enumerate(workers):
                if duration:
                    worker = f'{core}/PE {pe}/Vec'
                    index = self.paths.setdefault(worker,len(self.paths))
                    self.pending.extend(self.encode_row(
                        (index,start,start+duration,ready,op,-1-event_id*4-pe,0,0,ids)))
                    self.counts[-1] += 1
        if len(self.pending)>=65536:
            self.stream.write(self.pending)
            self.pending.clear()
        self.minima[-1] = start if self.minima[-1] is None else min(start,self.minima[-1])
        self.maxima[-1] = max(end,self.maxima[-1])

    def finish(self,summary,scope='cold target layers 0–4, Card 0 and associated external links'):
        meta = dict(paths=list(self.paths),ops=list(self.ops),layer_events=self.counts,
                    min_tick=self.minima,max_tick=self.maxima,reference_sha256=summary,
                    scope=scope)
        if self.cards:
            meta['cards'] = self.cards
        (self.output/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
