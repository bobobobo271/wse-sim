"""Compare tiled kernels on the fixed cold B64 prefix or full decode step."""
import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fixed_ep64.hbm_workload import DirectHBMWorkload
from fixed_ep64.mapping import AUX
from fixed_ep64.panel_gemm import panel_sizes
from fixed_ep64.peer_return import PeerReturnWorkload
from fixed_ep64.attention_moe_overlap import AttentionMoEOverlapWorkload


def run(reference, case, output, capture_card0=False, ssm_vector=None, combine_tile_rows=0, num_layers=5,
        return_ready_order=False, index_prefix_merge=False, direct_combine_receive=False,
        dispatch_source_ready=False, mhc_split_k=False, expert_decoded_panels=False,
        fp8_dispatch=False, unicast_flight_overlap=False, index_full_scan_two_banks=False,
        moe_stripe_endpoints=False, moe_peer_return=False,
        index_hierarchical_topk=False, attention_wo_b_split_k=False, attention_moe_overlap=False,
        attention_owner_projection=False, moe_router_bank_tail=False, moe_arrival_tiles=False,
        moe_receiver_append=False, moe_shared_wave_overlap=False, moe_split_dispatch=False,
        index_implicit_positions=False, expert_up_panel_cache=False, moe_return_burst_payload_bytes=0,
        ssm_native_e8m0=None, moe_return_egress_sender=False, moe_return_source_sram=False,
        moe_return_sram_spill=False, index_score_keys=None, swa_verify_reuse=False,
        expert_mx_profile=None, expert_mx_ops='gate-up', moe_expert_wave_interleave=False,
        full_step=False):
    raw = reference.read_bytes()
    frozen = json.loads(raw)
    h = frozen['hardware']
    assert (frozen['batch_total'],frozen['pipeline_policy'],frozen['scheduling_policy'],
            h['comm_slots'],h['warmup_iterations']) == (4096,'expert_streaming','gap_backfill',8,0)
    h = dict(h,expert_matmul={'baseline':'legacy','acc':'acc','matmul':'panel'}[case])
    if combine_tile_rows:
        h['combine_tile_rows']=combine_tile_rows
    if return_ready_order:
        h['return_ready_order']=True
    if index_prefix_merge:
        h['index_prefix_merge']=True
    if direct_combine_receive:
        h['direct_combine_receive']=True
    if dispatch_source_ready:
        h['dispatch_source_ready']=True
    if mhc_split_k:
        h['mhc_split_k']=True
    if expert_decoded_panels:
        h['expert_decoded_panels']=True
    if expert_up_panel_cache:
        h['expert_up_panel_cache']=True
    if fp8_dispatch:
        h['fp8_dispatch']=True
    if unicast_flight_overlap:
        h['unicast_flight_overlap']=True
    if index_full_scan_two_banks:
        h['index_full_scan_two_banks']=True
    if moe_stripe_endpoints:
        h['moe_stripe_endpoints']=True
    if moe_peer_return:
        h['moe_peer_return'] = True
        h.setdefault('combine_tile_rows', 32)
    if moe_return_burst_payload_bytes:
        if not moe_peer_return:
            raise ValueError('return bursts require --moe-peer-return')
        h['moe_return_burst_payload_bytes'] = moe_return_burst_payload_bytes
    if moe_return_egress_sender:
        if not moe_peer_return:
            raise ValueError('egress sender selection requires --moe-peer-return')
        h['moe_return_egress_sender'] = True
    if moe_return_source_sram:
        if not attention_moe_overlap or not expert_decoded_panels:
            raise ValueError('SRAM output return requires --attention-moe-overlap and --expert-decoded-panels')
        h['moe_return_source_sram'] = True
    if moe_return_sram_spill:
        if not moe_return_source_sram:
            raise ValueError('partial SRAM retention requires --moe-return-source-sram')
        h['moe_return_sram_spill'] = True
    if moe_expert_wave_interleave:
        if case!='matmul':
            raise ValueError('expert wave interleave requires panel matmul')
        h['moe_expert_wave_interleave'] = True
    if index_hierarchical_topk:
        h['index_hierarchical_topk'] = True
    if index_implicit_positions:
        h['index_implicit_positions'] = True
    if index_score_keys:
        if not index_full_scan_two_banks or not index_hierarchical_topk:
            raise ValueError('tiled index score requires the banked hierarchical index path')
        h['index_score_keys'] = index_score_keys
    if swa_verify_reuse:
        h['swa_verify_reuse'] = True
    if attention_wo_b_split_k:
        h['attention_wo_b_split_k'] = True
    if attention_owner_projection:
        h['attention_owner_projection'] = True
    if moe_receiver_append:
        if not attention_moe_overlap or moe_arrival_tiles:
            raise ValueError('receiver append requires --attention-moe-overlap and its own inbox layout')
        h['moe_receiver_append'] = True
    if moe_shared_wave_overlap:
        if not attention_moe_overlap:
            raise ValueError('shared expert wave overlap requires --attention-moe-overlap')
        h['moe_shared_wave_overlap'] = True
    if moe_split_dispatch:
        if not moe_receiver_append:
            raise ValueError('split dispatch requires --moe-receiver-append')
        h['moe_split_dispatch'] = True
    if moe_arrival_tiles:
        if not attention_moe_overlap:
            raise ValueError('arrival-ordered expert tiles require --attention-moe-overlap')
        h['moe_arrival_tiles'] = True
    if moe_router_bank_tail:
        if not attention_moe_overlap:
            raise ValueError('router bank tails require --attention-moe-overlap')
        h['moe_router_bank_tail'] = True
    if attention_moe_overlap:
        if not moe_peer_return:
            raise ValueError('attention-to-MoE overlap requires --moe-peer-return')
        h['attention_moe_overlap'] = True
    if ssm_vector is not None:
        probe_bytes = ssm_vector.read_bytes()
        probe = json.loads(probe_bytes)
        cases = probe['cases']
        assert case=='matmul' and probe['fp32_scales_preexpanded']
        assert all(cases[fmt+'_1pe']['functional_single_pe_exact'] for fmt in ('fp4','fp8'))
        h['ssm_vector'] = dict(pes=4,tile_elements=probe['elements_per_tile'],
                               fp4_cycles=max(max(x) for x in cases['fp4_4pe']['chain_cycles_by_pe']),
                               fp8_cycles=max(max(x) for x in cases['fp8_4pe']['chain_cycles_by_pe']),
                               cast_cycles=max(row[2] for fmt in ('fp4','fp8') for row in cases[fmt+'_4pe']['stage_cycles']),
                               probe_sha256=hashlib.sha256(probe_bytes).hexdigest(),
                               ssm_revision=probe['ssm_revision'],gfsim_sha256=probe['gfsim_sha256'])
    if ssm_native_e8m0 is not None:
        native_bytes = ssm_native_e8m0.read_bytes()
        native = json.loads(native_bytes)
        if (ssm_vector is None or not native['weights_and_scales_prepacked']
                or native['scale_block_elements'] != 32 or native['tile_shape'] != [32,32]):
            raise ValueError('native E8M0 requires the same local Tile vector calibration')
        cfg = h['ssm_vector']
        for field in ('tile_elements','ssm_revision','gfsim_sha256'):
            if native[field] != cfg[field]:
                raise ValueError('native E8M0 probe mismatch for '+field)
        for fmt in ('fp4','fp8'):
            single,group = (native['cases'][f'{fmt}_{p}pe'] for p in (1,4))
            if not single['functional_single_pe_exact'] or group.get('timing_outputs_exact') != cfg['pes']:
                raise ValueError('native E8M0 probe must match the output on every configured PE')
            assert group['retired_vector_blocks'] == 4*len(group['chain_samples'])
            cfg[f'native_{fmt}_e8m0_cycles'] = max(x['cycles'] for x in group['chain_samples'])
        cfg['native_e8m0_probe_sha256'] = hashlib.sha256(native_bytes).hexdigest()
    if expert_mx_profile is not None:
        mx_bytes = expert_mx_profile.read_bytes()
        mx = json.loads(mx_bytes)
        if (case!='matmul' or not fp8_dispatch or ssm_vector is None or mx['schema_version']!=1
                or mx['tile_shape']!=[32,32,512] or mx['clock_hz']!=h['core_hz']
                or mx['accumulator']!='explicit_vec_fp32' or not mx['full_k_validated']
                or mx['validated_k']!=5120 or mx['valid_rows']>=32):
            raise ValueError('expert MX requires the validated 5120-wide native chain and matching clock')
        h['expert_mx_ops'] = expert_mx_ops
        h['expert_mx_profile'] = dict(mx,sha256=hashlib.sha256(mx_bytes).hexdigest())
    model = json.loads((ROOT/'configs/comparison/model.json').read_text())
    output.mkdir(parents=True,exist_ok=False)
    if ssm_vector is not None:
        (output/'vector_probe.json').write_bytes(probe_bytes)
    if ssm_native_e8m0 is not None:
        (output/'native_e8m0_probe.json').write_bytes(native_bytes)
    if expert_mx_profile is not None:
        (output/'expert_mx_profile.json').write_bytes(mx_bytes)
    source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [*sorted((ROOT/'fixed_ep64').glob('*.py')),
                             *sorted((ROOT/'comparison').glob('*.py')),Path(__file__)]}
    started = time.perf_counter()
    workload = PeerReturnWorkload if moe_peer_return else DirectHBMWorkload
    if attention_moe_overlap:
        workload = AttentionMoEOverlapWorkload
    w = workload(h,model,4096,capture_card0,'gap_backfill','expert_streaming')
    s = w.s
    if full_step:
        return run_full_step(w, h, raw, output, capture_card0, source_sha256, started)
    w.route_cursor = 3
    deps = [s.join('initial',[]) for _ in range(64)]
    s.context = {'iteration_id':1,'run_id':case}
    layers = []
    if capture_card0:
        capture = Card0Capture(output/'front5_resource_capture')
        s.sink = capture.record
    for layer in range(num_layers):
        if capture_card0:
            capture.start_layer(layer)
        s.advance_frontier(min(d.end for d in deps))
        s.context['layer_id'] = layer
        if layer == 0:
            deps = [w.stage(c,'target.embedding',[d],256*5120*2,256*5120*2,cores=AUX)
                    for c,d in enumerate(deps)]
        if layer == 1:
            deps = [w.engram(c,d,256,layer) for c,d in enumerate(deps)]
        attn = [w.attention(c,d,layer,256,False) for c,d in enumerate(deps)]
        deps = w.moe(attn,256,False)
        assert w.pipeline_stats['contribution_rows']==(layer+1)*64*256*6
        layers.append(dict(layer=layer,end_tick=max(d.end for d in deps),events=s.count,
                           panel=dict(w.panel_stats)))
        print(json.dumps({'case':case,**layers[-1],'end_ms':layers[-1]['end_tick']/66e6}),flush=True)
    assert max(s.free.values())<=layers[-1]['end_tick']
    if capture_card0:
        capture.close()
    result = dict(case=case,hardware=h,reference_sha256=hashlib.sha256(raw).hexdigest(),
                  scope=f'64 cards, B64 per owner, target layers 0–{num_layers-1} from cold state, no draft or warmup',
                  layers=layers,model_ticks=layers[-1]['end_tick'],host_seconds=time.perf_counter()-started,
                  events=s.count,memory=w.memory,workload_ledger=dict(w.ledger),
                  phase_events=w.phase_events,all_services_drained=True,pipeline=w.pipeline_stats,
                  b_per_rank=w.b,batch_total=w.batch,warmup_iterations=h['warmup_iterations'],
                  hbm=dict(w.direct_hbm.stats),communication=dict(w.direct_staging_stats),
                  comm_slots=w.comm_release.summary(),panel_layout_bytes=panel_sizes(),
                  expert_decoded_panel_layout=w.panel_cache_layout,
                  index_full_scan_layouts=w.full_scan_layouts,source_sha256=source_sha256)
    if moe_peer_return:
        result['moe_peer_return'] = dict(w.moe_peer_return_stats)
    if w.wo_b_layout:
        result['attention_wo_b_layout'] = w.wo_b_layout
    if w.index_score_bytes:
        result['index_score_bytes'] = dict(w.index_score_bytes)
    if w.swa_reuse_stats:
        result['swa_reuse'] = dict(w.swa_reuse_stats)
    if expert_mx_profile is not None:
        result['matrix_resource_busy_ticks'] = {
            unit:sum(st['busy_ticks'] for key,st in s.stats.items() if key.endswith('/'+unit))
            for unit in ('Cube','Vec','SRAM','MEM')}
    if attention_moe_overlap:
        result['wave_dispatch_profile'] = w.wave_dispatch_profile
        result['pinned_router_weight_bytes'] = w.pinned_router_weight_bytes
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    if capture_card0:
        capture.finish(hashlib.sha256(summary.encode()).hexdigest())


def run_full_step(w, hardware, reference, output, capture_card0, source_sha256, started):
    scheduler = w.s
    capture = Card0Capture(output/'front5_resource_capture') if capture_card0 else None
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
    summary = json.dumps(result,indent=2)+'\n'
    (output/'summary.json').write_text(summary)
    if capture is not None:
        capture.finish(hashlib.sha256(summary.encode()).hexdigest(),
                       scope='full decode step, target layers 0–4, Card 0 and associated external links')
    return result


class Card0Capture:
    def __init__(self,output):
        self.output = output
        self.output.mkdir()
        self.paths,self.ops = {},{}
        self.counts,self.minima,self.maxima = [],[],[]
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def start_layer(self,layer):
        self.close()
        assert layer==len(self.counts)
        self.stream = gzip.open(self.output/f'layer_{layer}.jsonl.gz','wt',compresslevel=1)
        self.counts.append(0)
        self.minima.append(None)
        self.maxima.append(0)

    def record(self,e,_):
        path = e['resource']
        if not path:
            return
        external = path.startswith('System/Interconnect/') and (
            e.get('source_router',-160)//160==0 or e.get('target_router',-160)//160==0)
        if not (path.startswith('System/Cards/Card 0/') or external):
            return
        start,end,ready = e['start_tick'],e['end_tick'],e['ready_tick']
        assert 0<=ready<=start<end
        op = self.ops.setdefault(e['op_name'],len(self.ops))
        def write(resource,stop,event_id,nbytes,flops):
            track = self.paths.setdefault(resource,len(self.paths))
            row = (track,start,stop,ready,op,event_id,nbytes,flops,e['dependency_ids'])
            self.stream.write(json.dumps(row,separators=(',',':'))+'\n')
            self.counts[-1] += 1
        write(path,end,e['event_id'],e['bytes'],e['FLOPs'])
        workers = e.get('vec_worker_ticks',())
        if workers:
            assert max(workers)==end-start and path.endswith('/Vec')
            core = path.removesuffix('/Vec')
            for pe,duration in enumerate(workers):
                if duration:
                    # Model sub-intervals share the parent's input dependencies.
                    # Their IDs occupy a separate range from scheduler events.
                    write(f'{core}/PE {pe}/Vec', start+duration,
                          -1-e['event_id']*4-pe,0,0)
        self.minima[-1] = start if self.minima[-1] is None else min(start,self.minima[-1])
        self.maxima[-1] = max(end,self.maxima[-1])

    def finish(self,summary,scope='cold target layers 0–4, Card 0 and associated external links'):
        meta = dict(paths=list(self.paths),ops=list(self.ops),layer_events=self.counts,
                    min_tick=self.minima,max_tick=self.maxima,reference_sha256=summary,
                    scope=scope)
        (self.output/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--case',choices=('baseline','acc','matmul'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--capture-card0',action='store_true')
    parser.add_argument('--combine-tile-rows',type=int,default=0,choices=(0,4,8,16,32))
    parser.add_argument('--return-ready-order',action='store_true')
    parser.add_argument('--index-prefix-merge',action='store_true')
    parser.add_argument('--direct-combine-receive',action='store_true')
    parser.add_argument('--dispatch-source-ready',action='store_true')
    parser.add_argument('--mhc-split-k',action='store_true')
    parser.add_argument('--expert-decoded-panels',action='store_true')
    parser.add_argument('--expert-up-panel-cache',action='store_true')
    parser.add_argument('--fp8-dispatch',action='store_true')
    parser.add_argument('--unicast-flight-overlap',action='store_true')
    parser.add_argument('--index-full-scan-two-banks',action='store_true')
    parser.add_argument('--moe-stripe-endpoints',action='store_true')
    parser.add_argument('--moe-peer-return',action='store_true',help='Commit peer expert rows directly to the owner HBM before token-group combine')
    parser.add_argument('--index-hierarchical-topk',action='store_true')
    parser.add_argument('--index-implicit-positions',action='store_true')
    parser.add_argument('--index-score-keys',choices=('reload','resident'))
    parser.add_argument('--swa-verify-reuse',action='store_true')
    parser.add_argument('--expert-mx-profile',type=Path)
    parser.add_argument('--expert-mx-ops',choices=('up','gate-up'),default='gate-up')
    parser.add_argument('--moe-expert-wave-interleave',action='store_true')
    parser.add_argument('--attention-wo-b-split-k',action='store_true')
    parser.add_argument('--attention-moe-overlap',action='store_true')
    parser.add_argument('--attention-owner-projection',action='store_true')
    parser.add_argument('--moe-router-bank-tail',action='store_true')
    parser.add_argument('--moe-arrival-tiles',action='store_true')
    parser.add_argument('--moe-receiver-append',action='store_true')
    parser.add_argument('--moe-shared-wave-overlap',action='store_true')
    parser.add_argument('--moe-split-dispatch',action='store_true',help='Send expert inputs in 128-row owner windows')
    parser.add_argument('--moe-return-burst-payload-bytes',type=int,default=0)
    parser.add_argument('--moe-return-egress-sender',action='store_true')
    parser.add_argument('--moe-return-source-sram',action='store_true')
    parser.add_argument('--moe-return-sram-spill',action='store_true')
    parser.add_argument('--layers',type=int,choices=(1,5),default=5)
    parser.add_argument('--full-step',action='store_true',
                        help='Run three draft layers, 40 target layers, and final sampling')
    parser.add_argument('--ssm-vector',type=Path,help='SSM Vector scale probe summary (Matmul case)')
    parser.add_argument('--ssm-native-e8m0',type=Path,help='SSM packed E8M0 conversion and broadcast-multiply probe')
    args=parser.parse_args()
    run(args.reference,args.case,args.output,args.capture_card0,args.ssm_vector,
        args.combine_tile_rows,args.layers,args.return_ready_order,args.index_prefix_merge,
        args.direct_combine_receive,args.dispatch_source_ready,args.mhc_split_k,args.expert_decoded_panels,
        args.fp8_dispatch,args.unicast_flight_overlap,args.index_full_scan_two_banks,
        args.moe_stripe_endpoints,args.moe_peer_return,
        args.index_hierarchical_topk,args.attention_wo_b_split_k,args.attention_moe_overlap,
        args.attention_owner_projection,args.moe_router_bank_tail,args.moe_arrival_tiles,
        args.moe_receiver_append,args.moe_shared_wave_overlap,args.moe_split_dispatch,
        args.index_implicit_positions,args.expert_up_panel_cache,args.moe_return_burst_payload_bytes,
        args.ssm_native_e8m0,args.moe_return_egress_sender,args.moe_return_source_sram,
        args.moe_return_sram_spill,args.index_score_keys,args.swa_verify_reuse,
        args.expert_mx_profile,args.expert_mx_ops,args.moe_expert_wave_interleave,args.full_step)
