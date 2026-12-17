"""Compare two drained runs. Verify each recorded expert Cube slice against its operand loads."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

TICKS_MS = 66_000_000
OPS = ('expert.gate', 'expert.up', 'expert.down')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_layer(path, layer, meta, hardware):
    fp8 = hardware.get('routed_expert_fp8')
    dtype = 'fp8' if fp8 else 'bf16'
    rate = hardware['cube_flops_per_s_per_core'][dtype]*hardware['cube_efficiency']
    unit = 33 if fp8 else 64
    operands = {}
    calls, busy, work, volume = Counter(), Counter(), Counter(), Counter()
    examples = {}
    ops, paths = meta['ops'], meta['paths']
    with gzip.open(path/f'layer_{layer}.jsonl.gz') as stream:
        for number, line in enumerate(stream,1):
            track,start,end,ready,op,event,size,flops,deps = json.loads(line)
            if event<0:
                continue
            name = ops[op]
            if not name.startswith('expert.'):
                continue
            core,resource = paths[track].rsplit('/',1)
            assert ready<=start<end
            calls[name] += 1
            busy[name] += end-start
            volume[name] += size
            work[name] += flops
            prefix, _, kind = name.rpartition('.')
            if kind in ('panel_a_read','panel_b_ready'):
                assert resource=='SRAM' and size%unit==0
                operands[event] = (name,core,end,size)
            elif kind=='panel_accumulate':
                assert resource=='Cube' and prefix in OPS
                a,b = (operands[d] for d in deps[:2])
                assert a[0]==prefix+'.panel_a_read' and b[0]==prefix+'.panel_b_ready'
                assert a[1]==b[1]==core and max(a[2],b[2])<=start
                # Recover M,K,N independently from actual A/B sizes and FLOPs.
                mk,kn = a[3]*32//unit,b[3]*32//unit
                k = 2*mk*kn//flops
                m,n = mk//k,kn//k
                assert k in (256,512) and m in (16,32) and n in (16,64)
                assert m*k==mk and k*n==kn and 2*m*k*n==flops
                assert end-start==640*(k//128)+math.ceil(flops*66e9/rate)
                if (m,k,n)==(32,512,64) and prefix not in examples:
                    examples[prefix]=dict(event=event,core=core,a_bytes=a[3],b_bytes=b[3],
                        start=start,end=end,ticks=end-start,shape_mkn=[m,k,n])
    assert number==meta['layer_events'][layer]
    for prefix in OPS:
        assert prefix in examples and calls[prefix+'.panel_accumulate']>0
        assert calls[prefix+('.fp4_to_fp8' if fp8 else '.fp4_unpack_scale')]>0
        assert not calls[prefix+('.fp4_unpack_scale' if fp8 else '.fp4_to_fp8')]
    assert bool(calls['expert.swiglu_mxfp8_pack'])==bool(fp8)
    assert bool(calls['expert.mxfp8_unpack'])!=bool(fp8)
    return dict(layer=layer,raw_events=number,examples=examples,
                expert_cube_calls=sum(calls[k+'.panel_accumulate'] for k in OPS),
                expert_cube_ticks=sum(busy[k+'.panel_accumulate'] for k in OPS),
                expert_cube_flops=sum(work[k+'.panel_accumulate'] for k in OPS),
                expert_vec_conversion_ticks=sum(v for k,v in busy.items()
                    if k.endswith(('.fp4_to_fp8','.fp4_unpack_scale','.mxfp8_unpack','.swiglu_mxfp8_pack'))),
                swiglu_multicast_bytes=volume['expert.local_intermediate_multicast.sram_read'])


def inspect_run(path):
    s = read(path/'summary.json')
    verification = read(path/'verification.json')
    digest_sum = digest(path/'summary.json')
    capture = path/'front5_resource_capture'
    meta = read(capture/'manifest.json')
    comparison = read(path/'comparison.json')
    assert verification['passed'] and verification['summary_sha256']==digest_sum
    assert meta['reference_sha256']==comparison['summary_sha256']==digest_sum
    assert s['all_services_drained'] and len(meta['layer_events'])==5
    layers = [inspect_layer(capture,i,meta,s['hardware']) for i in range(5)]
    stage = {row['layer']:row['end_tick'] for row in s['stage_boundaries']}
    assert stage[43]==s['model_ticks']
    parts = [0,stage[42],stage[4],stage[9],stage[19],stage[29],stage[39],stage[43]]
    segments = dict(zip(('draft','0-4','5-9','10-19','20-29','30-39','drain'),
                        [(b-a)/TICKS_MS for a,b in zip(parts,parts[1:])]))
    ledger = s['measured_workload_ledger']
    util = s['resource_utilization']
    measures = dict(summary_sha256=digest_sum,step_ms=s['model_ticks']/TICKS_MS,
        card_tokens_s=s['Y_tokens_s_card'],host_seconds=s['host_seconds'],events=s['events'],
        front5_ms=comparison['front5_envelope_ms'],segment_ms=segments,
        layer_ms=[(stage[i]-(stage[i-1] if i else s['front5_origin_tick']))/TICKS_MS
                  for i in range(40)],
        expert_rows=s['pipeline_stats']['contribution_rows'],
        expert_panel_bytes={suffix:sum(ledger[k+'.'+suffix]['logical_bytes'] for k in OPS)
                            for suffix in ('panel_a_read','panel_b_ready','panel_packed_read','cached_panel_read')},
        unit_busy={k:v['fraction'] for k,v in util['whole_system_unit_busy'].items()},
        peak_wire={k:v['busiest_by_wire_rate'][0]['wire_utilization'] for k,v in util['link_families'].items()},
        checks=len(verification['checks']),captured_card0=layers)
    return s,measures


def compare(base,trial):
    before,old = inspect_run(base)
    after,new = inspect_run(trial)
    h,g = before['hardware'],after['hardware']
    changes = sorted(k for k in h.keys()|g.keys() if h.get(k)!=g.get(k))
    assert changes==['routed_expert_fp8'] and not h.get('routed_expert_fp8') and g['routed_expert_fp8']
    equal_fields = ('reference_sha256','batch_total','b_per_rank','tau','ep','warmup_iterations',
                    'memory','index_score_bytes','selected_kv_cache_stats','expert_decoded_panel_layout',
                    'draft_decoded_panel_layout','pipeline_layout')
    for key in equal_fields:
        assert before[key]==after[key],key
    assert before['no_hbm']['kv']==after['no_hbm']['kv']
    hashes = {}
    for filename in ('sram_placement.json','engram_hot_rows.json','engram_row_trace.json',
                     'vector_probe.json','native_e8m0_probe.json'):
        hashes[filename] = digest(base/filename)
        assert hashes[filename]==digest(trial/filename),filename
    a,b = (s['measured_workload_ledger'] for s in (before,after))
    assert {k:v for k,v in a.items() if k.startswith('shared.')}=={
        k:v for k,v in b.items() if k.startswith('shared.')}
    for k in OPS:
        assert a[k+'.panel_accumulate']==b[k+'.panel_accumulate']
        assert a[k+'.panel_a_read']['logical_bytes']*33==b[k+'.panel_a_read']['logical_bytes']*64
    c,d = read(base/'comparison.json'), read(trial/'comparison.json')
    assert c['reference_b64']==d['reference_b64']
    ref = d['deepinfer_950dt']
    return dict(passed=True,hardware_changes=changes,identical_fields=equal_fields,identical_files_sha256=hashes,
                bf16=old,fp8=new,deepinfer_950dt=ref,
                saved_ms=old['step_ms']-new['step_ms'],latency_reduction_pct=100*(1-new['step_ms']/old['step_ms']),
                throughput_increase_pct=100*(new['card_tokens_s']/old['card_tokens_s']-1),
                gap_to_950dt_ms=new['step_ms']-ref['step_ms_inferred'],
                card_tps_vs_950dt_pct=100*(new['card_tokens_s']/ref['tokens_s_card']-1))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('trial',type=Path)
    args = parser.parse_args()
    result = compare(args.baseline,args.trial)
    (args.trial/'precision_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('bf16','fp8')},indent=2))
