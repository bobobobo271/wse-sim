#!/usr/bin/env python3
"""Bounded single-layer sensitivity probes; NEVER deployment predictions.

Same b64/global4096, seed1017, fixed routing/mapping and M32 tiling. Every probe
starts with all owners ready at tick zero; no prior-layer contention or state.
Layer20 initializes its own source KV and index. Exactly one perturbation per
probe. Runtime modules and the accepted full-decode result remain unchanged.
"""
from pathlib import Path
import argparse,copy,hashlib,json,math,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fixed_ep64.workload import Workload
from comparison.scheduler import split

def run(layer,variant,pipeline='expert_streaming'):
    h=json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text())
    m=json.loads((ROOT/'configs/comparison/model.json').read_text());h['progress']=False
    if variant=='noc_bw_x10':
        for k in ['noc_wire_Bps','noc_credit_flits']:h[k]*=10
    if variant=='intercard_bw_x10':
        for k in ['su_wire_Bps_per_card','server_nic_wire_Bps_per_card','server_uplink_wire_Bps','su_credit_flits','router_credit_flits']:h[k]*=10
    t=time.perf_counter();w=Workload(h,m,4096,False,'gap_backfill',pipeline);s=w.s
    w.route_cursor=3+layer;s.context={'iteration_id':0,'layer_id':layer,'run_id':'diagnostic-only'}
    service={};current=[None];original_stage=w.stage;allocate=s.allocate
    def stage(card,name,*args,**kwargs):
        current[0]=name
        try:return original_stage(card,name,*args,**kwargs)
        finally:current[0]=None
    def alloc(resource,ready,duration):
        unit=resource.rsplit('/',1)[-1]
        selected_vec = unit=='Vec' and (
            variant=='vec_service_x0_1'
            or (variant=='fp4_unpack_service_x0_1' and (current[0] or '').endswith('.fp4_unpack_scale'))
            or (variant=='kv_unpack_service_x0_1' and current[0]=='attention.kv_unpack_scale'))
        if selected_vec or (variant=='cube_service_x0_1' and unit=='Cube'):
            duration=max(1,math.ceil(duration/10))
        if current[0] and unit in ['Cube','Vec']:
            key=current[0]+'/'+unit;service[key]=service.get(key,0)+duration
        return allocate(resource,ready,duration)
    w.stage=stage;s.allocate=alloc
    if variant=='kv_destination_bytes_div16':
        tree=s.tree
        def hypothetical(messages,deps,name,**kwargs):
            if name.startswith('attention.kv_delivery.'):
                messages=[(a,b,math.ceil(n/16)) for a,b,n in messages]
            return tree(messages,deps,name,**kwargs)
        s.tree=hypothetical
    initial=[s.join('initial',[]) for _ in range(64)]
    attn=[w.attention(c,d,layer,256,False) for c,d in enumerate(initial)]
    result=w.moe(attn,256,False);end=s.join('layer.complete',result)
    assert max(s.free.values())<=end.end
    byte_work={k:{f:v[f] for f in ['bytes','flops','events']} for k,v in s.stats.items()}
    out={'layer':layer,'variant':variant,'pipeline':pipeline,'hardware':h,'layer_ms':end.end/66e6,'attention_latest_ms':max(d.end for d in attn)/66e6,
         'moe_tail_after_latest_attention_ms':(end.end-max(d.end for d in attn))/66e6,'host_seconds':time.perf_counter()-t,'events':s.count,
         'ledger':dict(w.ledger),'stage_service_resource_ms':{k:v/66e6 for k,v in service.items()},
         'resource_work_hash':hashlib.sha256(json.dumps(byte_work,sort_keys=True).encode()).hexdigest(),
         'total_wire_and_memory_bytes':sum(v['bytes'] for v in s.stats.values()),'all_services_drained':True,
         'status':'diagnostic counterfactual, not a validated hardware configuration or numerical kernel'}
    print(json.dumps({k:v for k,v in out.items() if k not in ['ledger','stage_service_resource_ms']}),flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--layers',type=int,nargs='+',default=[0,20],choices=[0,20])
    p.add_argument('--variants',nargs='+',default=['baseline','noc_bw_x10','intercard_bw_x10','vec_service_x0_1','cube_service_x0_1','kv_destination_bytes_div16'],choices=['baseline','noc_bw_x10','intercard_bw_x10','vec_service_x0_1','cube_service_x0_1','kv_destination_bytes_div16','fp4_unpack_service_x0_1','kv_unpack_service_x0_1'])
    p.add_argument('--pipeline',choices=['serial','expert_double_buffer','expert_streaming'],default='expert_streaming')
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if 'baseline' not in a.variants:p.error('--variants must include baseline')
    cases=[(layer,v) for layer in a.layers for v in a.variants]
    rows=[]
    for layer,variant in cases:
        r=run(layer,variant,a.pipeline);rows.append(r);(out/f'layer{layer}_{variant}.json').write_text(json.dumps(r,indent=2))
    checks={}
    for layer,variant in cases:
        base=next(r for r in rows if r['layer']==layer and r['variant']=='baseline');r=next(r for r in rows if r['layer']==layer and r['variant']==variant)
        checks[f'{layer}.{variant}.ledger']=r['ledger']==base['ledger']
        if variant!='kv_destination_bytes_div16':checks[f'{layer}.{variant}.resource_work']=r['resource_work_hash']==base['resource_work_hash']
        r['change_percent']=100*(r['layer_ms']/base['layer_ms']-1)
    assert all(checks.values()),checks
    (out/'summary.json').write_text(json.dumps({'cases':rows,'checks':checks,'passed':True,'scope':'isolated layers; do not extrapolate percentages to full decode','source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'fixed_ep64/workload.py',ROOT/'comparison/scheduler.py',ROOT/'tools/diagnose_fixed_ep64.py']}},indent=2))
