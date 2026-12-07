"""Fixed B64 five consecutive backbone layers; finite comm-slot scan only."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fixed_ep64.hbm_workload import DirectHBMWorkload
from fixed_ep64.mapping import AUX

def run(slots,out):
    if (out/f'slots{slots}').exists():raise FileExistsError('Choose a fresh output directory; existing case is preserved')
    start=time.perf_counter()
    h=json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text())
    h.update(comm_slots=slots,sram_first_ticks=0,progress=False,warmup_iterations=0)
    m=json.loads((ROOT/'configs/comparison/model.json').read_text())
    w=DirectHBMWorkload(h,m,4096,False,'gap_backfill','expert_streaming');s=w.s
    deps=[s.join('initial',[]) for _ in range(64)];w.iteration=0;w.route_cursor=3
    s.context={'iteration_id':1,'run_id':'five-layer-slots-'+str(slots)}
    layers=[]
    for layer in range(5):
        s.advance_frontier(min(d.end for d in deps));s.context['layer_id']=layer
        if layer==0:deps=[w.stage(c,'target.embedding',[d],256*5120*2,256*5120*2,cores=AUX) for c,d in enumerate(deps)]
        if layer==1:deps=[w.engram(c,d,256,layer) for c,d in enumerate(deps)]
        deps=[w.attention(c,d,layer,256,False) for c,d in enumerate(deps)]
        deps=w.moe(deps,256,False)
        layers.append(max(d.end for d in deps));print(json.dumps({'slots':slots,'layer':layer,'elapsed_model_ms':layers[-1]/66e6}),flush=True)
    end=s.join('five_layers.complete',deps)
    assert max(s.free.values())<=end.end
    r=dict(slots=slots,model_ms=end.end/66e6,host_seconds=time.perf_counter()-start,
           layers=list(range(5)),layer_end_ticks=layers,hardware=h,events=s.count,
           ledger=dict(w.ledger),communication=w.comm_release.summary(),
           direct_staging_stats=w.direct_staging_stats,direct_hbm_stats=w.direct_hbm.stats,
           memory=w.memory,phase_events=w.phase_events,all_services_drained=True,
           conditions='B64 per owner, global4096, q256, S131072, seed1017, no warmup, consecutive layers0..4, embedding+Engram+KV/index source2+MoE, unchanged compute/network',
           code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('fixed_ep64','comparison') for p in (ROOT/folder).glob('*.py')})
    dest=out/f'slots{slots}';dest.mkdir(parents=True,exist_ok=False)
    (dest/'summary.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:r[k] for k in ['slots','model_ms','host_seconds','events']}),flush=True)
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--slots',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=[run(n,out) for n in a.slots]
    base=rows[0];checks={}
    for r in rows:
        checks[str(r['slots'])+'.ledger']=r['ledger']==base['ledger']
        checks[str(r['slots'])+'.payload']=r['direct_staging_stats']['network_payload_bytes']==base['direct_staging_stats']['network_payload_bytes']
        checks[str(r['slots'])+'.capacity']=r['memory']==base['memory']
        assert r['communication']['allocated_bytes_per_core']<=1000000
    assert all(checks.values()),checks
    best=min(rows,key=lambda r:(r['model_ms'],r['slots']))
    (out/'scan_summary.json').write_text(json.dumps(dict(best_slots=best['slots'],checks=checks,passed=True,rows=[{k:r[k] for k in ['slots','model_ms','host_seconds','events','communication']} for r in rows]),indent=2))
