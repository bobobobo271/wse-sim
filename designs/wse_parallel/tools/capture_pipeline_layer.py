#!/usr/bin/env python3
"""Same b64/64-card isolated target layer0; collect Card0 plus its external links.
Not the ongoing full-decode run. Uncaptured lanes are not shown as idle.
"""
import argparse,gzip,json,sys,time,hashlib
from array import array
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fixed_ep64.workload import Workload
from comparison.native_trace import Writer


def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    h=json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text());h['progress']=False
    m=json.loads((ROOT/'configs/comparison/model.json').read_text());t=time.perf_counter()
    w=Workload(h,m,4096,True,'gap_backfill','expert_streaming');s=w.s
    w.route_cursor=3;s.context={'iteration_id':1,'layer_id':0,'run_id':'isolated-layer0-b64-current-pipeline'}
    ends=array('Q');kept=[];edges=0;writer=Writer(out/'layer0_card0.pftrace')
    sinkfile=gzip.open(out/'events.jsonl.gz','wt',compresslevel=1)
    s.resource('System/Dependencies','System','logical')
    def sink(e,s):
        nonlocal edges
        assert e['event_id']==len(ends);ends.append(e['end_tick'])
        key=e['resource']
        if not key:return
        selected=key.startswith('System/Cards/Card 0/') or (key.startswith('System/Interconnect/') and (e.get('source_router',-100)//160==0 or e.get('target_router',-100)//160==0))
        if not selected:return
        for d in e['dependency_ids']:assert ends[d]<=e['start_tick']
        kept.append(e);sinkfile.write(json.dumps(e,separators=(',',':'))+'\n')
        incoming=[]
        # Show every predecessor for selected core0, HBM and source links.
        show='/Core 0/' in key or '/HBM/' in key or e.get('modeled_link',[None])[0]==e.get('source_router',-1)
        if show:
            for dep in e['dependency_ids']:
                fid=(e['event_id']<<32)|dep;incoming.append(fid);edges+=1
                writer.event('System/Dependencies','producer.complete',ends[dep],ends[dep],{'event_id':dep},s.resources,outgoing=[fid])
        writer.event(key,e['op_name'],e['start_tick'],e['end_tick'],{'event_id':e['event_id'],'ready_tick':e['ready_tick'],'layer_id':0,'expert_tile':e.get('expert_tile',-1),'buffer_bank':e.get('expert_buffer_bank',-1),'queued_ticks':e['start_tick']-e['ready_tick']},s.resources,incoming=incoming)
    s.sink=sink
    deps=[s.join('initial',[]) for _ in range(64)]
    attn=[w.attention(c,d,0,256,False) for c,d in enumerate(deps)]
    done=w.moe(attn,256,False);end=s.join('layer.complete',done)
    assert max(s.free.values())<=end.end
    sinkfile.close();writer.close()
    result={'scope':'isolated layer0, all64cards simulated, only Card0 physical resources and associated external links captured; no prior-layer backlog; no full-model trace','b_per_rank':64,'global_requests':4096,'context_len':131072,'layer_id':0,'step_id':'isolated','pipeline':'expert_streaming','scheduler':'gap_backfill','layer_ms':end.end/66e6,'attention_latest_ms':max(d.end for d in attn)/66e6,'events_simulated':s.count,'events_captured':len(kept),'flows':edges,'host_seconds':time.perf_counter()-t,'all_services_drained':True,'tick_ns':1/66,'resources':s.resources,'pipeline_layout':w.pipeline_layout,'buffer_lease_samples':w.pipeline_stats['lease_samples'],'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'fixed_ep64/workload.py',ROOT/'fixed_ep64/pipeline.py',ROOT/'comparison/scheduler.py']}}
    (out/'manifest.json').write_text(json.dumps(result,indent=2))
    # Compact offline view: selected real service intervals; complete selected
    # Card0 events stay in gzip/pftrace. Dependency endpoints retain event IDs.
    preview=[e for e in kept if any(f'/Core {c}/' in e['resource'] for c in [0,16,118]) or '/HBM/' in e['resource']]
    (out/'preview_events.json').write_text(json.dumps(preview,separators=(',',':')))
    print(json.dumps({k:v for k,v in result.items() if k not in ['resources','buffer_lease_samples','code_sha256','pipeline_layout']}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
