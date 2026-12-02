"""One streaming pass over complete raw events: causality, bandwidth, resources."""
from array import array
from collections import defaultdict
from pathlib import Path
import gzip,hashlib,json,time
import orjson

def audit(trace):
    trace=Path(trace);t=time.perf_counter();r=json.loads((trace/'summary.json').read_text());h=r['hardware']
    resources=json.loads((trace/'resources.json').read_text());m=json.loads((trace/'trace_manifest.json').read_text())
    ends=array('Q');last={};stats=defaultdict(lambda:{'bytes':0,'FLOPs':0,'busy_ticks':0,'queued_ticks':0,'events':0})
    from .reservations import Reservations
    book=Reservations(defaultdict(int)) if r.get('scheduling_policy')=='gap_backfill' else None
    base=None;edges=0;warm_edges=0;flops=0;peak_ratio=0;sample=[]
    transfers=set();payload=defaultdict(int);hbm_by_card=defaultdict(lambda:{"read_bytes":0,"write_bytes":0});op_service=defaultdict(lambda:{"bytes":0,"FLOPs":0,"service_ticks":0,"queue_ticks":0})
    for layer in [40,41,42,*range(40),43]:
        with gzip.open(trace/'events'/f'layer_{layer:02d}.jsonl.gz','rb') as f:
            for line in f:
                e=orjson.loads(line);i=e['event_id']
                if book and e.get('reservation_frontier_tick',0)>book.floor:
                    book.prune(e['reservation_frontier_tick'])
                if base is None:base=i
                assert i-base==len(ends),(i,base,len(ends))
                assert e['start_tick']>=e['ready_tick'] and e['end_tick']>=e['start_tick']
                for dep in e['dependency_ids']:
                    assert dep<i,(dep,i)
                    if dep>=base:
                        assert ends[dep-base]<=e['ready_tick'],(dep,i);edges+=1
                    else:warm_edges+=1
                ends.append(e['end_tick']);flops+=e['FLOPs']
                if 'transfer_id' in e and e['transfer_id'] not in transfers:
                    transfers.add(e['transfer_id'])
                    payload[e['op_name']]+=e.get('logical_group_payload',e['payload_bytes'])
                key=e['resource']
                if key:
                    if book:book.reserve(key,e['start_tick'],e['end_tick'])
                    else:assert e['start_tick']>=last.get(key,0),(key,i)
                    last[key]=max(last.get(key,0),e['end_tick']);s=stats[key];duration=e['end_tick']-e['start_tick']
                    kind=resources[key]['kind']
                    op=op_service[e['op_name']];op['bytes']+=e['bytes'];op['FLOPs']+=e['FLOPs'];op['service_ticks']+=duration;op['queue_ticks']+=e['start_tick']-e['ready_tick']
                    if kind=='hbm':hbm_by_card[resources[key]['card_id']]['write_bytes' if 'write' in e['op_name'] or 'append' in e['op_name'] else 'read_bytes']+=e['bytes']
                    if e['bytes']:
                        bw=resources[key]['raw_Bps'] if 'raw_Bps' in resources[key] else h['hbm_Bps_per_card'] if kind=='hbm' else h['sram_Bps_per_core'] if kind in ('sram','mem') else h['su_wire_Bps_per_card']/2 if key.startswith('System/Interconnect/SU ') else h['noc_wire_Bps']
                        ratio=e['bytes']*66e9/(duration*bw);peak_ratio=max(peak_ratio,ratio)
                        assert ratio<=1+1e-10,(key,i,ratio)
                    for k,v in [('bytes',e['bytes']),('FLOPs',e['FLOPs']),('busy_ticks',duration),('queued_ticks',e['start_tick']-e['ready_tick']),('events',1)]:s[k]+=v
                if len(sample)<20 and i%10007==0:sample.append({'file':f'events/layer_{layer:02d}.jsonl.gz','event_id':i,'resource':key,'start_tick':e['start_tick'],'end_tick':e['end_tick']})
    assert len(ends)==m['events']
    assert max(ends)==m['end_tick'],'work remains after declared step completion'
    assert flops==sum(x['FLOPs'] for x in r['measured_workload_ledger'].values()) if 'measured_workload_ledger' in r else 2*flops==sum(x['FLOPs'] for x in r['workload_ledger'].values())
    result={'passed':True,'all_scheduled_work_drained_at_step_end':True,'events':len(ends),'dependency_edges_checked':edges,'warm_boundary_edges':warm_edges,'peak_payload_or_wire_bandwidth_fraction':peak_ratio,'FLOPs':flops,'logical_transfer_payload_by_op':dict(payload),'host_seconds':time.perf_counter()-t,'sample':sample}
    (trace/'hbm_by_card.json').write_text(json.dumps(dict(hbm_by_card),indent=2))
    (trace/'op_statistics.json').write_text(json.dumps(dict(op_service),indent=2))
    (trace/'raw_event_verification.json').write_text(json.dumps(result,indent=2))
    (trace/'resource_statistics.json').write_text(json.dumps([{**resources[k],'resource':k,**v,'reservation_fraction':v['busy_ticks']/m['T_step_ticks']} for k,v in stats.items()],indent=2))
    print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':
    import sys
    audit(sys.argv[1])
