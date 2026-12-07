#!/usr/bin/env python3
"""Controlled isolated HBM-connection comparison; not full-decode performance."""
import argparse, copy, hashlib, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fixed_ep64.optimized_workload import OptimizedWorkload
from fixed_ep64.hbm_workload import DirectHBMWorkload

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    h=json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text());h['progress']=False
    m=json.loads((ROOT/'configs/comparison/model.json').read_text())
    result={'conditions':{'seed':1017,'batch_total':512,'q':32,'card':0,'release_tick':777,'layers':[0,20],
        'scope':'isolated one-card attention, all resources present, no preceding decode layers',
        'controlled':'same software dataflow, costs, byte bandwidths, placement and queries; HBM connection/endpoint service changes',
        'host_timing':'single sample, not stable host benchmark'},'cases':{}}
    for layer in (0,20):
        rows=[]
        for label,cls in [('mesh_hbm',OptimizedWorkload),('direct_hbm',DirectHBMWorkload)]:
            w=cls(copy.deepcopy(h),m,512,False,'gap_backfill','expert_streaming')
            w.s.context={'iteration_id':1,'layer_id':layer};w.iteration=1
            start=time.perf_counter()
            from comparison.scheduler import Done
            done=w.attention(0,Done(-1,777),layer,32,False)
            wall=time.perf_counter()-start
            ledger=dict(w.ledger)
            rows.append({'mode':label,'latency_ticks':done.end-777,'latency_ms':(done.end-777)/66e6,'host_seconds':wall,
                'events':w.s.count,'hbm_bytes':sum(x['bytes'] for k,x in w.s.stats.items() if '/HBM/' in k),
                'noc_wire_bytes':sum(x['bytes'] for k,x in w.s.stats.items() if '/NoC/' in k),
                'all_services_drained':max(w.s.free.values())<=done.end,
                'math':{k:v['FLOPs'] for k,v in ledger.items()}})
        assert rows[0]['math']==rows[1]['math']
        result['cases'][str(layer)]={'before':rows[0],'after':rows[1],
            'model_speedup':rows[0]['latency_ticks']/rows[1]['latency_ticks'],
            'host_speedup':rows[0]['host_seconds']/rows[1]['host_seconds']}
    result['hardware_sha256']=hashlib.sha256(json.dumps(h,sort_keys=True).encode()).hexdigest()
    (out/'isolated_attention_comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
