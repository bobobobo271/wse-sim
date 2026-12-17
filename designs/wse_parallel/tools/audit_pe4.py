"""Audit SSM samples and the per-resource service trace without running decode."""
import argparse
import gzip
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
from fast_runtime.costs import cube_block


def calibration(root):
    samples={}
    def read(name):
        return json.loads((root/name).read_bytes())
    for source,dtypes in [('cubes5',('bf16','fp8')),('cubes7',('fp4',))]:
        for key,x in read(source+'/cube.json').items():
            if key.split('_')[0] not in dtypes:
                continue
            if 'error' in x or not all(x['exact']):
                samples[key]=dict(accepted=False,reason=x.get('error','numeric mismatch'))
                continue
            cycles=[r[4] for r in x['events'] if 'BUF' in r[1]]
            assert len(cycles)==x['pes']
            row=dict(accepted=True,buffer_cycles=cycles)
            if x['dtype']!='fp4':
                pred=cube_block(x['m'],x['k'],x['n'],16 if x['dtype']=='bf16' else 32)[0]
                row.update(predicted=pred,max_relative_error=max(abs(pred-v)/v for v in cycles))
            if x['mix']:
                pipes=[r for r in x['events'] if '_SLOT' in r[1] or 'BUF' in r[1]]
                row['overlap_union_cycles']=len(set().union(*(
                    range(max(t,u),min(t+d,u+v))
                    for _,track,_,t,d,_ in pipes if 'BUF' in track
                    for _,slot,_,u,v,_ in pipes if '_SLOT' in slot)))
            samples[key]=row
    probes=read('chains/chains.json')
    probes.update(read('chains2/chains.json'))
    chains={}
    for k,x in probes.items():
        assert all(x['exact'])
        units=Counter(e[0].split('_')[1] for e in x['events'] if '_BUF' in e[0])
        chains[k]=dict(window=x['window'],exact=x['exact'],matmuls=units,
                       vector_cycles=[e[3] for e in x['events'] if '_SLOT' in e[0]])
    assert sorted(chains['unequal_4']['matmuls'].values())==[1,2,3,4]
    assert chains['fp4_fp8_cube_4']['vector_cycles']==[19]*4
    valid=[r['max_relative_error'] for r in samples.values() if 'max_relative_error' in r]
    assert len(valid)==34 and max(valid)<=.1
    return dict(buffer_count=len(valid),buffer_max_error=max(valid),matrix=samples,
                chains=chains,vector={k:v['max_chain_cycles'] for k,v in read('cal/vec.json').items() if 'fp' in k},
                scope='BUF occupancy only. No acceptance of whole operator or FP4 timing.')


def layer_audit(run,layer):
    root=run/'front5_resource_capture'
    meta=json.loads((root/'manifest.json').read_bytes())
    paths=meta['paths']
    units=[p.rsplit('/',1)[1] for p in paths]
    intervals=defaultdict(list)
    count=Counter()
    busy=Counter()
    delays=Counter()
    total=0
    wide=0
    with gzip.open(root/f'layer_{layer}.jsonl.gz','rb') as data:
        for line in data:
            pid,start,end,ready,op,eid,size,work,deps=json.loads(line)
            total+=1
            assert ready<=start<end and 0<=eid<2**53
            if '/Core ' not in paths[pid]:
                continue
            unit=units[pid]
            if unit=='TLSU.Store':
                wide+=len(deps)==4
            if unit=='Cube' or unit.startswith('Vec.'):
                assert '/PE ' in paths[pid] and len(deps)==1
            count[unit]+=1
            busy[unit]+=end-start
            delays[unit]+=start-ready
            intervals[pid].append((start,end))
    assert total==meta['layer_events'][layer]
    for pid,rows in intervals.items():
        rows.sort()
        prev=0
        for a,b in rows:
            assert prev<=a,(paths[pid],prev,a)
            prev=b
    assert count['FrontEnd']==count['TLSU.Load']==count['TLSU.Store']>0
    assert count['CellReg']==2*sum(count[u] for u in ('Cube','Vec.INT','Vec.FMA','Vec.LNEXP'))
    return dict(layer=layer,events=total,unit_counts=count,busy_ticks=busy,
                queue_ticks=delays,full_width_stores=wide,exclusive=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--run')
    args=ap.parse_args()
    if args.run:
        root=args.root/args.run
        from concurrent.futures import ProcessPoolExecutor
        from itertools import repeat
        with ProcessPoolExecutor(5) as pool:
            layers=list(pool.map(layer_audit,repeat(root),range(5)))
        data=dict(layers=layers,sha256=hashlib.sha256((root/'summary.json').read_bytes()).hexdigest())
        dest=root/'lane_audit.json'
    else:
        data=calibration(args.root)
        dest=args.root/'calibration.json'
    dest.write_text(json.dumps(data,indent=2)+'\n')
    print(dest)
