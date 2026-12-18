"""Check per-lane occupancy and event dependencies in a five-layer trace."""
import gzip
import hashlib
import json
from collections import Counter,defaultdict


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


def audit(root):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat
    with ProcessPoolExecutor(5) as pool:
        layers = list(pool.map(layer_audit, repeat(root), range(5)))
    data = dict(layers=layers, sha256=hashlib.sha256((root/'summary.json').read_bytes()).hexdigest())
    (root/'lane_audit.json').write_text(json.dumps(data, indent=2) + '\n')
