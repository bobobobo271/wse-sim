"""Validate a complete FA run, including all failures and physical thread IDs."""
import json
import argparse
from pathlib import Path
from wse_sim.engine.scheduler import Scheduler
from wse_sim.model.ssm_fa import schedule
from check_ssm_ops import hardware

CORE = 'System/Cards/Card 0/Die 0/Core 0/'


def check(row, h):
    dims = {k:row[k] for k in ('rows','d','n','v','blocks','pes')}
    r = dict(**dims,case=row['case'],seed=row['seed'],passed=False)
    if row.get('error') or not row.get('numeric'):
        r['error'] = row.get('error','numeric')
        return r
    events = row['events']
    b = row['blocks']
    actual = []
    for i in range(row['pes']):
        stream = [e for e in events if e[4]==i]
        q = [t for s,o,t,d,p in stream if s.startswith('CUBE_')]
        end = [t+d for s,o,t,d,p in stream if s.startswith('VECTOR_')]
        assert len(q)==2*b and len(end)==6+13*(b-1)+2, (row['case'],len(q),len(end))
        assert sum('LOAD' in e[0] for e in stream)==1+2*b
        assert sum('STORE' in e[0] for e in stream)==1
        actual.append(max(end)-min(q))
    assert len(events)==sum(1 for e in events if 0<=e[4]<row['pes'])
    total = max(e[2]+e[3] for e in events)-min(e[2] for e in events)
    for ref in (False,True):
        s = Scheduler(h, True, 'gap_backfill')
        s.context.update(iteration_id=1)
        finish,read,final = schedule(s,CORE,[],**dims,standalone=ref)
        if not ref:
            r['wse']=finish.end/40
            r['kernel']=(final.end-read.end)/40
            continue
        pred=(final.end-read.end)/40
        assert pred==r['kernel'] and finish.end==max(e['end_tick'] for e in s.events)
        r.update(pred=pred,total_pred=finish.end/40,actual=actual,total=total,
                 error_core=max(abs(pred/x-1) for x in actual),
                 error_total=abs(finish.end/40/total-1),numeric=max(row['errors']),
                 dense=max(row['dense']),absolute=max(row['absolute']))
        r['passed']=max(r['error_core'],r['error_total'])<=.10
        if row['pes']==4 and row['d']==512 and b==2 and row['n']==32:
            r['timeline']=[[e['resource'],e['op_name'],e['start_tick']/40,e['active_ticks']/40]
                           for e in s.events if e['resource']]
    return r


def validate(root, label):
    data=json.loads((root/label/'samples.json').read_bytes())
    h=hardware()
    results=[check(x,h) for x in data['samples']]
    assert len(set(r['case'] for r in results))==len(results)>0
    assert data['binary']=='4cd7f1dab488efcae30376c4be3956463df2cd1fbfb14733d12676c6c298979f'
    (root/(label+'.json')).write_text(json.dumps(results,indent=1))
    print(label,sum(r['passed'] for r in results),'/',len(results))
    for r in results:
        if not r['passed']:
            print(r['case'], r.get('actual'),r.get('pred'),r.get('total'),r.get('total_pred'))
    return all(r['passed'] for r in results)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('labels',nargs='+')
    args=ap.parse_args()
    if not all([validate(args.root,label) for label in args.labels]):
        raise SystemExit(1)
