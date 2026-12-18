"""Compare native M32 probes against scheduled vector and complete tile windows."""
import argparse
import json
from pathlib import Path
from statistics import mean
from wse_sim.engine.scheduler import Scheduler
from wse_sim.model.ssm_ops import OPS,timed_template,physical_width
from wse_sim.model.core import configure


def hardware():
    root=Path(__file__).resolve().parents[1]
    h=json.loads((root/'tests/fixtures/hardware.json').read_bytes())
    h.update(no_hbm=True,ssm_vector=dict(pes=4),routed_expert_fp8=True,
             sram_first_ticks=0,sram_Bps_per_core=220_000_000_000_000//136)
    configure(h,'ssm')
    return h


def predict(h,op,n,pes,standalone,legacy):
    s=Scheduler(h,True,'gap_backfill')
    s.context.update(iteration_id=1)
    end=timed_template(s,op,n,pes,standalone=standalone,legacy=legacy)
    vec=[e for e in s.events if '/Vec.' in e['resource']]
    assert len(vec)==pes and min(e['start_tick'] for e in s.events)==0
    assert end.end==max(e['end_tick'] for e in s.events)
    return end.end/40,max(e['active_ticks'] for e in vec)/40


def check(root,split,cols,pes_list):
    raw=json.loads((root/split/'samples.json').read_bytes())
    h=hardware()
    data=[]
    expected={(op,n,p) for op in OPS for n in cols for p in pes_list}
    for x in raw['samples']:
        op,n,pes=x['op'],x['n'],x['pes']
        expected.remove((op,n,pes))
        row=dict(case=x['case'],op=op,n=n,pes=pes,seed=x['seed'],passed=False)
        data.append(row)
        if not x.get('numeric'):
            row['failure']=x.get('error','numeric')
            continue
        assert x['physical']==physical_width(op,n) and len(x['execution'])==pes
        total,vec=predict(h,op,n,pes,True,False)
        orig,oldvec=predict(h,op,n,pes,True,True)
        wse,other=predict(h,op,n,pes,False,False)
        assert other==vec
        err=max(abs(vec-v)/v for v in x['execution'])
        allerr=abs(total/x['cycles']-1)
        row.update(actual=x['cycles'],predicted=total,actual_vec=x['execution'],predicted_vec=vec,
                   physical=x['physical'],legacy_vec=oldvec,legacy_same_transport=orig,
                   wse_cycles=wse,err=allerr,err_vec=err,
                   olderr_vec=max(abs(oldvec-v)/v for v in x['execution']),
                   passed=max(err,allerr)<=.10)
    assert not expected
    result=dict(binary=raw['binary'],generator=raw['generator'],split=split,rows=data,
                count=len(data),passed=sum(x['passed'] for x in data),by_op={})
    for op in OPS:
        group=[r for r in data if r['op']==op and 'err' in r]
        if not group:
            continue
        result['by_op'][op]=dict(count=len(group),passed=sum(r['passed'] for r in group),
            worst=max(r['err'] for r in group),worst_vec=max(r['err_vec'] for r in group),
            mean=mean(r['err'] for r in group),mean_vec=mean(r['err_vec'] for r in group),
            mean_old_vec=mean(r['olderr_vec'] for r in group))
    (root/(split+'.json')).write_text(json.dumps(result,indent=2))
    print(split,result['passed'],len(data))
    for r in sorted((x for x in data if not x['passed']),key=lambda r:-max(r.get('err',1),r.get('err_vec',1)))[:18]:
        print(r['case'],r.get('actual'),r.get('predicted'),r.get('actual_vec'),r.get('predicted_vec'))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--final',action='store_true')
    args=ap.parse_args()
    a=check(args.root,'fit',[8,12,24,32,48,64],[1,4])
    b=check(args.root,'blind',[4,16,20,28,36,40,44,52,56,60],[1,2,3,4])
    results=[a,b]
    if args.final:
        results.append(check(args.root,'final',[68,80,96,112,128],[1,2,3,4]))
        results.append(check(args.root,'accept',[72,76,84,88,92,100,104,108,116,120,124],[1,2,3,4]))
    if (args.root/'holdout').exists():
        results.append(check(args.root,'holdout',[6,14,22,30,46,62,70,82,94,106,118,126],[1,2,3,4]))
    assert len({r['binary'] for r in results})==1
    if any(r['passed']!=r['count'] for r in results):
        raise SystemExit(1)
