"""Validate SSM tensor windows and numerical results. Run on the simulator host."""
from pathlib import Path
import json
import sys
import numpy as np
from wse_sim.model.stream_cost import attention, expert_panel, serial_expert_cycles


def span(events):
    return max(e[2]+e[3] for e in events)-min(e[2] for e in events)


def occupancy(events):
    """Sweep the half-open intervals, merging overlapping slots of one engine."""
    edges=[]
    for name,_,start,duration,thread in events:
        if name.startswith('TLSU'):
            continue
        engine='_'.join(name.split('_')[:2])
        edges.extend([(start,1,engine,thread),(start+duration,-1,engine,thread)])
    active={}
    t0=0
    both=same=peak=cube=vec=0
    for t,delta,engine,thread in sorted(edges):
        c={pair for pair in active if pair[0].startswith('CUBE')}
        v=set(active)-c
        cube+=(t-t0)*bool(c)
        vec+=(t-t0)*bool(v)
        both+=(t-t0)*bool(c and v)
        same+=(t-t0)*bool({i for _,i in c}&{i for _,i in v})
        if t>t0:
            peak=max(peak,len({e for e,i in c}))
        t0=t
        key=engine,thread
        active[key]=active.get(key,0)+delta
        if not active[key]:
            del active[key]
    assert not active
    return dict(both=both,same=same,peak=peak,cube=cube,vec=vec)


def check(root,path,group):
    r=json.loads((root/path/'result.json').read_text())
    stage=r.get('stage',r.get('kind'))
    k=r.get('length',5120 if stage=='gate' else 2304)
    block=r.get('n',0)
    cost=attention(k,block) if stage=='fa' else expert_panel(k,stage=stage if stage!='moe' else 'chain')
    assert 'fourpe' in r['cmd'] and 'core.soc_default_latency=30' in r['cmd']
    assert r.get('binary',SHA)==SHA
    z=r['events']
    assert {e[-1] for e in z}==set(range(4))
    windows=[]
    for j in range(4):
        thread=[e for e in z if e[-1]==j]
        calc=[e for e in thread if not e[0].startswith('TLSU')]
        assert any('TLOAD' in e[1] for e in thread) and any('TSTORE' in e[1] for e in thread)
        assert sum('TMATMUL' in e[1] for e in calc)==cost.products
        casts={'fa':cost.products//2,'gate':326,'down':72,'moe':k//16+6}[stage]
        assert sum('TCVT' in e[1] for e in calc)==casts
        windows.append([span(calc)]+[sum(e[3] for e in calc if e[0].startswith(s)) for s in ('CUBE','VECTOR')])
    actual=span(z)
    error=[abs(cost.cycles/actual-1)]
    error.extend(max(abs(p/a[i]-1) for a,p in zip(windows,pred)) for i,pred in
                 enumerate((cost.spans,[cost.cube]*4,[cost.vector]*4)))
    numeric=max(r['pe_errors'])
    return dict(path=path,stage=stage,k=k,block=block,seed=r['seed'],group=group,actual=actual,
                predicted=cost.cycles,windows=windows,model=cost._asdict(),error=error,
                relative=r['relative'],dense=r.get('dense'),numeric=numeric,
                ok=max(error)<.10 and numeric<.005,**occupancy(z))


SHA='4cd7f1dab488efcae30376c4be3956463df2cd1fbfb14733d12676c6c298979f'


def main(root):
    rows=[]
    for length,label,seed in [(131,'d',1017),(132,'f',2917),(643,'f',1017),(644,'f',2917),
                              (195,'blind',5931),(387,'blind',5931)]:
        for n in (32,64):
            rows.append(check(root,f'{label}_fa_{length}_{n}_128_{seed}_0',
                              'fit' if seed==1017 else 'shape' if seed==5931 else 'tail'))
    for label,ks,seed,kind in [
            ('m2',[32,128,256],1017,'fit'),('m3',[64],1041,'fit'),('m3',[512],1017,'fit'),
            ('mp',[1024,5120],1017,'fit'),('m3',[128,256,512],2917,'seed'),
            ('mp',[5120],2917,'seed'),('blind',[512,1024,5120],5931,'seed'),
            ('verify',[1536],8231,'shape'),('split',[4096],8231,'retry'),
            ('split',[4096],1017,'retry'),('fence',[2048],1017,'retry'),('split',[3072],5931,'retry'),('split',[3072],1017,'retry')]:
        for k in ks:
            rows.append(check(root,f'{label}_moe_{k}_32_32_{seed}_0',kind))
    full=root/'expert2'
    assert SHA in (full/'source.sha256').read_text()
    norms={}
    for stage,count,file,key in [('gate',18,'handoff','decoded'),('down',40,'output','actual')]:
        parts=[]
        for i in range(count):
            path=f'expert2/{stage}{i:02d}'
            rows.append(check(root,path,'repeat' if i else 'panel'))
            with np.load(root/path/'values.npz') as arrays:
                parts.append(dict(arrays))
        with np.load(full/(file+'.npz')) as arrays:
            for name in arrays.files:
                np.testing.assert_array_equal(arrays[name],np.hstack([p[name] for p in parts]))
            assert arrays[key].shape==(32,count*128)
            for name in ('ref','before_quant' if stage=='gate' else 'dense'):
                norms[stage+'_'+name]=float(np.linalg.norm(arrays[key]-arrays[name])/np.linalg.norm(arrays[name]))
    actual=sum(r['actual'] for r in rows if r['stage'] in ('gate','down'))
    pred=serial_expert_cycles()
    fails=[(r['path'],r['error'],r['numeric']) for r in rows if not r['ok']]
    data=dict(rows=rows,norms=norms,serial=[actual,pred],binary=SHA)
    (root/'summary.json').write_text(json.dumps(data,allow_nan=False,indent=1))
    print(len(rows),norms,actual,pred,'failures',fails)
    assert not fails and abs(pred/actual-1)<.10 and max(norms['gate_ref'],norms['down_ref'])<.005


if __name__=='__main__':
    main(Path(sys.argv[1]))
