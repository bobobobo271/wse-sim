#!/usr/bin/env python3
"""64-card analytical comparison; separate from strict SSM-coupled run_decode."""
from pathlib import Path
import argparse,csv,hashlib,json,sys,time,subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from comparison.workload import Workload


def run(batch,ep,optimized,out,capture=False,overrides=None):
    cfg=ROOT/'configs/comparison';out=Path(out);out.mkdir(parents=True,exist_ok=True)
    hw=json.loads((cfg/'hardware.json').read_text());hw.update(overrides or {})
    model=json.loads((cfg/'model.json').read_text())
    start=time.perf_counter();w=Workload(hw,model,batch,ep,optimized,capture)
    if capture:
        from comparison.native_trace import Capture
        cap=Capture(out);w.s.sink=cap
    result=w.run();result['host_simulation_seconds']=time.perf_counter()-start
    result['T_step_seconds']=result['model_ticks']/66e9
    result['X_tokens_s_user']=3.25/result['T_step_seconds'];result['Y_tokens_s_card']=batch/64*result['X_tokens_s_user']
    result['hardware']=hw;result['source_metadata']=json.loads((cfg/'sources.json').read_text())
    result['code_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'comparison').glob('*.py'))}
    result['git_head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    result['branch']=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    kind={}
    for key,st in w.s.stats.items():
        k=w.s.resources[key]['kind'];dst=kind.setdefault(k,{a:0 for a in st})
        for a,v in st.items():dst[a]+=v
    result['resource_stats_two_iterations']=kind
    if capture:cap.close(w,result)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'memory.json').write_text(json.dumps(w.memory,indent=2))
    print(json.dumps({k:result[k] for k in ('batch_total','ep','optimized','T_step_seconds','X_tokens_s_user','Y_tokens_s_card','host_simulation_seconds','events')}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','sweep','render','verify','all'])
    p.add_argument('--output',default='outputs/comparison');p.add_argument('--batch-size',type=int,default=2048);p.add_argument('--ep',type=int,default=64)
    p.add_argument('--optimized',action='store_true');p.add_argument('--capture',action='store_true');p.add_argument('--override',default='{}')
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.action=='run':run(a.batch_size,a.ep,a.optimized,out,a.capture,json.loads(a.override));return
    if a.action in ('sweep','all'):
        results=[]
        for opt,ep in [(False,64),(True,64),(True,32),(True,16),(True,8)]:
            for b in [512,1024,2048,4096,8192,16384]:
                target=out/f'ep{ep}_b{b}_opt{int(opt)}';file=target/'summary.json'
                if file.exists():r=json.loads(file.read_text())
                else:r=run(b,ep,opt,target)
                results.append(r)
                (out/'candidates.json').write_text(json.dumps(results,indent=2))
        if a.action=='all' and not (out/'trace/summary.json').exists():run(2048,8,True,out/'trace',True)
    if a.action in ('render','all'):
        from comparison.render import render
        render(out)
    if a.action in ('verify','all'):
        from comparison.verify import verify
        verify(out)
        from comparison.audit_events import audit
        if not (out/'trace/raw_event_verification.json').exists():audit(out/'trace')
        from comparison.report import write
        write(out)
if __name__=='__main__':main()
