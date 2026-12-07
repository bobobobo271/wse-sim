#!/usr/bin/env python3
"""One fixed EP64 mapping; six specified batch points, no search."""
from pathlib import Path
import argparse,hashlib,json,sys,time,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fixed_ep64.workload import Workload
from fixed_ep64.mapping import slot_table

def hardware_config(dataflow, sram_first_ticks, comm_slots, warmup_iterations,
                    expert_matmul, moe_peer_return, return_ready_order=False):
    h=json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text())
    if sram_first_ticks is not None:
        if not isinstance(sram_first_ticks,int) or sram_first_ticks<0:raise ValueError('SRAM first response must be nonnegative ticks')
        h['sram_first_ticks']=sram_first_ticks
    h['comm_slots']=comm_slots;h['warmup_iterations']=warmup_iterations
    direct_pipeline=h.get('hbm_connection_model')=='direct_per_core_sram' and dataflow=='local_pipeline'
    if direct_pipeline:
        h['expert_matmul']=expert_matmul
    if moe_peer_return:
        if not direct_pipeline:
            raise ValueError('HBM-backed peer returns require the direct-HBM local pipeline')
        h.update(moe_peer_return=True, combine_tile_rows=32)
    if return_ready_order:
        if not moe_peer_return:
            raise ValueError('credit-ready issue requires HBM-backed peer returns')
        h['return_ready_order'] = True
    return h


def run(b,out,capture_override=None,scheduling_policy="gap_backfill",pipeline_policy="expert_streaming",dataflow="baseline",sram_first_ticks=None,comm_slots=1,warmup_iterations=1,expert_matmul="panel",moe_peer_return=False,return_ready_order=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    h=hardware_config(dataflow,sram_first_ticks,comm_slots,warmup_iterations,
                      expert_matmul,moe_peer_return,return_ready_order)
    m=json.loads((ROOT/'configs/comparison/model.json').read_text())
    capture=(b==64) if capture_override is None else capture_override
    cls=Workload
    if dataflow=='local_pipeline':
        from fixed_ep64.optimized_workload import OptimizedWorkload
        cls=OptimizedWorkload
    if h.get('hbm_connection_model') == 'direct_per_core_sram':
        from fixed_ep64.hbm_workload import DirectBaselineWorkload, DirectHBMWorkload
        cls=DirectHBMWorkload if dataflow=='local_pipeline' else DirectBaselineWorkload
    if moe_peer_return:
        from fixed_ep64.peer_return import PeerReturnWorkload
        cls=PeerReturnWorkload
    start=time.perf_counter();w=cls(h,m,b*64,capture,scheduling_policy,pipeline_policy)
    (out/'placement.json').write_text(json.dumps({'per_card_allocations':w.allocations,'weights':w.weights,'target_slots':slot_table(False),'draft_slots':slot_table(True)}))
    (out/'memory.json').write_text(json.dumps(w.memory,indent=2))
    if capture:
        from comparison.native_trace import Capture
        cap=Capture(out);w.s.sink=cap
    result=w.run();result['host_simulation_seconds']=time.perf_counter()-start
    result['dataflow_policy']=dataflow
    result['T_step_seconds']=result['model_ticks']/66e9
    result['X_tokens_s_user']=3.25/result['T_step_seconds'];result['Y_tokens_s_card']=b*result['X_tokens_s_user']
    result['hardware']=h;result['source_metadata']=json.loads((ROOT/'configs/comparison/sources.json').read_text())
    result['code_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('fixed_ep64','comparison') for p in sorted((ROOT/folder).glob('*.py'))}
    result['config_sha256']=hashlib.sha256(json.dumps(h,sort_keys=True).encode()).hexdigest()
    result['branch']=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    result['git_head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    result['resource_stats']={k:dict(v) for k,v in w.s.stats.items()}
    result['resource_stats_iteration_count']=warmup_iterations+1
    if warmup_iterations:result['resource_stats_two_iterations']=result['resource_stats']
    if capture:cap.close(w,result)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('b_per_rank','T_step_seconds','X_tokens_s_user','Y_tokens_s_card','host_simulation_seconds','events')}),flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','all','render','verify']);p.add_argument('--batch-per-rank',type=int,choices=[8,16,32,64,128,256],default=64);p.add_argument('--output',default='outputs/fixed_ep64_mesh');p.add_argument('--no-trace',action='store_true');p.add_argument('--dataflow',choices=['baseline','local_pipeline'],default='baseline');p.add_argument('--pipeline',choices=['serial','expert_double_buffer','expert_streaming'],default='expert_streaming');p.add_argument('--scheduler',choices=['append','gap_backfill'],default='gap_backfill');p.add_argument('--sram-first-ticks',type=int,default=None,help='override SRAM first response; 66 ticks = 1 ns');p.add_argument('--comm-slots',type=int,default=1);p.add_argument('--warmup-iterations',type=int,choices=[0,1],default=1);p.add_argument('--expert-matmul',choices=['panel','legacy'],default='panel')
    p.add_argument('--moe-peer-return',action='store_true',help='Use owner HBM spools for peer expert outputs and combine in token groups')
    p.add_argument('--return-ready-order',action='store_true',help='Issue returns in producer and endpoint slot readiness order')
    a=p.parse_args()
    if a.moe_peer_return and (a.pipeline != 'expert_streaming' or a.dataflow != 'local_pipeline'):
        p.error('--moe-peer-return requires expert_streaming and --dataflow local_pipeline')
    if a.return_ready_order and not a.moe_peer_return:
        p.error('--return-ready-order requires --moe-peer-return')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.action=='run':run(a.batch_per_rank,out/f'b{a.batch_per_rank}',False if a.no_trace else None,a.scheduler,a.pipeline,a.dataflow,a.sram_first_ticks,a.comm_slots,a.warmup_iterations,a.expert_matmul,a.moe_peer_return,a.return_ready_order);return
    if a.action=='all':
        for b in [8,16,32,64,128,256]:
            dest=out/f'b{b}'
            if not (dest/'summary.json').exists():run(b,dest,False if a.no_trace else None,a.scheduler,a.pipeline,a.dataflow,a.sram_first_ticks,a.comm_slots,a.warmup_iterations,a.expert_matmul,a.moe_peer_return,a.return_ready_order)
            else:
                previous=json.loads((dest/'summary.json').read_text())
                hardware=hardware_config(a.dataflow,a.sram_first_ticks,a.comm_slots,
                                         a.warmup_iterations,a.expert_matmul,a.moe_peer_return,a.return_ready_order)
                expected=hashlib.sha256(json.dumps(hardware,sort_keys=True).encode()).hexdigest()
                if previous['config_sha256']!=expected or previous.get('scheduling_policy','append')!=a.scheduler or previous.get('pipeline_policy','serial')!=a.pipeline or previous.get('dataflow_policy','baseline')!=a.dataflow:raise RuntimeError(f'{dest}: hardware changed; choose a fresh output directory')
    if a.action in ['all','render']:
        from fixed_ep64.deliver import render
        render(out)
    if a.action in ['all','verify']:
        from fixed_ep64.deliver import verify
        verify(out)
if __name__=='__main__':main()
