"""Controlled tests for the two no-HBM PE4 profiles. Run with native scheduler."""
import unittest
from unittest.mock import patch
from importlib.util import find_spec
from .test_network import H
from wse_sim.model.network import GATE, SERVER_PORT, SPINE, set_ep64_fabric
from wse_sim.model.core import configure, PE_PEAK, panel_ticks
from wse_sim.engine.scheduler import Scheduler

CORE='System/Cards/Card 0/Die 0/Core 0/'


def config(mode):
    h=dict(H,no_hbm=True,routed_expert_fp8=True,ssm_vector=dict(pes=4))
    set_ep64_fabric(h,112)
    configure(h,mode)
    return h


class ProfileTest(unittest.TestCase):
    def test_network(self):
        h=config('split')
        s=Scheduler(dict(h,pe_model=None))
        for a,b in ((GATE,GATE+1),(GATE,SERVER_PORT),(SERVER_PORT,SPINE)):
            self.assertEqual(s.link(a,b)[1],112e9)
            self.assertEqual(s.link(b,a)[1],112e9)
        self.assertEqual(h['server_nic_wire_Bps_per_card'],896e9)
        self.assertEqual(h['server_uplink_wire_Bps'],896e9)
        self.assertEqual(h['interdie_wire_Bps'],10e12)
        self.assertEqual(h['noc_wire_Bps'],128e9)

    def test_peak(self):
        h=config('split')
        self.assertEqual(h['cube_flops_per_s_per_core'],H['cube_flops_per_s_per_core'])
        h=config('ssm')
        self.assertEqual(h['pe_cube_flops_per_cycle'],PE_PEAK)
        self.assertEqual(h['pe_vec_fp32_lanes'],32)
        self.assertEqual(panel_ticks(32,64,4),4*40*131)


@unittest.skipUnless(find_spec('wse_sim.engine._native'),'requires native scheduler')
@patch.dict('os.environ',WSE_NATIVE_SCHEDULER='1')
class ReservationTest(unittest.TestCase):
    def make(self,capture=True):
        s=Scheduler(config('ssm'),capture,'gap_backfill')
        s.context.update(iteration_id=1)
        return s

    def test_independent_and_join(self):
        s=self.make()
        a=s.event('a',CORE+'Vec',ticks=4000,flops=100,vec_worker_ticks=(4000,0,0,0))
        b=s.event('b',CORE+'Vec',ticks=1000,flops=41,vec_worker_ticks=(0,1000,500,0))
        c=s.event('mul',CORE+'Cube',ticks=2000,flops=100)
        d=s.event('softmax',CORE+'Vec',[a,b,c],ticks=400)
        self.assertLess(b.end,a.end)
        self.assertLess(c.end,a.end)
        self.assertEqual(sum(e['FLOPs'] for e in s.events),241)
        self.assertEqual(len(set(e['event_id'] for e in s.events)),len(s.events))
        self.assertEqual(sum(e['resource'].endswith('/Cube') for e in s.events),4)
        self.assertEqual(sum(e['resource'].endswith('/Vec.LNEXP') for e in s.events),4)
        self.assertEqual(d.end,max(e['end_tick'] for e in s.events))
        ids={e['event_id']:e for e in s.events}
        for e in s.events:
            for dep in e['dependency_ids']:
                self.assertLessEqual(ids[dep]['end_tick'],e['start_tick'])
        for path in {e['resource'] for e in s.events}:
            rows=sorted((e['start_tick'],e['end_tick']) for e in s.events if e['resource']==path)
            self.assertTrue(all(b<=c for (_,b),(c,_) in zip(rows,rows[1:])))

    def test_fast_and_captured_stages(self):
        s,t=self.make(False),self.make()
        work=[(2400,160),(3200,256)]
        workers=((120,400,0,0),(100,100,100,100))
        h=s.hw
        h['sram_Bps_per_core']=1_000_000_000_000
        h['sram_first_ticks']=80
        import math
        for ix in range(6):
            end=s.native.stage(s,0,(0,1),work,[],dict(FLOPs=0,logical_bytes=0,calls=0),
                               False,1.,1,None,None,workers,2)
            results=[]
            for core,(f,n) in enumerate(work):
                root=CORE.replace('Core 0',f'Core {core}')
                a=t.event('read',root+'SRAM',ticks=80+math.ceil(n*.066),nbytes=n)
                b=t.event('kv.unpack',root+'Vec',[a],ticks=max(workers[core]),flops=f,vec_worker_ticks=workers[core])
                results.append(t.event('write',root+'SRAM',[b],ticks=40+math.ceil((n//8)*.066),nbytes=n//8))
            self.assertEqual(end.end,max(x.end for x in results))
        s.native.publish()
        t.native.publish()
        self.assertEqual(dict(s.stats),dict(t.stats))

    def test_panel_paths_equal(self):
        from .test_attention_moe_overlap import make_workload
        from wse_sim.engine.scheduler import Done
        def replay(capture, overlap, rotate):
            w=make_workload(no_hbm=True,pe_model='ssm',expert_overlap_cast=overlap,
                            expert_rotate_panels=rotate,expert_balanced_columns=True,
                            expert_decoded_panels=True,expert_bf16_m16_tail=True,
                            routed_expert_fp8=dict(convert_elements=1024,convert_cycles=19),
                            nohbm_expert_down_m16_tail=True, target_expert_a_prefetch=True)
            s=w.s
            s.context.update(expert_group=0,layer_id=0)
            s.capture=capture
            s.compact_sink=lambda *args: None
            w.up_panel_cache={0:dict(base=0,bytes=65536)}
            decoded={}
            results=[]
            for rows in [(32,), (32,16), (9,), (32,32), (17,)]:
                d=Done(-1,4000)
                tiles=[(j,count,Done(-1,4000+j*85000)) for j,count in enumerate(rows)]
                for op in ('expert.gate','expert.up','expert.down'):
                    results.extend(w._panel_gemm(1,op,'fixture',tiles,decoded,weights_ready=d))
            s.native.publish()
            return [d.end for d in results],w.ledger,s.stats
        for opts in ((False,False),(True,False),(False,True),(True,True)):
            a,b=replay(True,*opts),replay(False,*opts)
            self.assertEqual(a[0],b[0])
            self.assertEqual(a[1],b[1])
            for k in set(a[2])|set(b[2]):
                self.assertEqual(a[2][k],b[2][k],k)

    def test_columns_alternate_and_drain_before_bank_reuse(self):
        from .test_attention_moe_overlap import make_workload
        from wse_sim.engine.scheduler import Done

        def replay(overlap, rotate):
            w = make_workload(no_hbm=True, pe_model='ssm', target_expert_a_prefetch=True,
                              expert_overlap_cast=overlap, expert_rotate_panels=rotate, expert_balanced_columns=True,
                              routed_expert_fp8=dict(convert_elements=1024,convert_cycles=19))
            s = w.s
            s.context.update(expert_group=0, layer_id=20)
            # Five N64 columns per lane, including a short K panel at the end.
            ready = Done(-1, 4000)
            end, = w._panel_gemm(0, 'expert.down', 'fixture', [(0,32,ready)])
            rows = [e for e in s.events if (e['resource'] or '').startswith(CORE)]
            cubes = [e for e in rows if e['resource'].endswith('PE 0/Cube')]
            writes = [e for e in rows if e['op_name']=='expert.down.output_write']
            self.assertEqual((len(cubes),len(writes)), (25,5))
            for j, write in enumerate(writes):
                self.assertGreaterEqual(write['start_tick'], cubes[j*5+4]['end_tick'])
                self.assertGreaterEqual(end.end,write['end_tick'])
                if j >= 2:
                    self.assertGreaterEqual(cubes[j*5]['start_tick'],writes[j-2]['end_tick'])
            self.assertEqual(w.panel_acc_leases[0,0,0].end,max(e['end_tick'] for e in writes))
            return end.end,dict(w.ledger),sum(cubes[j*5]['start_tick'] < writes[j-1]['end_tick']
                                              for j in range(1,5))

        before, after = replay(False,False), replay(True,True)
        # A write-overlap-only change cannot help if every first read
        # still waits on the last K panel occupying the same input slot.
        self.assertEqual(before, replay(True,False))
        self.assertLess(replay(False,True)[0], before[0])
        self.assertEqual(before[1],after[1])
        self.assertEqual(before[2],0)
        self.assertGreater(after[2],0)
        self.assertLess(after[0],before[0])

    def test_queue(self):
        s=self.make()
        for i in range(4):
            s.event('topk',CORE+'Vec',ticks=400)
        for pe in range(4):
            path=CORE+f'PE {pe}/Vec.INT'
            self.assertEqual(s.stats[path]['busy_ticks'],4*400)
            self.assertGreater(s.stats[path]['queue_ticks'],0)
        self.assertEqual(s.stats[CORE+'TLSU.Load']['events'],4)
        self.assertEqual(s.stats[CORE+'TLSU.Store']['events'],4)
