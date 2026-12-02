"""Controlled, non-numerical scheduler/trace tests for this comparison mode."""
import copy,json,tempfile,unittest
from pathlib import Path
from .scheduler import Scheduler,Done,split
from .topology import resources,path,router
from .workload import Workload
ROOT=Path(__file__).resolve().parents[1]
H=json.loads((ROOT/'configs/comparison/hardware.json').read_text())
M=json.loads((ROOT/'configs/comparison/model.json').read_text())
class Contracts(unittest.TestCase):
    def test_partition_conservation(self):
        for n in [0,1,135,136,137,9846748608]:
            self.assertEqual(sum(split(n,136,c) for c in range(136)),n)
    def test_stage_statistics_vs_capture(self):
        a=Workload(H,M,2048,64,False,False);b=Workload(H,M,2048,64,False,True)
        for w in [a,b]:w.s.context={'iteration_id':1,'layer_id':0}
        for i,(unit,dt) in enumerate([('Cube','fp4'),('Vec','bf16'),('Cube','fp32')]):
            deps=[Done(0,1700+i*3)]
            x=a.stage(0,'control',deps,170000000123,81000003,unit=unit,dtype=dt)
            y=b.stage(0,'control',deps,170000000123,81000003,unit=unit,dtype=dt)
            self.assertEqual(x,y)
        self.assertEqual(dict(a.s.free),dict(b.s.free));self.assertEqual(dict(a.s.stats),dict(b.s.stats))
    def test_network_statistics_vs_capture_and_contention(self):
        a=Scheduler(H,False);b=Scheduler(H,True)
        for s in [a,b]:resources(s);s.context={'iteration_id':1,'layer_id':0}
        for source,target,size,collective in [(0,159,52,True),(0,159,1000003,True),(0,160*63,778913,False),(40,159,512000,True)]:
            x=a.transfer(source,target,size,[Done(0,999)],'control',collective=collective)
            y=b.transfer(source,target,size,[Done(0,999)],'control',collective=collective)
            self.assertEqual(x,y)
        self.assertEqual(dict(a.free),dict(b.free));self.assertEqual(dict(a.stats),dict(b.stats))
        old=x.end;z=a.transfer(40,159,512000,[Done(0,999)],'control',collective=True)
        self.assertGreater(z.end,old)
    def test_hbm_shared_budget_and_latency(self):
        s=Scheduler(H);resources(s)
        a=s.memory(0,10**9,[],'first');b=s.memory(0,10**9,[],'second');c=s.memory(1,10**9,[],'other')
        self.assertEqual(b.end,2*a.end);self.assertEqual(c.end,a.end)
        h=copy.deepcopy(H);h['hbm_first_ticks']*=2;t=Scheduler(h);resources(t)
        self.assertEqual(t.memory(0,10**9,[],'slow').end-a.end,H['hbm_first_ticks'])
    def test_tree_coalescing_and_capture_equivalence(self):
        models=[]
        for capture in [False,True]:
            s=Scheduler(H,capture);resources(s);s.context={'iteration_id':1,'layer_id':0}
            done=s.tree([(0,1,52),(0,2,52)],[Done(0,999)],'broadcast',broadcast=True,collective=True)
            self.assertEqual(sum(v['bytes'] for v in s.stats.values()),128)
            models.append((done,dict(s.free),dict(s.stats)))
        self.assertEqual(models[0],models[1])
        s=Scheduler(H);resources(s)
        s.tree([(0,1,52),(0,2,52)],[],'scatter')
        self.assertEqual(sum(v['bytes'] for v in s.stats.values()),192)
    def test_routes_and_capacity_all_candidates(self):
        for ep in [8,16,32,64]:
            for batch in [512,1024,2048,4096,8192,16384]:
                w=Workload(H,M,batch,ep,True,False)
                self.assertTrue(w.memory['within_capacity'])
                self.assertEqual(sum(x['total'] for x in w.memory['per_core']),w.memory['per_card_sram_bytes'])
        for a,b in [(0,159),(160*63+159,0),(41,42)]:
            p=path(a,b);self.assertEqual(p[0][0],a);self.assertEqual(p[-1][1],b)
            self.assertTrue(all(x[1]==y[0] for x,y in zip(p,p[1:])))
if __name__=='__main__':unittest.main()
