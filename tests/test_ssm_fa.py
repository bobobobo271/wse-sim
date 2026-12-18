"""FA panel acceptance. Test native and captured paths with identical WSE SRAM."""
import unittest
from unittest.mock import patch
from wse_sim.engine.scheduler import Scheduler
from wse_sim.model.fa_panel import VERIFIED, panel_shape, run_panel
from wse_sim.model.ssm_fa import geometry, schedule
from .test_core import config, CORE


@patch.dict('os.environ', WSE_NATIVE_SCHEDULER='1')
class FlashAttention(unittest.TestCase):
    def make(self,capture=True):
        h=config('ssm')
        h.update(sram_first_ticks=0,sram_Bps_per_core=220_000_000_000_000//136)
        s=Scheduler(h,capture,'gap_backfill')
        s.context.update(iteration_id=1)
        return s

    def test_reblock(self):
        self.assertEqual(panel_shape(8,128,16,32,4),panel_shape(8,128,32,32,2))
        with self.assertRaises(ValueError):
            panel_shape(8,512,128,512,5)
        with self.assertRaises(ValueError):
            geometry(8,512,64,128,4,4)

    def test_paths(self):
        for dims in VERIFIED:
            shape=panel_shape(*dims)
            for p in (1,2,3,4):
                ends=[]
                for capture in (True,False):
                    s=self.make(capture)
                    a=run_panel(s,0,0,[],pes=p,**shape)
                    b=run_panel(s,0,0,[a],pes=p,**shape)
                    self.assertEqual(a.end*2,b.end)
                    ends.append(b.end)
                    if capture:
                        nb=geometry(*dims,p)
                        self.assertEqual(sum(e['bytes'] for e in s.events),2*sum(nb[:2]))
                        self.assertEqual({e['pe_id'] for e in s.events if e.get('pe_id',-1)>=0},set(range(p)))
                self.assertEqual(*ends)

    def test_overlap(self):
        shape=panel_shape(8,512,32,32,2)
        s=self.make()
        write,read,final=schedule(s,CORE,[],pes=4,standalone=True,**shape)
        self.assertEqual((final.end-read.end)/40,3060)
        self.assertEqual(write.end/40,26063)
        def stage(name):
            return [e for e in s.events if e.get('pe_id')==0 and e['op_name']==name]
        q1,q2=stage('fa.qk')
        soft=stage('fa.online_softmax')[0]
        self.assertLessEqual(q1['end_tick'],soft['start_tick'])
        self.assertLess(soft['start_tick'],q2['end_tick'])
        self.assertLess(q2['start_tick'],soft['end_tick'])
        self.assertEqual(len(stage('fa.pv')),2)
        self.assertEqual(len(stage('fa.merge')),1)
        self.assertNotEqual(run_panel(self.make(),0,0,[],pes=4,**shape).end,write.end)
