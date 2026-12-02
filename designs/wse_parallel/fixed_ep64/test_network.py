"""Same bytes/release times; vary only paths or capture mode, no decode sweep."""
import json,unittest
from pathlib import Path
from comparison.scheduler import Scheduler,Done
from comparison.topology import resources
from .network import path,LEAF,GATE,SERVER_PORT,SPINE
H=json.loads((Path(__file__).resolve().parents[1]/'configs/fixed_ep64/hardware.json').read_text())
class Network(unittest.TestCase):
    def scheduler(self,capture=False):
        s=Scheduler(H,capture);resources(s);s.context={'iteration_id':1,'layer_id':0};return s
    def test_mesh_and_router_paths(self):
        self.assertEqual(path(39,7*160+39),((39,GATE),(GATE,GATE+7),(GATE+7,7*160+39)))
        p=path(39,63*160+39);self.assertEqual(len(p),6)
        self.assertTrue(all(x[1]==y[0] for x,y in zip(p,p[1:])))
        self.assertEqual(len({n for edge in p for n in edge if n>=SERVER_PORT or SPINE<=n<GATE}),3)
    def test_bandwidths(self):
        s=self.scheduler();self.assertEqual(s.link(38,78)[1],10e12)
        self.assertEqual(s.link(GATE,SERVER_PORT)[1],56e9)
        self.assertEqual(s.link(SERVER_PORT,SPINE)[1],56e9)
        self.assertEqual(s.link(GATE,GATE+1)[1]*7,392e9)
    def test_capture_equivalence(self):
        a,b=self.scheduler(),self.scheduler(True)
        for src,dst,size in [(0,159,100003),(39,199,52),(39,63*160+39,1000003),(199,62*160+39,321123)]:
            self.assertEqual(a.transfer(src,dst,size,[Done(-1,777)],'probe',collective=True),b.transfer(src,dst,size,[Done(-1,777)],'probe',collective=True))
        self.assertEqual(dict(a.free),dict(b.free));self.assertEqual(dict(a.stats),dict(b.stats))
    def test_shared_server_queue_and_disjoint_overlap(self):
        s=self.scheduler();a=s.transfer(39,8*160+39,10**6,[],'one');b=s.transfer(199,15*160+39,10**6,[],'same uplink');self.assertGreater(b.end,a.end)
        t=self.scheduler();c=t.transfer(39,8*160+39,10**6,[],'one');d=t.transfer(16*160+39,24*160+39,10**6,[],'other server');self.assertEqual(c.end,d.end)
    def test_native_nanosecond_conversion_is_monotone(self):
        for edge in [0,1,32,33,39,40,65,66,67,10**12+33]:
            for gap in [0,1,32,33,40,66,1000]:
                self.assertLessEqual(edge//66,(edge+gap)//66)
                self.assertLess(abs((edge+gap)//66-edge//66-gap/66),1)
    def test_tree_equivalence(self):
        a,b=self.scheduler(),self.scheduler(True)
        for s in [a,b]:s.tree([(39,199,521),(39,63*160+39,1053)],[Done(-1,333)],'tree',collective=True)
        self.assertEqual(dict(a.free),dict(b.free));self.assertEqual(dict(a.stats),dict(b.stats))
if __name__=='__main__':unittest.main()
