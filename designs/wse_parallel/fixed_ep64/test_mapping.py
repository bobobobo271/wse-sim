"""Mapping/cost tests: M=33 tail, fixed K/N tiles, same work with/without capture."""
import json,unittest
from pathlib import Path
from .workload import Workload
from .mapping import GROUPS,MAIN,AUX,physical,slot_table,columns
R=Path(__file__).resolve().parents[1]
H=json.loads((R/'configs/fixed_ep64/hardware.json').read_text());M=json.loads((R/'configs/comparison/model.json').read_text())
class Mapping(unittest.TestCase):
    def test_partition_and_replicas(self):
        self.assertEqual(len(set(MAIN)),128);self.assertFalse(set(MAIN)&set(AUX));self.assertEqual(set(MAIN)|set(AUX),set(range(136)))
        for g in GROUPS:self.assertEqual(len({c//34 for c in g}),1)
        for draft,ne,slots in [(False,384,7),(True,128,3)]:
            table={(x['card'],x['slot']):x for x in slot_table(draft)}
            for e in range(ne):
                for owner in [0,1,63]:
                    c,s=physical(e,owner,0,0,draft);self.assertEqual(table[c,s]['logical_expert'],e)
            self.assertEqual(len(table),64*slots)
    def test_gemm_capture_and_resident_unpack(self):
        a=Workload(H,M,512);b=Workload(H,M,512,True)
        for w in [a,b]:w.s.context={'iteration_id':1,'layer_id':0}
        for w in [a,b]:
            w.gemm(0,'probe','0.slot0.gate',33,[],k=5120,n=2304,cores=GROUPS[0],storage='fp4')
        self.assertEqual(a.s.count,b.s.count);self.assertEqual(dict(a.s.stats),dict(b.s.stats));self.assertEqual(dict(a.s.free),dict(b.s.free))
        self.assertTrue(any('.fp4_unpack_scale' in e['op_name'] and e['FLOPs']>0 for e in b.s.events))
        self.assertFalse(any('/HBM/' in k for k in a.s.stats))
        self.assertEqual(a.ledger['probe']['FLOPs'],2*64*5120*2304)
        self.assertLessEqual(max(x['total'] for x in a.memory['per_core']),100000000)
if __name__=='__main__':unittest.main()
