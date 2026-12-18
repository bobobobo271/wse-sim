"""Mapping/cost tests: M=33 tail, fixed K/N tiles, same work with/without capture."""
import json,unittest
from pathlib import Path
from wse_sim.model.workload import Workload
from wse_sim.model.mapping import GROUPS,MAIN,AUX,physical,slot_table,columns
from wse_sim.model.network import CARDS_PER_SERVER
R=Path(__file__).resolve().parents[1]
H=json.loads((R/'tests/fixtures/hardware.json').read_text());M=json.loads((R/'wse_sim/data/model.json').read_text())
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
    def test_prefer_owner_server_preserves_logical_choices_and_resident_slots(self):
        for draft,experts in ((False,384),(True,128)):
            table={(x['card'],x['slot']):x for x in slot_table(draft)}
            original_remote = preferred_remote = 0
            for expert in range(experts):
                owners = {card//CARDS_PER_SERVER for (card,_),value in table.items()
                          if value['logical_expert']==expert}
                for owner in range(64):
                    server=owner//CARDS_PER_SERVER
                    for row in range(2):
                        before=physical(expert,owner,row,0,draft)
                        after=physical(expert,owner,row,0,draft,prefer_owner_server=True)
                        self.assertEqual(table[after]['logical_expert'],expert)
                        if server not in owners:
                            self.assertEqual(before,after)
                        else:
                            self.assertEqual(after[0]//CARDS_PER_SERVER,server)
                        original_remote += before[0]//CARDS_PER_SERVER != server
                        preferred_remote += after[0]//CARDS_PER_SERVER != server
            self.assertEqual(original_remote-preferred_remote,64*CARDS_PER_SERVER*2)
if __name__=='__main__':unittest.main()
