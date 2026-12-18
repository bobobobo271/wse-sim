import unittest
from wse_sim.model.mesh import route_in_die,directed_edges
class Mesh(unittest.TestCase):
    def test_all_pairs_minimal_connected_and_all_columns_vertical(self):
        for die in [0,3,255]:
            edges=set(directed_edges(die));self.assertEqual(len(edges),134)
            for a in range(40):
                for b in range(40):
                    src=die*40+a;dst=die*40+b;p=route_in_die(src,dst)
                    self.assertEqual(len(p),abs(a%8-b%8)+abs(a//8-b//8))
                    self.assertTrue(all(e in edges for e in p))
                    self.assertTrue(all(x[1]==y[0] for x,y in zip(p,p[1:])))
                    if p:self.assertEqual((p[0][0],p[-1][1]),(src,dst))
            for x in range(8):self.assertIn((die*40+x,die*40+x+8),edges)
    def test_no_comb_detour(self):
        self.assertEqual(route_in_die(0,8),((0,8),))
        self.assertEqual(route_in_die(1,33),((1,9),(9,17),(17,25),(25,33)))
    def test_reject_interdie_call(self):
        with self.assertRaises(ValueError):route_in_die(0,40)
if __name__=='__main__':unittest.main()

class Endpoints(unittest.TestCase):
    def test_every_sram_cross_die_cross_card(self):
        from wse_sim.model.network import path,GATE,hbm_router
        from wse_sim.model.mapping import MAIN,AUX
        from wse_sim.engine.topology import router
        for core in MAIN+AUX:
            source=router(3,core)
            for card,dc in [(3,(core+34)%136),(6,135-core),(59,core)]:
                target=router(card,dc);p=path(source,target)
                self.assertEqual((p[0][0],p[-1][1]),(source,target))
                self.assertTrue(all(a[1]==b[0] for a,b in zip(p,p[1:])))
                if card!=3:
                    self.assertIn((source//40*40+39,GATE+3),p)
                    self.assertIn((GATE+card,target//40*40+39),p)
                    # A non-die0 SRAM no longer detours through die0's port.
                    if core//34:self.assertNotIn(3*160+39,{x for e in p for x in e})
            hp=path(hbm_router(3,core//34),source)
            self.assertTrue(all(a//40==source//40 and b//40==source//40 for a,b in hp))
    def test_dies_share_card_nic_not_four_copies(self):
        import json
        from pathlib import Path
        from wse_sim.engine.scheduler import Scheduler,Done
        from wse_sim.engine.topology import resources,router
        from wse_sim.model.network import path,link,GATE,LEAF,SERVER_PORT
        h=json.loads((Path(__file__).resolve().parents[1]/'tests/fixtures/hardware.json').read_text())
        s=Scheduler(h,True,'gap_backfill');resources(s);s.context={'iteration_id':1,'layer_id':0}
        for d in range(4):s.transfer(router(0,d*34),router(8,d*34),10**6,[Done(-1,0)],'direct_sram')
        key=s.link(GATE,SERVER_PORT)[0];rows=sorted((e['start_tick'],e['end_tick']) for e in s.events if e['resource']==key)
        self.assertEqual(len(rows),4)
        self.assertTrue(all(a[1]<=b[0] for a,b in zip(rows,rows[1:])))
        self.assertEqual(s.resources[key]['raw_Bps'],56e9)
        self.assertFalse(any(e['resource'] and ('/SRAM' in e['resource'] or '/Cube' in e['resource'] or '/Vec' in e['resource']) for e in s.events))
