"""User port contract: 7x56 internal/card,8x56 external/card,448 shared/server.
Same 1MB messages/release0. Test resource arbitration, not hardware calibration.
"""
import unittest,json
from pathlib import Path
from wse_sim.engine.scheduler import Scheduler,Done
from wse_sim.engine.topology import resources
from wse_sim.model.network import path,link,GATE,SPINE,SERVER_PORT
H=json.loads((Path(__file__).resolve().parents[1]/'tests/fixtures/hardware.json').read_text())
class Ports(unittest.TestCase):
    def scheduler(self,capture=True):
        s=Scheduler(H,capture,'gap_backfill');resources(s);s.context={'iteration_id':1,'layer_id':0};return s
    def test_card_and_server_budgets(self):
        s=self.scheduler();card_rates=[];shared_rates=[]
        for p in range(8):
            card_rates.append(s.link(GATE,SERVER_PORT+p)[1])
            shared_rates.append(s.link(SERVER_PORT+p,SPINE+p//4)[1])
        self.assertEqual(card_rates,[56e9]*8);self.assertEqual(sum(shared_rates),448e9)
        self.assertEqual(sum(s.link(GATE,GATE+d)[1] for d in range(1,8)),392e9)
        self.assertEqual(H['su_ports_per_card'],15)
    def test_eight_cards_contend_same_shared_port(self):
        s=self.scheduler()
        for c in range(8):
            d=8+(-c)%8
            s.transfer(c*160+39,d*160+39,1000000,[Done(-1,0)],'contend')
        key=s.link(SERVER_PORT,SPINE)[0]
        events=sorted((e for e in s.events if e['resource']==key),key=lambda e:e['start_tick'])
        self.assertEqual(len(events),8)
        self.assertTrue(all(a['end_tick']<=b['start_tick'] for a,b in zip(events,events[1:])))
        span=events[-1]['end_tick']-events[0]['start_tick'];rate=sum(e['bytes'] for e in events)*66e9/span
        self.assertLessEqual(rate,56e9)
        self.assertEqual(len({e['resource'] for e in s.events if e['resource'] and 'NIC Port 0 TX' in e['resource']}),8)
    def test_eight_shared_ports_are_distinct_and_directional(self):
        s=self.scheduler();keys=[]
        for c in range(8):
            d=8+(2*c)%8
            src=c*160+39;dst=d*160+(c//4)*40+39
            s.transfer(src,dst,1000000,[Done(-1,0)],'spread')
            p=(c+d)%8;keys.append(s.link(SERVER_PORT+p,SPINE+p//4)[0])
            self.assertNotEqual(s.link(SERVER_PORT+p,SPINE+p//4)[0],s.link(SPINE+p//4,SERVER_PORT+p)[0])
        self.assertEqual(len(set(keys)),8)
        self.assertEqual(sum(s.resources[k]['raw_Bps'] for k in set(keys)),448e9)
    def test_fast_and_capture_same_ports_and_times(self):
        a,b=self.scheduler(False),self.scheduler(True)
        for s in [a,b]:
            for c in range(8):s.transfer(c*160+39,(8+(-c)%8)*160+39,52123,[Done(-1,1234)],'probe',collective=True)
        self.assertEqual(dict(a.stats),dict(b.stats));self.assertEqual(dict(a.free),dict(b.free));self.assertEqual(a.count,b.count)
if __name__=='__main__':unittest.main()
