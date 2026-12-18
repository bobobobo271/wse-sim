"""Controlled scheduler tests. Identical service costs/bytes/dependencies; vary
append vs gap policy, or capture only. Random oracle uses integer ticks, not a
production cycle loop. No hardware timing calibration is claimed here.
"""
import random
import unittest
from collections import defaultdict
from wse_sim.engine.reservations import Reservations
from wse_sim.engine.scheduler import Scheduler, Done
from wse_sim.engine.topology import resources
from wse_sim.engine.calendar import at_clock, service_clock
from .test_network import H
from .test_mapping import M
from wse_sim.model.workload import Workload
from wse_sim.model.mapping import GROUPS


def scheduler(capture=False, policy='gap_backfill'):
    s=Scheduler(H,capture,policy);resources(s)
    s.context={'iteration_id':1,'layer_id':0}
    return s

class Backfill(unittest.TestCase):
    def test_future_reservation(self):
        for policy, expected in [('append',112),('gap_backfill',2)]:
            s=scheduler(policy=policy)
            a=s.event('future','test',[Done(-1,100)],ticks=10)
            b=s.event('ready','test',[],ticks=2)
            self.assertEqual(a.end,110);self.assertEqual(b.end,expected)
            c=s.event('depends','test',[a],ticks=1)
            self.assertGreaterEqual(c.end,a.end+1)

    def test_split_exact_fit_and_no_overlap(self):
        book=Reservations(defaultdict(int));book.reserve('r',100,110)
        book.reserve('r',20,30);book.reserve('r',0,20)
        self.assertEqual(book.first_fit('r',0,70),30)
        book.reserve('r',30,100)
        self.assertEqual(book.first_fit('r',0,1),110)
        with self.assertRaises(ValueError):book.reserve('r',15,35)

    def test_random_against_occupancy_oracle(self):
        rng=random.Random(1017);book=Reservations(defaultdict(int));occupied=set()
        for _ in range(2000):
            ready=rng.randrange(20000);duration=rng.randrange(1,31)
            expect=ready
            while any(t in occupied for t in range(expect,expect+duration)):expect+=1
            got=book.first_fit('r',ready,duration)
            self.assertEqual(got,expect)
            book.reserve('r',got,got+duration);occupied.update(range(got,got+duration))

    def test_prune_keeps_future_and_rejects_past(self):
        book=Reservations(defaultdict(int));book.reserve('r',100,110);book.reserve('r',20,30)
        book.prune(25)
        self.assertEqual(book.first_fit('r',25,70),30)
        self.assertEqual(book.first_fit('r',30,71),110)
        with self.assertRaises(ValueError):book.first_fit('r',24,1)
        with self.assertRaises(ValueError):book.reserve('r',24,25)
        book.prune(110);self.assertEqual(book.gaps['r'],[])

    def test_atomic_path_offsets_and_calendar(self):
        s=scheduler();s.reservations.reserve('a',10,20);s.reservations.reserve('b',30,40)
        launch,span=s.common_window(0,[('a',0,0),('b',5,0)],lambda t:8)
        self.assertEqual((launch,span),(0,8))
        launch,span=s.common_window(5,[('a',0,0),('b',5,0)],lambda t:8)
        self.assertEqual((launch,span),(35,8))
        for cal in [None,(20,0,10)]:
            t=scheduler(True);t.event('future','r',[Done(-1,100)],ticks=10,calendar=cal)
            t.event('early','r',[],ticks=4,calendar=cal)
            events=sorted(t.events,key=lambda x:x['start_tick'])
            self.assertLess(events[0]['end_tick'],100)
            self.assertLessEqual(events[0]['end_tick'],events[1]['start_tick'])

    def test_transfer_window_matches_absolute_calendar_times(self):
        calendar, active = (20,3,11), 16
        links = [('a',0,1,0,2), ('b',1,2,7,4), ('c',1,3,47,3)]
        for policy in ('append','gap_backfill'):
            s = scheduler(policy=policy)
            occupied = dict(a=[(25,60),(143,175)], b=[(60,80)], c=[(136,163)])
            for key, intervals in occupied.items():
                for start,end in intervals:
                    if s.reservations:
                        s.reservations.reserve(key,start,end)
                    else:
                        s.free[key] = end

            # Use absolute times to check shifts across multiple periods.
            def absolute_span(t):
                return max(at_clock(service_clock(t+offset,calendar)+active,calendar)-t-offset
                           for _,_,_,offset,_ in links)

            for ready in range(185):
                if s.reservations:
                    expected = s.common_window(ready,[(key,o,f) for key,_,_,o,f in links],
                                               absolute_span)
                else:
                    launch = max(ready,max(s.free[key]-o for key,_,_,o,_ in links))
                    expected = launch,absolute_span(launch)
                self.assertEqual(s.transfer_window(links,ready,active,calendar,False),expected)

    def test_network_capture_and_overlap(self):
        a,b=scheduler(),scheduler(True)
        for s in [a,b]:
            for ready,src,dst,size in [(10**9,39,63*160+39,100003),(0,39,63*160+39,100003),(123,199,62*160+39,321123)]:
                s.transfer(src,dst,size,[Done(-1,ready)],'probe',collective=True)
            s.tree([(39,199,521),(39,63*160+39,1053)],[Done(-1,10**10)],'future_tree',collective=True)
            s.tree([(39,199,521),(39,63*160+39,1053)],[Done(-1,0)],'early_tree',collective=True)
        self.assertEqual(dict(a.stats),dict(b.stats));self.assertEqual(dict(a.free),dict(b.free));self.assertEqual(a.count,b.count)
        self.assertGreater(a.reservations.insertions,0)
        rows=defaultdict(list)
        for e in b.events:
            if e['resource']:rows[e['resource']].append((e['start_tick'],e['end_tick']))
        for intervals in rows.values():
            intervals.sort()
            self.assertTrue(all(x[1]<=y[0] for x,y in zip(intervals,intervals[1:])))

    def test_fp4_gemm_fast_capture_and_work_conservation(self):
        # One 16-core group, M=33 (padded64), K=5120, N=2304,
        # explicit unpack. Warm future lease followed by an earlier-ready GEMM.
        rows=[]
        for capture,policy in [(False,'append'),(False,'gap_backfill'),(True,'gap_backfill')]:
            w=Workload(H,M,512,capture,policy);w.s.context={'iteration_id':1,'layer_id':0}
            for ready in [10**10,0]:
                w.gemm(0,'probe','0.slot0.gate',33,[Done(-1,ready)],k=5120,n=2304,cores=GROUPS[0],storage='fp4')
            rows.append(w)
        a,b,c=rows
        self.assertEqual(dict(b.s.stats),dict(c.s.stats));self.assertEqual(dict(b.s.free),dict(c.s.free))
        self.assertEqual(a.s.count,b.s.count)
        for key,stat in a.s.stats.items():
            for field in ['bytes','flops','events']:self.assertEqual(stat[field],b.s.stats[key][field])
        self.assertEqual(dict(a.ledger),dict(b.ledger))
        self.assertGreater(b.s.reservations.insertions,0)

if __name__=='__main__':unittest.main()
