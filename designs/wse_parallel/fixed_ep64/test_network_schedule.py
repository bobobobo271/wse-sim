"""Same routes/bytes/Calendar/credit; vary only independent tree scheduling.

Synthetic finite messages exercise isolated branches, shared edges, contention,
nonzero releases, capture equivalence and directionality. No silicon calibration.
"""
from collections import defaultdict
import unittest

from comparison.scheduler import Scheduler, Done
from comparison.topology import resources, router
from .network_schedule import install_independent_tree_schedule
from .test_network import H


def scheduler(capture=False, optimized=True):
    s = Scheduler(H, capture, 'gap_backfill')
    resources(s)
    s.context = {'iteration_id': 1, 'layer_id': 0}
    if optimized:
        install_independent_tree_schedule(s)
    return s


def byte_counts(s):
    return {k: v['bytes'] for k, v in s.stats.items() if v['bytes']}


class IndependentTrees(unittest.TestCase):
    def test_tree_plan_cache_keeps_events_and_live_arbitration_identical(self):
        records = []
        for size in (0,8):
            s = Scheduler(dict(H,tree_plan_cache_entries=size),True,'gap_backfill')
            resources(s)
            s.context = dict(iteration_id=1)
            message = [(0,3,53),(0,4,53),(1,4,105)]
            for ready in (777,318,777,60000,328):
                s.tree(iter(message),[Done(-1,ready)],'tree',broadcast=True,collective=True,distinct_sources=True)
                s.transfer(0,3,123,[Done(-1,ready)],'competing')
            records.append((s.events,dict(s.stats),dict(s.free),s.count))
            if size:
                self.assertEqual(s.tree_plan_cache.cache_info().hits,4)
        self.assertEqual(*records)

    def test_distinct_multicast_blocks_preserve_packet_padding_on_shared_links(self):
        s = scheduler(True)
        done = s.tree([(0,2,52),(0,3,52),(1,3,53)], [Done(-1,321)], 'multicast',
                      broadcast=True,collective=True,distinct_sources=True)
        edges = {tuple(e['modeled_link']):(e['payload_bytes'],e['bytes'])
                 for e in s.events if e['op_name']=='multicast'}
        self.assertEqual(edges,{(0,1):(52,64),(1,2):(105,192),(2,3):(105,192)})
        self.assertLessEqual(max(s.free.values()),done.end)

    def test_disjoint_branch_releases_early_and_retains_join(self):
        # One 52B local branch and one 1MB independent die branch. The second
        # ready transfer may use the first branch before the large one drains.
        results = []
        for optimized in (False, True):
            s = scheduler(True, optimized)
            end = s.tree([(0, 1, 52), (40, 47, 1000000)], [Done(-1, 777)], 'tree')
            follower = s.transfer(0, 1, 52, [Done(-1, 777)], 'follower')
            results.append((s, end, follower))
        old, new = results
        self.assertEqual(byte_counts(old[0]), byte_counts(new[0]))
        self.assertLess(new[2].end, old[2].end)
        self.assertLess(new[2].end, new[1].end)
        self.assertEqual(new[1].end, old[1].end)
        self.assertEqual(new[0].network_schedule_stats['partitioned_calls'], 1)
        join = next(e for e in new[0].events if e['event_id'] == new[1].id)
        lookup = {e['event_id']: e for e in new[0].events}
        self.assertEqual(join['end_tick'], max(lookup[i]['end_tick'] for i in join['dependency_ids']))

    def test_shared_edges_remain_coupled_and_coalesced(self):
        for broadcast in (False, True):
            a, b = scheduler(True, False), scheduler(True)
            # Both paths include0->1. They must remain one component, retaining
            # summed gather/scatter bytes or coalesced broadcast bytes exactly.
            for s in (a, b):
                s.tree([(0, 1, 521), (0, 2, 1053)], [Done(-1, 333)], 'shared',
                       broadcast=broadcast, collective=True)
            self.assertEqual(dict(a.stats), dict(b.stats))
            self.assertEqual(dict(a.free), dict(b.free))
            self.assertEqual(a.count, b.count)
            self.assertEqual(b.network_schedule_stats['partitioned_calls'], 0)

    def test_transitive_sharing_forms_one_component(self):
        s = scheduler()
        # First and third have disjoint paths but the middle bridges them.
        s.tree([(0, 1, 521), (0, 3, 521), (2, 3, 521)], [], 'transitive')
        self.assertEqual(s.network_schedule_stats['max_components'], 1)

    def test_calendar_capture_equivalence_and_no_overlap(self):
        a, b = scheduler(False), scheduler(True)
        for s in (a, b):
            for ready in (10**8, 317, 1025):
                s.tree([(0, 8, 52), (0, 2, 5213), (40, 47, 10531)],
                       [Done(-1, ready)], 'calendar', broadcast=True, collective=True)
            s.tree([(1, 0, 1053), (0, 1, 521)], [Done(-1, 1301)], 'directions')
        self.assertEqual(dict(a.stats), dict(b.stats))
        self.assertEqual(dict(a.free), dict(b.free))
        self.assertEqual(a.count, b.count)
        rows = defaultdict(list)
        for e in b.events:
            self.assertGreaterEqual(e['start_tick'], e['ready_tick'])
            if e['resource']:
                rows[e['resource']].append((e['start_tick'], e['end_tick']))
                bw = b.resources[e['resource']]['raw_Bps']
                self.assertLessEqual(e['bytes'] * 66e9, (e['end_tick']-e['start_tick']) * bw)
        for intervals in rows.values():
            intervals.sort()
            self.assertTrue(all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:])))
        self.assertNotIn('tree_parent_id', b.context)

    def test_credit_limited_shared_port_stays_one_component(self):
        # Same destination/server port keeps unrelated sources in one component.
        a, b = scheduler(False, False), scheduler(False)
        messages = [(39, 8*160+39, 100003), (40+39, 8*160+40+39, 200003)]
        for s in (a, b):
            s.tree(messages, [Done(-1, 777)], 'shared_port', collective=True)
        self.assertEqual(dict(a.stats), dict(b.stats))
        self.assertEqual(dict(a.free), dict(b.free))
        self.assertEqual(b.network_schedule_stats['max_components'], 1)

    def test_empty_local_and_bounded_cached_partition(self):
        s = scheduler(True)
        for messages in ([], [(0, 1, 0)], [(0, 0, 52)], [(0, 0, 52), (40, 40, 100)]):
            self.assertEqual(s.tree(messages, [Done(-1, 123)], 'local').end, 123)
        self.assertFalse(any(e['resource'] for e in s.events))
        for _ in range(2):
            s.tree([(0, 1, 52), (40, 41, 52)], [], 'repeat')
        self.assertGreater(s.network_partition_cache_info().hits, 0)
        self.assertEqual(s.network_partition_cache_info().maxsize, 4096)
        self.assertIs(install_independent_tree_schedule(s), s)


class UnicastFlight(unittest.TestCase):
    def send_pair(self, hw, capture, collective=False):
        s = Scheduler(hw,capture,'gap_backfill')
        resources(s)
        s.context = {'iteration_id':1}
        a,b = router(0,0),router(9,0)
        first = s.transfer(a,b,52,[Done(-1,777)],'first',collective=collective)
        second = s.transfer(a,b,52,[Done(-1,777)],'second',collective=collective)
        return s, first, second

    def test_inflight_tail_frees_link_and_preserves_destination_ready(self):
        config = dict(H,unicast_flight_overlap=True)
        s, first, second = self.send_pair(config,True)
        fast, first_fast, second_fast = self.send_pair(config,False)
        reference, first_regular, second_regular = self.send_pair(H,True)
        self.assertEqual((first,second),(first_fast,second_fast))
        self.assertEqual(dict(s.stats),dict(fast.stats))
        self.assertEqual(byte_counts(s),byte_counts(reference))
        self.assertEqual(first.end,first_regular.end)
        self.assertLess(second.end,second_regular.end)
        first_hops = {e['resource']:e for e in s.events if e['op_name']=='first'}
        second_hops = {e['resource']:e for e in s.events if e['op_name']=='second'}
        self.assertEqual(first_hops.keys(),second_hops.keys())
        for key,e in first_hops.items():
            self.assertEqual(e['end_tick'],second_hops[key]['start_tick'])
            self.assertLess(second_hops[key]['start_tick'],e['tail_arrival_tick'])
        self.assertEqual(first.end,max(e['tail_arrival_tick'] for e in first_hops.values()))
        self.assertEqual(second.end,max(e['tail_arrival_tick'] for e in second_hops.values()))

    def test_calendar_and_exhausted_credits_retain_previous_guards(self):
        for hw, collective in ((H,True),(dict(H,noc_credit_flits=1),False)):
            base, f1, f2 = self.send_pair(hw,True,collective)
            candidate, g1, g2 = self.send_pair(dict(hw,unicast_flight_overlap=True),True,collective)
            self.assertEqual((f1,f2),(g1,g2))
            self.assertEqual(base.events,candidate.events)
            self.assertEqual(dict(base.stats),dict(candidate.stats))


if __name__ == '__main__':
    unittest.main()
