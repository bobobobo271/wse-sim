"""Direct HBM contract tests: fixed hardware, same bytes/releases, no NoC.

These verify event service/visibility semantics and resource limits, not actual
memory values or a silicon memory controller. No efficiency factor is changed.
"""
import copy
import json
from pathlib import Path
import unittest

from comparison.scheduler import Scheduler, Done
from comparison.topology import resources
from .direct_hbm import install_direct_hbm, TICKS_PER_SECOND

ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text())


class DirectMemory(unittest.TestCase):
    def scheduler(self, capture=True, policy='gap_backfill', hardware=None):
        s = Scheduler(copy.deepcopy(hardware or H), capture, policy)
        resources(s)
        s.context = dict(iteration_id=1, layer_id=0)
        helper = install_direct_hbm(s)
        self.assertIs(install_direct_hbm(s), helper)
        return s

    def test_all_136_srams_direct_no_router_or_wire_traffic(self):
        s = self.scheduler()
        done = s.direct_read(0, [(c, 128) for c in range(136)], [Done(-1,777)], 'all_cores')
        services = [e for e in s.events if e['resource']]
        self.assertEqual(len(services), 137)
        self.assertFalse(any('/NoC/' in e['resource'] or '/Interdie/' in e['resource'] for e in services))
        self.assertTrue(all(e['noc_wire_bytes'] == 0 for e in services))
        self.assertEqual({e['endpoint_core'] for e in services if e['endpoint_core'] is not None}, set(range(136)))
        self.assertEqual(s.stats['System/Cards/Card 0/HBM/Aggregate port']['bytes'], 136*128)
        self.assertEqual(sum(v['bytes'] for k,v in s.stats.items() if k.endswith('/SRAM')),136*128)
        self.assertEqual(s.flow,0)
        self.assertEqual(max(s.free.values()),done.end)

    def test_card_hbm_is_shared_and_other_cards_overlap(self):
        s = self.scheduler()
        a = s.direct_read(0, [(c,1000000) for c in range(16)], [Done(-1,0)], 'a')
        b = s.direct_read(0, [(c,1000000) for c in range(16,32)], [Done(-1,0)], 'b')
        other = s.direct_read(1, [(c,1000000) for c in range(16)], [Done(-1,0)], 'other')
        hbm = [e for e in s.events if e['resource']=='System/Cards/Card 0/HBM/Aggregate port']
        self.assertEqual(len(hbm),2)
        self.assertEqual(hbm[1]['start_tick'],a.end)
        self.assertGreater(b.end,a.end)
        self.assertEqual(other.end,a.end)
        self.assertEqual(s.direct_hbm.stats['read_bytes'],48_000_000)

    def test_endpoint_sram_and_ordinary_hbm_share_real_ports(self):
        s = self.scheduler()
        prior = s.memory(0, 20_000_000, [], 'existing_sram', hbm=False, core=7)
        read = s.direct_read(0, [(7,1000000)], [Done(-1,0)], 'direct')
        services = [e for e in s.events if e['op_name']=='direct.hbm']
        self.assertGreaterEqual(services[0]['start_tick'],prior.end)
        self.assertGreater(read.end,prior.end)
        ordinary = s.memory(0, 1000000, [], 'ordinary_hbm')
        record = next(e for e in s.events if e['op_name']=='ordinary_hbm')
        # Backfill may use the gap while direct HBM is waiting on SRAM.
        self.assertTrue(ordinary.end <= services[0]['start_tick'] or record['start_tick'] >= read.end)
        other = self.scheduler()
        prior_hbm = other.memory(0,20_000_000,[],'old_hbm')
        other.direct_read(0,[(7,1000000)],[],'next_direct')
        direct = next(e for e in other.events if e['op_name']=='next_direct.hbm')
        self.assertGreaterEqual(direct['start_tick'],prior_hbm.end)

    def test_core_budget_and_latency_guard_are_charged_once(self):
        s = self.scheduler()
        size = 1000000
        done = s.direct_read(0, [(4,size)], [], 'single')
        expected = H['hbm_first_ticks']+H['sram_first_ticks']+(size*TICKS_PER_SECOND+H['sram_Bps_per_core']-1)//H['sram_Bps_per_core']
        self.assertEqual(done.end,expected)
        for key,row in s.stats.items():
            rate = H['hbm_Bps_per_card'] if '/HBM/' in key else H['sram_Bps_per_core']
            self.assertLessEqual(row['bytes']*TICKS_PER_SECOND,rate*row['busy_ticks'])
        doubled = copy.deepcopy(H);doubled['hbm_first_ticks'] += 6600
        slow = self.scheduler(hardware=doubled)
        later = slow.direct_read(0, [(4,size)], [], 'single')
        self.assertEqual(later.end-done.end,6600)

    def test_write_visible_before_dependent_read_or_consumer(self):
        s = self.scheduler()
        producer = s.event('producer', 'System/Cards/Card 0/Die 0/Core 1/Vec', ticks=1000)
        written = s.direct_write(0, [(1,257),(2,513)], [producer], 'commit')
        read = s.direct_read(0, [(100,770)], [written], 'load')
        consumer = s.event('consumer','System/Cards/Card 0/Die 2/Core 100/Vec',[read],ticks=20)
        records = {e['event_id']:e for e in s.events}
        for e in s.events:
            for dep in e['dependency_ids']:
                self.assertLessEqual(records[dep]['end_tick'],e['start_tick'])
        commit = next(e for e in s.events if e['op_name']=='commit.visible')
        self.assertEqual(commit['end_tick'],written.end)
        self.assertEqual(len(commit['dependency_ids']),3)
        load = next(e for e in s.events if e['op_name']=='load.hbm')
        self.assertGreaterEqual(load['start_tick'],written.end)
        self.assertEqual(s.direct_hbm.stats['write_bytes'],770)
        self.assertGreater(consumer.end,read.end)

    def test_coalescing_empty_and_rejected_ranges(self):
        s = self.scheduler()
        done = s.direct_read(0, [(3,11),(3,17),(4,0)], [], 'merged')
        self.assertEqual(s.direct_hbm.stats['endpoint_services'],1)
        self.assertEqual(s.direct_hbm.stats['read_bytes'],28)
        self.assertEqual(len([e for e in s.events if e['resource']]),2)
        prior = dict(s.stats)
        empty = s.direct_write(0, [], [done], 'empty')
        self.assertEqual(empty.end,done.end)
        self.assertEqual(dict(s.stats),prior)
        for card,endpoints in [(64,[(0,1)]),(0,[(136,1)]),(0,[(-1,1)]),(0,[(0,-1)]),(0,[(0,1.5)])]:
            with self.assertRaises(ValueError):s.direct_read(card,endpoints,[],'bad')

    def test_capture_fast_and_append_equivalence(self):
        for policy in ['append','gap_backfill']:
            a,b = self.scheduler(False,policy),self.scheduler(True,policy)
            results=[]
            for s in (a,b):
                first=s.direct_read(0,[(0,65537),(34,131073)],[Done(-1,777)],'one')
                second=s.direct_write(0,[(34,32769),(135,17)],[first],'two')
                third=s.direct_read(1,[(135,1000000)],[],'three')
                results.append((first,second,third))
            self.assertEqual(results[0],results[1])
            self.assertEqual(dict(a.stats),dict(b.stats))
            self.assertEqual(dict(a.free),dict(b.free))
            self.assertEqual(a.count,b.count)
            self.assertEqual(a.direct_hbm.stats,b.direct_hbm.stats)
            intervals={}
            for e in b.events:
                if e['resource']:intervals.setdefault(e['resource'],[]).append(e)
            for group in intervals.values():
                group.sort(key=lambda e:e['start_tick'])
                self.assertTrue(all(x['end_tick']<=y['start_tick'] for x,y in zip(group,group[1:])))

    def test_hbm_blocked_at_sram_has_no_hidden_queue_or_noc_activity(self):
        s = self.scheduler()
        key='System/Cards/Card 0/Die 3/Core 135/SRAM'
        s.event('block_sram',key,not_before=1_000_000,ticks=100_000)
        # This request cannot fit before that reservation and must move its
        # HBM and SRAM leases together; no response arrives into an unbounded queue.
        done=s.direct_read(0,[(135,20_000_000)],[],'blocked')
        services=[e for e in s.events if e['op_name'].startswith('blocked.') and e['resource']]
        self.assertEqual(len({(e['start_tick'],e['end_tick']) for e in services}),1)
        self.assertGreaterEqual(services[0]['start_tick'],1_100_000)
        self.assertTrue(all(e['buffering']=='paced_buffer_free' for e in services))
        self.assertEqual(max(s.free.values()),done.end)

    def test_first_access_overlap_uses_finite_descriptors_and_one_data_port(self):
        hardware = dict(H,hbm_pipeline_first_access=True)
        rate = hardware['sram_Bps_per_core']
        data_lease = hardware['sram_first_ticks']+(10240*TICKS_PER_SECOND+rate-1)//rate
        single_latency = hardware['hbm_first_ticks']+data_lease
        for policy in ('gap_backfill','append'):
            traced = self.scheduler(True,policy,hardware)
            untraced = self.scheduler(False,policy,hardware)
            for s in (traced,untraced):
                base=s.direct_read(0,[(1,10240)],[],'a')
                independent=s.direct_read(0,[(2,10240)],[],'b')
                same_endpoint=s.direct_read(0,[(1,10240)],[],'c')
                stored=s.direct_write(0,[(3,10240)],[same_endpoint],'store')
                consumed=s.direct_read(0,[(4,10240)],[stored],'load')
                self.assertEqual(base.end,single_latency)
                self.assertEqual(independent.end-base.end,data_lease)
                self.assertGreaterEqual(same_endpoint.end-base.end,single_latency)
                self.assertGreaterEqual(consumed.end-stored.end,single_latency)
            self.assertEqual(dict(traced.stats),dict(untraced.stats))
            self.assertEqual(traced.direct_hbm.stats,untraced.direct_hbm.stats)
            events={row['op_name']:row for row in traced.events}
            self.assertLess(events['b.command']['start_tick'],events['a.command']['end_tick'])
            self.assertGreaterEqual(events['c.command']['start_tick'],events['a.command']['end_tick'])
            self.assertGreaterEqual(events['load.command']['start_tick'],events['store.visible']['end_tick'])
            port=traced.stats['System/Cards/Card 0/HBM/Aggregate port']
            self.assertEqual(port['bytes'],5*10240)
            self.assertEqual(port['busy_ticks'],5*data_lease)
            self.assertLessEqual(port['bytes']*TICKS_PER_SECOND,port['busy_ticks']*H['hbm_Bps_per_card'])
            self.assertEqual(max(traced.free.values()),consumed.end)

    def test_distinct_srams_share_a_fixed_card_budget(self):
        hardware = dict(H,hbm_pipeline_first_access=True,hbm_concurrent_shares=True)
        rate = hardware['sram_Bps_per_core']
        width = hardware['hbm_Bps_per_card']//rate
        ready = Done(-1,555)
        for policy in ('gap_backfill','append'):
            traced = self.scheduler(True,policy,hardware)
            untraced = self.scheduler(False,policy,hardware)
            results = []
            for s in (traced,untraced):
                first = [s.direct_read(0,[(core,1_000_000)],[ready],f'read{core}') for core in range(width)]
                self.assertEqual(len({event.end for event in first}),1)
                delayed = s.direct_write(0,[(width,1_000_000)],[ready],'delayed_write')
                independent = s.direct_write(1,[(width,1_000_000)],[ready],'other_card')
                verify = s.direct_read(0,[(0,11)],[delayed],'consume')
                self.assertEqual(independent.end,first[0].end)
                self.assertGreater(delayed.end,first[0].end)
                self.assertGreater(verify.end,delayed.end)
                results.append((first,delayed,independent,verify))
            self.assertEqual(results[0],results[1])
            self.assertEqual(dict(traced.stats),dict(untraced.stats))
            by_lane = {}
            for event in traced.events:
                if event['op_name'].endswith('.hbm'):
                    by_lane.setdefault(event['resource'],[]).append(event)
                    self.assertLessEqual(event['bytes']*TICKS_PER_SECOND,rate*event['active_ticks'])
            self.assertEqual(len([lane for lane in by_lane if '/Card 0/' in lane]),width)
            for spans in by_lane.values():
                spans.sort(key=lambda event:event['start_tick'])
                self.assertTrue(all(a['end_tick']<=b['start_tick'] for a,b in zip(spans,spans[1:])))
            self.assertEqual(sum(e['bytes'] for spans in by_lane.values() for e in spans),(width+2)*1_000_000+11)
            with self.assertRaisesRegex(ValueError,'explicit'):
                traced.memory(0,64,[],'implicit')

    def test_shared_multicore_request_fits_a_joint_gap(self):
        hardware = dict(H,hbm_pipeline_first_access=True,hbm_concurrent_shares=True,
                        hbm_Bps_per_card=2*H['sram_Bps_per_core'],hbm_first_ticks=10,sram_first_ticks=0)
        s = self.scheduler(hardware=hardware)
        upcoming = s.direct_read(0,[(2,512)],[Done(-1,200)],'upcoming')
        a = s.direct_read(0,[(0,512),(1,511)],[Done(-1,100)],'both_shares')
        b = s.direct_read(0,[(0,512),(1,511)],[Done(-1,172)],'queued_shares')
        self.assertLess(a.end,upcoming.end)
        self.assertGreater(b.end,upcoming.end)
        hbm = [e for e in s.events if e['op_name']=='queued_shares.hbm']
        self.assertEqual(len(hbm),2)
        self.assertEqual({e['start_tick'] for e in hbm},{upcoming.end})
        self.assertEqual(sum(e['bytes'] for e in hbm),1023)
        self.assertEqual({e['end_tick'] for e in hbm},{b.end})


if __name__=='__main__':
    unittest.main()
