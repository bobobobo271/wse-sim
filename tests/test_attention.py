"""Integrated finite-cache/dataflow contracts on the unchanged hardware config.

Timing probes use q32 at batch512 and q64 at batch1024, i.e. 4 target queries
per owner request. One card's layer0 is isolated at t=0; all logical resources
are present. These are event-model contracts, not a full checkpoint oracle.
"""
import copy
import json
from collections import defaultdict
from pathlib import Path
import unittest

from wse_sim.engine.scheduler import Done
from wse_sim.model.attention import OptimizedWorkload
from wse_sim.model.workload import Workload
from wse_sim.model.weight_cache import WeightCacheMixin, BLOCK

ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT / 'tests/fixtures/hardware.json').read_text())
H['progress'] = False
M = json.loads((ROOT / 'wse_sim/data/model.json').read_text())


def make(capture=False, batch=512, kind=OptimizedWorkload):
    w = kind(copy.deepcopy(H), M, batch, capture, 'gap_backfill', 'expert_streaming')
    w.s.context = {'iteration_id': 1, 'layer_id': 0}
    return w


def attend(w, q=32):
    return w.attention(0, w.s.join('initial', []), 0, q, False)


class CacheContracts(unittest.TestCase):
    def test_layout_uses_only_unallocated_headroom(self):
        before = make(kind=Workload)
        after = make()
        old = {r['core']: r['total'] for r in before.memory['per_core']}
        for allocation in after.allocations:
            if allocation['category'] != 'cache':
                continue
            core = allocation['core']
            self.assertGreaterEqual(allocation['offset'], old[core])
            self.assertEqual(allocation['offset'] % 4096, 0)
            self.assertEqual(allocation['allocated_bytes'] % BLOCK, 0)
            self.assertLessEqual(allocation['offset'] + allocation['allocated_bytes'], 100_000_000)
        self.assertEqual(after.memory['per_card_sram_bytes'], sum(r['total'] for r in after.memory['per_core']))
        self.assertEqual(after.h, before.h)

    def test_same_weight_hits_without_hbm_refill(self):
        w = make(capture=True)
        w.s.context['layer_id'] = 20
        key = '20.q_b.0'
        first = w.gemm(0, 'probe', key, 32, [])
        self.assertGreater(w.weight_cache_stats['refill_bytes'], 0)
        loaded = w.weight_cache_stats['refill_bytes']
        hbm_before = sum(s['bytes'] for k, s in w.s.stats.items() if '/HBM/' in k)
        second = w.gemm(0, 'probe', key, 32, [first])
        self.assertEqual(w.weight_cache_stats['refill_bytes'], loaded)
        self.assertEqual(sum(s['bytes'] for k, s in w.s.stats.items() if '/HBM/' in k), hbm_before)
        self.assertGreater(w.weight_cache_stats['hits'], 0)
        self.assertGreater(second.end, first.end)
        self.assertTrue(all(not x['resident'] for x in w.weights[key]['shards'] if x['bytes']))
        for cache in w.weight_caches.values():
            for entry in cache['entries'].values():
                self.assertGreaterEqual(entry['last_use'].end, entry['ready'].end)

    def test_eviction_returns_last_reader_dependencies(self):
        # Minimal 2-block cache fixture, independent of allocation heuristics.
        w = WeightCacheMixin()
        w.weight_cache_caps = {0: 2 * BLOCK}
        w.weight_caches = {}
        w.weight_cache_stats = dict(hits=0, misses=0, evictions=0, avoided_hbm_bytes=0)
        a, new, _ = w.cache_slot(0, 0, 'A', BLOCK)
        self.assertTrue(new)
        a['last_use'] = Done(10, 1000)
        b, _, _ = w.cache_slot(0, 0, 'B', BLOCK)
        b['last_use'] = Done(11, 2000)
        hit, new, _ = w.cache_slot(0, 0, 'A', BLOCK)
        self.assertIs(hit, a)
        self.assertFalse(new)
        c, new, release = w.cache_slot(0, 0, 'C', BLOCK)
        self.assertTrue(new)
        self.assertEqual(c['blocks'], b['blocks'])
        self.assertEqual([d.end for d in release], [2000])
        self.assertEqual(set(w.weight_caches[0, 0]['entries']), {'A', 'C'})
        c['last_use'] = Done(12, 3000)
        whole, _, release = w.cache_slot(0, 0, 'D', 2 * BLOCK)
        self.assertEqual(whole['blocks'], [0, 1])
        self.assertEqual(sorted(d.end for d in release), [1000, 3000])
        with self.assertRaises(AssertionError):
            w.cache_slot(0, 0, 'oversize', 2 * BLOCK + 1)


class OptimizedAttention(unittest.TestCase):
    def test_capture_equivalence_and_resource_causality(self):
        fast, traced = make(batch=1024), make(capture=True, batch=1024)
        a, b = attend(fast, 64), attend(traced, 64)
        self.assertEqual(a.end, b.end)
        self.assertEqual(fast.s.count, traced.s.count)
        self.assertEqual(dict(fast.s.stats), dict(traced.s.stats))
        self.assertEqual(dict(fast.s.free), dict(traced.s.free))
        self.assertEqual(dict(fast.ledger), dict(traced.ledger))
        self.assertLessEqual(max(traced.s.free.values()), b.end)
        ends = {}
        resources = defaultdict(list)
        for e in traced.s.events:
            self.assertLessEqual(e['ready_tick'], e['start_tick'])
            self.assertLessEqual(e['start_tick'], e['end_tick'])
            for dep in e['dependency_ids']:
                self.assertLess(dep, e['event_id'])
                self.assertLessEqual(ends[dep], e['ready_tick'])
            ends[e['event_id']] = e['end_tick']
            if e['resource']:
                resources[e['resource']].append(e)
        for events in resources.values():
            events.sort(key=lambda e: e['start_tick'])
            self.assertTrue(all(a['end_tick'] <= b['start_tick'] for a, b in zip(events, events[1:])))
        # The independent second M32 wave must use bank1 before wave0 retires.
        first_end = max(e['end_tick'] for e in traced.s.events if e.get('query_tile') == 0)
        second_begin = min(e['start_tick'] for e in traced.s.events if e.get('query_tile') == 1 and e['resource'])
        self.assertLess(second_begin, first_end)
        self.assertEqual({e['attention_buffer_bank'] for e in traced.s.events if e.get('query_tile') == 1}, {1})

    def test_full_wave_math_preserved_except_explicit_current_kv_decode(self):
        old, new = make(kind=Workload), make()
        attend(old)
        attend(new)
        self.assertEqual(set(old.ledger), set(new.ledger))
        for op in old.ledger:
            before, after = old.ledger[op]['FLOPs'], new.ledger[op]['FLOPs']
            if op == 'attention.kv_unpack_scale':
                # Four explicit current KV positions/query now need decode.
                self.assertEqual(after - before, 8 * 32 * 4 * 512 * 4)
            else:
                self.assertEqual(after, before, op)
        self.assertLessEqual(max(x['total'] for x in new.memory['per_core']), 100_000_000)

    def test_tail_queries_execute_independent_m8_heads(self):
        w = make()
        w.attention(0, w.s.join('initial', []), 0, 17, False)
        # No nonexistent query is charged; head M8 is a legal native shape.
        self.assertEqual(w.ledger['attention.qk']['FLOPs'], 8 * 2 * 17 * 8 * 512 * 192)
        self.assertEqual(w.ledger['attention.av']['FLOPs'], 8 * 2 * 17 * 8 * 512 * 256)

    def test_attention_waits_for_prior_expert_bank_release(self):
        w = make(capture=True)
        release = 66_000_000
        w.expert_banks[0, 0] = [Done(-1, release), None]
        attend(w)
        serviced = [e for e in w.s.events if e['resource']]
        self.assertTrue(serviced)
        self.assertGreaterEqual(min(e['start_tick'] for e in serviced), release)


if __name__ == '__main__':
    unittest.main()
