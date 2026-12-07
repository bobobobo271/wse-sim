"""Numeric invariants and event-level causality for the attention reductions."""

import json
import unittest

import numpy as np

from .mapping import GROUPS, MAIN
from .peer_return import PeerReturnWorkload
from .test_hbm_workload import H, M


def bf16_round(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


class AttentionReductionsTest(unittest.TestCase):
    def test_hierarchical_topk_keeps_ties_and_unsigned_indices(self):
        rng = np.random.default_rng(1017)
        for positions in (65536, 131072):
            indices = np.arange(positions, dtype=np.uint32)
            for scores in (
                np.zeros(positions, dtype=np.float32),
                rng.integers(-8, 9, size=positions).astype(np.float32),
                rng.standard_normal(positions, dtype=np.float32),
            ):
                def topk(ids):
                    return ids[np.lexsort((ids, -scores[ids]))[:512]]

                per_core = np.array([topk(part) for part in np.split(indices, 128)])
                per_die = [topk(part.ravel()) for part in np.split(per_core, 4)]
                np.testing.assert_array_equal(topk(np.concatenate(per_die)), topk(indices))
                if positions == 65536:
                    # Each source shard has exactly k scores. Preserve natural
                    # score order, recovering positions at the Die reducer.
                    offsets = np.arange(512, dtype=np.uint32)
                    implicit = [topk((s[:,None]*512+offsets).ravel())
                                for s in np.split(np.arange(128,dtype=np.uint32),4)]
                    np.testing.assert_array_equal(implicit,per_die)

    def test_complete_index_shard_transports_scores_and_keeps_oversized_shard_topk(self):
        h = dict(H,combine_tile_rows=32,index_prefix_merge=True,index_full_scan_two_banks=True,
                 index_hierarchical_topk=True,index_implicit_positions=True)
        for layer,record_bytes in ((2,4),(20,8)):
            w = PeerReturnWorkload(h,M,512,True)
            s = w.s
            s.context = dict(layer_id=layer,iteration_id=1)
            finish = w.attention(0,s.join('initial',[]),layer,32,False)
            score = [e for e in s.events if e['op_name']=='index.score.writeback']
            local = [e for e in s.events if e['op_name']=='index.local_topk.writeback']
            stores = [e for e in s.events if e['op_name']=='index.merge_workspace_write.hbm']
            reducers = [e for e in s.events if e['op_name']=='index.die_merge_topk']
            self.assertTrue(score and reducers)
            self.assertEqual(bool(local),layer==20)
            self.assertEqual(sum(e['bytes'] for e in stores),32*128*512*record_bytes)
            self.assertTrue(all(e['input_record_bytes']==record_bytes for e in reducers))
            self.assertGreaterEqual(stores[0]['ready_tick'],max(e['end_tick'] for e in local or score))
            self.assertLessEqual(max(s.free.values()),finish.end)

    def test_output_k_shards_keep_all_products_and_one_final_bf16_round(self):
        rng = np.random.default_rng(1017)
        activations = bf16_round(rng.normal(size=(4, 8192)).astype(np.float32))
        # Finite, nonzero E4M3 values. Vary signs, mantissas and exponents.
        mantissa = 1 + rng.integers(0, 8, size=(8192, 96)).astype(np.float32) / 8
        weights = np.ldexp(mantissa, rng.integers(-5, 5, size=mantissa.shape, dtype=np.int32))
        weights *= rng.choice(np.array([-1, 1], dtype=np.float32), size=weights.shape)
        golden = activations.astype(np.float64) @ weights.astype(np.float64)
        sum_abs = np.abs(activations.astype(np.float64)) @ np.abs(weights.astype(np.float64))
        parts = [a @ b for a, b in zip(np.split(activations, 8, axis=1), np.split(weights, 8, axis=0))]
        reduced = np.sum(parts, axis=0, dtype=np.float32)
        # FP32 roundoff bound for a length-1024 subtotal and the final 8-term sum.
        u = 2.0**-24
        gamma = (1024+8) * u / (1-(1024+8)*u)
        np.testing.assert_array_less(np.abs(reduced.astype(np.float64)-golden), gamma*sum_abs)
        result = bf16_round(reduced)
        half_bf16_ulp = np.ldexp(np.ones_like(golden), np.frexp(np.abs(reduced))[1]-9)
        np.testing.assert_array_less(np.abs(result.astype(np.float64)-golden),
                                     gamma*sum_abs + half_bf16_ulp + np.finfo(np.float32).tiny)

    def test_projection_reduces_at_each_residual_column_owner(self):
        h = dict(H, combine_tile_rows=32, attention_wo_b_split_k=True,
                 attention_owner_projection=True)
        work = PeerReturnWorkload(h, M, 512, True)
        work.s.context = {'iteration_id': 1, 'layer_id': 0}
        final = work.attention(0, work.s.join('initial', []), 0, 32, False)
        events = work.s.events

        def stage(name):
            return [e for e in events if e['op_name'] == name]

        writes = stage('attention.wo_b_partial_reduce.writeback')
        read = stage('attention.wo_b_partial_read.hbm')[0]
        self.assertEqual(read['endpoint_count'], 128)
        self.assertEqual(read['bytes'], 32*5120*8*4)
        self.assertEqual(len(writes), 128)
        self.assertTrue(all(e['bytes'] == 32*40*2 and e['owner_column_count'] == 40
                            for e in writes))
        self.assertEqual({int(e['resource'].split('/Core ')[1].split('/')[0]) for e in writes},
                         set(MAIN))
        self.assertFalse(any(e['op_name'].startswith('attention.hidden_allgather') for e in events))
        posts = stage('mHC.attn_post.read')
        self.assertTrue(posts)
        self.assertGreaterEqual(min(e['ready_tick'] for e in posts),max(e['end_tick'] for e in writes))
        self.assertLessEqual(max(work.s.free.values()),final.end)

    def test_two_reductions_model_real_producers_and_hbm_bytes(self):
        h = dict(H, combine_tile_rows=32, index_prefix_merge=True, index_full_scan_two_banks=True,
                 index_hierarchical_topk=True, attention_wo_b_split_k=True)
        w = PeerReturnWorkload(h, M, 512, True)
        s = w.s
        s.context = {'layer_id': 2, 'iteration_id': 1}
        done = w.attention(0, s.join('initial', []), 2, 32, False)
        def events(name):
            return [e for e in s.events if e['op_name'] == name]
        local = events('index.local_topk.writeback')
        self.assertEqual(sum(e['bytes'] for e in local), 32*128*512*8)
        self.assertEqual(len(events('index.die_merge_topk')), 128)
        final = events('index.final_merge_topk.writeback')
        self.assertEqual(sum(e['bytes'] for e in final), 32*512*8)
        self.assertFalse(events('index.candidate_merge_topk'))
        self.assertTrue(events('index.die_topk_gather'))
        self.assertEqual(len(events('attention.wo_b')), 128)
        self.assertFalse(events('attention.output_groups_allgather.gather'))
        projection = [w.weights[f'2.wo_b.{g}'] for g in range(8)]
        for g, group in enumerate(projection):
            self.assertEqual(tuple(s['core'] for s in group['shards']), GROUPS[g])
            self.assertEqual({s['k_range'] for s in group['shards']}, {(g*1024, 1024)})
            cols = [col for shard in group['shards'] for col, _, _ in shard['columns']]
            self.assertEqual(sorted(cols), list(range(0, 5120, 64)))
        for suffix in ('write.hbm', 'read.hbm'):
            wave = events('attention.wo_b_partial_' + suffix)
            self.assertEqual(len(wave), 1)
            self.assertEqual(wave[0]['bytes'], 32*5120*8*4)
            self.assertEqual(wave[0]['buffer_offset_bytes'], 0)
        self.assertEqual(sum(e['bytes'] for e in events('attention.wo_b_partial_reduce.writeback')),
                         32*5120*2)
        self.assertLessEqual(w.memory['per_card_hbm_bytes'], h['hbm_bytes_per_card'])
        self.assertLessEqual(max(c['total'] for c in w.memory['per_core']), h['sram_bytes_per_core'])
        self.assertLessEqual(max(s.free.values()), done.end)
        by_id = {}
        for e in s.events:
            self.assertLessEqual(e['ready_tick'], e['start_tick'])
            self.assertTrue(all(by_id[d] <= e['ready_tick'] for d in e['dependency_ids']))
            by_id[e['event_id']] = e['end_tick']
