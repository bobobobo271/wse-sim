"""Nonzero independent-query oracle, exact movement coverage, finite buffers.

Seed1017. Numerical tests use8heads,dim32,67distinctKVrows/query to cross a
64-position boundary. This tests row ownership, not checkpoint precision or
SSM timing. Layout test uses fullshape512+128+4 positions and512dimensions.
"""
import unittest
import numpy as np

from wse_sim.model.attention_dataflow import (row_partitions, projection_exchange, output_exchange,
                                 attention_bank_layout, full_scan_index_layout, swa_verification_layout)
from wse_sim.model.index_score import shard_panels
from wse_sim.model.dataflow import PanelWorkload
from wse_sim.model.mapping import GROUPS
from .test_dataflow import H, M


class AttentionDataflow(unittest.TestCase):
    def test_row_multicast_keeps_the_tail_and_fits_the_existing_projection_bank(self):
        w = PanelWorkload(dict(H),M,512,True,pipeline_policy='expert_streaming')
        s = w.s
        s.context = dict(iteration_id=1,layer_id=0)
        available = s.event('fixture.av','fixture/matrix',ticks=1000)
        done = w.attention_row_multicast(0,GROUPS[0],19,1,available)
        reads = [e for e in s.events if e['op_name']=='attention.row_multicast_source_read']
        writes = [e for e in s.events if e['op_name']=='attention.row_multicast_projection_write']
        edges = [e for e in s.events if e['op_name']=='attention.row_multicast']
        self.assertEqual([e['bytes'] for e in reads],[2*8192]*3+[8192]*13)
        self.assertEqual([e['bytes'] for e in writes],[19*8192]*16)
        self.assertTrue(all(e['ready_tick']>=available.end for e in reads))
        self.assertTrue(all(e['ready_tick']>=max(r['end_tick'] for r in reads) for e in edges))
        self.assertTrue(all(e['ready_tick']>=max(r['end_tick'] for r in edges) for e in writes))
        fields = w.attention_layout['fields']
        bank = w.attention_layout['bank_stride_bytes']
        self.assertEqual({e['staging_offset_bytes'] for e in writes},
                         {bank+fields['projection_input_bf16']['offset']})
        self.assertLessEqual(max(s.free.values()),done.end)

    def test_index_tiles_keep_only_completely_shared_keys(self):
        layout = full_scan_index_layout(attention_bank_layout(),4000000,65536,63488,tiled_score=True)
        self.assertEqual(shard_panels(65536,63488),(True,)*7+(False,))
        self.assertEqual(layout['bank_fields']['score_tile']['valid_bytes'],2*8*32*64*4)
        self.assertLessEqual(layout['bank_need'],layout['bank_capacity'])
        self.assertLessEqual(layout['workspace_used'],layout['workspace_capacity'])

    def test_swa_reuse_preserves_position_mask_across_a_ring_wrap(self):
        values = np.random.default_rng(1017).integers(-127,128,(16,260,8),dtype=np.int16)
        request_base = 255
        ring = np.empty((16,128,8),dtype=np.int16)
        history = request_base-128
        for absolute in range(history,request_base):
            ring[:,absolute%128] = values[:,absolute]
        for wave_first,rows in [(0,32),(32,20)]:
            for part in row_partitions(rows):
                retained = {}
                for owner,old_first,count in swa_verification_layout(part,wave_first):
                    absolute_range = list(range(history+old_first,history+old_first+count))
                    old = ring[owner,np.array(absolute_range)%128]
                    current = values[owner,request_base:request_base+4]
                    start = history+old_first
                    retained[owner] = (start,np.concatenate([old,current]))
                for entry in range(part['first'],part['first']+part['rows']):
                    owner,pos = divmod(wave_first+entry,4)
                    start,window = retained[owner]
                    first = history+pos-start
                    np.testing.assert_array_equal(window[first:first+128],values[owner,history+pos:request_base+pos])
                    self.assertEqual(request_base+pos,start+first+128)

    def test_partition_and_m8_queries(self):
        for rows in [1, 2, 15, 16, 17, 31, 32]:
            parts = row_partitions(rows)
            owned = [q for p in parts for q in range(p['first'], p['first'] + p['rows'])]
            self.assertEqual(owned, list(range(rows)))
            self.assertLessEqual(max(p['rows'] for p in parts), 2)
            # One M8 per distinct query, never one M16 mixing query K/V.
            self.assertEqual(sum(p['rows'] * 8 for p in parts), rows * 8)

    def test_projection_transpose_exact_once(self):
        for rows in [1, 17, 32]:
            width = 4096
            source = np.arange(rows * width, dtype=np.int64).reshape(rows, width)
            parts = {p['lane']: p for p in row_partitions(rows)}
            dest = {lane: np.full((p['rows'], width), -1, dtype=np.int64) for lane, p in parts.items()}
            coverage = np.zeros_like(source)
            messages = projection_exchange(rows)
            self.assertEqual(sum(n for _, _, n in messages), rows * width * 2)
            for src, dst, nbytes in messages:
                p = parts[dst]
                rr = slice(p['first'], p['first'] + p['rows'])
                cc = slice(src * 256, (src + 1) * 256)
                self.assertEqual(nbytes, p['rows'] * 256 * 2)
                dest[dst][:, cc] = source[rr, cc]
                coverage[rr, cc] += 1
            np.testing.assert_array_equal(coverage, 1)
            np.testing.assert_array_equal(np.concatenate(list(dest.values())), source)
            # wo_a column partitions each require the complete row-owned input.
            returned = output_exchange(rows)
            self.assertEqual(sum(n for _, _, n in returned), rows * width * 2 * 16)
            for dst in range(16):
                self.assertEqual(sum(n for _, d, n in returned if d == dst), rows * width * 2)

    def test_distinct_kv_attention_matches_batched_oracle(self):
        rng = np.random.default_rng(1017)
        for rows in [1, 17, 32]:
            q = rng.normal(size=(rows, 8, 32))
            kv = rng.normal(size=(rows, 67, 32))
            sinks = rng.normal(size=(rows, 8))
            valid = 65 + np.arange(rows) % 3
            # Independent vectorized reference; every query has different KV.
            scores = np.einsum('qhd,qsd->qhs', q, kv) / np.sqrt(32)
            scores = np.where(np.arange(67)[None, None, :] < valid[:, None, None], scores, -np.inf)
            maximum = np.maximum(scores.max(axis=-1), sinks)
            exp = np.exp(scores - maximum[..., None])
            prob = exp / (exp.sum(axis=-1) + np.exp(sinks - maximum))[..., None]
            reference = np.einsum('qhs,qsd->qhd', prob, kv)
            output = np.empty_like(reference)
            for p in row_partitions(rows):
                for idx in range(p['first'], p['first'] + p['rows']):
                    values = kv[idx, :valid[idx]]
                    local = q[idx] @ values.T / np.sqrt(32)
                    mx = np.maximum(local.max(axis=1), sinks[idx])
                    numerator = np.exp(local - mx[:, None])
                    weights = numerator / (numerator.sum(axis=1) + np.exp(sinks[idx] - mx))[:, None]
                    output[idx] = weights @ values
            np.testing.assert_allclose(output, reference, rtol=2e-13, atol=2e-13)
            if rows > 1:
                # Catch the invalid shortcut: use query0's KV for query1.
                wrong_scores = q[1] @ kv[0].T / np.sqrt(32)
                wrong_prob = np.exp(wrong_scores - wrong_scores.max(axis=1, keepdims=True))
                wrong = (wrong_prob / wrong_prob.sum(axis=1, keepdims=True)) @ kv[0]
                self.assertGreater(np.max(np.abs(wrong - reference[1])), .1)

    def test_fullshape_bank_is_finite_and_disjoint(self):
        layout = attention_bank_layout()
        self.assertLessEqual(layout['bank_required_bytes'], 3997696)
        self.assertLessEqual(2 * layout['bank_stride_bytes'], 8000000)
        fields = list(layout['fields'].values())
        for f in fields:
            self.assertEqual(f['offset'] % 4096, 0)
            self.assertLessEqual(f['bytes'], f['allocated_bytes'])
        for a, b in zip(fields, fields[1:]):
            self.assertLessEqual(a['offset'] + a['allocated_bytes'], b['offset'])
        self.assertEqual(layout['max_queries_per_lane'], 2)
        with self.assertRaises(ValueError):
            attention_bank_layout(100000)


if __name__ == '__main__':
    unittest.main()
