"""M32 FP4 pipeline: fixed costs, finite buffers, nonzero K128 partial oracle."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np

from wse_sim.model.gemm_pipeline import GemmPipelineMixin, optimized_bank_layout
from wse_sim.model.workload import Workload
from wse_sim.model.mapping import GROUPS, columns

ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT / 'tests/fixtures/hardware.json').read_text())
M = json.loads((ROOT / 'wse_sim/data/model.json').read_text())


class Pipelined(GemmPipelineMixin, Workload):
    pass


def workload(kind=Pipelined, capture=False):
    w = kind(H, M, 512, capture, 'gap_backfill', 'expert_streaming')
    w.s.context = {'iteration_id': 1, 'layer_id': 0,
                   'expert_buffer_bank': 0, 'expert_group': 0}
    return w


def launch(w, name='probe', m=32, n=2304):
    return w.gemm(0, name, '0.slot0.gate', m, [], k=5120, n=n,
                  cores=GROUPS[0], storage='fp4')


class Pipeline(unittest.TestCase):
    def test_capacity_and_numerical_partial_assembly(self):
        layout = optimized_bank_layout(H['core_staging_bytes'])
        self.assertLessEqual(layout['bank_required_bytes'], layout['bank_stride_bytes'])
        self.assertEqual(layout['reserved_bytes'], 8_000_000)
        self.assertEqual(layout['bank_required_bytes'], 3_698_688)
        rng = np.random.default_rng(1017)
        # Nonzero E2M1 nibble data plus scale blocks. M/N tails and K128
        # partial accumulation are checked independently from timing code.
        m, k, n = 19, 384, 211
        a = rng.normal(size=(m, k)).astype(np.float32)
        codes = rng.integers(0, 16, (k, n), dtype=np.uint8)
        flat = codes.reshape(-1)
        backing = flat[::2] | (flat[1::2] << 4)
        unpacked = np.empty(flat.size, np.uint8)
        unpacked[::2] = backing & 15; unpacked[1::2] = backing >> 4
        values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6,
                           0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
        scales = rng.uniform(.03, .2, (k // 32, n)).astype(np.float32)
        weights = values[unpacked.reshape(k, n)] * np.repeat(scales, 32, axis=0)
        actual = np.zeros((m, n), np.float32)
        for lane in columns(n, 4):
            for start, valid, pad in lane:
                operand = np.zeros((k, pad), np.float32)
                operand[:, :valid] = weights[:, start:start+valid]
                partials = [a[:, pos:pos+128] @ operand[pos:pos+128]
                            for pos in range(0, k, 128)]
                value = partials[0].copy()
                for part in partials[1:]:
                    value += part
                actual[:, start:start+valid] = value[:, :valid]
        np.testing.assert_allclose(actual, a @ weights, rtol=2e-5, atol=3e-5)

    def test_same_math_explicit_extra_traffic_and_speed(self):
        base, new = workload(Workload), workload()
        a, b = launch(base), launch(new)
        self.assertEqual({k: v['FLOPs'] for k, v in base.ledger.items()},
                         {k: v['FLOPs'] for k, v in new.ledger.items()})
        def byte_sum(w, suffix):
            return sum(s['bytes'] for k, s in w.s.stats.items() if k.endswith(suffix))
        self.assertEqual(byte_sum(new, '/SRAM') - byte_sum(base, '/SRAM'),
                         new.gemm_pipeline_stats['additional_sram_read_bytes'])
        self.assertEqual(byte_sum(new, '/MEM') - byte_sum(base, '/MEM'),
                         new.gemm_pipeline_stats['additional_partial_write_bytes'] +
                         new.gemm_pipeline_stats['bf16_materialization_write_bytes'])
        # Conservative partial materialization is charged; no efficiency or
        # frequency adjustment is made to manufacture this improvement.
        self.assertLess(b.end, a.end)

    def test_capture_matches_fast_and_no_overlapping_resources(self):
        fast, captured = workload(), workload(capture=True)
        launch(fast); launch(captured)
        self.assertEqual(fast.s.count, captured.s.count)
        self.assertEqual(dict(fast.s.stats), dict(captured.s.stats))
        self.assertEqual(dict(fast.s.free), dict(captured.s.free))
        per_resource = {}
        for event in captured.s.events:
            if event['resource']:
                per_resource.setdefault(event['resource'], []).append(event)
        for events in per_resource.values():
            events.sort(key=lambda e: e['start_tick'])
            self.assertTrue(all(a['end_tick'] <= b['start_tick'] for a, b in zip(events, events[1:])))
        decoded_writes = [e for e in captured.s.events
                          if e['op_name'] == 'probe.fp4_unpack_scale.writeback']
        self.assertEqual(sum(e['bytes'] for e in decoded_writes), 5120 * 2304 * 2)
        for e in captured.s.events:
            if e['op_name'] == 'probe.read':
                pad = e['padded_columns']
                self.assertEqual(e['bytes'], 5120 * pad * 2 + 32 * 5120 * 2)
            elif e['op_name'] == 'probe.writeback':
                self.assertEqual(e['bytes'], (5120 // 128) * 32 * e['padded_columns'] * 4)

    def test_shared_scratch_across_gate_up_and_tail(self):
        w = workload(capture=True)
        launch(w, 'gate', m=19); launch(w, 'up', m=19)
        events = [e for e in w.s.events if e.get('physical_core') == 0]
        # A decoded weight slot cannot be overwritten before its prior Cube
        # writeback consumes it. Gate/up share a pool in this outer bank.
        prior = {}
        for event in events:
            op = event['op_name']; slot = event['weight_buffer']
            if op in ('gate.fp4_unpack_scale.read', 'up.fp4_unpack_scale.read'):
                self.assertGreaterEqual(event['start_tick'], prior.get(slot, 0))
            elif op in ('gate.writeback', 'up.writeback'):
                prior[slot] = event['end_tick']
        self.assertLessEqual(max(x['total'] for x in w.memory['per_core']), H['sram_bytes_per_core'])

    def test_non_fp4_and_unleased_gemm_use_baseline(self):
        base, new = workload(Workload), workload()
        for w in (base, new):
            w.s.context.pop('expert_buffer_bank')
            launch(w, m=33)
        self.assertEqual(dict(base.s.stats), dict(new.s.stats))
        self.assertEqual(dict(base.ledger), dict(new.ledger))


if __name__ == '__main__':
    unittest.main()
