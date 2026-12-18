"""Read, arithmetic and write costs on one otherwise idle core."""
from collections import defaultdict
from importlib.util import find_spec
from math import ceil
import unittest
from unittest.mock import patch

from wse_sim.config import profile
from wse_sim.engine.scheduler import Scheduler
from wse_sim.model.gemm_pipeline import GemmPipelineMixin
from wse_sim.model.panel_costs import panel_plan
from wse_sim.model.panel_gemm import PanelGemmMixin
from wse_sim.model.workload import Workload


class Pipeline(GemmPipelineMixin, Workload):
    pass


def fixture(capture=True, pe=False, pipeline=False):
    cls = Pipeline if pipeline else Workload
    w = cls.__new__(cls)
    w.h = profile(False)
    if not pe:
        w.h.pop('pe_model')
    w.s = Scheduler(w.h, capture, 'gap_backfill')
    w.s.context.update(iteration_id=1, layer_id=0, expert_buffer_bank=0)
    w.weights = {}
    w.ledger = defaultdict(lambda: dict(FLOPs=0, logical_bytes=0, calls=0))
    return w


def run_matrix(w, m=32, k=256, n=64, storage='bf16'):
    return w.gemm(0, 'probe', 'probe', m, [], k=k, n=n, cores=(0,), storage=storage)


def event(w, name):
    return next(e for e in w.s.events if e['op_name'] == name)


def analytic_ticks(ops):
    # 4 PEs x 32 FP32 lanes, 60% efficiency, 40 ticks/cycle, 8-cycle setup.
    return 320 + ceil(ops * 40 / (4 * 32 * .6))


@patch.dict('os.environ', WSE_NATIVE_SCHEDULER='0')
class Accounting(unittest.TestCase):
    def test_gemm_has_two_inputs_and_separate_partial_reduction(self):
        w = fixture()
        run_matrix(w)
        self.assertEqual(event(w, 'probe.read')['bytes'], 48 * 1024)
        self.assertEqual(w.ledger['probe']['logical_bytes'], 48 * 1024)
        write = event(w, 'probe.writeback')
        self.assertEqual(write['bytes'], 8 * 1024)
        read = event(w, 'probe.k_reduce.read')
        self.assertEqual(read['bytes'], 16 * 1024)
        self.assertGreaterEqual(read['start_tick'], write['end_tick'])
        self.assertEqual(event(w, 'probe.k_reduce')['active_ticks'], analytic_ticks(2048))
        self.assertEqual(event(w, 'probe.k_reduce.writeback')['bytes'], 4096)

    def test_m_tail_and_n_padding_do_not_add_c_reads(self):
        w = fixture()
        run_matrix(w, m=33, n=61)
        self.assertEqual(event(w, 'probe.read')['bytes'], 2 * 48 * 1024)
        self.assertEqual(event(w, 'probe.writeback')['bytes'], 33 * 61 * 4)

    def test_explicit_pipeline_reads_unpacked_weights_and_activation(self):
        w = fixture(pipeline=True)
        run_matrix(w, storage='fp4')
        self.assertEqual(event(w, 'probe.read')['bytes'], 48 * 1024)
        self.assertEqual(event(w, 'probe.writeback')['bytes'], 2 * 8192)
        self.assertEqual(event(w, 'probe.k_reduce.read')['bytes'], 2 * 8192)
        self.assertEqual(event(w, 'probe.k_reduce')['active_ticks'], analytic_ticks(2048))

    def test_input_size_only_changes_sram_service_at_fixed_work_and_output(self):
        for size in (8192, 16384, 32768):
            for ops in (2048, 4096):
                with self.subTest(size=size, ops=ops):
                    w = fixture()
                    w.stage(0, 'v', [], ops, size, cores=(0,), output_bytes=4096)
                    self.assertEqual(event(w, 'v.read')['active_ticks'],
                                     ceil(size * 66e9 / w.h['sram_Bps_per_core']))
                    self.assertEqual(event(w, 'v')['active_ticks'], analytic_ticks(ops))
                    self.assertEqual(event(w, 'v.writeback')['bytes'], 4096)

    def test_panel_plan_without_calibration_uses_arithmetic_cost(self):
        w = PanelGemmMixin.__new__(PanelGemmMixin)
        w.h = profile(False)
        for name in ('pe_model', 'ssm_vector', 'routed_expert_fp8'):
            w.h.pop(name)
        columns, *_ = panel_plan(w, 'expert.gate', (0,), [[(0, 64, 64)]],
                                 512, [32], [32], None, None)
        _, _, panels, outputs = columns[0][0]
        self.assertEqual(panels[0][6], analytic_ticks(4 * 512 * 64))
        self.assertEqual(outputs[0][3], analytic_ticks(32 * 64))


@unittest.skipUnless(find_spec('wse_sim.engine._native'), 'requires compiled scheduler')
@patch.dict('os.environ', WSE_NATIVE_SCHEDULER='1')
class NativeAccounting(unittest.TestCase):
    def test_captured_and_native_fast_path_match(self):
        for capture in (True, False):
            w = fixture(capture=capture, pe=True)
            done = run_matrix(w)
            self.assertEqual(w.ledger['probe']['logical_bytes'], 49152)
            if capture:
                self.assertEqual(event(w, 'probe.k_reduce')['active_ticks'], analytic_ticks(2048))
            ends = [done.end]
            for size in (8192, 16384, 32768):
                done = w.stage(0, 'v', [done], 2048, size, cores=(0,), output_bytes=4096)
                ends.append(done.end)
            w.s.native.publish()
            if capture:
                expected = ends, dict(w.s.stats)
            else:
                self.assertEqual((ends, dict(w.s.stats)), expected)
