"""Same workload/resources, changing only SRAM first response 660 -> 0 ticks."""
import copy
import unittest
from .test_gemm_pipeline import H, M, Pipelined


class SRAMLatency(unittest.TestCase):
    def test_stage_and_unpack_use_config_in_fast_and_capture(self):
        results = {}
        for capture in (False, True):
            for latency in (0, 660):
                h = copy.deepcopy(H); h['sram_first_ticks'] = latency
                w = Pipelined(h, M, 512, capture, 'gap_backfill', 'expert_streaming')
                w.s.context = {'iteration_id': 1, 'layer_id': 0}
                a = w.stage(0, 'stage', [], 512, 2048, cores=(0,), output_bytes=1024)
                b = w._gemm_service(0, 1, 'unpack', [], 32768, 4352, written=16384)
                results[capture, latency] = (a.end, b.end, dict(w.s.stats))
            high, low = results[capture, 660], results[capture, 0]
            self.assertEqual(high[0]-low[0], 660)
            self.assertEqual(high[1]-low[1], 660)
            for resource, stats in high[2].items():
                other = low[2][resource]
                for key in ('bytes', 'flops', 'events'):
                    self.assertEqual(stats[key], other[key])
                delta = 660 if resource.endswith('/SRAM') else 0
                self.assertEqual(stats['busy_ticks']-other['busy_ticks'], delta)
        for latency in (0, 660):
            self.assertEqual(results[False, latency], results[True, latency])


if __name__ == '__main__':
    unittest.main()
