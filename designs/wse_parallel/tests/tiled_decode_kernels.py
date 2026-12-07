"""Small dependency and numeric checks for the experimental EP64 kernels."""
import json
from pathlib import Path
import unittest

from comparison.scheduler import Scheduler
from comparison.topology import resources
from fixed_ep64.attention_dataflow import attention_bank_layout, row_partitions
from fixed_ep64.direct_hbm import install_direct_hbm
from fixed_ep64.gemm_pipeline import optimized_bank_layout
from fixed_ep64.mapping import GROUPS
from fixed_ep64.panel_gemm import PanelGemmMixin, panel_sizes

ROOT = Path(__file__).resolve().parents[1]


class Probe(PanelGemmMixin):
    def __init__(self):
        from collections import defaultdict
        self.h = json.loads((ROOT/'configs/fixed_ep64/hardware.json').read_text())
        self.h['sram_first_ticks']=0
        self.s = Scheduler(self.h,True,'gap_backfill')
        resources(self.s)
        self.direct_hbm = install_direct_hbm(self.s)
        self.ledger = defaultdict(lambda:dict(FLOPs=0,logical_bytes=0,calls=0))
        self.s.context = {'iteration_id':1,'expert_group':0}
        self.pipeline_layout = optimized_bank_layout(self.h['core_staging_bytes'])
        self.attention_layout = attention_bank_layout(self.pipeline_layout['bank_stride_bytes'])
        self.panel_stats = dict(m_tiles=0,pairs=0,packed_weight_bytes_saved=0,
                                unpack_work_saved=0,partial_write_avoided_bytes=0)
        self.panel_b_leases = {}

    def check_events(self):
        ends = {e['event_id']:e['end_tick'] for e in self.s.events}
        by_resource = {}
        for e in self.s.events:
            assert all(ends[i]<=e['start_tick'] for i in e['dependency_ids'])
            if e['resource']:
                by_resource.setdefault(e['resource'],[]).append((e['start_tick'],e['end_tick']))
        for spans in by_resource.values():
            spans.sort()
            assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))


class TileChecks(unittest.TestCase):
    def test_gemm_reuses_only_b_and_keeps_independent_outputs(self):
        p = Probe()
        a = p.s.join('first_input',[])
        b = p.s.join('second_input',[])
        d = p._panel_gemm(0,'expert.gate','0.slot0.gate',[(0,32,a),(1,17,b)])
        p.check_events()
        self.assertEqual(len(d),2)
        self.assertEqual(p.panel_stats['pairs'],1)
        self.assertEqual(p.panel_stats['packed_weight_bytes_saved'],5120*2304*17//32)
        self.assertEqual(p.ledger['expert.gate.panel_accumulate']['FLOPs'],2*64*5120*2304)
        self.assertEqual(p.ledger['expert.gate.output_write']['logical_bytes'],49*2304*2)
        self.assertLessEqual(panel_sizes()['fp32_chains'],32*1024)


if __name__=='__main__':
    unittest.main()
