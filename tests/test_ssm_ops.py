"""Regression checks for vector models, including the actual WSE workload dispatch."""
import os
import unittest
from unittest.mock import patch
from importlib.util import find_spec
from wse_sim.model.ssm_ops import (OPS, execution_cycles, physical_width, swiglu_workers,
                      cast_workers, timed_template)
from .test_core import config
from wse_sim.model.vector_cost import vector_workers
from .test_attention_moe_overlap import make_workload
from wse_sim.model.core import configure
from wse_sim.engine.scheduler import Scheduler


class VectorCosts(unittest.TestCase):
    def test_geometry(self):
        for n in (0,129):
            with self.assertRaises(ValueError):
                physical_width('softmax',n)
        self.assertEqual(physical_width('softmax',68),128)
        self.assertEqual(physical_width('cast',68),68)
        self.assertEqual(execution_cycles('add',32),43)
        self.assertEqual(execution_cycles('fp4_fp8',32),19)
        self.assertEqual(execution_cycles('cast',32),45)

    def test_partial_conversion(self):
        hw=config('ssm')
        hw['ssm_vector'].update(tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45)
        self.assertEqual(cast_workers(0),(0,)*4)
        self.assertEqual(vector_workers(hw,'cast',1024+256),(1800,840,0,0))
        self.assertEqual(cast_workers(4096+256),(2640,1800,1800,1800))
        del hw['ssm_vector_templates']
        self.assertEqual(vector_workers(hw,'cast',1024+256),(1800,1800,0,0))

    def test_unequal(self):
        self.assertEqual(swiglu_workers(2),(5040,5040,0,0))
        self.assertEqual(swiglu_workers(4096),(350*40,)*4)
        self.assertEqual(swiglu_workers(8193),(40*(606+126),)+(606*40,)*3)


@unittest.skipUnless(find_spec('wse_sim.engine._native'),'build native reservations first')
@patch.dict(os.environ,WSE_NATIVE_SCHEDULER='1')
class VectorIntegration(unittest.TestCase):
    def test_transport_isolation(self):
        for name in OPS:
            def run(standalone):
                h=config('ssm')
                h.update(sram_first_ticks=0,sram_Bps_per_core=220_000_000_000_000//136)
                s=Scheduler(h,True,'gap_backfill')
                s.context.update(iteration_id=1)
                job=timed_template(s,name,32,4,standalone=standalone)
                return (job.end,sum(e['bytes'] for e in s.events),
                        [e['active_ticks'] for e in s.events if '/Vec.' in e['resource']])
            wse,ref=run(False),run(True)
            self.assertNotEqual(wse[0],ref[0])
            self.assertEqual(wse[1:],ref[1:])
            self.assertEqual(len(wse[2]),4)

    def test_workload_paths(self):
        def replay(capture):
            h=config('ssm')
            w=make_workload(no_hbm=True,pe_model='ssm',ssm_vector_templates=h['ssm_vector_templates'],
                            expert_balanced_columns=True,expert_decoded_panels=True,
                            expert_bf16_m16_tail=True,nohbm_expert_down_m16_tail=True,
                            routed_expert_fp8=dict(convert_elements=1024,convert_cycles=19))
            configure(w.h,'ssm')
            s=w.s
            s.capture=capture
            s.context.update(expert_group=0,layer_id=0)
            s.compact_sink=lambda *a: None
            d=w.stage(1,'expert.swiglu',[],0,0,cores=(0,1),per_core=[(4096*18,4096*8),(0,0)],
                      outputs=[8192,0])
            s.native.publish()
            self.assertEqual(sum(x['busy_ticks'] for k,x in s.stats.items() if '/Vec.' in k),4*40*350)
            # Eleven FP32 pairs over three cores must yield exactly 22 BF16 bytes.
            def ram():
                return sum(x['bytes'] for k,x in s.stats.items() if k.endswith('/SRAM'))
            before=ram()
            shared=w.stage(1,'shared.swiglu',[d],11*18,11*8,cores=(0,1,2))
            s.native.publish()
            self.assertEqual(ram()-before,110)
            ends=[d.end,shared.end]
            tiles=[(0,32,d),(1,9,d)]
            for op in ('expert.gate','expert.up','expert.down'):
                ends.extend(e.end for e in w._panel_gemm(1,op,'fixture',tiles,{},weights_ready=d))
            s.native.publish()
            return ends,w.ledger,dict(s.stats)
        fast=replay(False)
        captured=replay(True)
        self.assertEqual(fast[0],captured[0])
        self.assertEqual(fast[1],captured[1])
        self.assertEqual(fast[2].keys(),captured[2].keys())
        for k in fast[2]:
            self.assertEqual(fast[2][k],captured[2][k],k)
