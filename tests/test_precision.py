"""950DT precision contracts. Isolate operand size from PE scheduling."""
import json
import os
from unittest import TestCase
from unittest.mock import patch

from wse_sim.config import DATA, profile
from wse_sim.model.attention_reductions import _projection_bytes
from wse_sim.model.mapping import packed
from wse_sim.model.peer_return import PeerReturnWorkload
from wse_sim.model.storage import PAGE, final_stage_limits, layer_scratch, plan_dense_staging
from wse_sim.model.workload import TEXT_PARAMETERS, Workload
from .test_cost_accounting import event, fixture


@patch.dict(os.environ, WSE_NATIVE_SCHEDULER='0')
class Precision(TestCase):
    def test_deployed_matrix_types_and_text_residency(self):
        w = Workload.__new__(Workload)
        w.h = profile(True)
        w.m = json.loads((DATA/'model.json').read_bytes())
        self.assertTrue(w.h['deepinfer_precision'])
        self.assertFalse(w.h['nohbm_return_mxfp8'])
        self.assertFalse(w.h['nohbm_return_mxfp8_shards'])
        specs = {key:(k,n,dt) for key,k,n,dt,_ in w.specs()}
        for layer in range(43):
            for group in range(8):
                self.assertEqual(specs[f'{layer}.wo_a.{group}'],(4096,1024,'fp8'))
            gates = [s for key,s in specs.items() if key.startswith(f'{layer}.router')]
            self.assertEqual(sum(k for k,_,_ in gates),5120)
            self.assertTrue(all(dt=='bf16' for _,_,dt in gates))
        compression = [s for key,s in specs.items() if '.compress' in key]
        self.assertEqual(sum(k*n for k,n,_ in compression),7*5120*512)
        self.assertTrue(all(dt=='bf16' for _,_,dt in compression))
        self.assertEqual(specs['lm_head'],(5120,129280,'bf16'))
        self.assertEqual(TEXT_PARAMETERS['embed.weight'],1323827200)
        self.assertEqual(sum(TEXT_PARAMETERS.values()),1391409992)
        # Checkpoint scales are 32x32, runtime scales have one byte per 32.
        on_disk = sum(k*n+(k*n//1024) if dt=='fp8' else packed(k,n,dt)
                      for k,n,dt in specs.values())
        # The three draft KVs have a concatenated second runtime view.
        self.assertEqual(on_disk+sum(TEXT_PARAMETERS.values())-5120*1536*1025//1024,
                         10560177480)

    def test_output_projection_has_two_packed_operands_and_packed_result(self):
        w = fixture()
        w.gemm(0,'attention.wo_a','0.wo_a.0',32,[],k=4096,n=64,cores=(0,),storage='fp8')
        self.assertEqual(event(w,'attention.wo_a.read')['bytes'],96*4224)
        self.assertEqual(event(w,'attention.wo_a.writeback')['bytes'],32*64*4)
        pack = event(w,'attention.wo_a.k_reduce_mxfp8_pack.writeback')
        self.assertEqual(pack['bytes'],32*66)
        self.assertEqual(_projection_bytes(32,2048,True),32*2112)
        self.assertEqual(_projection_bytes(32,8192,True),32*8448)
        self.assertEqual(_projection_bytes(32,8192,False),32*16384)

    def test_quant_and_swiglu_operand_sizes(self):
        w = fixture()
        w.pack_dense(0,'probe',[],(0,),[4096])
        self.assertEqual(event(w,'probe.mxfp8_pack.read')['bytes'],8192)
        self.assertEqual(event(w,'probe.mxfp8_pack.writeback')['bytes'],4224)
        for name in ('expert.swiglu','shared.swiglu'):
            w.stage(0,name,[],4096*18,4096*4,cores=(0,))
            self.assertEqual(event(w,name+'.read')['bytes'],4096*4)
            self.assertEqual(event(w,name+'.writeback')['bytes'],4096*2)

    def test_bf16_multiply_fp32_logits(self):
        for name,key in [('moe.router','40.router'),('target.lm_head','lm_head'),
                         ('dspark.lm_head','lm_head'),('dspark.markov','dspark.markov')]:
            with self.subTest(name=name):
                w = fixture()
                w.gemm(0,name,key,32,[],k=256,n=64,cores=(0,),storage='bf16')
                self.assertEqual(event(w,name+'.read')['bytes'],96*256*2)
                self.assertEqual(event(w,name+'.k_reduce.writeback')['bytes'],32*64*4)
                extra = 32*64*4 if name=='dspark.markov' else 0
                self.assertEqual(event(w,name+'.k_reduce.read')['bytes'],32*64*8+extra)

    def test_return_wire_payload(self):
        w = PeerReturnWorkload.__new__(PeerReturnWorkload)
        for compressed in (False,True):
            w.return_mxfp8 = compressed
            self.assertEqual(w.return_wire_row_bytes(0,1),10240)
            self.assertEqual(w.return_wire_row_bytes(0,8),5280 if compressed else 10240)

    def test_layer_extension_can_displace_a_larger_shard(self):
        tensors = [(key,dict(shards=[dict(core=0,bytes=n*PAGE)]))
                   for key,n in [('0.a',3),('1.a',2),('2.a',1),('2.b',1),('2.c',1)]]
        cores = [dict(total=0)]
        limits = plan_dense_staging(tensors,cores,6*PAGE)
        self.assertEqual(limits,{0:PAGE})
        scratch = layer_scratch(tensors,cores,6*PAGE,limits)
        self.assertEqual(scratch,{0:3*PAGE})
        self.assertEqual(final_stage_limits(tensors,cores,6*PAGE,scratch),{0:2*PAGE})
