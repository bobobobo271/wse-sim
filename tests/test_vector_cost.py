"""The measured E8M0 chain replaces its proxy only for compatible scales."""
import unittest

from wse_sim.model.vector_cost import vector_workers


class VectorCostTest(unittest.TestCase):
    def test_native_scale_work_is_charged_once_on_each_pe(self):
        calibrated = dict(pes=4,tile_elements=1024,fp4_cycles=130,fp8_cycles=129,cast_cycles=45)
        control = dict(core_hz=1_650_000_000,ssm_vector=calibrated)
        native = dict(control,ssm_vector=dict(calibrated,native_fp4_e8m0_cycles=147,
                                             native_fp8_e8m0_cycles=146))
        self.assertEqual(vector_workers(control,'expert',4096),(212*40,)*4)
        self.assertEqual(vector_workers(native,'expert',4096),(147*40,)*4)
        self.assertEqual(vector_workers(native,'kv',0,4096),(146*40,)*4)
        self.assertEqual(vector_workers(native,'kv',4096),vector_workers(control,'kv',4096))
        self.assertEqual(vector_workers(native,'cast',4096),vector_workers(control,'cast',4096))
        self.assertEqual(vector_workers(native,'expert',1025),(147*40,147*40,0,0))
