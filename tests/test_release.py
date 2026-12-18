"""Validate the packaged configuration without running a full step."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wse_sim.config import DATA, FULL_ONLY, inputs, profile
from wse_sim.model.storage import engram_page_counts, engram_hot_rows


class ReleaseTest(unittest.TestCase):
    def test_modes_share_placement_and_hardware(self):
        full = profile(True)
        prefix = profile(False)
        self.assertEqual(set(full) - set(prefix), set(FULL_ONLY))
        self.assertEqual(prefix, {k: v for k, v in full.items() if k not in FULL_ONLY})
        self.assertEqual(json.loads((DATA / 'model.json').read_bytes())['n_layers'], 40)
        self.assertTrue(full['no_hbm'])
        self.assertEqual(full['hbm_bytes_per_card'], 0)
        self.assertEqual(full['hbm_Bps_per_card'], 0)
        self.assertEqual(full['cards'], 64)
        self.assertEqual(full['pes_per_core'], 4)
        self.assertEqual(full['sram_bytes_per_core'], 22_000_000_000 // 136)
        self.assertEqual(full['sram_Bps_per_card'], 220_000_000_000_000)
        self.assertEqual(full['h2d_Bps_per_card'], 384_000_000_000)
        self.assertEqual(full['server_uplink_wire_Bps'], 896_000_000_000)

    def test_manifest(self):
        with TemporaryDirectory() as directory:
            dest = Path(directory)
            h = profile(True)
            trace, hot = inputs(h, dest)
            self.assertTrue(engram_page_counts(trace, 64, 256))
            self.assertEqual(len(engram_hot_rows(hot)), h['engram_hot_rows']['count'])
            h['ssm_vector']['probe_sha256'] = 'corrupt'
            with self.assertRaisesRegex(ValueError, 'vector_probe'):
                inputs(h, dest)
