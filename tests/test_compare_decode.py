from pathlib import Path
import unittest

from tools.compare_decode import compare, increments


class DecodeComparisonTest(unittest.TestCase):
    def test_overlap_is_counted_once(self):
        self.assertEqual(increments([dict(ready_tick=0,end_tick=50),
                                     dict(ready_tick=30,end_tick=80)]),[50,30])
        with self.assertRaises(ValueError):
            increments([dict(ready_tick=0,end_tick=50),dict(ready_tick=10,end_tick=30)])

    def test_same_run_has_zero_delta_and_no_missing_stages(self):
        root=Path(__file__).resolve().parents[1]/'results'
        x=compare(root,root)
        self.assertEqual(len(x['stages']),44)
        self.assertEqual(len(x['groups']),10)
        self.assertTrue(all(r['change_us']==0 for r in x['stages']))
        self.assertAlmostEqual(sum(r['new_ms'] for r in x['groups']),x['step']['new_ms'])
