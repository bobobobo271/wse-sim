import unittest

from tools.panel_gaps import summarize


class GapTest(unittest.TestCase):
    def test_order_and_wait_coverage(self):
        op = 'expert.down'
        # A different Cube consumer must break adjacency. The final
        # operation was ready while the previous one was still running.
        lanes = {0: [(60,70,op,3),(20,25,None,0),(10,20,op,1),
                     (75,85,op,4),(25,40,op,2),(100,110,op,5)]}
        result = summarize(lanes, {3:(55,[7,8]),4:(61,[]),5:(92,[9,10])},
                           {7:(48,'weight'),8:(55,'activation'),9:(92,'activation'),10:(92,'weight')})
        self.assertEqual(dict(result[op]),dict(calls=5,busy=55,adjacent=3,gap=40,
                                              activation=15,tied=7,issue_to_cube=18))

    def test_reject_overlapping_cubes(self):
        with self.assertRaises(ValueError):
            summarize({0:[(20,30,None,0),(29,40,None,0)]},{},{})
