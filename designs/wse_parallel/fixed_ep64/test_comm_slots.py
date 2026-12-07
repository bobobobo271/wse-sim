"""Same 1MB capacity; finite reuse, aliasing and message split checks."""
import unittest
from .comm_slots import CommSlots
from comparison.scheduler import Done
class Slots(unittest.TestCase):
    def test_four_slots_then_wait(self):
        q=CommSlots(4,1000000)
        for i in range(4):
            self.assertIsNone(q.get('a'));q['a']=Done(i,100+i)
        self.assertEqual(q.get('a').end,100)
        q['a']=Done(9,200)
        self.assertEqual(q.summary()['allocated_bytes_per_core'],999424)
    def test_alias_and_extended_receive(self):
        q=CommSlots(2,1000000)
        self.assertIsNone(q.get('a'));self.assertIsNone(q.get('a'))
        q['a']=Done(0,10);q['a']=Done(1,20)
        self.assertIsNone(q.get('a'));q['a']=Done(2,30)
        self.assertEqual(q.get('a').end,20)
        q['a']=Done(3,40);q.summary()
    def test_overflow(self):
        q=CommSlots(16,1000000)
        with self.assertRaises(AssertionError):q.check(q.stride+1)
