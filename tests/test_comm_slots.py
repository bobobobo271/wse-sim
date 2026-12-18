"""Same 1MB capacity; finite reuse, aliasing and message split checks."""
import unittest
from wse_sim.model.comm_slots import CommSlots
from wse_sim.engine.scheduler import Done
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

    def test_protected_slots_remain_available_after_early_returns(self):
        q = CommSlots(8,1_000_000)
        auxiliary = 7,32
        ordinary = 7,0
        with q.reserve_first_half((32,)):
            for slot in range(4,8):
                self.assertIsNone(q.get(auxiliary))
                self.assertEqual(q.selected[auxiliary],slot)
                q[auxiliary] = Done(slot,100+slot)
            self.assertEqual(q.next_release_tick(auxiliary),104)
            self.assertIsNone(q.get(ordinary))
            self.assertEqual(q.selected[ordinary],0)
            q[ordinary] = Done(8,110)
        self.assertEqual(q.next_release_tick(auxiliary),0)
        self.assertIsNone(q.get(auxiliary))
        self.assertEqual(q.selected[auxiliary],0)
        q[auxiliary] = Done(9,10)
        self.assertEqual(q.summary()['slots'],8)
