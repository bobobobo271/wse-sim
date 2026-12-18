import unittest
from wse_sim.model.stream_cost import attention, expert_panel, serial_expert_cycles


class StreamCostTest(unittest.TestCase):
    def test_masked(self):
        for n, short, long in [(32,153175,650609),(64,134550,482607)]:
            for length, measured in [(131,short),(132,short),(643,long),(644,long)]:
                cost=attention(length,n)
                self.assertLess(abs(cost.cycles/measured-1),.1)
                self.assertEqual(cost.products,2*((length+n-1)//n))
                self.assertTrue(all(0<x<cost.cycles for x in cost.spans))
        for args in [(128,32),(192,64),(645,64),(131,16)]:
            with self.assertRaises(ValueError):
                attention(*args)
        with self.assertRaises(ValueError):
            attention(132,output=128)

    def test_projection(self):
        self.assertEqual(expert_panel(5120).products,21)
        self.assertEqual(expert_panel(5120,stage='gate').products,20)
        self.assertEqual(expert_panel(2304,stage='down').products,9)
        self.assertLess(abs(serial_expert_cycles()/(18*231373+40*52327)-1),.1)
        for k,stage in [(0,'chain'),(2304,'chain'),(32,'down'),(1024,'gate')]:
            with self.assertRaises(ValueError):
                expert_panel(k,stage=stage)
