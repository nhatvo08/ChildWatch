import unittest
import numpy as np
from test_tracking import person


class DyadTests(unittest.TestCase):
    def test_contact_duration_and_reset(self):
        from src.perception.dyad import Pairs
        pairs = Pairs()
        for i in range(31):
            ab = pairs.step(i/10,[person(115, 3), person(100, 2)])[0]
            self.assertEqual(ab.key, (2,3))
            self.assertEqual(ab.trigger, 'B' if i==30 else '')
        self.assertFalse(pairs.step(1,[person(100,2),person(110,3)])[0].trigger)

    def test_surround_and_queue_bounds(self):
        from src.perception.dyad import Pairs
        people = [person(200,1), person(135,2), person(230,3,205), person(230,4,95)]
        p = Pairs()
        for i in range(32):
            best = p.step(i/10, people)
        self.assertEqual(best[0].trigger, 'B')
        self.assertEqual(len(p.step(3.2,[person(i*24+42,i) for i in range(12)])),8)

    def test_wrist_direction_and_window(self):
        from src.perception.dyad import Pairs, tensor
        p = Pairs()
        a, b = person(100, 4), person(170, 8)
        for i in range(32):
            dyad = p.step(i/10, [a,b])[0]
        a = person(100, 4)
        a.joints[9,0] += 34
        d = p.step(3.2, [a,b])[0]
        self.assertEqual(d.trigger, "K")
        sample = tensor(d.history)
        self.assertEqual(sample.shape, (7,48,17,2))
        self.assertAlmostEqual(sample[5,-1,1,0],1.75)
        self.assertTrue(np.isfinite(sample).all())
        self.assertLess(sample[0,0,9,0],sample[0,-1,9,0])
        self.assertFalse(p.step(3.3, [a,b], [[(80,120),(120,120),(120,180),(80,180)]]))
