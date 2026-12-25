import unittest
import numpy as np


def person(x, track=-1, y=150, score=.96):
    from src.perception.pose import Person
    joints = np.full((17, 3), [x, y, .99], dtype=np.float32)
    joints[5:7, 1] -= 40
    return Person(np.array([x-24, y-85, x+24, y+60]), score, joints, track)


class TrackingTests(unittest.TestCase):
    def test_reordered_people_and_occlusion(self):
        from src.perception.tracking import Tracker
        tracker = Tracker()
        a, b = tracker.update(0, [person(80), person(400)])
        self.assertNotEqual(a.track, b.track)
        matched = tracker.update(.1, [person(401), person(82, score=.2)])
        self.assertEqual({p.track:p.joints[0, 0] for p in matched}, {a.track:82, b.track:401})
        self.assertEqual(tracker.update(.2, []), [])
        self.assertEqual(tracker.update(.3, [person(83)])[0].track, a.track)
        self.assertEqual(len(tracker.trails[a.track]), 3)

    def test_independent_reset(self):
        from src.perception.tracking import Tracker
        tracker = Tracker()
        tracker.update(1, [person(100)])
        tracker.update(0, [])
        self.assertFalse(tracker.trails)
        tracker.update(2, [person(101)])
        tracker.update(8, [])
        self.assertFalse(tracker.trails)
