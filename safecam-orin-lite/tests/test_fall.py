import unittest
from test_tracking import person
import numpy as np


def moving(f):
    p = person(200,4,150+95*f)
    p.joints[5:7,1] += 40*f
    p.joints[5:7,0] += 40*f
    p.box = np.array([110,50+160*f,190+110*f,280])
    return p


class FallTests(unittest.TestCase):
    def test_single_person_dwell_and_no_duplicate(self):
        from src.temporal.fall import Falls
        f = Falls()
        events = []
        for i in range(60):
            for event in f.step(i/12,[moving(min(1,max(0,(i-12)/5)))]):
                self.assertGreaterEqual(i/12-event.start,1.5)
                events.append(event)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0].key,(4,))
        self.assertEqual(events[0].stage,"FALL_REVIEW")
        self.assertIsNone(events[0].features)

    def test_stationary_sitting_bending_recovery_and_lost_track(self):
        from src.temporal.fall import Falls
        for mode in ("lying","sit","bend","recover","lost","slow","low_conf"):
            f=Falls()
            for i in range(65):
                down = i>=14
                value = float(down)
                if mode=="lying": value=1.
                if mode=="slow": value=min(i/60,1)
                if mode=="recover" and i>20: value=0.
                p=moving(value)
                if mode=="sit": p.box[2]=p.box[0]+40
                if mode=="bend": p.joints[11:13,1]=150
                if mode=="low_conf": p.joints[:,2]=.05
                if mode=="lost" and down: p.track=9
                self.assertFalse(f.step(i/12,[p]),mode)

    def test_drop_then_tracker_switch_only_when_alone_and_overlapping(self):
        from src.temporal.fall import Falls
        for other,offset,expected in ((False,0,1),(True,0,0),(False,300,0)):
            tracker = Falls()
            result = []
            for i in range(55):
                p = moving(float(i>=14))
                if i>=19:
                    p.track = 19
                    p.box[[0,2]] += offset
                people = [p,person(450,11)] if other else [p]
                result.extend(tracker.step(i/12,people))
            self.assertEqual(len(result),expected)

    def test_disabled_by_default(self):
        from src.perception.pipeline import Pipeline
        self.assertIsNone(Pipeline(12).falls)
        self.assertIsNotNone(Pipeline(12,fall_enabled=True).falls)
