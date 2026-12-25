import unittest
import numpy as np
from test_tracking import person
from src.perception.dyad import Dyad


def series(walk=False):
    d = Dyad((1,2))
    for i in range(26):
        d.trigger = "K" if i==0 else ""
        a,b = person(90+2*i),person(160+2*i if walk else 160)
        d.history.append((i/10,np.stack([a.joints,b.joints])))
        yield i/10,d


class InferenceTests(unittest.TestCase):
    def test_two_windows_and_veto(self):
        from src.temporal.inference import Monitor
        for walk,expected in ((True,"PLAY_VETOED"),(False,"RED_CONFIRMED")):
            monitor = Monitor(lambda x:.91)
            for t,d in series(walk):
                results = monitor.tick(t,[d])
                if t < 2.5:
                    self.assertFalse(results)
                if t == 1:
                    self.assertEqual(monitor.states[d.key].stage,"YELLOW_WATCH")
            self.assertEqual(results[0].stage,expected)
            self.assertEqual(results[0].start,0)

    def test_single_score_and_missing_observations_never_promote(self):
        from src.temporal.inference import Monitor
        monitor = Monitor(lambda x:.91)
        for t,d in series():
            events = monitor.tick(t,[d] if t<1.3 else [])
        self.assertEqual(events[0].stage,"YELLOW_LOG")

    def test_privacy_fail_closed_and_buffer(self):
        from src.privacy.privacy import Privacy,Buffer
        p = Privacy()
        frame = np.random.default_rng(7).integers(255,size=(384,672,3),dtype=np.uint8)
        p.faces = lambda im: []
        self.assertFalse(p.apply(frame,[]).any())
        safe = p.apply(frame,[person(90)])
        self.assertLess(np.std(safe[75:95,85:95]),1)
        self.assertTrue(safe.any())
        p.faces = lambda im: 1/0
        self.assertFalse(p.apply(frame,[person(90)]).any())
        buffer = Buffer()
        for i in range(20):
            buffer.add(i*.5,safe)
        images = buffer.three(7)
        self.assertLessEqual(len(buffer.items),13)
        self.assertEqual(len(images),3)
        self.assertLess(sum(map(len,images)),105000)
