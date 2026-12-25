import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from test_tracking import person
from src.perception.dyad import Pairs
from src.temporal.inference import Monitor
from test_inference import series


class CrowdTests(unittest.TestCase):
    def test_resumes_only_short_occlusions_and_never_invents_people(self):
        pairs = Pairs()
        people = [person(110,1),person(178,2)]
        for i in range(12):
            pairs.step(i/10,people)
        self.assertEqual(pairs.step(1.2,[people[0]]),[])
        d, = pairs.step(1.3,people)
        self.assertEqual(len(d.history),13)
        self.assertNotIn(1.2,[t for t,_ in d.history])
        for i in range(14,19):
            self.assertFalse(pairs.step(i/10,[]))
        d, = pairs.step(1.9,people)
        self.assertEqual(len(d.history),1)
        self.assertFalse(pairs.step(2,people,[[(80,120),(140,120),(140,210),(80,210)]]))
        self.assertEqual(len(pairs.step(2.1,people)[0].history),1)

    def test_pretrigger_history_survives_ranking_changes(self):
        pairs = Pairs()
        ab = [person(80,1),person(190,2)]
        crowd = [person(400+i*5,10+i) for i in range(6)]
        for i in range(20):
            ds = pairs.step(i/10,ab+crowd)
            self.assertEqual(len(ds),8)
            self.assertNotIn((1,2),[d.key for d in ds])
        ab[0] = person(80,1)
        ab[0].joints[9,0] += 87
        ds = pairs.step(2.,ab+crowd)
        d = next(p for p in ds if p.key==(1,2))
        self.assertEqual(len(d.history),21)
        self.assertEqual(d.trigger,"K")

    def test_distant_wrist_jitter_in_crowd(self):
        pairs = Pairs()
        people = [person(70,1),person(175,2)]+[person(330+i*65,i+3) for i in range(5)]
        pairs.step(0,people)
        people[0]=person(70,1)
        people[0].joints[9,0]+=10
        self.assertFalse(any(d.trigger for d in pairs.step(.1,people) if d.key==(1,2)))

    def test_monitor_resets_on_seek(self):
        m = Monitor(lambda x:.94)
        for t,d in series():
            m.tick(t,[d])
        self.assertTrue(m.cooldown)
        m.tick(0,[])
        self.assertFalse(m.cooldown)
        self.assertFalse(m.states)

    def test_detail_pass_no_duplicates_or_new_weak_tracks(self):
        from src.perception.detail import merge
        a,b = person(450,1,100),person(510,2,100)
        a.confidence = .23
        b.confidence = .16
        confident = person(450,5,100)
        full = merge([a],[confident,b])
        self.assertEqual(len(full),1)
        self.assertGreater(full[0].confidence,.9)

    def test_zoom_respects_coordinates_and_is_per_stream(self):
        from src.perception.pipeline import Pipeline
        image = np.zeros((384,672,3),np.uint8)
        group = [person(365+i*44,i,94,.35) for i in range(7)]
        for p in group:
            p.box = np.array([p.box[0]+8,10,p.box[2]-8,100])
        def fake(frame):
            if frame is image:
                return group
            return [person(58,0,100)]
        pipeline = Pipeline(12)
        for _ in range(5):
            boxes = pipeline.detect(fake,image)
        self.assertEqual(len(boxes),7)
        self.assertGreater(boxes[0].confidence,.9)
        np.testing.assert_array_equal(boxes[0].joints[0,:2],[365,50])
        self.assertEqual(Pipeline(12).activity.max(),0)

    def test_crowd_suppresses_isolated_jitter_then_rearms(self):
        m = Monitor(lambda x:.6)
        d = list(series())[-1][1]
        d.crowded,d.trigger,d.impulse = True,"K",3.
        m.tick(0,[d])
        self.assertFalse(m.states)
        m.tick(.1,[d])
        self.assertIn(d.key,m.states)
        m.tick(.6,[])
        self.assertTrue(m.states[d.key].interrupted)

    def test_sample_button_real_files(self):
        from test_review import app
        from src.ops.ui import Window
        from src.ingest.manifest import load
        from src.ops.lab import DATA
        with TemporaryDirectory() as tmp:
            w=Window(Path(tmp))
            self.addCleanup(w.close)
            files = {DATA/r["file"] for r in load() if r["split"]=="test"}
            w.sample_button.click()
            a=w.path
            self.assertIn(a,files)
            w.sample_button.click()
            self.assertIn(w.path,files-{a})
            self.assertTrue(w.advance.isEnabled(),w.status.text())
            with patch("src.ops.ui.choose_sample",side_effect=ValueError("Thiếu tập test")):
                w.sample_button.click()
                self.assertIn("Thiếu tập test",w.status.text())
