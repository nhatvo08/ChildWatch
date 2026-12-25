import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from test_review import app,images,event
from src.ops.ui import Window
from src.temporal.inference import Observation


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Window(vault_dir=Path(tmp.name))
        self.addCleanup(self.w.close)

    def test_comparable_rates_and_no_stale_data(self):
        from scripts.compare_pc import REPORT,REPLAY
        w = self.w
        w.buttons.button(1).click()
        data = json.loads(REPORT.read_text("utf8"))
        playback = json.loads(REPLAY.read_text("utf8")) if REPLAY.exists() else data
        for scene in (0,1):
            w.measure.setCurrentIndex(scene)
            for i,name in enumerate(("candidate","baseline")):
                w.edition.setCurrentIndex(i)
                s = data["scores"][name]["scene"] if scene else playback["queue"][name]
                total = data["coverage"] if scene else len(data["observations"])
                n = s["tp"]+s["tn"]
                self.assertIn(f"{n}/{total}",w.correct.text())
                self.assertEqual(w.accuracy.text(),f"{n/total:.1%}".replace(".",","))
                self.assertIn(str(s["fp"]),w.outcomes[2].text())
                self.assertIn(str(s["fn"]),w.outcomes[3].text())
        with patch("src.ops.metrics_ui.COMPARISON",Path("absent")):
            w.reload_metrics()
            self.assertIn("Chưa",w.scope.text())
            self.assertTrue(w.summary.isHidden())
        w.reload_metrics()
        self.assertFalse(w.summary.isHidden())

    def test_zero_is_not_a_missing_denominator(self):
        from src.ops.metrics_ui import percent
        self.assertEqual(percent(0,5),"0,0%")
        self.assertEqual(percent(0,0),"—")

    def test_switching_video_modes_resets_tracking(self):
        from src.ops.ui import SAMPLE
        w = self.w
        self.assertFalse(w.fall_toggle.isChecked())
        self.assertEqual(w.model_box.currentIndex(),0)
        w.open_video(SAMPLE)
        old = w.core
        w.step()
        w.model_box.setCurrentIndex(1)
        self.assertIsNot(old,w.core)
        self.assertEqual(w.time,0)
        self.assertIsNot(old.monitor.predict,w.core.monitor.predict)
        w.fall_toggle.click()
        self.assertIsNotNone(w.core.falls)
        w.fall_toggle.click()
        self.assertIsNone(w.core.falls)

    def test_fall_requires_human_review_and_never_becomes_violence(self):
        from src.temporal.feedback import approve
        w = self.w
        w.source = "demo"
        w.playing = True
        e = Observation((3,),1,"F","FALL_REVIEW",features=event().features)
        key = w.receive(e,images())
        self.assertFalse(w.playing)
        self.assertTrue(key)
        self.assertIsNone(w.vault.read(key)["features"])
        self.assertIsNone(w.vault.read(key)["decision"])
        w.notice.click()
        self.assertIn("té ngã",w.context.text())
        self.assertTrue(w.choices["yes"].isHidden())
        with self.assertRaises(ValueError):
            w.vault.decide(key,"yes","")
        w.choices["fall_yes"].click()
        self.assertEqual(w.vault.read(key)["decision"],"fall_yes")
        w.filter.setCurrentIndex(2)
        self.assertEqual(w.queue.count(),0)
        w.filter.setCurrentIndex(1)
        self.assertFalse(w.accept.isEnabled())
        with self.assertRaises(ValueError):
            approve(w.vault,key,True,True)
        key = w.receive(event(),images())
        with self.assertRaises(ValueError):
            w.vault.decide(key,"fall_no","")
        self.assertFalse(w.choices["yes"].isHidden())
        self.assertTrue(w.choices["fall_yes"].isHidden())
