from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from test_review import app
from src.ops.ui import Window,SAMPLE


class TrainingUITests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Window(Path(tmp.name))
        self.addCleanup(self.w.close)
        self.w.show()
        self.w.buttons.button(3).click()
        app.processEvents()

    def wait_idle(self):
        until = monotonic()+35
        while self.w.worker is not None and monotonic()<until:
            app.processEvents()
            sleep(.02)
        self.assertIsNone(self.w.worker,self.w.train_status.text())

    def test_start_is_explicit_and_preview_is_manual(self):
        w = self.w
        self.assertFalse(w.train_enabled.isChecked())
        self.assertFalse(w.train_start.isEnabled())
        self.assertFalse(w.train_feedback.isEnabled())
        self.assertEqual(w.trial_list.count(),0)
        w.train_enabled.click()
        w.train_runs.setValue(2)
        w.train_epochs.setValue(3)
        self.assertIn("6",w.train_total.text())
        self.assertFalse(w.train_feedback.isEnabled())
        w.train_start.click()
        self.assertFalse(w.train_start.isEnabled())
        self.assertTrue(w.train_stop.isEnabled())
        self.wait_idle()
        self.assertEqual(w.trial_list.count(),2,w.train_status.text())
        self.assertEqual(w.train_progress.value(),6)
        self.assertEqual(w.model_box.currentIndex(),0)
        key = w.trial_list.currentItem().data(Qt.UserRole)
        w.try_trial.click()
        self.assertEqual(w.pages.currentIndex(),0,w.train_status.text())
        self.assertEqual(w.model_box.currentData(),key)
        w.open_video(SAMPLE)
        self.assertTrue(w.advance.isEnabled(),w.status.text())
        w.step()
        self.assertGreater(w.time,0)
        w.model_box.setCurrentIndex(0)
        self.assertIsNone(w.trial_guard)

    def test_stop_then_restart_after_error(self):
        w = self.w
        w.train_enabled.click()
        w.train_epochs.setValue(1000)
        w.train_start.click()
        w.train_stop.click()
        self.wait_idle()
        self.assertIn("dừng",w.train_status.text())
        self.assertEqual(w.trial_list.count(),0)
        with patch("src.temporal.trials.run",side_effect=ValueError("Lỗi thử nghiệm")):
            w.train_start.click()
            self.wait_idle()
        self.assertIn("Lỗi thử nghiệm",w.train_status.text())
        self.assertTrue(w.train_start.isEnabled())

    def test_close_cancels_worker(self):
        w = self.w
        w.train_enabled.click()
        w.train_start.click()
        w.close()
        app.processEvents()
        self.assertIsNone(w.worker)
