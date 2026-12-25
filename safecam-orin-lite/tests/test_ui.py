import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

app = QApplication.instance() or QApplication([])


class InterfaceTests(unittest.TestCase):
    def test_load_pause_step_rewind_and_overlays(self):
        from src.ops.ui import Window
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        w = Window(vault_dir=Path(tmp.name))
        try:
            w.show()
            w.open_video(Path("datasets/raw/violence-detection-dataset/non-violent/cam1/1.mp4"))
            def wait_frame():
                for _ in range(800):
                    QTest.qWait(25)
                    if not w.busy:
                        return
                self.fail("Không nhận được khung hình")
            wait_frame()
            self.assertEqual(w.time, 0, w.status.text())
            self.assertGreaterEqual(w.count,2)
            w.advance.click()
            wait_frame()
            self.assertGreater(w.time,0)
            w.toggles["track"].click()
            self.assertFalse(w.toggles["track"].isChecked())
            w.rewind.click()
            wait_frame()
            self.assertEqual(w.time,0)
            w.play.click()
            self.assertTrue(w.playing)
            w.play.click()
            self.assertFalse(w.playing)
            self.assertFalse(w.grab().isNull())
            w.buttons.button(1).click()
            self.assertIn("Recall",w.quality.text())
            self.assertFalse(w.chart.pixmap().isNull())
        finally:
            w.close()
