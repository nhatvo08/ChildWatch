from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from test_review import app,event
from src.ops.ui import Window
from src.ingest.buffer import Buffer


class LocalPreviewTests(unittest.TestCase):
    def test_closed_window_stops_sweep(self):
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            w.close()
            self.assertFalse(w.sweep.isActive())

    def test_raw_playback_only_runs_yunet_for_evidence_frames(self):
        from src.ops.ui import SAMPLE
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            try:
                w.open_video(SAMPLE)
                with patch.object(w.privacy,"faces",wraps=w.privacy.faces) as faces:
                    w.step()
                    self.assertEqual(faces.call_count,0)
                    w.toggles["safe"].click()
                    self.assertEqual(faces.call_count,1)
                    self.assertIsNotNone(w.safe)
                    self.assertFalse(np.array_equal(w.original,w.safe))
                    w.step()
                    self.assertEqual(faces.call_count,2)
            finally:
                w.close()

    def test_raw_preview_and_redacted_storage_are_separate(self):
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            try:
                w.source = "demo"
                w.buffer = Buffer()
                self.assertTrue(w.toggles["video"].isChecked())
                self.assertFalse(w.toggles["safe"].isChecked())
                raw = np.full((384,672,3),222,np.uint8)
                safe = np.full_like(raw,22)
                w.original,w.safe = raw,safe
                w.stream = iter([])
                w.people,w.ranked,w.signal = [],[],[]
                w.render()
                self.assertEqual(w.canvas.pixmap().toImage().pixelColor(50,50).red(),222)
                w.buffer.add(0,safe,preview=raw)
                w.events,w.ranked = [event()],[]
                w.update_review()
                w.notice.click()
                self.assertGreater(w.photos[0].pixmap().toImage().pixelColor(50,50).red(),200)
                stored = w.vault.rows()[0]
                jpg = np.frombuffer(b64decode(stored["images"][0]),np.uint8)
                self.assertLess(cv2.imdecode(jpg,1).max(),30)
                w.toggles["safe"].click()
                w.refresh()
                self.assertLess(w.photos[0].pixmap().toImage().pixelColor(50,50).red(),30)
                self.assertLess(w.canvas.pixmap().toImage().pixelColor(50,50).red(),30)
                w.stream = None
            finally:
                w.stream = None
                w.close()
            self.assertFalse(w.previews)
            self.assertIsNone(w.original)
