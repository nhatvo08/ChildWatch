from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ops.ui import Window
from test_review import app,event,images


class OverflowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = Window(vault_dir=Path(tmp.name))
        self.addCleanup(self.w.close)
        self.w.source = "demo"
        self.images = images()
        for i in range(15):
            self.w.vault.add("other",event(i*4,"YELLOW_LOG"),self.images)

    def offer(self,start,pair,**changes):
        e = event(start,"YELLOW_LOG")
        e.key = pair
        for k,value in changes.items():
            setattr(e,k,value)
        self.assertIsNone(self.w.receive(e,self.images,[object()]*3))
        return e

    def test_manual_submission_uses_selected_evidence_only(self):
        w = self.w
        first = self.offer(60.2,(8,10))
        self.images = list(reversed(self.images))
        self.offer(63.7,(20,40))
        self.assertEqual(len(w.vault.rows()),15)
        self.assertFalse(w.previews)
        self.assertEqual(w.overflow_box.count(),2)
        self.assertIn("#20",w.review_limit.text())
        self.assertIn("63.70",w.review_limit.text())
        w.overflow_box.setCurrentIndex(1)
        w.overflow_send.click()
        self.assertEqual(w.pages.currentIndex(),2)
        row = w.selected
        self.assertEqual(row["kind"],"MANUAL")
        self.assertEqual(row["start"],first.start)
        self.assertEqual(row["pair"],[8,10])
        self.assertEqual(row["scores"],first.scores)
        self.assertEqual(b64decode(row["features"]),first.features.tobytes())
        self.assertEqual([b64decode(s) for s in row["images"]],images())
        self.assertIsNone(row["decision"])
        self.assertFalse(w.accept.isEnabled())
        self.assertEqual(w.overflow_box.count(),1)
        self.assertEqual(len(w.vault.rows()),16)
        self.assertFalse(w.previews)

    def test_distinct_pairs_bounded_and_expired_while_paused(self):
        w = self.w
        with patch("src.notify.review.monotonic",return_value=100) as clock:
            for i in range(9):
                self.offer(i,(i,20))
            clock.return_value = 120
            self.offer(30,(3,20),interrupted=True)
            self.assertEqual(w.overflow_box.count(),8)
            self.assertIn("30.00",w.overflow_box.itemText(0))
            self.assertTrue(w.overflow_timer.isActive())
            self.assertFalse(w.playing)
            clock.return_value = 160
            w.overflow_timer.timeout.emit()
            self.assertEqual(w.overflow_box.count(),1)
            w.overflow_send.click()
            self.assertEqual(w.selected["start"],30)
            self.assertIsNone(w.selected["features"])
            self.assertFalse(w.overflow_timer.isActive())
            self.assertTrue(w.review_limit.isHidden())

    def test_expiry_or_source_change_never_creates_a_case(self):
        w = self.w
        with patch("src.notify.review.monotonic",return_value=100) as clock:
            self.offer(60,(8,10))
            clock.return_value = 161
            w.overflow_send.click()
            self.assertFalse(w.overflow)
            self.assertEqual(w.overflow_box.count(),0)
        self.offer(61,(8,10))
        w.source = "another"
        w.overflow_send.click()
        self.assertFalse(w.overflow)
        self.offer(63,(8,10))
        w.clear_overflow()
        self.assertFalse(w.overflow_timer.isActive())
        self.assertFalse(w.overflow)
        self.assertEqual(len(w.vault.rows()),15)
