from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np
from test_review import app,images,event
from test_tracking import person
from src.ingest.buffer import Buffer
from src.ops.ui import Window


class HandoffTests(unittest.TestCase):
    def test_revoke_during_encryption_blocks_publication(self):
        from unittest.mock import patch
        from src.notify.store import Vault,protect
        from src.temporal.feedback import approve,revoke,candidate
        with TemporaryDirectory() as temp:
            v = Vault(Path(temp))
            for i,value in enumerate(("yes","no")):
                e = event()
                e.features[1] *= i
                key = v.add(value,e,images())
                v.decide(key,value,"")
                approve(v,key,True,True)

            def concurrent_revoke(data):
                revoke(Vault(Path(temp)),key)
                return protect(data)
            with patch("src.temporal.feedback.protect",concurrent_revoke):
                with self.assertRaises(ValueError):
                    candidate(v)
            self.assertFalse(list(v.root.glob("candidate-*.sealed")))

    def test_missing_pair_is_marked_and_blocks_learning(self):
        from src.temporal.feedback import approve
        with TemporaryDirectory() as temp:
            w = Window(vault_dir=Path(temp))
            try:
                w.source = "demo"
                w.buffer = Buffer()
                w.buffer.add(.5,np.ones((384,672,3),np.uint8),[person(60,1)])
                w.events = [event()]
                w.ranked = []
                w.update_review()
                self.assertIn("Thiếu",w.context.text())
                key = w.selected["id"]
                w.vault.decide(key,"yes","")
                with self.assertRaises(ValueError):
                    approve(w.vault,key,True,True)
            finally:
                w.close()

    def test_pending_filter_and_duplicate_open_the_correct_case(self):
        with TemporaryDirectory() as temp:
            w = Window(vault_dir=Path(temp))
            try:
                w.source = "demo"
                a = event()
                first = w.receive(a,images())
                second = w.receive(event(6),images())
                self.assertNotEqual(first,second)
                w.filter.setCurrentIndex(1)
                w.notice.click()
                self.assertEqual(w.filter.currentIndex(),0)
                self.assertEqual(w.queue.count(),2)
                w.receive(a,images())
                self.assertEqual(w.selected["id"],first)
                w.note.setText("Ghi chú")
                w.acknowledge.click()
                self.assertEqual(w.note.text(),"Ghi chú")
                w.choices["no"].click()
                self.assertEqual(w.vault.read(first)["decision"],"no")
                self.assertIsNone(w.vault.read(second)["decision"])
                w.receive(a,images())
                self.assertEqual(w.selected["id"],first)
                self.assertTrue(w.note.isReadOnly() or not w.note.isEnabled())
            finally:
                w.close()

    def test_pair_boxes_follow_each_frame_and_exclude_bystanders(self):
        buffer = Buffer()
        for i in range(7):
            safe = np.full((384,672,3),50,np.uint8)
            buffer.add(i/2,safe,[person(100+i*10,1),person(280,2),person(480,3)])
        frames = [cv2.imdecode(np.frombuffer(img,np.uint8),1) for img in buffer.three(.5,(1,2))]
        self.assertEqual(len(frames),3)
        for i,img in zip((0,3,6),frames):
            self.assertGreater(img[60:75,76+i*10:120+i*10].max(),180)
            self.assertGreater(img[60:75,255:304].max(),180)
            self.assertLess(img[:,430:].max(),80)
