from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np
from PySide6.QtWidgets import QApplication
from src.temporal.inference import Observation
from src.privacy.privacy import Buffer

app = QApplication.instance() or QApplication([])


def event(start=1,stage="RED_CONFIRMED"):
    return Observation((1,2),start,"K",stage,[.8,.7,.6,.8],np.ones((7,48,17,2),np.float32))


def images():
    b = Buffer()
    for i in range(7):
        b.add(i/2,np.full((384,672,3),50+i,dtype=np.uint8))
    return b.three(.5)


class ReviewTests(unittest.TestCase):
    def test_protection_dedup_ack_decision_and_expiry(self):
        from src.notify.store import Vault
        with TemporaryDirectory() as tmp:
            v = Vault(Path(tmp))
            key = v.add("demo",event(),images())
            self.assertFalse(v.add("demo",event(),images()))
            self.assertIsNone(v.read(key)["decision"])
            v.ack(key)
            self.assertIsNone(v.read(key)["decision"])
            v.decide(key,"unsure","nội dung thử")
            other = Vault(Path(tmp))
            self.assertEqual(other.read(key)["decision"],"unsure")
            self.assertNotIn(b"decision",other.file.read_bytes())
            with self.assertRaises(ValueError):
                other.decide(key,"yes","")
            other.purge(other.read(key)["expires"]+1)
            self.assertEqual(other.rows(),[])

    def test_limits_and_no_model_decision(self):
        from src.notify.store import Vault
        with TemporaryDirectory() as tmp:
            v = Vault(Path(tmp))
            self.assertFalse(v.add("demo",event(2,"PLAY_VETOED"),images()))
            for i in range(16):
                v.add("demo",event(10*i,"YELLOW_LOG"),images())
            self.assertEqual(len(v.rows()),15)
            self.assertTrue(all(r["decision"] is None for r in v.rows()))

    def test_user_flow(self):
        from src.ops.ui import Window
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            try:
                w.source = "test"
                w.receive(event(),images())
                self.assertIn("Cần xác minh",w.notice.text())
                w.notice.click()
                w.acknowledge.click()
                self.assertIsNone(w.vault.rows()[0]["decision"])
                w.choices["no"].click()
                self.assertEqual(w.vault.rows()[0]["decision"],"no")
                self.assertEqual(w.queue.count(),0)
            finally:
                w.close()
