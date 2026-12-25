from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np

from test_review import app,event,images
from test_tracking import person


class ClipAndAuditTests(unittest.TestCase):
    def test_audit_hash_chain_tamper_detection_and_no_pii_notes(self):
        from src.notify.store import Vault
        from src.temporal.feedback import approve,revoke
        with TemporaryDirectory() as tmp:
            v = Vault(Path(tmp))
            key = v.add("demo",event(),images())
            v.ack(key)
            secret_note = "Hoc sinh Nguyen Van Bi Mat"
            v.decide(key,"no",secret_note)
            approve(v,key,True,True)
            revoke(v,key)
            v.purge(v.read(key)["expires"]+1)
            ok,count,err = v.audit.verify()
            self.assertTrue(ok,err)
            self.assertGreaterEqual(count,6)
            raw_log = v.audit.file.read_text("utf-8")
            self.assertNotIn(secret_note,raw_log)
            actions = [r["action"] for r in v.audit.entries()]
            for expected in ("case.created","case.ack","case.decide","case.approve","case.revoke","case.purge"):
                self.assertIn(expected,actions)
            # Tamper with one character -> hash chain must fail verification
            v.audit.file.write_text(raw_log.replace("case.ack","case.ACK",1),"utf-8")
            ok_after,_,err_after = v.audit.verify()
            self.assertFalse(ok_after)
            self.assertTrue(err_after)

    def test_encrypted_clip_ring_fail_closed_and_auto_purge(self):
        from src.ingest.buffer import Buffer
        from src.notify.store import Vault
        from src.privacy.privacy import Privacy
        buf = Buffer()
        for i in range(50):
            frame = np.full((384,672,3),(30+i)%255,np.uint8)
            buf.add_clip(i/4.,frame,[person(120+i%40,1),person(220,2)])
        # Bounded 6-second ring even after 12 seconds of frames
        self.assertLessEqual(len(buf.clip_ring),25)
        snap = buf.clip_snapshot(6.0)
        self.assertGreaterEqual(len(snap),10)
        # Fail-closed when privacy fails
        broken = Privacy()
        broken.faces = lambda im: 1/0
        with self.assertRaises(ValueError):
            Buffer.encode_masked_clip(snap,(1,2),broken)
        # Real dual-masked encoding & DPAPI encrypted disk storage
        privacy = Privacy()
        privacy.faces = lambda im: []
        clip_data = Buffer.encode_masked_clip(snap[:6],(1,2),privacy)
        self.assertEqual(len(clip_data["frames"]),6)
        with TemporaryDirectory() as tmp:
            v = Vault(Path(tmp))
            # Path traversal rejected
            with self.assertRaises(ValueError):
                v.save_clip("../escape",clip_data)
            key = v.add("demo",event(6.0,"RED_CONFIRMED"),images())
            path = v.save_clip(key,clip_data)
            self.assertTrue(path.is_file())
            self.assertEqual(path.parent.name,"clips")
            # Raw JPEG header must NOT appear unencrypted on disk
            raw_bytes = path.read_bytes()
            self.assertNotIn(b"\xff\xd8\xff",raw_bytes)
            self.assertNotIn(b"frames",raw_bytes)
            loaded = v.read_clip(key)
            self.assertEqual(len(loaded["frames"]),6)
            # Auto-purge deletes the encrypted clip file together with the expired case
            v.purge(v.read(key)["expires"]+1)
            self.assertFalse(path.exists())
            self.assertFalse(v.has_clip(key))
            ok,_,err = v.audit.verify()
            self.assertTrue(ok,err)

    def test_ui_review_clip_playback_and_auto_pause_notice(self):
        from src.ops.ui import Window
        from src.ingest.buffer import Buffer
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            try:
                w.source = "demo"
                w.buffer = Buffer()
                w.playing = True
                for i in range(12):
                    raw = np.full((384,672,3),210,np.uint8)
                    safe = np.full((384,672,3),28,np.uint8)
                    pts = i/6.
                    w.buffer.add(pts,safe,[person(100+i*4,1),person(220,2)],preview=raw)
                    w.buffer.add_clip(pts,raw,[person(100+i*4,1),person(220,2)])
                snap = w.buffer.clip_snapshot(1.0)
                key = w.receive(event(1.0,"RED_CONFIRMED"),w.buffer.three(1.0,(1,2)),
                                w.buffer.preview(event(1.0,"RED_CONFIRMED"),1.0),
                                clip_snapshot=snap)
                self.assertTrue(key)
                self.assertFalse(w.playing)
                self.assertTrue(w._paused_for_review)
                # Wait for background encrypted clip writer
                w.clip_pool.shutdown(wait=True)
                self.assertTrue(w.vault.has_clip(key))
                # Open Review tab -> loads RAM preview clip (safe toggle off) & logs case.viewed
                w.notice.click()
                self.assertEqual(w.pages.currentIndex(),2)
                self.assertIn("Clip gốc RAM",w.clip_info.text())
                self.assertGreaterEqual(len(w._clip_frames),6)
                self.assertTrue(w.clip_play.isEnabled())
                w.toggle_clip()
                self.assertTrue(w._clip_playing)
                w._advance_clip()
                self.assertEqual(w._clip_index,1)
                w.replay_clip()
                self.assertEqual(w._clip_index,0)
                w.stop_clip()
                # Switch to masked mode -> loads DPAPI encrypted masked clip from disk
                w.toggles["safe"].click()
                w.refresh()
                self.assertIn("Clip đã che mặt",w.clip_info.text())
                self.assertIn("hợp lệ",w.audit_label.text())
                actions = [r["action"] for r in w.vault.audit.entries()]
                self.assertIn("case.viewed",actions)
                self.assertIn("clip.saved",actions)
                self.assertIn("config.change",actions)
                ok,_,err = w.vault.audit.verify()
                self.assertTrue(ok,err)
            finally:
                w.close()
            self.assertFalse(w.clip_previews)
