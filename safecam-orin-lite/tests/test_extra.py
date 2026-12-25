import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


class ExtraTrainingTests(unittest.TestCase):
    def test_daily_limit_visible_manual_label_still_possible(self):
        from src.ops.ui import Window
        from test_review import app,event,images
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            try:
                w.source = "example"
                photos = images()
                for i in range(15):
                    w.vault.add(w.source,event(i*4,"YELLOW_LOG"),photos)
                self.assertIsNone(w.receive(event(80,"YELLOW_LOG"),photos))
                self.assertFalse(w.review_limit.isHidden())
                self.assertIn("15",w.review_limit.text())
                e = event(80,"MANUAL")
                e.features = None
                key = w.receive(e,photos)
                self.assertTrue(key)
                w.choices["yes"].click()
                self.assertIn("Thiếu dữ liệu",w.version.text())
                self.assertEqual(w.vault.read(key)["decision"],"yes")
                w.filter.setCurrentIndex(2)
                self.assertFalse(w.accept.isEnabled())
                self.assertNotIn("approved",w.vault.read(key))
            finally:
                w.close()

    def test_portrait_keeps_shape_landscape_unchanged(self):
        from src.ingest.video import resize_frame
        import cv2
        vertical = np.full((720,540,3),77,np.uint8)
        fitted = resize_frame(vertical,(672,384),True)
        self.assertEqual(fitted.shape,(384,672,3))
        self.assertEqual(int((fitted[10,:,0]==77).sum()),288)
        self.assertTrue((resize_frame(vertical,(672,384),False)==77).all())
        horizontal = np.arange(90*160*3,dtype=np.uint8).reshape(90,160,3)
        np.testing.assert_array_equal(resize_frame(horizontal,(672,384),True),
                                      cv2.resize(horizontal,(672,384)))

    def test_duplicate_sources_and_near_matches_blocked(self):
        from src.temporal.extra import verify_inputs,check_signatures
        with self.assertRaises(ValueError):
            verify_inputs(["a","a","b"],set())
        with self.assertRaises(ValueError):
            verify_inputs(["a","b","c"],{"c"})
        with self.assertRaises(ValueError):
            verify_inputs(["a","b"],set())
        with self.assertRaises(ValueError):
            check_signatures([(1,3)],[(0,0)])
        check_signatures([(0,0)],[(65535,65535)])

    def test_scene_loss_gives_each_video_one_vote(self):
        from src.temporal.extra import video_loss
        logits = torch.tensor([[1.,2.],[1.,2.],[3.,0.],[0.,1.]],requires_grad=True)
        first = video_loss(logits,[2,1,1])
        second = video_loss(logits[1:],[1,1,1])
        torch.testing.assert_close(first,second)
        first.backward()
        self.assertTrue((logits.grad[:,1]<0).all())
        with self.assertRaises(ValueError):
            video_loss(logits,[0,1,3])

    def test_real_run_and_selection_if_installed(self):
        from src.temporal.train import V2,V3,V3_REPORT,load_model,evaluate
        from src.temporal.feedback import INDEX
        from src.temporal.dataset import CORPUS
        from src.ingest.manifest import sha
        from scripts.compare_pc import counts
        if not V3_REPORT.exists():
            self.assertFalse(V3.exists())
            return
        info = json.loads(V3_REPORT.read_text("utf8"))
        self.assertEqual(info["model"],sha(V3))
        self.assertEqual(info["parent"],sha(V2))
        self.assertEqual(info["corpus"],sha(CORPUS))
        self.assertEqual(len(info["clips"]),3)
        self.assertEqual(len(set(r["sha"] for r in info["clips"])),3)
        for row in info["clips"]:
            self.assertEqual(row["label"],1)
            self.assertEqual(row["split"],"train")
            self.assertIn(row["sha"],INDEX.read_text().splitlines())
            self.assertGreater(row["windows"],0)
        self.assertFalse(info["release"])
        self.assertEqual(info["best_epoch"],min(info["history"],key=lambda r:r["val_loss"])["epoch"])
        v2 = load_model(V2,"cpu")
        v3 = load_model(V3,"cpu")
        self.assertFalse(torch.equal(v2.head[1].weight,v3.head[1].weight))
        for name,p in v2.state_dict().items():
            if not name.startswith("head."):
                self.assertTrue(torch.equal(p,v3.state_dict()[name]),name)
        with np.load(CORPUS) as ds:
            test = ds["split"]=="test"
            x = torch.from_numpy(ds["x"][test]).cuda()
            self.assertEqual(evaluate(v3.cuda(),x,ds["y"][test],ds["group"][test]),info["scores"])
        self.assertEqual(len(info["observations"]),18)
        self.assertEqual(info["queue"],counts(info["observations"],"candidate"))

    def test_local_model_controls_are_opt_in(self):
        from src.temporal.train import V3,V3_REPORT
        from src.ops.ui import Window,SAMPLE
        from test_review import app
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            try:
                self.assertEqual(w.model_box.currentIndex(),0)
                if V3_REPORT.is_file() and V3.is_file():
                    w.edition.setCurrentIndex(2)
                    self.assertEqual(w.edition.currentIndex(),2)
                    self.assertFalse(w.summary.isHidden())
                    data = json.loads(V3_REPORT.read_text("utf8"))
                    from scripts.compare_pc import REPLAY
                    if REPLAY.exists():
                        data["queue"] = json.loads(REPLAY.read_text("utf8"))["queue"]["local"]
                    for i,key in enumerate(["queue","scene"]):
                        w.measure.setCurrentIndex(i)
                        row = data["queue"] if key=="queue" else data["scores"]["scene"]
                        n = row["tp"]+row["tn"]
                        self.assertIn(f"{n}/{n+row['fp']+row['fn']}",w.correct.text())
                    self.assertEqual(w.model_box.currentIndex(),0)
                    w.model_box.setCurrentIndex(2)
                    self.assertEqual(w.model_box.currentIndex(),2)
                    w.open_video(SAMPLE)
                    self.assertTrue(w.advance.isEnabled(),w.status.text())
                    from src.temporal.inference import network,score
                    x = np.ones((7,48,17,2),np.float32)
                    self.assertAlmostEqual(w.core.monitor.predict(x),score(x,network(V3)))
            finally:
                w.close()
