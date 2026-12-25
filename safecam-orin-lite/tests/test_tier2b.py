from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch

from test_tracking import person
from test_inference import series


class Tier2BTests(unittest.TestCase):
    def test_deterministic_seed_and_shapes_for_both_backbones(self):
        from src.temporal.tier2b import build_tier2b
        # VideoMAE-v2-Small: deterministic seed 731 produces identical outputs
        m1 = build_tier2b("videomae_v2_small", seed=731, device="cpu").eval()
        m2 = build_tier2b("videomae_v2_small", seed=731, device="cpu").eval()
        m3 = build_tier2b("videomae_v2_small", seed=999, device="cpu").eval()
        params_vmae = sum(p.numel() for p in m1.parameters())
        self.assertGreater(params_vmae, 20_000_000)
        self.assertLess(params_vmae, 25_000_000)
        x_v = torch.zeros((1, 3, 16, 224, 224), dtype=torch.float32)
        with torch.inference_mode():
            y1, y2, y3 = m1(x_v), m2(x_v), m3(x_v)
        self.assertEqual(tuple(y1.shape), (1, 2))
        self.assertTrue(torch.allclose(y1, y2))
        self.assertFalse(torch.allclose(y1, y3))

        # ViT-Small 4-segment: deterministic seed 731 and works with K=1 and K=3
        v1 = build_tier2b("vit_small_seg4", seed=731, per_segment=3, device="cpu").eval()
        v2 = build_tier2b("vit_small_seg4", seed=731, per_segment=3, device="cpu").eval()
        params_vit = sum(p.numel() for p in v1.parameters())
        self.assertGreater(params_vit, 20_000_000)
        self.assertLess(params_vit, 26_000_000)
        x_seg3 = torch.zeros((1, 4, 3, 3, 224, 224), dtype=torch.float32)
        x_seg1 = torch.zeros((1, 4, 1, 3, 224, 224), dtype=torch.float32)
        with torch.inference_mode():
            o1, o2, o_k1 = v1(x_seg3), v2(x_seg3), v1(x_seg1)
        self.assertEqual(tuple(o1.shape), (1, 2))
        self.assertEqual(tuple(o_k1.shape), (1, 2))
        self.assertTrue(torch.allclose(o1, o2))

    def test_fusion_occlusion_adaptation_and_fallback(self):
        from src.temporal.fusion import fuse_scores, joint_visibility
        # Fallback to 2A when 2B is None
        self.assertEqual(fuse_scores(0.42, None, 0.5), 0.42)
        # Standard 50/50 fusion when joints are clearly visible
        self.assertAlmostEqual(fuse_scores(0.30, 0.90, 0.5, visibility=0.8), 0.60)
        # Under heavy occlusion (visibility=0.25), trust 2B proportionally more
        occluded = fuse_scores(0.30, 0.90, 0.5, visibility=0.25)
        self.assertGreater(occluded, 0.70)
        feat = np.zeros((7, 48, 17, 2), np.float32)
        feat[2, :, :8, :] = 0.9
        self.assertAlmostEqual(joint_visibility(feat), 8 / 17, places=3)

    def test_monitor_and_pipeline_record_2a_2b_and_save_reload(self):
        from src.temporal.inference import Monitor
        from src.temporal.tier2b import Tier2BScorer, build_tier2b, load_tier2b
        from src.ingest.roi import PairROIBuffer

        class Fake2B:
            def score_pair(self, roi_buffer, key, t):
                return 0.92 if roi_buffer is not None else None

        buf = PairROIBuffer()
        monitor = Monitor(lambda x: 0.35, tier2b=Fake2B(), alpha=0.5)
        events = []
        for t, d in series(walk=False):
            events.extend(monitor.tick(t, [d], roi_buffer=buf))
        self.assertEqual(len(events), 1)
        ev = events[0]
        # 0.5*0.35 + 0.5*0.92 = 0.635 >= 0.5 -> RED_CONFIRMED
        self.assertEqual(ev.stage, "RED_CONFIRMED")
        self.assertEqual(len(ev.scores_2a), 4)
        self.assertEqual(len(ev.scores_2b), 4)
        self.assertAlmostEqual(ev.scores_2a[0], 0.35)
        self.assertAlmostEqual(ev.scores_2b[0], 0.92)

        # Save/load checkpoint roundtrip
        model = build_tier2b("videomae_v2_small", seed=731, device="cpu").eval()
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "t2b.pt"
            torch.save({"kind": "videomae_v2_small", "seed": 731,
                        "state_dict": model.state_dict()}, ckpt)
            reloaded, meta = load_tier2b(ckpt, device="cpu")
            self.assertEqual(meta["seed"], 731)
            scorer = Tier2BScorer(reloaded, "videomae_v2_small")
            frame = np.full((384, 672, 3), 120, np.uint8)
            for i in range(6):
                buf.update(i / 6., frame, [person(100, 1), person(180, 2)], [d])
            p = scorer.score_pair(buf, (1, 2), 1.0)
            self.assertIsNotNone(p)
            self.assertTrue(0.0 <= p <= 1.0)

    def test_ui_tier2b_selector_and_score_breakdown(self):
        from test_review import app
        from src.ops.ui import Window
        with TemporaryDirectory() as tmp:
            w = Window(vault_dir=Path(tmp))
            try:
                self.assertEqual(w.tier2b_box.currentIndex(), 0)
                self.assertIn("Lite", w.tier2b_box.currentText())
                w.display_score(0.66, (5, 12), 0.5, score_2a=0.42, score_2b=0.90)
                self.assertIn("2A 42%", w.indicator.text())
                self.assertIn("2B 90%", w.indicator.text())
                self.assertIn("#12", w.indicator.text())
            finally:
                w.close()
