import json
import unittest
from pathlib import Path


class AblationReportTests(unittest.TestCase):
    def test_ablation_report_structure_and_determinism_metadata(self):
        from scripts.ablation_pc import ABLATION_REPORT
        if not ABLATION_REPORT.is_file():
            self.fail("Chưa có báo cáo runtime/data-v2/ablation_2b.json")
        report = json.loads(ABLATION_REPORT.read_text("utf-8"))
        self.assertEqual(report["seed"], 731)
        self.assertTrue(report["from_scratch"])
        self.assertFalse(report["external_weights"])
        self.assertEqual(report["corpus"]["dhash_leaks"], 0)
        self.assertFalse(report["gate_ablation"]["default_tier2b_enabled"])
        for key in ("A1_gcn_v3", "A2a_videomae_natural", "A2b_vit_seg4_k3",
                    "A2b_vit_seg4_k1", "A3a_fused_videomae", "A3b_fused_vit_seg4_k3",
                    "A4_videomae_masked_bg"):
            self.assertIn(key, report["ablation"])
        for key in ("A1_gcn", "A2a_videomae", "A2b_vit_seg4_k3", "A2b_vit_seg4_k1"):
            lat = report["latency_gtx1650"][key]
            self.assertGreater(lat["mean_ms"], 0)
            self.assertGreater(lat["params"], 1_000_000)
