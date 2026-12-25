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

    def test_tier2b_onnx_bundle_isolated_and_verified(self):
        from scripts.export_pc import TIER2B_OUT, OUT, CANDIDATE_OUT, T2B_VIDEOMAE, T2B_VIT4
        from src.ingest.manifest import sha
        self.assertNotIn(TIER2B_OUT, (OUT, CANDIDATE_OUT))
        manifest = json.loads((TIER2B_OUT / "manifest.json").read_text("utf-8"))
        self.assertFalse(manifest["release"])
        self.assertFalse(manifest["default_tier2b_enabled"])
        self.assertFalse(manifest["external_weights"])
        self.assertEqual(set(manifest["sha256"]), {T2B_VIDEOMAE, T2B_VIT4})
        sums = (TIER2B_OUT / "SHA256SUMS").read_bytes()
        self.assertNotIn(b"\r", sums)
        for name, digest in manifest["sha256"].items():
            self.assertEqual(sha(TIER2B_OUT / name), digest)
            self.assertIn(f"{digest}  {name}\n".encode(), sums)
            self.assertLess(manifest["max_abs_diff"][name], 1e-4)
