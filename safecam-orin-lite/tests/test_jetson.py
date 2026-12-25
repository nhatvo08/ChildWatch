import json
import unittest
from pathlib import Path
import yaml


class JetsonHandoffTests(unittest.TestCase):
    def test_candidate_isolated_and_checked_with_runtime(self):
        from scripts.export_pc import CANDIDATE_OUT,OUT,check,POSE,DYAD,YUNET
        from src.temporal.train import V2
        from src.ingest.manifest import sha
        self.assertNotEqual(OUT,CANDIDATE_OUT)
        bundle = json.loads((CANDIDATE_OUT/"manifest.json").read_text())
        self.assertFalse(bundle["release"])
        self.assertFalse(bundle["comparison"]["locked"])
        self.assertEqual(bundle["report"]["model"],sha(V2))
        self.assertEqual(bundle["comparison"]["model_sha"]["candidate"],sha(V2))
        self.assertEqual(set(bundle["sha256"]),{POSE,DYAD,YUNET})
        sums = (CANDIDATE_OUT/"SHA256SUMS").read_bytes()
        self.assertNotIn(b"\r",sums)
        for name,digest in bundle["sha256"].items():
            self.assertEqual(sha(CANDIDATE_OUT/name),digest)
            self.assertIn(f"{digest}  {name}\n".encode(),sums)
        self.assertNotEqual(sha(OUT/DYAD),sha(CANDIDATE_OUT/DYAD))
        self.assertEqual(sha(CANDIDATE_OUT/"MODEL_CARD.md"),sha(Path("MODEL_CARD.md")))
        results = check(CANDIDATE_OUT,V2)
        self.assertEqual(len(results),6)
        self.assertLess(max(results.values()),1e-4)

    def test_orin_lite_defaults(self):
        from src.ops.compatibility import check_contract
        channels = yaml.safe_load(Path("configs/config.orin_lite.yaml").read_text("utf8"))["pipeline"]["channels"]
        for k in ("fall_rule_F","weapon_W"):
            with self.assertRaises(ValueError):
                check_contract(channels=channels|{k:True})

    def test_benchmark_covers_both_models_and_fall(self):
        report = json.loads(Path("runtime/data-v2/benchmark.json").read_text())
        self.assertEqual(len(report["clips"]),6)
        modes = {(r["model"],r["fall"]) for r in report["clips"]}
        self.assertEqual(modes,{("candidate",True),("candidate",False),("baseline",False)})
        for row in report["clips"]:
            self.assertGreater(row["frames"],10)
            self.assertGreater(row["p95_ms"],0)
            self.assertGreater(row["fps"],0)

    def test_source_index_recreates_frozen_list_without_touching_local_data(self):
        from scripts.restore_pc import records
        from src.ingest.manifest import load
        pairs = records()
        self.assertEqual([r for r,url in pairs],load())
        self.assertEqual(len({url for r,url in pairs}),120)
        self.assertTrue(all(url.startswith("https://") for r,url in pairs))

    def test_legacy_downloader_cannot_overwrite_selection(self):
        from src.ingest.sources import prepare
        with self.assertRaises(ValueError):
            prepare()

    def test_bash_checks_bundles_without_building_on_windows(self):
        import os
        import shutil
        import subprocess
        if os.name!="nt":
            bash = "bash"
        else:
            bash = Path(shutil.which("git")).parents[1]/"bin/bash.exe"
        script = "scripts/02_build_trt_engines.sh"
        subprocess.run([bash,"-n",script],check=True)
        for flag in ("--check","--check-candidate"):
            result = subprocess.run([bash,script,flag],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stdout.count("OK"),3)
        if os.name=="nt":
            for mode in ("--benchmark-25w","--benchmark-candidate-25w"):
                result = subprocess.run([bash,script,mode],capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)
                self.assertIn("destination Jetson",result.stderr)
                self.assertEqual("rwf-air-v2" in result.stdout,"candidate" in mode)
