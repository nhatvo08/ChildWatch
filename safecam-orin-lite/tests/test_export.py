import hashlib
import json
import unittest
from pathlib import Path


class ExportTests(unittest.TestCase):
    def test_layout(self):
        for name in ("ingest","perception","temporal","privacy","notify","ops"):
            self.assertTrue((Path("src")/name/"__init__.py").exists(),name)
        for name in ("models/onnx","models/trt","configs/zones","scripts","deploy/systemd",
                     "configs/config.orin_lite.yaml","configs/mediamtx.yml"):
            self.assertTrue(Path(name).exists(),name)

    def test_three_models_and_runtime(self):
        from scripts.export_pc import OUT,check
        manifest = json.loads((OUT/"manifest.json").read_text())
        self.assertEqual(len(manifest["sha256"]),3)
        for file,digest in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((OUT/file).read_bytes()).hexdigest(),digest)
        self.assertLess(max(check().values()),1e-4)

    def test_eof_needs_review_without_training(self):
        from src.temporal.inference import Monitor
        from test_inference import series
        monitor = Monitor(lambda x:.8)
        for t,d in series():
            monitor.tick(t,[d])
            if t>=1:
                break
        event, = monitor.finish()
        self.assertEqual(event.stage,"YELLOW_LOG")
        self.assertIsNone(event.features)
        self.assertFalse(monitor.finish())
