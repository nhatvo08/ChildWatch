import tempfile
import unittest
from pathlib import Path


class AssetTests(unittest.TestCase):
    def test_damaged_file_is_rejected_before_loading_weights(self):
        from src.ops.assets import validate
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "yolo26s-pose.pt"
            model.write_bytes(b"interrupted download")
            with self.assertRaises(ValueError):
                validate(model)

    def test_pc_weights_match_published_assets(self):
        from src.ops.assets import validate, PRETRAINED
        for filename in ("yolo26s-pose.pt", "yunet_mit.onnx"):
            self.assertEqual(validate(PRETRAINED / filename).name, filename)
