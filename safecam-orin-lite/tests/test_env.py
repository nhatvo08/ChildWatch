import unittest
import torch
from src.ops.lab import device_info, config


class LabTest(unittest.TestCase):
    def test_cuda_inference(self):
        info = device_info()
        self.assertGreater(info["vram_mb"], 0)
        self.assertTrue(torch.cuda.is_available())
        self.assertEqual(info["device"], torch.cuda.get_device_name(0))

    def test_safe_defaults(self):
        self.assertEqual(config()["size"], [672, 384])
        for key, bad in [("audio", True), ("shadow_mode", False),
                         ("fps", 30), ("channels", ["K", "W"]), ("top_k", 12)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                config(**{key: bad})
