import unittest
from pathlib import Path
import numpy as np


class PoseTest(unittest.TestCase):
    def test_real_clip(self):
        from src.perception.pose import Pose, read_video
        path = Path("datasets/raw/violence-detection-dataset/non-violent/cam1/1.mp4")
        clip = read_video(path)
        start, frame = next(clip)
        second, _ = next(clip)
        self.assertEqual(start, 0)
        self.assertAlmostEqual(second, 1/12, delta=.05)
        self.assertEqual(frame.shape, (384, 672, 3))
        detections = Pose()(frame)
        self.assertGreaterEqual(len(detections), 2)
        self.assertEqual(detections[0].joints.shape, (17, 3))
        self.assertTrue(np.isfinite(detections[0].joints).all())
        self.assertFalse(Pose()(np.zeros_like(frame)))

    def test_invalid_input(self):
        from src.perception.pose import read_video
        with self.assertRaises(ValueError):
            next(read_video(Path("no-such.mp4")))
