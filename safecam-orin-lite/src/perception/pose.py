"""Offline video inputs. Coordinates are pixels in the 672 × 384 image."""
from dataclasses import dataclass

import numpy as np

from src.ops.assets import PRETRAINED, validate
from src.ingest.video import read_video
from ultralytics import YOLO


@dataclass
class Person:
    box: np.ndarray
    confidence: float
    joints: np.ndarray
    track: int = -1


class Pose:
    def __init__(self,device=0):
        self.device = device
        self.model = YOLO(str(validate(PRETRAINED / "yolo26s-pose.pt")), task="pose")

    def __call__(self, frame):
        return self.batch([frame])[0]

    def batch(self, frames):
        if any(frame.shape != (384, 672, 3) for frame in frames):
            raise ValueError("Cần ảnh BGR 672 × 384")
        results = self.model.predict(frames, imgsz=(384, 672), device=self.device, half=False,
                                     conf=0.10, verbose=False, save=False)
        return [self.people(r) for r in results]

    @staticmethod
    def people(result):
        boxes = result.boxes.data.float().cpu().numpy()
        joints = result.keypoints.data.float().cpu().numpy()
        return [Person(row[:4], float(row[4]), k) for row, k in zip(boxes, joints)
                if np.isfinite(k).all() and np.isfinite(row).all()]
