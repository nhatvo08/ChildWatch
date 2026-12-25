"""Offline video inputs. Coordinates are pixels in the 672 × 384 image."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .assets import PRETRAINED, validate
from .lab import config
from ultralytics import YOLO


@dataclass
class Person:
    box: np.ndarray
    confidence: float
    joints: np.ndarray
    track: int = -1


def read_video(path: Path, fps=12):
    size = tuple(config(fps=fps)["size"])
    if not Path(path).is_file():
        raise ValueError("Không tìm thấy video cục bộ")
    reader = cv2.VideoCapture(str(path))
    try:
        rate = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or not 0 < rate <= 1000:
            raise ValueError("Không đọc được tốc độ khung hình")
        index, due, previous = 0, 0.0, -1
        while reader.grab():
            pts = reader.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(pts) or pts <= previous:
                pts = max(index / rate, previous + 1 / rate)
            previous = pts
            index += 1
            if pts + 1e-6 < due:
                continue
            ok, frame = reader.retrieve()
            if not ok:
                raise ValueError("Khung hình bị lỗi")
            due = (int(pts * fps + 1e-6) + 1) / fps
            yield pts, cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        if not index:
            raise ValueError("Video rỗng")
    finally:
        reader.release()


class Pose:
    def __init__(self):
        self.model = YOLO(str(validate(PRETRAINED / "yolo26s-pose.pt")), task="pose")

    def __call__(self, frame):
        return self.batch([frame])[0]

    def batch(self, frames):
        if any(frame.shape != (384, 672, 3) for frame in frames):
            raise ValueError("Cần ảnh BGR 672 × 384")
        results = self.model.predict(frames, imgsz=(384, 672), device=0, half=False,
                                     conf=0.10, verbose=False, save=False)
        return [self.people(r) for r in results]

    @staticmethod
    def people(result):
        boxes = result.boxes.data.float().cpu().numpy()
        joints = result.keypoints.data.float().cpu().numpy()
        return [Person(row[:4], float(row[4]), k) for row, k in zip(boxes, joints)
                if np.isfinite(k).all() and np.isfinite(row).all()]
