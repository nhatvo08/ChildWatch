"""Offline four-engine exercise. No event DB, image export or notification.
Run from the bundle root: .venv/bin/python -m deploy.jetson.check_fp16_clip FILE
"""
import argparse
from collections import defaultdict, deque
import json
import os
from pathlib import Path
import time

import cv2

from backend.app.ai.dyad_tracker import DyadTracker
from backend.app.ai.pipeline import _ModelBackend
from backend.app.ai.privacy_blur import DoubleFaceBlur
from backend.app.core.config import build_runtime_paths, load_app_config


def exercise(backend, path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Cannot read local video")
    start = {k: v.runs for k, v in backend.native.items()}
    privacy = DoubleFaceBlur(native_yunet=backend.native["yunet_mit"],
                             conf_threshold=backend.config.privacy.yunet_conf_min)
    backend.reset_tracking()
    tracker = DyadTracker()
    buffers = defaultdict(lambda: deque(maxlen=16))
    faces = people = processed = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 12
    try:
        for number in range(int(30 * fps)):
            ok, image = cap.read()
            if not ok:
                break
            if number / fps < processed / 12:
                continue
            frame = cv2.resize(image, (672, 384))
            processed += 1
            persons = backend.infer_pose(frame, number / fps)
            if not backend.pose_valid:
                raise RuntimeError("Pose inference failed")
            people += len(persons)
            blurred = privacy.blur_frame(frame, [p.keypoints for p in persons], [p.bbox for p in persons])
            if blurred.fail_closed_triggered:
                raise RuntimeError("Privacy fallback active")
            faces += blurred.yunet_count
            pairs = tracker.update(persons, number / fps)
            active = {p.pair_id for p in pairs}
            for pid in buffers.keys() - active:
                del buffers[pid]
            for pair in pairs:
                pid = pair.pair_id
                box = tracker.get_pair_roi_bbox(pid, 672, 384)
                if not box:
                    continue
                x, y, right, bottom = box
                crop = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2RGB)
                buffers[pid].append(cv2.resize(crop, (224, 224)))
                if len(buffers[pid]) < 16:
                    continue
                backend.score_dyad(pid, tracker.get_dyad_tensor(pid), list(buffers[pid]),
                                   pair.occlusion_ratio, 0, number / fps)
                if not backend._tier2b_sem.acquire(timeout=30):
                    raise TimeoutError("Video worker timed out")
                backend._tier2b_sem.release()
                if pid not in backend.completed(time.monotonic()):
                    raise RuntimeError("No fused result from video worker")
                counts = {k: v.runs - start[k] for k, v in backend.native.items()}
                if len(counts) != 4 or not all(counts.values()) or any(s.errors for s in backend.native.values()):
                    raise RuntimeError(f"Incomplete TensorRT exercise: {counts}")
                return dict(frames=processed, person_detections=people, face_detections=faces, runs=counts)
    finally:
        cap.release()
    raise RuntimeError("No sustained pair in first 30 seconds. Use a permitted clip with two people.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    args = parser.parse_args()
    path = args.clip.resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        parser.error("Provide a local video")
    os.environ["CHILDWATCH_TRT_REQUIRED"] = "1"
    config = load_app_config()
    backend = _ModelBackend(config, build_runtime_paths(config))
    for i in range(3):
        print(json.dumps({"round": i + 1, **exercise(backend, path)}), flush=True)
    print(json.dumps({k: v.evidence() for k, v in backend.native.items()}))


if __name__ == "__main__":
    main()
