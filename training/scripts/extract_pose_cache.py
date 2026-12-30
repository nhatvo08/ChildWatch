"""Extract 17-joint YOLO26s-pose (672x384) DyadTube caches (.npz) for Tier 2A & 2B.

Reads datasets/dataset_manifest.json, streams each video (releasing cv2.VideoCapture
immediately), runs YOLO26s-pose in FP16 batches, pairs persons via canonical
DyadTracker(min_id, max_id), and writes resumable .npz caches into datasets/pose_cache/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["HF_HOME"] = str(REPO_ROOT / ".cache" / "huggingface")
os.environ["TORCH_HOME"] = str(REPO_ROOT / ".cache" / "torch")

from backend.app.ai.dyad_tracker import DyadTracker, PersonPose  # noqa: E402
from backend.app.ai.pipeline import _supports_fast_torch_fp16  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
POSE_CACHE_DIR = DATASETS_DIR / "pose_cache"
DEFAULT_WEIGHTS = REPO_ROOT / "models" / "yolo26s-pose.pt"
TARGET_FRAMES = 38  # 3.2s @ 12 FPS
INPUT_W, INPUT_H = 672, 384


def _read_sampled_frames(video_path: Path, num_frames: int = TARGET_FRAMES) -> list[np.ndarray]:
    """Stream video and sample up to `num_frames` resized to 672x384 (16:9 no-letterbox)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []
    frames: list[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total >= num_frames:
            indices = set(np.linspace(0, total - 1, num=num_frames, dtype=int).tolist())
            idx = 0
            while len(frames) < num_frames:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if idx in indices:
                    frames.append(cv2.resize(fr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR))
                idx += 1
        else:
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                frames.append(cv2.resize(fr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR))
                if len(frames) >= num_frames * 2:
                    break
            if len(frames) > num_frames:
                sel = np.linspace(0, len(frames) - 1, num=num_frames, dtype=int)
                frames = [frames[int(i)] for i in sel]
    finally:
        cap.release()
    return frames


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


class _SimpleIoUTracker:
    """Fast deterministic IoU tracker per clip for offline pose cache extraction."""

    def __init__(self, iou_thresh: float = 0.25) -> None:
        self.iou_thresh = iou_thresh
        self._next_id = 1
        self._prev: dict[int, tuple[float, float, float, float]] = {}

    def assign(self, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        assigned: list[int] = [-1] * len(boxes)
        used_prev: set[int] = set()
        for idx, box in enumerate(boxes):
            best_tid = -1
            best_iou = self.iou_thresh
            for tid, prev_box in self._prev.items():
                if tid in used_prev:
                    continue
                score = _box_iou_xyxy(box, prev_box)
                if score > best_iou:
                    best_iou = score
                    best_tid = tid
            if best_tid != -1:
                assigned[idx] = best_tid
                used_prev.add(best_tid)
            else:
                assigned[idx] = self._next_id
                self._next_id += 1
        self._prev = {assigned[i]: boxes[i] for i in range(len(boxes))}
        return assigned


def extract_clip_dyad(
    yolo_model: Any,
    video_path: Path,
    batch_size: int,
    use_half: bool,
    device: str,
) -> tuple[np.ndarray, float, bool, np.ndarray]:
    """Extract (3, 38, 17, 2) tensor, mean_occlusion, has_pair, and normalized union ROI."""
    frames = _read_sampled_frames(video_path, TARGET_FRAMES)
    if not frames:
        return (
            np.zeros((3, TARGET_FRAMES, 17, 2), dtype=np.float32),
            1.0,
            False,
            np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        )

    iou_tracker = _SimpleIoUTracker()
    dyad_tracker = DyadTracker(fps=12, window_sec=3.2, top_k_pairs=12)
    pair_scores_acc: dict[tuple[int, int], float] = {}
    single_fallback_frames: list[np.ndarray] = []
    roi_boxes: list[tuple[float, float, float, float]] = []

    frame_idx = 0
    for start in range(0, len(frames), batch_size):
        chunk = frames[start : start + batch_size]
        results = yolo_model.predict(
            chunk,
            imgsz=(INPUT_H, INPUT_W),
            half=use_half,
            device=device,
            verbose=False,
            conf=0.20,
        )
        for res in results:
            t_sec = frame_idx / 12.0
            frame_idx += 1
            boxes_obj = res.boxes
            kpts_obj = res.keypoints
            if boxes_obj is None or len(boxes_obj) == 0:
                continue

            xyxy = boxes_obj.xyxy.cpu().numpy()
            kpts_arr = (
                kpts_obj.data.cpu().numpy()
                if kpts_obj is not None and kpts_obj.data is not None
                else np.zeros((len(xyxy), 17, 3), dtype=np.float32)
            )
            box_tuples = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in xyxy]
            tids = iou_tracker.assign(box_tuples)

            persons = [
                PersonPose(
                    track_id=tids[i],
                    bbox=box_tuples[i],
                    keypoints=kpts_arr[i].astype(np.float32) if i < len(kpts_arr) else np.zeros((17, 3), dtype=np.float32),
                    timestamp_sec=t_sec,
                )
                for i in range(len(box_tuples))
            ]

            pairs = dyad_tracker.update(persons, timestamp_sec=t_sec)
            if pairs:
                top = pairs[0]
                pair_scores_acc[top.pair_id] = pair_scores_acc.get(top.pair_id, 0.0) + top.priority_score
                roi_boxes.append(top.union_bbox)
            elif persons:
                # Fallback single-person normalized skeleton if only 1 person visible
                p0 = persons[0]
                arr = np.zeros((2, 17, 3), dtype=np.float32)
                cx = 0.5 * (p0.bbox[0] + p0.bbox[2])
                cy = 0.5 * (p0.bbox[1] + p0.bbox[3])
                sc = max(16.0, 0.35 * (p0.bbox[3] - p0.bbox[1]))
                arr[0, :, 0] = (p0.keypoints[:, 0] - cx) / sc
                arr[0, :, 1] = (p0.keypoints[:, 1] - cy) / sc
                arr[0, :, 2] = np.clip(p0.keypoints[:, 2], 0.0, 1.0)
                single_fallback_frames.append(arr)
                roi_boxes.append(p0.bbox)

    if pair_scores_acc:
        best_pair = max(pair_scores_acc.items(), key=lambda kv: kv[1])[0]
        tensor = dyad_tracker.get_dyad_tensor(best_pair)
        occ = dyad_tracker.get_mean_occlusion(best_pair)
        has_pair = True
        if tensor is None:
            tensor = np.zeros((3, TARGET_FRAMES, 17, 2), dtype=np.float32)
            has_pair = False
    elif single_fallback_frames:
        seq = np.stack(single_fallback_frames[:TARGET_FRAMES], axis=0)
        if seq.shape[0] < TARGET_FRAMES:
            pad = np.repeat(seq[-1:], TARGET_FRAMES - seq.shape[0], axis=0)
            seq = np.concatenate([seq, pad], axis=0)
        tensor = np.transpose(seq, (3, 0, 2, 1)).astype(np.float32)
        occ = float(np.mean(tensor[2, :, :, 0] < 0.25))
        has_pair = False
    else:
        tensor = np.zeros((3, TARGET_FRAMES, 17, 2), dtype=np.float32)
        occ = 1.0
        has_pair = False

    if roi_boxes:
        xs1 = [b[0] for b in roi_boxes]
        ys1 = [b[1] for b in roi_boxes]
        xs2 = [b[2] for b in roi_boxes]
        ys2 = [b[3] for b in roi_boxes]
        x1 = float(np.percentile(xs1, 15))
        y1 = float(np.percentile(ys1, 15))
        x2 = float(np.percentile(xs2, 85))
        y2 = float(np.percentile(ys2, 85))
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        # Expand +25% margin as specified for Tier 2B ROI
        nx1 = max(0.0, (x1 - 0.25 * bw) / INPUT_W)
        ny1 = max(0.0, (y1 - 0.25 * bh) / INPUT_H)
        nx2 = min(1.0, (x2 + 0.25 * bw) / INPUT_W)
        ny2 = min(1.0, (y2 + 0.25 * bh) / INPUT_H)
        roi_norm = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
    else:
        roi_norm = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)

    return tensor, round(float(occ), 4), has_pair, roi_norm


def resolve_device(device_arg: str) -> tuple[str, bool]:
    """Select inference device and enable FP16 only on GPUs with native Tensor Cores."""
    if device_arg == "cpu":
        return "cpu", False
    if torch.cuda.is_available():
        return "0", bool(_supports_fast_torch_fp16())
    return "cpu", False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract YOLO26s-pose DyadTube caches (.npz).")
    parser.add_argument("--manifest", type=str, default=str(DATASETS_DIR / "dataset_manifest.json"))
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--max-clips", type=int, default=0, help="Optional cap for smoke testing (0=all).")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing .npz cache files instead of skipping.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"[ERROR] Missing dataset manifest: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = [
        c
        for c in manifest.get("clips", [])
        if c.get("split") in ("train", "val", "locked_test", "cross_test")
    ]
    if args.max_clips > 0:
        clips = clips[: args.max_clips]

    POSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device, use_half = resolve_device(args.device)

    # Reduce batch size automatically on <=4.5GB VRAM GPUs (e.g. GTX 1650)
    batch_size = int(args.batch_size)
    if device != "cpu":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb < 5.0 and batch_size > 8:
            batch_size = 8

    from ultralytics import YOLO

    weights_path = Path(args.weights)
    yolo_model = YOLO(str(weights_path if weights_path.is_file() else "yolo26s-pose.pt"))

    total = len(clips)
    cached_skip = 0
    extracted = 0
    pair_hits = 0
    t0 = time.monotonic()

    print(
        f"[POSE CACHE] Starting extraction for {total} clips | device={device} half={use_half} "
        f"imgsz=({INPUT_H},{INPUT_W}) batch={batch_size} force={args.force}"
    )
    for idx, clip in enumerate(clips, start=1):
        clip_id = str(clip["clip_id"])
        out_npz = POSE_CACHE_DIR / f"{clip_id}.npz"
        if not args.force and out_npz.is_file() and out_npz.stat().st_size > 200:
            cached_skip += 1
            continue

        video_path = REPO_ROOT / clip["relative_path"]
        tensor, occ, has_pair, roi_norm = extract_clip_dyad(
            yolo_model=yolo_model,
            video_path=video_path,
            batch_size=batch_size,
            use_half=use_half,
            device=device,
        )
        np.savez_compressed(
            out_npz,
            tensor=tensor.astype(np.float16),
            occlusion=np.float32(occ),
            has_pair=np.bool_(has_pair),
            roi_norm=roi_norm.astype(np.float32),
            label=np.int64(clip["label"]),
            split=np.str_(clip["split"]),
            dataset_id=np.str_(clip["dataset_id"]),
        )
        extracted += 1
        if has_pair:
            pair_hits += 1

        if idx % 100 == 0 or idx == total:
            elapsed = time.monotonic() - t0
            rate = max(1e-3, extracted / max(1e-3, elapsed))
            print(
                f"[POSE CACHE] {idx}/{total} | extracted={extracted} skipped={cached_skip} "
                f"pair_hits={pair_hits} | {rate:.2f} clips/s"
            )

    summary = {
        "total_clips": total,
        "extracted_now": extracted,
        "already_cached": cached_skip,
        "pair_hits_now": pair_hits,
        "imgsz": [INPUT_H, INPUT_W],
        "use_half": bool(use_half),
        "force": bool(args.force),
        "cache_dir": str(POSE_CACHE_DIR.relative_to(REPO_ROOT)).replace("\\", "/"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    (REPO_ROOT / "runtime").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "runtime" / "pose_cache_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Pose cache extraction finished: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
