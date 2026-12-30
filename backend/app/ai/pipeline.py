"""1-Camera Edge AI Pipeline Worker for ChildWatch (Full Config A).

Implements Tier 0-3 runtime:
  - Tier 0: RTSP / Webcam / Video File capture, adaptive 1 FPS <-> 12 FPS,
    Tamper Detection, 30s Heartbeat telemetry.
  - Tier 1: Pose (YOLO26s-pose ONNX/PT when present, else lightweight motion
    fallback in Smoke-Test mode) + DyadTracker(min_id, max_id) + Zone Mask.
  - Tier 2: Dual-Stream (DyadGCN-Lite ONNX + VideoMAE-v2-Small ONNX with
    Semaphore=1 + Occlusion-Gated Fusion) when exported weights exist;
    explicitly flagged Smoke-Test Fallback mode when weights are not yet built.
  - Tier 3: Co-Walking Veto (1.5s, cosine >= 0.70) + Channel F Fall rule +
    Fast-Path 3 blurred keyframes < 150 KB (<= 3.0s) + Low-priority Async MP4.
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import re
import subprocess
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np
import psutil

from backend.app.ai.zones import ZoneMonitor, foot
from backend.app.ai.temporal import Evidence, Observations, fused_probability
from backend.app.ai.co_walking_veto import CoWalkingVeto
from backend.app.ai.dyad_tracker import DyadTracker, PersonPose
from backend.app.ai.privacy_blur import DoubleFaceBlur, encode_keyframe_jpeg
from backend.app.core.config import (
    AppConfig,
    RuntimePaths,
    ZoneMaskConfig,
    resolve_safe_path,
)
from backend.app.core.db import EventDatabase
from backend.app.core.notifier import AlertNotifier
from backend.app.core.models import (
    AlertLevel,
    BehaviorLikelihood,
    DeviceHealth,
    EventKind,
    EventPrivacy,
    EventRecord,
    EventReview,
    EventScores,
    EventTimestamps,
    FrameFitMode,
    LiveTelemetryFrame,
    SceneState,
    StreamSourceType,
)

VIDEO_SUFFIXES: tuple[str, ...] = (".mp4", ".avi", ".mkv", ".mov", ".webm")
RTSP_SCHEME_RE = re.compile(r"^rtsp://[^\s]{3,500}$", re.IGNORECASE)
RTSP_CRED_RE = re.compile(r"^(rtsp://)([^:/@\s]+):([^@\s]+)@", re.IGNORECASE)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1, 1)
_VMAE_NORM_LUT = (
    (np.arange(256, dtype=np.float32)[None, :] / 255.0 - IMAGENET_MEAN.reshape(3, 1))
    / IMAGENET_STD.reshape(3, 1)
).astype(np.float32)
# 3-channel LUTs for OpenCV SIMD cv2.LUT (shape (1, 256, 3), float32)
_VMAE_LUT_BGR = np.ascontiguousarray(_VMAE_NORM_LUT[::-1].T.reshape(1, 256, 3))
_VMAE_LUT_RGB = np.ascontiguousarray(_VMAE_NORM_LUT.T.reshape(1, 256, 3))
MOTION_GATE_W = 168
MOTION_GATE_H = 96
RateState = Literal["HIBERNATE", "SINGLE_CRUISE", "ACTIVE", "COOLDOWN"]


def prepare_tier2b_clip_into(
    frames_16: Sequence[np.ndarray],
    out_buf: np.ndarray,
    *,
    bgr_input: bool = True,
    scratch_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Fill a preallocated C-contiguous (1, 3, 16, 224, 224) float32 buffer via OpenCV LUT + split.

    When `bgr_input=True` (default from `_pair_roi_ring`), maps BGR -> RGB directly into
    `out_buf` with zero intermediate stacked/transposed allocations (~50-60 MB saved per inference).
    """
    if len(frames_16) < 16:
        raise ValueError("frames_16 must contain at least 16 frames")
    if out_buf.shape != (1, 3, 16, 224, 224) or out_buf.dtype != np.float32 or not out_buf.flags.c_contiguous:
        raise ValueError("out_buf must be a C-contiguous float32 array of shape (1, 3, 16, 224, 224)")
    tmp = (
        scratch_f32
        if (scratch_f32 is not None and scratch_f32.shape == (224, 224, 3) and scratch_f32.dtype == np.float32)
        else np.empty((224, 224, 3), dtype=np.float32)
    )
    lut3 = _VMAE_LUT_BGR if bgr_input else _VMAE_LUT_RGB
    out_r, out_g, out_b = out_buf[0, 0], out_buf[0, 1], out_buf[0, 2]
    if bgr_input:
        for idx, fr in enumerate(frames_16[-16:]):
            cv2.LUT(fr, lut3, dst=tmp)
            cv2.split(tmp, [out_b[idx], out_g[idx], out_r[idx]])
    else:
        for idx, fr in enumerate(frames_16[-16:]):
            cv2.LUT(fr, lut3, dst=tmp)
            cv2.split(tmp, [out_r[idx], out_g[idx], out_b[idx]])
    return out_buf


@dataclass(frozen=True, slots=True)
class MotionGateResult:
    """Lightweight 168x96 motion gate result (zone guard band + full watch mask)."""

    zone_motion_hit: bool
    scene_motion_hit: bool
    zone_ratio: float
    scene_ratio: float
    motion_energy: float


@dataclass(slots=True)
class _PendingPairState:
    """Separates live VideoMAE/fusion scores from peak alert scores across a 1.5s veto window."""

    latest_s2a: float
    latest_s2b: float
    latest_fused: float
    peak_s2a: float
    peak_s2b: float
    peak_fused: float
    last_mono: float
    first_pose_time: float
    corner_seen: bool = False


@dataclass(frozen=True, slots=True)
class _Tier3StepResult:
    """Aggregated Tier 3 evaluation result for a single frame."""

    alert_level: AlertLevel
    triggered_kind: EventKind | None
    triggered_pair_id: tuple[int, int] | None
    trigger_time: float
    top_scores: EventScores
    top_mean_cos: float
    best_observed_fusion: float | None


class LatestFrameSlot:
    """Single-slot lock-guarded handoff from _FrameGrabber to AI Worker (zero frame copies)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.frame_seq: int = 0
        self.captured_at: float = 0.0
        self.captured_mono: float = 0.0
        self.eof_or_error: bool = False
        self.consecutive_errors: int = 0

    def put(self, frame: np.ndarray, captured_at: float, captured_mono: float) -> int:
        with self._lock:
            self.frame = frame
            self.frame_seq += 1
            self.captured_at = captured_at
            self.captured_mono = captured_mono
            self.eof_or_error = False
            self.consecutive_errors = 0
            return self.frame_seq

    def mark_error(self, eof: bool = False) -> int:
        with self._lock:
            self.consecutive_errors += 1
            if eof or self.consecutive_errors >= 20:
                self.eof_or_error = True
            return self.consecutive_errors

    def get(self) -> tuple[np.ndarray | None, int, float, float, bool, int]:
        with self._lock:
            return (
                self.frame,
                self.frame_seq,
                self.captured_at,
                self.captured_mono,
                self.eof_or_error,
                self.consecutive_errors,
            )


class _FrameGrabber:
    """Ultra-lightweight reader thread for realtime rtsp/webcam sources (ONLY cap.read())."""

    def __init__(
        self,
        open_capture_fn: Any,
        capture_target: int | str,
        source_type: StreamSourceType,
        slot: LatestFrameSlot,
    ) -> None:
        self._open_capture_fn = open_capture_fn
        self._capture_target = capture_target
        self._source_type = source_type
        self.slot = slot
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._loop,
            name="childwatch-cam1-grabber",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        try:
            cap = self._open_capture_fn(self._capture_target, self._source_type)
            if cap is None or not cap.isOpened():
                self.slot.mark_error(eof=True)
                return
            while not self._stop_event.is_set():
                ok, raw_frame = cap.read()
                captured_at = time.time()
                captured_mono = time.monotonic()
                if ok and raw_frame is not None:
                    self.slot.put(raw_frame, captured_at, captured_mono)
                else:
                    errs = self.slot.mark_error(eof=False)
                    if errs >= 20:
                        self.slot.mark_error(eof=True)
                        break
                    if self._stop_event.wait(timeout=0.05):
                        break
        except Exception:
            self.slot.mark_error(eof=True)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass


class _EvidenceRingView:
    """Zero-copy view over `Evidence.ring` keeping backward compatibility without a duplicate deque."""

    def __init__(self, worker: CameraPipelineWorker) -> None:
        self._worker = worker
        self._synth_idx = 0

    def append(self, frame: np.ndarray) -> None:
        fps = max(1.0, float(self._worker.config.camera.fps))
        ts = -1000.0 + (self._synth_idx / fps)
        self._synth_idx += 1
        self._worker.evidence.ring.append((ts, frame))

    def clear(self) -> None:
        self._synth_idx = 0
        self._worker.evidence.ring.clear()

    def __len__(self) -> int:
        return len(self._worker.evidence.ring)

    def __iter__(self):
        return (frame for _, frame in self._worker.evidence.ring)


def mask_source_uri(uri: str) -> str:
    """Mask embedded credentials in RTSP URIs before returning to API/logs."""
    return RTSP_CRED_RE.sub(r"\1\2:***@", uri.strip())


def detect_static_black_bar_crop(
    frame: np.ndarray,
    dark_mean_thresh: float = 12.0,
    dark_std_thresh: float = 8.0,
    min_bar_fraction: float = 0.14,
) -> tuple[int, int, int, int]:
    """Detect static letterbox/pillarbox black bars on a video frame as (y1, y2, x1, x2)."""
    h, w = frame.shape[:2]
    if h < 64 or w < 64:
        return (0, h, 0, w)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Skip uniformly dark fade-in frames so we never collapse the active crop.
    if float(np.mean(gray)) < 18.0:
        return (0, h, 0, w)

    y1, y2, x1, x2 = 0, h, 0, w
    row_means = gray.mean(axis=1)
    row_stds = gray.std(axis=1)
    row_active = np.where((row_means > dark_mean_thresh) | (row_stds > dark_std_thresh))[0]
    if len(row_active) >= 48:
        cy1, cy2 = int(row_active[0]), int(row_active[-1]) + 1
        removed_h = h - (cy2 - cy1)
        if removed_h >= int(h * min_bar_fraction) and (cy2 - cy1) >= 48:
            y1, y2 = cy1, cy2

    sub_gray = gray[y1:y2, :]
    col_means = sub_gray.mean(axis=0)
    col_stds = sub_gray.std(axis=0)
    col_active = np.where((col_means > dark_mean_thresh) | (col_stds > dark_std_thresh))[0]
    if len(col_active) >= 48:
        cx1, cx2 = int(col_active[0]), int(col_active[-1]) + 1
        removed_w = w - (cx2 - cx1)
        if removed_w >= int(w * min_bar_fraction) and (cx2 - cx1) >= 48:
            x1, x2 = cx1, cx2

    return (y1, y2, x1, x2)


def fit_frame_letterbox(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    aspect_tol: float = 0.05,
) -> np.ndarray:
    """Resize frame to (target_w, target_h) preserving aspect ratio via letterbox when non-16:9."""
    fh, fw = frame.shape[:2]
    if fw == target_w and fh == target_h:
        return frame
    src_ar = float(fw) / float(max(1, fh))
    dst_ar = float(target_w) / float(max(1, target_h))
    if abs(src_ar - dst_ar) / dst_ar <= aspect_tol:
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    scale = min(float(target_w) / float(max(1, fw)), float(target_h) / float(max(1, fh)))
    nw = max(2, min(target_w, int(round(fw * scale))))
    nh = max(2, min(target_h, int(round(fh * scale))))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    dx = (target_w - nw) // 2
    dy = (target_h - nh) // 2
    canvas[dy : dy + nh, dx : dx + nw] = resized
    return canvas


def compute_behavior_likelihood(
    fusion_score: float | None,
    alert_level: AlertLevel,
    active_pairs: int,
    mean_cosine: float = 0.0,
    yellow_threshold: float = 0.52,
    red_threshold: float = 0.86,
) -> BehaviorLikelihood:
    """Derive honest 4-band likelihood distribution from real fusion score, veto cosine, and thresholds."""
    y = float(np.clip(yellow_threshold, 0.05, 0.90))
    r = float(np.clip(max(red_threshold, y + 0.05), 0.10, 0.98))

    if alert_level == "NORMAL" and active_pairs <= 0 and (fusion_score is None or fusion_score <= 0.01):
        return BehaviorLikelihood(
            violence=0.0,
            possible=0.0,
            playful=0.0,
            normal=1.0,
            yellow_threshold=round(y, 4),
            red_threshold=round(r, 4),
            dominant="normal",
        )

    s = float(np.clip(fusion_score if fusion_score is not None else 0.0, 0.0, 1.0))
    cos_pos = float(np.clip(mean_cosine, 0.0, 1.0))

    if alert_level == "PLAY_VETOED":
        play_w = 0.65 + 0.18 * cos_pos
        norm_w = max(0.08, (1.0 - s) * 0.45)
        poss_w = 0.10
        viol_w = min(0.06, s * 0.08)
    elif alert_level == "RED_CONFIRMED":
        s_eff = max(s, r)
        tail = (s_eff - r) / max(0.02, 1.0 - r)
        viol_w = 0.72 + 0.23 * tail
        poss_w = 0.18 * (1.0 - 0.5 * tail)
        play_w = 0.03
        norm_w = 0.02
    else:
        norm_w = max(0.0, 1.0 - s / y) ** 1.2 + 0.08 * max(0.0, 1.0 - s)
        play_w = (
            (0.12 + 0.38 * cos_pos) * max(0.0, 1.0 - max(0.0, s - y) / max(0.05, r - y))
            if active_pairs > 0
            else 0.0
        )
        mid = 0.5 * (y + r)
        half_span = max(0.10, 0.55 * (r - y))
        poss_w = 0.85 * float(np.exp(-(((s - mid) / half_span) ** 2))) if s > 0.08 else 0.0
        if s < y * 0.5:
            viol_w = 0.0
        elif s < r:
            viol_w = 0.75 * (((s - y * 0.5) / max(0.05, r - y * 0.5)) ** 2.2)
        else:
            viol_w = 0.85 + 0.65 * ((s - r) / max(0.02, 1.0 - r))

    total = max(1e-6, norm_w + play_w + poss_w + viol_w)
    v = round(viol_w / total, 4)
    p = round(poss_w / total, 4)
    pl = round(play_w / total, 4)
    n = round(max(0.0, 1.0 - v - p - pl), 4)
    best_label = max(
        (("violence", v), ("possible", p), ("playful", pl), ("normal", n)),
        key=lambda item: item[1],
    )[0]
    return BehaviorLikelihood(
        violence=v,
        possible=p,
        playful=pl,
        normal=n,
        yellow_threshold=round(y, 4),
        red_threshold=round(r, 4),
        dominant=best_label,
    )


def draw_live_overlay(
    frame: np.ndarray,
    persons: list[PersonPose],
    pairs: list[Any],
    alert_level: AlertLevel,
) -> np.ndarray:
    """Draw clean debug overlays on a live MJPEG copy (never written to saved evidence)."""
    out = frame.copy()
    for p in persons:
        x1, y1, x2, y2 = (int(round(v)) for v in p.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (120, 185, 80), 1, cv2.LINE_AA)
        cv2.putText(
            out,
            f"#{p.track_id}",
            (x1 + 2, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 245, 215),
            1,
            cv2.LINE_AA,
        )
    pair_color = (60, 75, 220) if alert_level == "RED_CONFIRMED" else (
        (40, 175, 240) if alert_level in ("YELLOW_REVIEW", "YELLOW_WATCH") else (195, 195, 90)
    )
    for pair in pairs[:3]:
        (ax, ay), (bx, by) = pair.centroids
        cv2.line(out, (int(ax), int(ay)), (int(bx), int(by)), pair_color, 2, cv2.LINE_AA)
        ux1, uy1, ux2, uy2 = (int(round(v)) for v in pair.union_bbox)
        cv2.rectangle(out, (ux1, uy1), (ux2, uy2), pair_color, 1, cv2.LINE_AA)
    return out


def build_nvdec_gstreamer_pipeline(rtsp_uri: str, width: int = 672, height: int = 384) -> str:
    """Build a Jetson hardware NVDEC GStreamer pipeline for RTSP TCP H.264 ingestion."""
    safe_uri = rtsp_uri.strip()
    if not RTSP_SCHEME_RE.match(safe_uri) or any(ch in safe_uri for ch in ('"', "'", "!", "\n", "\r")):
        raise ValueError("Unsafe RTSP URI for GStreamer pipeline.")
    return (
        f"rtspsrc location={safe_uri} protocols=tcp latency=100 drop-on-latency=true ! "
        "rtph264depay ! h264parse ! nvv4l2decoder ! "
        f"nvvidconv ! video/x-raw,width={int(width)},height={int(height)},format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink drop=1 sync=false max-buffers=1"
    )


def _supports_fast_torch_fp16(
    device_name: str | None = None,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True only on GPUs with native Tensor Core FP16 acceleration (excludes GTX 16xx)."""
    override = os.environ.get("CHILDWATCH_POSE_FP16", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False

    if capability is None or device_name is None:
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            if capability is None:
                capability = tuple(int(v) for v in torch.cuda.get_device_capability(0))
            if device_name is None:
                device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            return False

    major, minor = int(capability[0]), int(capability[1])
    name_upper = str(device_name).upper()
    if any(tag in name_upper for tag in ("GTX 16", "1650", "1660", "1630")):
        return False
    return major >= 8 or (major == 7 and minor >= 5)


def decode_pose_onnx(
    raw_output: np.ndarray,
    frame_w: int,
    frame_h: int,
    input_w: int = 672,
    input_h: int = 384,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> tuple[list[tuple[float, float, float, float]], list[np.ndarray]]:
    """Decode standard YOLO-pose ONNX output [1, 56, N] without PyTorch/Ultralytics."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        return [], []
    if arr.shape[0] == 56 and arr.shape[1] != 56:
        preds = arr.T  # (N, 56)
    elif arr.shape[1] == 56:
        preds = arr
    else:
        return [], []

    scores = preds[:, 4]
    keep_mask = scores >= float(conf_thresh)
    if not np.any(keep_mask):
        return [], []

    kept = preds[keep_mask]
    kept_scores = scores[keep_mask]
    same_size = frame_w == input_w and frame_h == input_h
    if same_size:
        cx = kept[:, 0]
        cy = kept[:, 1]
        bw = kept[:, 2]
        bh = kept[:, 3]
    else:
        scale_x = float(frame_w) / float(max(1, input_w))
        scale_y = float(frame_h) / float(max(1, input_h))
        cx = kept[:, 0] * scale_x
        cy = kept[:, 1] * scale_y
        bw = kept[:, 2] * scale_x
        bh = kept[:, 3] * scale_y

    half_w = 0.5 * bw
    half_h = 0.5 * bh
    x1 = np.clip(cx - half_w, 0.0, float(frame_w))
    y1 = np.clip(cy - half_h, 0.0, float(frame_h))
    x2 = np.clip(cx + half_w, 0.0, float(frame_w))
    y2 = np.clip(cy + half_h, 0.0, float(frame_h))

    boxes_xywh = np.column_stack(
        (x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1))
    ).tolist()
    nms_indices = cv2.dnn.NMSBoxes(
        boxes_xywh,
        kept_scores.tolist(),
        float(conf_thresh),
        float(iou_thresh),
    )
    if len(nms_indices) == 0:
        return [], []

    out_boxes: list[tuple[float, float, float, float]] = []
    out_kpts: list[np.ndarray] = []
    for raw_idx in np.asarray(nms_indices).reshape(-1):
        idx = int(raw_idx)
        out_boxes.append((float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])))
        kp = kept[idx, 5:].reshape(17, 3).copy()
        if same_size:
            np.clip(kp[:, 0], 0.0, float(frame_w), out=kp[:, 0])
            np.clip(kp[:, 1], 0.0, float(frame_h), out=kp[:, 1])
        else:
            kp[:, 0] = np.clip(kp[:, 0] * scale_x, 0.0, float(frame_w))
            kp[:, 1] = np.clip(kp[:, 1] * scale_y, 0.0, float(frame_h))
        out_kpts.append(kp)
    return out_boxes, out_kpts


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _lower_current_process_or_thread_priority() -> None:
    """Apply cross-platform low CPU priority for background MP4 encoding."""
    try:
        if os.name == "nt":
            psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(15)
    except Exception:
        return


def _resolve_ffmpeg_exe() -> str | None:
    """Locate bundled imageio-ffmpeg or system ffmpeg binary for browser-playable H.264 MP4."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:
        pass
    import shutil

    return shutil.which("ffmpeg")


def _encode_mp4_worker(
    frames: list[np.ndarray],
    output_path: Path,
    fps: float,
    event_id: str,
    db: EventDatabase,
    on_updated: Any | None = None,
    full: bool = True,
    timing: dict | None = None,
) -> None:
    """Background low-priority worker encoding browser-playable H.264 (yuv420p + faststart) MP4."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not frames:
            updated = db.update_clip_state(event_id, "failed", None)
            if on_updated and updated is not None:
                on_updated(updated)
            return

        h, w = frames[0].shape[:2]
        # Ensure even dimensions required by yuv420p H.264
        ew = w - (w % 2)
        eh = h - (h % 2)
        safe_fps = max(1.0, float(fps))
        ffmpeg_exe = _resolve_ffmpeg_exe()
        encoded_ok = False

        vfr = []
        if timing:
            # Preserve the real spacing through 1 -> 12 fps transitions without frame duplication.
            pts = timing["pts"]
            last_ms = max(1, round(len(frames) / fps * 1000) - pts[-1])
            def timestamp_expr(lo, hi):
                # Keep filter parser depth logarithmic even for a full clip.
                if hi - lo == 1:
                    return str(pts[lo])
                mid = (lo + hi) // 2
                return f"if(lt(N,{mid}),{timestamp_expr(lo, mid)},{timestamp_expr(mid, hi)})"

            steps = timestamp_expr(0, len(pts))
            # Older JetPack FFmpeg uses -vsync. Recent binaries removed it.
            version = subprocess.check_output([ffmpeg_exe, "-version"], timeout=4).splitlines()[0]
            major = re.search(rb"version (\d+)", version)
            sync = "-vsync" if major and int(major[1]) < 6 else "-fps_mode"
            vfr = ["-vf", f"settb=1/1000,setpts='{steps}'", sync, "vfr", "-enc_time_base", "1:1000"]
        if ffmpeg_exe:
            cmd = [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{ew}x{eh}",
                "-r",
                f"1000/{last_ms}" if timing else f"{safe_fps:.5f}",
                "-i",
                "-",
                "-an",
                *vfr,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "2",
                "-crf",
                "26",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
            else:
                cmd = ["nice", "-n", "15", *cmd]

            proc = subprocess.Popen(cmd, **popen_kwargs)
            assert proc.stdin is not None
            try:
                for fr in frames:
                    crop = fr[:eh, :ew]
                    proc.stdin.write(np.ascontiguousarray(crop).tobytes())
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            encoded_ok = proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 256

        if not encoded_ok and not timing:
            # Fallback to OpenCV avc1 -> mp4v inside low-priority helper
            for codec in ("avc1", "mp4v"):
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), safe_fps, (ew, eh))
                if not writer.isOpened():
                    writer.release()
                    continue
                for fr in frames:
                    writer.write(fr[:eh, :ew])
                writer.release()
                if output_path.is_file() and output_path.stat().st_size > 256:
                    encoded_ok = True
                    break

        if encoded_ok:
            updated = db.update_clip_state(
                event_id,
                "ready" if full else "partial",
                f"/api/v1/events/{event_id}/clip",
                round(len(frames) / safe_fps, 3),
                timing,
            )
        else:
            updated = db.update_clip_state(event_id, "failed", None)
        if on_updated and updated is not None:
            on_updated(updated)
    except Exception:
        try:
            updated = db.update_clip_state(event_id, "failed", None)
            if on_updated and updated is not None:
                on_updated(updated)
        except Exception:
            pass


_GPU_TEMP_LOCK = threading.Lock()
_GPU_TEMP_LAST_TS: float = 0.0
_GPU_TEMP_CACHED: float | None = None
_GPU_TEMP_REFRESHING: bool = False


def _refresh_gpu_temp_nvidia_smi() -> None:
    """Background worker updating GPU temperature via nvidia-smi without blocking callers."""
    global _GPU_TEMP_LAST_TS, _GPU_TEMP_CACHED, _GPU_TEMP_REFRESHING
    val: float | None = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            val = round(float(proc.stdout.strip().splitlines()[0]), 1)
    except Exception:
        val = None
    finally:
        with _GPU_TEMP_LOCK:
            _GPU_TEMP_LAST_TS = time.monotonic()
            _GPU_TEMP_CACHED = val
            _GPU_TEMP_REFRESHING = False


def _read_gpu_temp_c() -> float | None:
    """Read SoC/GPU temperature safely with 5-second cache (never blocks event loop on nvidia-smi)."""
    global _GPU_TEMP_LAST_TS, _GPU_TEMP_CACHED, _GPU_TEMP_REFRESHING
    now = time.monotonic()
    with _GPU_TEMP_LOCK:
        if _GPU_TEMP_LAST_TS > 0.0 and (now - _GPU_TEMP_LAST_TS) < 5.0:
            return _GPU_TEMP_CACHED

    jetson_zone = Path("/sys/devices/virtual/thermal/thermal_zone0/temp")
    if jetson_zone.is_file():
        val: float | None = None
        try:
            val = round(float(jetson_zone.read_text().strip()) / 1000.0, 1)
        except Exception:
            val = None
        with _GPU_TEMP_LOCK:
            _GPU_TEMP_LAST_TS = now
            _GPU_TEMP_CACHED = val
        return val

    # Windows / GPU Dev path: return cached temperature immediately and refresh asynchronously.
    spawn = False
    with _GPU_TEMP_LOCK:
        cached = _GPU_TEMP_CACHED
        if not _GPU_TEMP_REFRESHING and (_GPU_TEMP_LAST_TS == 0.0 or (now - _GPU_TEMP_LAST_TS) >= 5.0):
            _GPU_TEMP_REFRESHING = True
            spawn = True
    if spawn:
        threading.Thread(
            target=_refresh_gpu_temp_nvidia_smi,
            name="gpu-temp-refresh",
            daemon=True,
        ).start()
    return cached


def _linear_sum_assignment_min(cost_matrix: np.ndarray) -> tuple[list[int], list[int]]:
    """Exact minimum-cost linear assignment (Hungarian algorithm, zero external dependencies)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] == 0 or cost.shape[1] == 0:
        return [], []
    n_rows, n_cols = cost.shape
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    inf = 1e18

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = inf
            j1 = 0
            cur_row = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(cur_row[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind: list[int] = []
    col_ind: list[int] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r = int(p[j]) - 1
            c = j - 1
            if transposed:
                row_ind.append(c)
                col_ind.append(r)
            else:
                row_ind.append(r)
                col_ind.append(c)
    return row_ind, col_ind


class _IoUPersonTracker:
    """Zero-dependency global-optimal 2-pass person tracker with age tiers & damped inertia."""

    def __init__(
        self,
        iou_thresh: float = 0.25,
        max_age: int = 12,
        short_lost_age: int = 6,
        dist_thresh: float = 0.75,
        velocity_damping: float = 0.7,
        max_dt_inertia: float = 0.5,
    ) -> None:
        self.iou_thresh = float(iou_thresh)
        self.max_age = int(max_age)
        self.short_lost_age = int(short_lost_age)
        self.dist_thresh = float(dist_thresh)
        self.velocity_damping = float(velocity_damping)
        self.max_dt_inertia = float(max_dt_inertia)
        self._next_id = 1
        self._last_timestamp_sec: float | None = None
        # tid -> (bbox, age, vx, vy, last_seen_ts)
        self._tracks: dict[int, tuple[tuple[float, float, float, float], int, float, float, float]] = {}

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / max(1e-6, area_a + area_b - inter)

    def _predict_box(
        self,
        prev_box: tuple[float, float, float, float],
        age: int,
        vx: float,
        vy: float,
        dt: float,
        inertia_allowed: bool,
    ) -> tuple[float, float, float, float]:
        if not inertia_allowed or age < 1 or age > self.short_lost_age or (vx == 0.0 and vy == 0.0):
            return prev_box
        # Geometric damped displacement across missed frames, capped at 0.5 * max(bw, bh)
        steps = sum(self.velocity_damping ** k for k in range(1, age + 1))
        dx = vx * dt * steps
        dy = vy * dt * steps
        pbw = max(1.0, prev_box[2] - prev_box[0])
        pbh = max(1.0, prev_box[3] - prev_box[1])
        max_shift = 0.5 * max(pbw, pbh)
        mag = math.hypot(dx, dy)
        if mag > max_shift and mag > 1e-6:
            scale = max_shift / mag
            dx *= scale
            dy *= scale
        return (prev_box[0] + dx, prev_box[1] + dy, prev_box[2] + dx, prev_box[3] + dy)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_timestamp_sec = None

    def assign(
        self,
        boxes: list[tuple[float, float, float, float]],
        timestamp_sec: float | None = None,
    ) -> list[int]:
        default_dt = 1.0 / 12.0
        if timestamp_sec is None:
            cur_ts = (self._last_timestamp_sec + default_dt) if self._last_timestamp_sec is not None else 0.0
            dt = default_dt
        else:
            cur_ts = float(timestamp_sec)
            dt = (cur_ts - self._last_timestamp_sec) if self._last_timestamp_sec is not None else default_dt
        self._last_timestamp_sec = cur_ts

        # Guard for Block [1] 4-state FPS transitions (e.g. HIBERNATE 1 FPS -> ACTIVE 12 FPS)
        inertia_allowed = 0.0 < dt <= self.max_dt_inertia
        if not inertia_allowed and self._tracks:
            self._tracks = {
                tid: (bbox, age, 0.0, 0.0, last_ts)
                for tid, (bbox, age, _vx, _vy, last_ts) in self._tracks.items()
            }

        n_boxes = len(boxes)
        assigned = [-1] * n_boxes
        used_tids: set[int] = set()
        big_cost = 1e6

        predicted_boxes: dict[int, tuple[float, float, float, float]] = {}
        for tid, (bbox, age, vx, vy, last_ts) in self._tracks.items():
            elapsed = cur_ts - last_ts
            step_dt = min(self.max_dt_inertia, elapsed / float(max(1, age + 1))) if elapsed > 0.0 else dt
            allow_track_inertia = inertia_allowed and (0.0 < elapsed <= 1.0)
            predicted_boxes[tid] = self._predict_box(bbox, age, vx, vy, step_dt, allow_track_inertia)

        def _run_iou_pass(box_indices: list[int], track_ids: list[int], use_predicted: bool) -> None:
            if not box_indices or not track_ids:
                return
            cost = np.full((len(box_indices), len(track_ids)), big_cost, dtype=np.float64)
            iou_vals = np.zeros((len(box_indices), len(track_ids)), dtype=np.float64)
            for ri, b_idx in enumerate(box_indices):
                b = boxes[b_idx]
                for ci, tid in enumerate(track_ids):
                    ref_box = predicted_boxes[tid] if use_predicted else self._tracks[tid][0]
                    score = self._iou(b, ref_box)
                    iou_vals[ri, ci] = score
                    if score > self.iou_thresh:
                        cost[ri, ci] = 1.0 - score
            rows, cols = _linear_sum_assignment_min(cost)
            for ri, ci in zip(rows, cols):
                if iou_vals[ri, ci] > self.iou_thresh:
                    b_idx = box_indices[ri]
                    tid = track_ids[ci]
                    assigned[b_idx] = tid
                    used_tids.add(tid)

        # Pass 1a: Global-optimal IoU matching against active tracks (age <= 1)
        active_tids = [tid for tid, tr in self._tracks.items() if tr[1] <= 1]
        _run_iou_pass(list(range(n_boxes)), active_tids, use_predicted=False)

        # Pass 1b: Global-optimal IoU matching against short-lost tracks (2 <= age <= 6)
        unmatched_boxes = [i for i in range(n_boxes) if assigned[i] == -1]
        short_lost_tids = [
            tid for tid, tr in self._tracks.items() if tid not in used_tids and 2 <= tr[1] <= self.short_lost_age
        ]
        _run_iou_pass(unmatched_boxes, short_lost_tids, use_predicted=True)

        # Pass 2: Global-optimal center-distance fallback against predicted boxes (age <= 6)
        unmatched_boxes = [i for i in range(n_boxes) if assigned[i] == -1]
        fallback_tids = [
            tid for tid, tr in self._tracks.items() if tid not in used_tids and tr[1] <= self.short_lost_age
        ]
        if unmatched_boxes and fallback_tids:
            cost = np.full((len(unmatched_boxes), len(fallback_tids)), big_cost, dtype=np.float64)
            dist_vals = np.full((len(unmatched_boxes), len(fallback_tids)), self.dist_thresh + 1.0, dtype=np.float64)
            for ri, b_idx in enumerate(unmatched_boxes):
                box = boxes[b_idx]
                cx = 0.5 * (box[0] + box[2])
                cy = 0.5 * (box[1] + box[3])
                bw = max(1.0, box[2] - box[0])
                bh = max(1.0, box[3] - box[1])
                for ci, tid in enumerate(fallback_tids):
                    pbox = predicted_boxes[tid]
                    pcx = 0.5 * (pbox[0] + pbox[2])
                    pcy = 0.5 * (pbox[1] + pbox[3])
                    pbw = max(1.0, pbox[2] - pbox[0])
                    pbh = max(1.0, pbox[3] - pbox[1])
                    ref = max(bw, bh, pbw, pbh)
                    norm_dist = math.hypot(cx - pcx, cy - pcy) / ref
                    dist_vals[ri, ci] = norm_dist
                    if norm_dist < self.dist_thresh:
                        cost[ri, ci] = norm_dist
            rows, cols = _linear_sum_assignment_min(cost)
            for ri, ci in zip(rows, cols):
                if dist_vals[ri, ci] < self.dist_thresh:
                    b_idx = unmatched_boxes[ri]
                    tid = fallback_tids[ci]
                    assigned[b_idx] = tid
                    used_tids.add(tid)

        # Assign new IDs to remaining unmatched detections
        for idx in range(n_boxes):
            if assigned[idx] == -1:
                assigned[idx] = self._next_id
                self._next_id += 1

        next_tracks: dict[int, tuple[tuple[float, float, float, float], int, float, float, float]] = {}
        for tid, (prev_box, age, vx, vy, last_ts) in self._tracks.items():
            if tid not in used_tids and age + 1 <= self.max_age:
                next_tracks[tid] = (prev_box, age + 1, vx, vy, last_ts)

        for idx, box in enumerate(boxes):
            tid = assigned[idx]
            prev = self._tracks.get(tid)
            if prev is not None and inertia_allowed:
                prev_box, _prev_age, old_vx, old_vy, last_ts = prev
                track_dt = cur_ts - last_ts
                if 1e-4 < track_dt <= self.max_dt_inertia:
                    cx = 0.5 * (box[0] + box[2])
                    cy = 0.5 * (box[1] + box[3])
                    pcx = 0.5 * (prev_box[0] + prev_box[2])
                    pcy = 0.5 * (prev_box[1] + prev_box[3])
                    vx_new = (cx - pcx) / track_dt
                    vy_new = (cy - pcy) / track_dt
                    vx = 0.6 * vx_new + 0.4 * old_vx
                    vy = 0.6 * vy_new + 0.4 * old_vy
                else:
                    vx, vy = 0.0, 0.0
            else:
                vx, vy = 0.0, 0.0
            next_tracks[tid] = (box, 0, vx, vy, cur_ts)

        self._tracks = next_tracks
        return assigned


class _ModelBackend:
    """Runtime inference wrapper: TensorRT -> ONNXRuntime CUDA -> PyTorch/CPU -> Smoke Fallback."""

    def __init__(self, config: AppConfig, paths: RuntimePaths) -> None:
        self.config = config
        self.paths = paths
        self.active_model_id: str | None = None
        self.mode: str = "smoke_test_fallback"
        self.model_version: str = "safecam-a-smoke-fallback"
        self._tier2b_sem = threading.Semaphore(1)
        self._tier2b_cache_lock = threading.Lock()
        self._tier2b_scores: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
        self._tier2b_input_buf: np.ndarray = np.empty((1, 3, 16, 224, 224), dtype=np.float32)
        self._tier2b_scratch_f32: np.ndarray = np.empty((224, 224, 3), dtype=np.float32)
        self._tier2b_job_queue: queue.Queue[tuple[Any, ...] | None] = queue.Queue(maxsize=1)
        self._tier2b_worker_lock = threading.Lock()
        self._tier2b_worker: threading.Thread | None = None
        self._tier2b_closed: bool = False
        self._tier2b_error_count: int = 0
        self._tier2b_last_error_log_mono: float = 0.0
        self._generation = 0

        self._ort_providers: list[Any] = ["CPUExecutionProvider"]
        self._ort_provider_names: list[str] = ["CPUExecutionProvider"]
        self.pose_valid = False
        self._pose_lock = threading.Lock()
        self._pose_warmup_done = threading.Event()
        self._pose_warmup_wait_sec = 5.0
        self._pose_yolo: Any | None = None
        self._pose_torch_net: Any | None = None
        self._pose_device: str = "cpu"
        self._pose_half: bool = False
        self._pose_tracker = _IoUPersonTracker()
        self._pose_ort: Any | None = None
        self._dyad_ort: Any | None = None
        self._vmae_ort: Any | None = None
        self._vmae_ort_loaded: Any | None = None
        self._vmae_torch_net: Any | None = None
        self._vmae_half: bool = False
        self._vmae_torch_warmed: bool = False
        self._fusion_cfg: dict[str, Any] = {
            "alpha": 0.45,
            "beta": 0.55,
            "occlusion_slope": 0.35,
            "temperature": 1.0,
            "yellow_threshold": 0.52,
            "red_threshold": 0.86,
        }
        self.native = {}
        if os.getenv("CHILDWATCH_TRT_REQUIRED") == "1":
            from .trt_runtime import load

            if tuple(config.pipeline.input_size) != (672, 384):
                raise ValueError("Jetson requires 672x384 pose input")
            folder = paths.models_onnx_dir
            self.native = load(folder, paths.models_trt_dir)
            self._fusion_cfg.update(json.loads((folder / "fusion_config.json").read_text(encoding="utf-8")))
            self._pose_ort = self.native["pose_672x384"]
            self._dyad_ort = self.native["dyadgcn_lite"]
            self._vmae_ort = self.native["videomae_v2_small"]
            self._vmae_ort_loaded = self._vmae_ort
            self._ort_provider_names = []
            self.mode = self.active_model_id = "dual_stream_onnx"
            self.model_version = "safecam-a-1.0.0-trt"
            self._pose_warmup_done.set()
            logging.getLogger(__name__).info(
                "Pose backend ready: engine=tensorrt_native device=gpu half=trt_fp16"
            )
            logging.getLogger(__name__).info(
                "VideoMAE backend ready: engine=tensorrt_native device=gpu half=trt_fp16"
            )
        else:
            self._load_available_models()

    def _load_available_models(self) -> None:
        has_ort_cuda = False
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            if "TensorrtExecutionProvider" in avail:
                trt_cache_dir = self.paths.models_trt_dir / "ort_cache"
                trt_cache_dir.mkdir(parents=True, exist_ok=True)
                trt_opts: dict[str, Any] = {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(trt_cache_dir),
                    "trt_max_workspace_size": str(1024 * 1024 * 1024),
                }
                self._ort_providers = [
                    ("TensorrtExecutionProvider", trt_opts),
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
                self._ort_provider_names = [
                    "TensorrtExecutionProvider(FP16+Cache)",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
                has_ort_cuda = True
            elif "CUDAExecutionProvider" in avail:
                self._ort_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._ort_provider_names = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                has_ort_cuda = True
            else:
                self._ort_providers = ["CPUExecutionProvider"]
                self._ort_provider_names = ["CPUExecutionProvider"]

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.inter_op_num_threads = 1

            def _create_ort_session(model_file: Path) -> Any:
                try:
                    return ort.InferenceSession(
                        str(model_file), sess_options=sess_opts, providers=self._ort_providers
                    )
                except Exception:
                    fallback = [p[0] if isinstance(p, tuple) else p for p in self._ort_providers]
                    return ort.InferenceSession(str(model_file), sess_options=sess_opts, providers=fallback)

            dyad_path = resolve_safe_path(self.config.pipeline.dyadgcn_onnx, self.paths.repo_root)
            if dyad_path.is_file():
                self._dyad_ort = _create_ort_session(dyad_path)

            vmae_path = resolve_safe_path(self.config.pipeline.videomae_small_onnx, self.paths.repo_root)
            if vmae_path.is_file():
                self._vmae_ort = _create_ort_session(vmae_path)
                self._vmae_ort_loaded = self._vmae_ort
        except Exception:
            self._dyad_ort = None
            self._vmae_ort = None
            self._vmae_ort_loaded = None

        # Dev Windows acceleration (Option 3A): when ORT is CPU-only, prefer PyTorch Direct CUDA
        # using models/checkpoints/videomae_v2_small_best.pt (lazy import; never required on Jetson).
        if not has_ort_cuda:
            vmae_ckpt = self.paths.repo_root / "models" / "checkpoints" / "videomae_v2_small_best.pt"
            arch_file = self.paths.repo_root / "training" / "scripts" / "models_arch.py"
            if vmae_ckpt.is_file() and arch_file.is_file():
                try:
                    import importlib.util
                    import torch

                    if torch.cuda.is_available():
                        spec = importlib.util.spec_from_file_location(
                            "_childwatch_models_arch", str(arch_file)
                        )
                        if spec is not None and spec.loader is not None:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            model_cls = getattr(mod, "VideoMAEv2Small", None)
                            if model_cls is not None:
                                ckpt = torch.load(str(vmae_ckpt), map_location="cpu", weights_only=False)
                                state = (
                                    ckpt["model_state_dict"]
                                    if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                                    else ckpt
                                )
                                net = model_cls(num_classes=2)
                                net.load_state_dict(state, strict=True)
                                self._vmae_half = _supports_fast_torch_fp16()
                                self._vmae_torch_net = net.to("cuda:0").eval()
                except Exception:
                    self._vmae_torch_net = None
                    self._vmae_half = False

        vmae_engine = (
            "onnxruntime_gpu"
            if (self._vmae_ort is not None and has_ort_cuda)
            else (
                "pytorch_direct_cuda"
                if self._vmae_torch_net is not None
                else ("onnxruntime_cpu" if self._vmae_ort is not None else "none")
            )
        )
        logging.getLogger(__name__).info(
            "VideoMAE backend ready: engine=%s device=%s half=%s",
            vmae_engine,
            "cuda:0" if self._vmae_torch_net is not None else ("gpu" if has_ort_cuda else "cpu"),
            self._vmae_half,
        )

        fusion_path = self.paths.models_onnx_dir / "fusion_config.json"
        if fusion_path.is_file():
            try:
                loaded = json.loads(fusion_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._fusion_cfg.update(loaded)
            except Exception:
                pass

        # Load Pose model:
        # 1) Outside the native Jetson service, prefer ONNXRuntime when CUDA is available.
        # 2) On Dev GPU with PyTorch CUDA + CPU-only ONNXRuntime: local .pt on CUDA for 40+ FPS.
        pose_onnx = resolve_safe_path(self.config.pipeline.pose_onnx, self.paths.repo_root)
        pose_pt = self.paths.repo_root / "models" / "yolo26s-pose.pt"
        torch_cuda = False
        if pose_pt.is_file() and not has_ort_cuda:
            try:
                import torch
                torch_cuda = bool(torch.cuda.is_available())
            except Exception:
                torch_cuda = False

        if pose_onnx.is_file() and (has_ort_cuda or not (pose_pt.is_file() and torch_cuda)):
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 2
                sess_opts.inter_op_num_threads = 1
                try:
                    self._pose_ort = ort.InferenceSession(
                        str(pose_onnx), sess_options=sess_opts, providers=self._ort_providers
                    )
                except Exception:
                    fallback = [p[0] if isinstance(p, tuple) else p for p in self._ort_providers]
                    self._pose_ort = ort.InferenceSession(
                        str(pose_onnx), sess_options=sess_opts, providers=fallback
                    )
            except Exception:
                self._pose_ort = None

        if self._pose_ort is None:
            try:
                from ultralytics import YOLO

                fast_fp16 = _supports_fast_torch_fp16() if torch_cuda else False
                if pose_pt.is_file() and torch_cuda and not has_ort_cuda:
                    self._pose_yolo = YOLO(str(pose_pt), task="pose")
                    self._pose_device = "0"
                    self._pose_half = fast_fp16
                elif pose_onnx.is_file():
                    self._pose_yolo = YOLO(str(pose_onnx), task="pose")
                    self._pose_device = "0" if has_ort_cuda else "cpu"
                    self._pose_half = False
                elif pose_pt.is_file():
                    self._pose_yolo = YOLO(str(pose_pt), task="pose")
                    self._pose_device = "0" if torch_cuda else "cpu"
                    self._pose_half = fast_fp16
            except Exception:
                self._pose_yolo = None

        # Extract fused PyTorch nn.Module on CUDA to bypass Ultralytics .predict() per-frame wrapper overhead
        if self._pose_yolo is not None and self._pose_device != "cpu" and pose_pt.is_file():
            try:
                import torch

                if torch.cuda.is_available() and hasattr(self._pose_yolo, "model"):
                    torch.backends.cudnn.benchmark = True
                    net = self._pose_yolo.model
                    if hasattr(net, "fuse"):
                        net = net.fuse(verbose=False)
                    net = net.to("cuda:0").eval()
                    self._pose_torch_net = net.half() if self._pose_half else net.float()
            except Exception:
                self._pose_torch_net = None

        pose_engine = (
            "onnxruntime_gpu"
            if (self._pose_ort is not None and has_ort_cuda)
            else (
                "onnxruntime_cpu"
                if self._pose_ort is not None
                else (
                    "pytorch_direct_cuda"
                    if self._pose_torch_net is not None
                    else ("pytorch_yolo" if self._pose_yolo is not None else "none")
                )
            )
        )
        logging.getLogger(__name__).info(
            "Pose backend ready: engine=%s device=%s half=%s",
            pose_engine,
            self._pose_device if self._pose_yolo is not None else ("gpu" if has_ort_cuda else "cpu"),
            self._pose_half,
        )

        # Pre-warm Pose kernels in background; infer_pose waits cleanly if warmup is still in progress
        if self._pose_yolo is not None or self._pose_ort is not None:
            threading.Thread(
                target=self._warmup_pose,
                name="yolo-pose-warmup",
                daemon=True,
            ).start()
        else:
            self._pose_warmup_done.set()

        if self._dyad_ort is not None and self._vmae_ort is not None:
            self.mode = "dual_stream_onnx"
            self.model_version = "safecam-a-1.0.0"
            self.active_model_id = "dual_stream_onnx"
        elif self._pose_yolo is not None or self._pose_ort is not None:
            self.mode = "smoke_test_pose_fallback"
            self.model_version = "safecam-a-smoke-fallback"
            self.active_model_id = "pose_fallback"
        else:
            self.mode = "smoke_test_motion_fallback"
            self.model_version = "safecam-a-smoke-fallback"
            self.active_model_id = "motion_fallback"

    def _warmup_pose(self) -> None:
        try:
            if self._pose_torch_net is None and self._pose_yolo is None and self._pose_ort is None:
                return
            with self._pose_lock:
                if self._pose_warmup_done.is_set():
                    return
                try:
                    w_cfg, h_cfg = self.config.pipeline.input_size
                    if self._pose_ort is not None:
                        inp_name = self._pose_ort.get_inputs()[0].name
                        dummy_t = np.zeros((1, 3, h_cfg, w_cfg), dtype=np.float32)
                        self._pose_ort.run(None, {inp_name: dummy_t})
                    elif self._pose_torch_net is not None:
                        import torch

                        dtype = torch.float16 if self._pose_half else torch.float32
                        with torch.inference_mode():
                            dummy_g = torch.zeros((1, 3, h_cfg, w_cfg), device="cuda:0", dtype=dtype)
                            _ = self._pose_torch_net(dummy_g)
                            torch.cuda.synchronize()
                    elif self._pose_yolo is not None:
                        dummy = np.zeros((h_cfg, w_cfg, 3), dtype=np.uint8)
                        self._pose_yolo.predict(
                            dummy,
                            imgsz=(h_cfg, w_cfg),
                            device=self._pose_device,
                            half=self._pose_half,
                            verbose=False,
                            conf=0.25,
                        )
                except Exception:
                    pass
        finally:
            self._pose_warmup_done.set()

    def prune_stale_scores(self, active_pair_ids: set[tuple[int, int]], max_keep: int = 24) -> None:
        """Prevent unbounded RAM growth during 24/7 Jetson operation."""
        with self._tier2b_cache_lock:
            if len(self._tier2b_scores) <= max_keep:
                return
            stale = [pid for pid in self._tier2b_scores if pid not in active_pair_ids]
            for pid in stale:
                self._tier2b_scores.pop(pid, None)
                if len(self._tier2b_scores) <= max_keep:
                    break

    def reset_tracking(self) -> None:
        self._generation += 1
        self._pose_tracker.reset()
        with self._tier2b_cache_lock:
            self._tier2b_scores.clear()

    def select(self, model_id):
        if model_id == "motion_fallback":
            self._pose_ort = self._pose_torch_net = self._pose_yolo = self._dyad_ort = self._vmae_ort = None
            self._vmae_ort_loaded = self._vmae_torch_net = None
        elif model_id == "pose_fallback" and (self._pose_ort is not None or self._pose_yolo is not None):
            self._dyad_ort = self._vmae_ort = self._vmae_ort_loaded = self._vmae_torch_net = None
        elif model_id == "dual_stream_onnx" and self.mode == model_id and self._pose_ort is not None:
            return True
        else:
            return False
        self.mode = "smoke_test_" + model_id
        self.model_version = "demo-" + model_id
        self.active_model_id = model_id
        return True

    def infer_pose(self, frame: np.ndarray, timestamp_sec: float) -> list[PersonPose]:
        """Run YOLO26s-pose (672x384) via TensorRT/ONNXRuntime or direct PyTorch + 2-pass tracker."""
        self.pose_valid = False
        if not self._pose_warmup_done.is_set():
            acquired = self._pose_lock.acquire(timeout=self._pose_warmup_wait_sec)
        else:
            acquired = self._pose_lock.acquire(blocking=False)
        if not acquired:
            return []
        try:
            w_cfg, h_cfg = self.config.pipeline.input_size
            if self._pose_ort is not None:
                fh, fw = frame.shape[:2]
                resized = frame if (fw == w_cfg and fh == h_cfg) else cv2.resize(frame, (w_cfg, h_cfg))
                blob = cv2.dnn.blobFromImage(
                    resized,
                    scalefactor=1.0 / 255.0,
                    size=(w_cfg, h_cfg),
                    swapRB=True,
                    crop=False,
                )
                inp_name = self._pose_ort.get_inputs()[0].name
                raw = self._pose_ort.run(None, {inp_name: blob})[0]
                box_tuples, kpts_list = decode_pose_onnx(raw, fw, fh, w_cfg, h_cfg, conf_thresh=0.25)
                self.pose_valid = True
                if not box_tuples:
                    return []
                tids = self._pose_tracker.assign(box_tuples, timestamp_sec=timestamp_sec)
                return [
                    PersonPose(
                        track_id=tids[idx],
                        bbox=box_tuples[idx],
                        keypoints=kpts_list[idx],
                        timestamp_sec=timestamp_sec,
                    )
                    for idx in range(len(box_tuples))
                ]

            if self._pose_torch_net is not None:
                import torch

                fh, fw = frame.shape[:2]
                resized = frame if (fw == w_cfg and fh == h_cfg) else cv2.resize(frame, (w_cfg, h_cfg))
                dtype = torch.float16 if self._pose_half else torch.float32
                with torch.inference_mode():
                    tensor = torch.from_numpy(resized).to("cuda:0", non_blocking=True)
                    tensor = tensor.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype).mul_(1.0 / 255.0)
                    raw_out = self._pose_torch_net(tensor)
                    pred = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
                    raw_np = pred.float().cpu().numpy()
                box_tuples, kpts_list = decode_pose_onnx(raw_np, fw, fh, w_cfg, h_cfg, conf_thresh=0.25)
                self.pose_valid = True
                if not box_tuples:
                    return []
                tids = self._pose_tracker.assign(box_tuples, timestamp_sec=timestamp_sec)
                return [
                    PersonPose(
                        track_id=tids[idx],
                        bbox=box_tuples[idx],
                        keypoints=kpts_list[idx],
                        timestamp_sec=timestamp_sec,
                    )
                    for idx in range(len(box_tuples))
                ]

            if self._pose_yolo is not None:
                results = self._pose_yolo.predict(
                    frame,
                    imgsz=(h_cfg, w_cfg),
                    device=self._pose_device,
                    half=self._pose_half,
                    verbose=False,
                    conf=0.25,
                )
                persons: list[PersonPose] = []
                if results:
                    r0 = results[0]
                    boxes = r0.boxes
                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy()
                        box_tuples = [
                            (float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in xyxy
                        ]
                        tids = self._pose_tracker.assign(box_tuples, timestamp_sec=timestamp_sec)
                        kpts = r0.keypoints
                        kpts_data = (
                            np.asarray(kpts.data.cpu().numpy(), dtype=np.float32)
                            if (kpts is not None and kpts.data is not None)
                            else None
                        )
                        n_kpts = len(kpts_data) if kpts_data is not None else 0
                        for idx, box in enumerate(box_tuples):
                            kp = (
                                kpts_data[idx]
                                if idx < n_kpts
                                else np.zeros((17, 3), dtype=np.float32)
                            )
                            persons.append(
                                PersonPose(
                                    track_id=tids[idx],
                                    bbox=box,
                                    keypoints=kp,
                                    timestamp_sec=timestamp_sec,
                                )
                            )
                self.pose_valid = True
                return persons
        except Exception:
            self.pose_valid = False
            return []
        finally:
            if self.pose_valid and not self._pose_warmup_done.is_set():
                self._pose_warmup_done.set()
            self._pose_lock.release()
        return []

    def _ensure_tier2b_worker(self) -> bool:
        """Lazily start the single persistent daemon worker thread for Tier 2B (GC-safe via weakref)."""
        with self._tier2b_worker_lock:
            if self._tier2b_closed:
                return False
            if self._tier2b_worker is not None and self._tier2b_worker.is_alive():
                return True
            worker = threading.Thread(
                target=self._tier2b_worker_entry,
                args=(weakref.ref(self), self._tier2b_job_queue),
                name="tier2b-videomae-worker",
                daemon=True,
            )
            self._tier2b_worker = worker
            worker.start()
            return True

    def _warmup_vmae_torch_once(self) -> None:
        if self._vmae_torch_net is None or self._vmae_torch_warmed:
            return
        self._vmae_torch_warmed = True
        try:
            import torch

            with torch.inference_mode():
                dummy = torch.zeros((1, 3, 16, 224, 224), device="cuda:0", dtype=torch.float32)
                if self._vmae_half:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        _ = self._vmae_torch_net(dummy)
                else:
                    _ = self._vmae_torch_net(dummy)
                torch.cuda.synchronize()
        except Exception:
            pass

    def warmup_tier2b(self) -> None:
        """Trigger a one-time background CUDA warmup on the persistent worker when a stream starts."""
        if self._vmae_torch_net is None or self._vmae_torch_warmed or self._tier2b_closed:
            return
        if not self._tier2b_sem.acquire(blocking=False):
            return
        try:
            if self._ensure_tier2b_worker():
                self._tier2b_job_queue.put_nowait(("__warmup__",))
            else:
                self._tier2b_sem.release()
        except Exception:
            self._tier2b_sem.release()

    @staticmethod
    def _tier2b_worker_entry(
        backend_ref: weakref.ReferenceType[_ModelBackend],
        job_q: queue.Queue[tuple[Any, ...] | None],
    ) -> None:
        while True:
            try:
                job = job_q.get(timeout=1.0)
            except queue.Empty:
                if backend_ref() is None:
                    return
                continue
            if job is None:
                return
            backend = backend_ref()
            if backend is None:
                return
            if job[0] == "__warmup__":
                try:
                    backend._warmup_vmae_torch_once()
                finally:
                    backend._tier2b_sem.release()
            else:
                backend._run_tier2b_async(*job)
            del backend

    def close(self, timeout: float = 2.0) -> None:
        """Stop the persistent Tier 2B background worker cleanly without leaking threads."""
        with self._tier2b_worker_lock:
            self._tier2b_closed = True
            worker = self._tier2b_worker
        if worker is not None and worker.is_alive():
            try:
                self._tier2b_job_queue.put(None, timeout=timeout)
            except queue.Full:
                pass
            worker.join(timeout=timeout)
        with self._tier2b_worker_lock:
            if self._tier2b_worker is worker and (worker is None or not worker.is_alive()):
                self._tier2b_worker = None
        self._vmae_torch_net = None

    def _infer_tier2b_logits(self, clip: np.ndarray) -> np.ndarray:
        """Run VideoMAE-v2-Small on a C-contiguous (1, 3, 16, 224, 224) float32 tensor."""
        torch_net = self._vmae_torch_net
        if torch_net is not None and self._vmae_ort is self._vmae_ort_loaded:
            import torch

            with torch.inference_mode():
                tensor = torch.from_numpy(clip).to("cuda:0", non_blocking=True)
                if self._vmae_half:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits_t = torch_net(tensor)
                else:
                    logits_t = torch_net(tensor)
                return logits_t[0].float().cpu().numpy()
        inp_name = self._vmae_ort.get_inputs()[0].name
        return np.asarray(self._vmae_ort.run(None, {inp_name: clip})[0][0], dtype=np.float32)

    def _run_tier2b_async(
        self,
        pair_id: tuple[int, int],
        frames_16: list[np.ndarray],
        generation: int,
        started: float,
        margin_a: float,
        occ: float,
        source_time: float,
        bgr_input: bool = True,
    ) -> None:
        try:
            clip = prepare_tier2b_clip_into(
                frames_16,
                self._tier2b_input_buf,
                bgr_input=bgr_input,
                scratch_f32=self._tier2b_scratch_f32,
            )
            logits = self._infer_tier2b_logits(clip)
            if logits.ndim == 0 or len(logits) == 1:
                val = float(logits.reshape(-1)[0])
                prob = float(1.0 / (1.0 + np.exp(-val)))
            else:
                ex = np.exp(logits - np.max(logits))
                prob = float(ex[1] / np.sum(ex))
            with self._tier2b_cache_lock:
                if self._generation == generation:
                    margin = val if logits.size == 1 else float(logits[1] - logits[0])
                    self._tier2b_scores[pair_id] = (
                        float(1 / (1 + np.exp(-np.clip(margin_a, -40, 40)))),
                        prob,
                        fused_probability(margin_a, margin, occ, self._fusion_cfg),
                        started,
                        source_time,
                    )
        except Exception as exc:
            self._tier2b_error_count += 1
            now_mono = time.monotonic()
            if now_mono - self._tier2b_last_error_log_mono >= 5.0:
                self._tier2b_last_error_log_mono = now_mono
                logging.getLogger(__name__).warning(
                    "Tier 2B inference error (count=%d): %s",
                    self._tier2b_error_count,
                    exc,
                )
        finally:
            self._tier2b_sem.release()

    def infer_tier2a(self, dyad_tensor: np.ndarray | None) -> tuple[float | None, float | None]:
        """Run Tier 2A (DyadGCN-Lite) on a (3, 38, 17, 2) tensor and return (prob, logit_margin)."""
        if self._dyad_ort is None or dyad_tensor is None:
            return None, None
        try:
            inp_name = self._dyad_ort.get_inputs()[0].name
            x = np.expand_dims(dyad_tensor, axis=0).astype(np.float32)
            logits = self._dyad_ort.run(None, {inp_name: x})[0][0]
            margin_a = float(logits.reshape(-1)[0]) if logits.size == 1 else float(logits[1] - logits[0])
            if logits.ndim == 0 or len(logits) == 1:
                val = float(logits.reshape(-1)[0])
                s2a = float(1.0 / (1.0 + np.exp(-val)))
            else:
                ex = np.exp(logits - np.max(logits))
                s2a = float(ex[1] / np.sum(ex))
            return s2a, margin_a
        except Exception:
            return None, None

    def launch_tier2b(
        self,
        pair_id: tuple[int, int],
        roi_frames: Any | None,
        margin_a: float | None,
        occlusion_ratio: float,
        source_time: float,
        *,
        bgr_input: bool = True,
    ) -> bool:
        """Acquire Semaphore(1) and dispatch Tier 2B (VideoMAE-v2-Small) to the single persistent worker."""
        if (
            self._vmae_ort is None
            or margin_a is None
            or roi_frames is None
            or len(roi_frames) < 16
            or self._tier2b_closed
        ):
            return False
        if not self._tier2b_sem.acquire(blocking=False):
            return False
        try:
            if not self._ensure_tier2b_worker():
                self._tier2b_sem.release()
                return False
            frames_16 = list(roi_frames)[-16:]
            self._tier2b_job_queue.put_nowait(
                (
                    pair_id,
                    frames_16,
                    self._generation,
                    time.monotonic(),
                    margin_a,
                    occlusion_ratio,
                    source_time,
                    bgr_input,
                )
            )
            return True
        except Exception:
            self._tier2b_sem.release()
            return False

    def score_dyad(
        self,
        pair_id: tuple[int, int],
        dyad_tensor: np.ndarray | None,
        roi_frames_16: list[np.ndarray] | None,
        occlusion_ratio: float,
        fallback_motion_energy: float,
        source_time: float,
    ) -> tuple[float, float, float]:
        """Return (score_2a, score_2b, fusion_score) in [0, 1] without blocking MJPEG."""
        s2a, margin_a = self.infer_tier2a(dyad_tensor)
        self.launch_tier2b(
            pair_id=pair_id,
            roi_frames=roi_frames_16,
            margin_a=margin_a,
            occlusion_ratio=occlusion_ratio,
            source_time=source_time,
        )

        if self._vmae_ort is not None:
            return round(s2a or 0.0, 4), 0.0, 0.0
        if s2a is not None:
            return s2a, 0.0, s2a
        base = float(np.clip(fallback_motion_energy, 0, 0.88))
        return round(base, 4), round(base, 4), round(base, 4)

    def completed(
        self,
        now: float,
        source_time: float | None = None,
        max_age_sec: float = 6.0,
    ):
        """Consume each RGB result once with its original skeleton, even if the pair separated."""
        with self._tier2b_cache_lock:
            ready, self._tier2b_scores = self._tier2b_scores, {}
        out = {}
        for pid, value in ready.items():
            if source_time is not None and len(value) >= 5:
                age = source_time - value[4]
            else:
                age = now - value[3]
            if age <= max_age_sec:
                out[pid] = value
        return out


class CameraPipelineWorker:
    """Single-camera worker managing capture, Tier 0-3 AI, MJPEG, WS telemetry, and async MP4."""

    def __init__(
        self,
        config: AppConfig,
        paths: RuntimePaths,
        zone_mask: ZoneMaskConfig,
        db: EventDatabase,
        notifier: AlertNotifier | None = None,
    ) -> None:
        self.config = config
        self.paths = paths
        self.zone_mask = zone_mask
        self.db = db
        from backend.app.core.adaptation import Companion

        self.companion = Companion(db)
        self.notifier = notifier

        yunet_path = resolve_safe_path(config.privacy.yunet_onnx, paths.repo_root)
        self.backend = _ModelBackend(config, paths)
        self.privacy_blur = DoubleFaceBlur(
            native_yunet=self.backend.native.get("yunet_mit"),
            yunet_onnx_path=yunet_path if yunet_path.is_file() else None,
            conf_threshold=config.privacy.yunet_conf_min,
            pose_head_expand_ratio=config.privacy.pose_head_expand_ratio,
            fail_closed=True,
        )
        self.dyad_tracker = DyadTracker(
            fps=config.camera.fps,
            window_sec=config.pipeline.window_sec,
            top_k_pairs=config.pipeline.top_k_pairs,
            exclude_polygons=zone_mask.exclude_polygons,
        )
        self.co_walking_veto = CoWalkingVeto(
            enabled=config.pipeline.co_walking_veto.enabled,
            post_observe_sec=config.pipeline.co_walking_veto.post_observe_sec,
            cosine_similarity_min=config.pipeline.co_walking_veto.cosine_similarity_min,
            yellow_threshold=float(self.backend._fusion_cfg.get("yellow_threshold", 0.52)),
            red_threshold=float(self.backend._fusion_cfg.get("red_threshold", 0.86)),
        )

        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._encode_queue_lock = threading.Lock()
        self._telemetry_cache_lock = threading.Lock()
        self._telemetry_cache_json: str = ""
        self._telemetry_cache_ts: float = 0.0
        self._telemetry_cache_sig: tuple[Any, ...] | None = None
        self._private_jpeg_ts: float = 0.0
        self._private_jpeg_bytes: bytes | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._grabber: _FrameGrabber | None = None
        self._started_monotonic = time.monotonic()

        self._running = False
        self._source_type: StreamSourceType | None = None
        self._source_uri: str = ""
        self._anonymize_faces: bool = True
        self._show_overlay: bool = False
        self._fall_channel_enabled: bool = True

        self._latest_jpeg: bytes = self._make_placeholder_jpeg("Camera chưa khởi chạy")
        self._latest_jpeg_valid: bool = True
        self.jpeg_seq: int = 0
        self.mjpeg_clients: int = 0
        self._last_raw_frame: np.ndarray | None = None
        self._last_blurred_frame: np.ndarray | None = None
        self._last_persons: list[PersonPose] = []
        self._last_pairs: list[Any] = []
        self._fps_actual: float = 0.0
        self._target_fps: float = float(config.pipeline.tier0_active_fps)
        self._rate_state: RateState = "ACTIVE"
        self._cooldown_until: float = 0.0
        self._motion_wake_until: float = 0.0
        self._cooldown_sec: float = 6.0
        self._single_cruise_fps: float = 6.0
        self._motion_poll_interval_sec: float = 0.20
        self._grabber_stall_timeout_sec: float = float(os.environ.get("CHILDWATCH_GRABBER_STALL_SEC", "4.5"))
        self._latency_window: deque[float] = deque(maxlen=10)
        self._frame_latency_ms: float = 0.0
        self._tier_active: str = "TIER_0_IDLE"
        self._alert_level: AlertLevel = "NORMAL"
        self._scene_state: SceneState = "idle"
        self._people_count: int = 0
        self._active_pairs: int = 0
        self._faces_blurred_count: int = 0
        self._motion_level: float = 0.0
        self._top_fusion_score: float | None = None
        self._behavior_probs: BehaviorLikelihood | None = None
        self._source_position_sec: float | None = None
        self._source_duration_sec: float | None = None
        self._frame_fit_mode: FrameFitMode = "native_16_9"
        self._tamper_ok: bool = True
        self._latest_event: EventRecord | None = None
        self._last_event_time: float = 0.0
        self._last_kind_time: dict[tuple[EventKind, AlertLevel], float] = {}
        self._last_pair_event_time: dict[tuple[tuple[int, int], EventKind, AlertLevel], float] = {}
        self._tamper_bad_since: float | None = None
        self._last_tamper_alert_time: float = 0.0
        self.private_clients = set()
        self.private_frame = None
        self.restricted = []
        self.zones = ZoneMonitor()
        self._encoders = threading.BoundedSemaphore(1)
        self._pending_encodes: int = 0
        self._max_encode_queue: int = 3
        self._event_seq: int = 0
        self._nvdec_active: bool = False
        self._unexpected_stop = False

        # Single source-timed ring buffer in Evidence.ring (no duplicate _blurred_ring deque).
        self._pair_roi_ring: dict[tuple[int, int], deque[np.ndarray]] = {}
        self._last_2a_time: dict[tuple[int, int], float] = {}
        self._last_2a_state: dict[tuple[int, int], tuple[float, float | None]] = {}
        self._last_2b_launch_time: dict[tuple[int, int], float] = {}
        self._min_2a_frames: int = 4
        self._max_normal_2a_per_frame: int = 3
        self.evidence = Evidence()
        self._blurred_ring = _EvidenceRingView(self)
        self.observations = Observations()
        self.last_frame_utc = None
        self.last_progress = time.monotonic()
        self._prev_gray: np.ndarray | None = None
        self._motion_prev_gray: np.ndarray | None = None
        self._watch_mask: np.ndarray = np.full((MOTION_GATE_H, MOTION_GATE_W), 255, dtype=np.uint8)
        self._zone_guard_mask: np.ndarray = np.zeros((MOTION_GATE_H, MOTION_GATE_W), dtype=np.uint8)
        self._rebuild_motion_masks()

    @staticmethod
    def _make_placeholder_jpeg(label: str) -> bytes:
        canvas = np.full((384, 672, 3), 26, dtype=np.uint8)
        cv2.putText(
            canvas,
            label,
            (40, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (235, 232, 224),
            2,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else b""

    def _validate_source(self, source_type: StreamSourceType, source_uri: str) -> int | str:
        uri = source_uri.strip()
        if source_type == "webcam":
            if not uri.isdigit():
                raise ValueError("Webcam source_uri must be a non-negative integer index (e.g. '0').")
            idx = int(uri)
            if idx < 0 or idx > 16:
                raise ValueError("Webcam index out of safe range (0..16).")
            return idx
        if source_type == "rtsp":
            if not RTSP_SCHEME_RE.match(uri):
                raise ValueError("RTSP source_uri must start with 'rtsp://'.")
            return uri
        if source_type == "video_file":
            resolved = resolve_safe_path(uri, self.paths.repo_root)
            if not resolved.is_file() or resolved.suffix.lower() not in VIDEO_SUFFIXES:
                raise ValueError("Video file not found or unsupported format.")
            return str(resolved)
        raise ValueError(f"Unsupported source_type: {source_type}")

    def start(
        self,
        source_type: StreamSourceType,
        source_uri: str,
        anonymize_faces: bool = True,
        fall_channel_enabled: bool = True,
    ) -> dict[str, Any]:
        capture_target = self._validate_source(source_type, source_uri)
        if any(z.enabled for z in self.restricted) and self.backend._pose_ort is None and self.backend._pose_yolo is None:
            raise ValueError("Vùng cấm cần bộ phát hiện người. Kiểm tra cấu hình camera.")
        if (
            source_type != "video_file"
            and self.backend.mode.startswith("smoke_test")
            and os.getenv("CHILDWATCH_SCHOOL_MODE") == "1"
        ):
            raise ValueError("Không chạy mô hình thử trên camera trường.")
        self.stop()
        if self._thread is not None and self._thread.is_alive():
            raise ValueError("Nguồn trước đang ngắt kết nối.")

        effective_anonymize = bool(anonymize_faces)

        # Pre-open capture for video_file so live preview appears fast when MJPEG client is connected;
        # NEVER assign pre-Pose preview frame into `_last_blurred_frame` (wait for full YuNet U Pose in _run_loop).
        initial_cap: cv2.VideoCapture | None = None
        first_jpeg = self._make_placeholder_jpeg("Dang khoi dong luong hinh anh...")
        first_jpeg_valid = True
        if source_type == "video_file":
            cap_probe = cv2.VideoCapture(capture_target)
            if cap_probe.isOpened():
                ok0, fr0 = cap_probe.read()
                if ok0 and fr0 is not None:
                    with self._frame_lock:
                        has_clients = self.mjpeg_clients > 0
                    if has_clients:
                        tw, th = self.config.pipeline.input_size
                        cy1, cy2, cx1, cx2 = detect_static_black_bar_crop(fr0)
                        fr0_res = fit_frame_letterbox(fr0[cy1:cy2, cx1:cx2], tw, th)
                        display0 = (
                            self.privacy_blur.blur_frame(fr0_res, anonymize=True).frame
                            if effective_anonymize
                            else fr0_res
                        )
                        ok_e, enc0 = cv2.imencode(".jpg", display0, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        if ok_e:
                            first_jpeg = enc0.tobytes()
                    else:
                        first_jpeg_valid = False
                    cap_probe.set(cv2.CAP_PROP_POS_FRAMES, 0)
                initial_cap = cap_probe
            else:
                cap_probe.release()

        safe_uri = mask_source_uri(source_uri) if source_type == "rtsp" else source_uri
        with self._lock:
            self.zones = ZoneMonitor(self.restricted, self.config.pipeline.input_size)
            self._rebuild_motion_masks()
            self._source_type = source_type
            self._source_uri = safe_uri
            self._anonymize_faces = effective_anonymize
            self._fall_channel_enabled = bool(fall_channel_enabled)
            self._stop_event.clear()
            self._running = True
            self._unexpected_stop = False
            self.last_progress = time.monotonic()
            self.dyad_tracker._tracks.clear()
            self.dyad_tracker._tubes.clear()
            self.evidence = Evidence()
            self._blurred_ring._synth_idx = 0
            self.observations = Observations()
            self.companion.scene = None
            self.last_frame_utc = None
            self._latest_event = None
            self._tamper_bad_since = None
            self._last_event_time = 0
            self._last_kind_time.clear()
            self._last_pair_event_time.clear()
            self._tamper_ok = True
            self._pair_roi_ring.clear()
            self._last_2a_time.clear()
            self._last_2a_state.clear()
            self._last_2b_launch_time.clear()
            self._prev_gray = None
            self._motion_prev_gray = None
            self._latency_window.clear()
            self._frame_latency_ms = 0.0
            self._rate_state = "ACTIVE"
            self._cooldown_until = 0.0
            self._motion_wake_until = 0.0
            self._target_fps = float(self.config.pipeline.tier0_active_fps)
            self._faces_blurred_count = 0
            self._motion_level = 0.0
            self._top_fusion_score = None
            self._behavior_probs = compute_behavior_likelihood(
                None,
                "NORMAL",
                0,
                0.0,
                self.co_walking_veto.yellow_threshold,
                self.co_walking_veto.red_threshold,
            )
            self._scene_state = "monitoring"
            self._source_position_sec = 0.0 if source_type == "video_file" else None
            self._source_duration_sec = None
            self._frame_fit_mode = "native_16_9"
            self._show_overlay = False
            self.co_walking_veto.reset()
            self.backend.reset_tracking()
            self.backend.warmup_tier2b()
            self._tier_active = (
                "TIER_2_DUAL_STREAM" if self.backend.mode == "dual_stream_onnx" else "TIER_1_SMOKE_FALLBACK"
            )

        with self._frame_lock:
            self._last_raw_frame = None
            self._last_blurred_frame = None
            self._last_persons = []
            self._last_pairs = []
            self._latest_jpeg = first_jpeg
            self._latest_jpeg_valid = first_jpeg_valid
            self.jpeg_seq += 1

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(capture_target, source_type, initial_cap),
            name="childwatch-cam1-worker",
            daemon=True,
        )
        self._thread.start()
        return {
            "stream_running": True,
            "source_type": source_type,
            "source_uri": safe_uri,
            "mode": self.backend.mode,
        }

    def stop(self) -> dict[str, Any]:
        self.close_private()
        self._stop_event.set()
        self._unexpected_stop = False
        grabber = self._grabber
        if grabber is not None:
            grabber.stop(timeout=1.5)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            if thread is None or not thread.is_alive():
                self._thread = None
            self._grabber = None
            self._running = False
            self._fps_actual = 0.0
            self._frame_latency_ms = 0.0
            self._tier_active = "TIER_0_IDLE"
            self._alert_level = "NORMAL"
            self._scene_state = "idle"
            self._people_count = 0
            self._active_pairs = 0
            self._faces_blurred_count = 0
            self._motion_level = 0.0
            self._top_fusion_score = None
            self._behavior_probs = None
            self._source_position_sec = None
            self._source_duration_sec = None
        placeholder = self._make_placeholder_jpeg("Camera dang tam dung")
        with self._frame_lock:
            self._last_raw_frame = None
            self._last_blurred_frame = None
            self._last_persons = []
            self._last_pairs = []
            self._latest_jpeg = placeholder
            self._latest_jpeg_valid = True
            self.jpeg_seq += 1
        return {"stream_running": False, "stopped_at_utc": utc_now_iso()}

    def activate_model(self, model_id: str) -> tuple[bool, str]:
        if self.backend.native:
            return False, "Bộ bốn mô hình Jetson chỉ được thay khi bảo trì và khởi động lại."
        if self._running or (self._thread and self._thread.is_alive()):
            return False, "Dừng camera trước khi đổi cấu hình."
        candidate = _ModelBackend(self.config, self.paths)
        if not candidate.select(model_id):
            candidate.close()
            return False, "Không nạp đủ thành phần. Giữ nguyên bản đang dùng."
        old_backend = self.backend
        self.backend = candidate
        self.co_walking_veto.yellow_threshold = float(
            self.backend._fusion_cfg.get("yellow_threshold", 0.52)
        )
        self.co_walking_veto.red_threshold = float(
            self.backend._fusion_cfg.get("red_threshold", 0.86)
        )
        self.co_walking_veto.reset()
        old_backend.close()
        return True, "Đã nạp " + model_id

    def _rebuild_motion_masks(self) -> None:
        """Precompute 168x96 watch_mask (excl. polygons) and dilated zone_guard_mask (15-20%)."""
        tw, th = self.config.pipeline.input_size
        sx = float(MOTION_GATE_W) / float(max(1, tw))
        sy = float(MOTION_GATE_H) / float(max(1, th))
        watch = np.full((MOTION_GATE_H, MOTION_GATE_W), 255, dtype=np.uint8)
        for poly in getattr(self.dyad_tracker, "_exclude_polys", ()):
            arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if len(arr) >= 3:
                scaled = np.round(arr * np.array([sx, sy], dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(watch, [scaled], 0)
        zone_guard = np.zeros((MOTION_GATE_H, MOTION_GATE_W), dtype=np.uint8)
        active_zones = self.zones.zones
        if not active_zones and self.restricted:
            active_zones = ZoneMonitor(self.restricted, self.config.pipeline.input_size).zones
        if active_zones:
            for occ in active_zones.values():
                arr = np.asarray(occ.contour, dtype=np.float32).reshape(-1, 2)
                if len(arr) >= 3:
                    scaled = np.round(arr * np.array([sx, sy], dtype=np.float32)).astype(np.int32)
                    cv2.fillPoly(zone_guard, [scaled], 255)
            # Dilate ~10 px radius at 168x96 (~15-20% buffer around restricted polygons)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            zone_guard = cv2.dilate(zone_guard, kernel, iterations=1)
            zone_guard = cv2.bitwise_and(zone_guard, watch)
        self._watch_mask = watch
        self._zone_guard_mask = zone_guard

    def check_motion_gate(self, frame_672x384: np.ndarray) -> MotionGateResult:
        """Ultra-lightweight 168x96 motion gate resistant to uniform lighting shifts."""
        small = cv2.resize(frame_672x384, (MOTION_GATE_W, MOTION_GATE_H), interpolation=cv2.INTER_AREA)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_small, (3, 3), 0)
        prev = self._motion_prev_gray
        self._motion_prev_gray = blurred
        if prev is None or prev.shape != blurred.shape:
            return MotionGateResult(False, False, 0.0, 0.0, 0.0)

        diff_signed = blurred.astype(np.int16) - prev.astype(np.int16)
        watch_bool = self._watch_mask > 0
        if np.any(watch_bool):
            global_shift = int(np.median(diff_signed[watch_bool]))
        else:
            global_shift = int(np.median(diff_signed))
        abs_diff = np.abs(diff_signed - global_shift)
        changed = abs_diff > 18

        zone_bool = self._zone_guard_mask > 0
        if np.any(zone_bool):
            zone_ratio = float(np.mean(changed[zone_bool]))
            zone_motion_hit = zone_ratio >= 0.015
        else:
            zone_ratio = 0.0
            zone_motion_hit = False

        if np.any(watch_bool):
            scene_ratio = float(np.mean(changed[watch_bool]))
            scene_motion_hit = scene_ratio >= 0.012
            motion_energy = float(np.mean(abs_diff[watch_bool])) / 64.0
        else:
            scene_ratio = 0.0
            scene_motion_hit = False
            motion_energy = 0.0

        return MotionGateResult(
            zone_motion_hit=zone_motion_hit,
            scene_motion_hit=scene_motion_hit,
            zone_ratio=zone_ratio,
            scene_ratio=scene_ratio,
            motion_energy=motion_energy,
        )

    @staticmethod
    def _person_pre_fall_ratio(person: PersonPose) -> bool:
        x1, y1, x2, y2 = person.bbox
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        return (w / h) >= 1.15

    def _person_in_zone_guard(self, person: PersonPose) -> bool:
        if not self.zones.zones or not np.any(self._zone_guard_mask):
            return False
        tw, th = self.config.pipeline.input_size
        sx = float(MOTION_GATE_W) / float(max(1, tw))
        sy = float(MOTION_GATE_H) / float(max(1, th))
        fx, fy = foot(person)
        x1, y1, x2, y2 = person.bbox
        probe_pts = (
            (fx, fy),
            (x1, y2),
            (x2, y2),
            (0.5 * (x1 + x2), 0.5 * (y1 + y2)),
        )
        for px, py in probe_pts:
            gx = int(np.clip(round(px * sx), 0, MOTION_GATE_W - 1))
            gy = int(np.clip(round(py * sy), 0, MOTION_GATE_H - 1))
            if self._zone_guard_mask[gy, gx] > 0:
                return True
        return False

    def _update_rate_state(
        self,
        *,
        now_sec: float,
        source_type: StreamSourceType,
        persons: list[PersonPose],
        current_level: AlertLevel,
        zone_motion_hit: bool,
        scene_motion_hit: bool,
        pending_pairs: bool,
    ) -> float:
        """4-state adaptive FPS machine: HIBERNATE (1) <-> SINGLE_CRUISE (6) <-> ACTIVE/COOLDOWN (12)."""
        active_fps = float(self.config.pipeline.tier0_active_fps)
        hibernate_fps = float(self.config.pipeline.tier0_hibernate_fps)
        cruise_fps = float(self._single_cruise_fps)

        active_trigger = (
            source_type == "video_file"
            or len(persons) >= 2
            or any(self._person_pre_fall_ratio(p) for p in persons)
            or any(self._person_in_zone_guard(p) for p in persons)
            or zone_motion_hit
            or bool(self.zones.occupied())
            or bool(self.evidence.pending)
            or pending_pairs
            or bool(self.backend._tier2b_scores)
            or self.co_walking_veto.has_active_windows()
            or current_level != "NORMAL"
        )

        if active_trigger:
            self._rate_state = "ACTIVE"
            self._cooldown_until = 0.0
            return active_fps

        if self._rate_state == "ACTIVE":
            self._rate_state = "COOLDOWN"
            self._cooldown_until = now_sec + self._cooldown_sec
            return active_fps

        if self._rate_state == "COOLDOWN":
            if now_sec < self._cooldown_until:
                return active_fps
            if len(persons) == 1:
                self._rate_state = "SINGLE_CRUISE"
                return cruise_fps
            if scene_motion_hit:
                self._rate_state = "SINGLE_CRUISE"
                self._motion_wake_until = now_sec + 1.0
                return cruise_fps
            self._rate_state = "HIBERNATE"
            return hibernate_fps

        if self._rate_state == "SINGLE_CRUISE":
            if len(persons) == 1:
                return cruise_fps
            if scene_motion_hit:
                self._motion_wake_until = now_sec + 1.0
                return cruise_fps
            if now_sec < self._motion_wake_until:
                return cruise_fps
            self._rate_state = "HIBERNATE"
            return hibernate_fps

        # HIBERNATE
        if len(persons) == 1:
            self._rate_state = "SINGLE_CRUISE"
            return cruise_fps
        if scene_motion_hit:
            self._rate_state = "SINGLE_CRUISE"
            self._motion_wake_until = now_sec + 1.0
            return cruise_fps
        return hibernate_fps

    def close_private(self):
        with self._frame_lock:
            self.private_clients.clear()
            self.private_frame = None

    def publish_private(self, frame):
        # A single transient slot, never part of the evidence or shared preview.
        with self._frame_lock:
            if self.private_clients:
                self.private_frame = (time.perf_counter(), frame)

    def try_register_mjpeg_client(self, max_clients: int) -> bool:
        """Atomically register an MJPEG client if under `max_clients`; return False when at capacity."""
        limit = max(1, int(max_clients))
        with self._frame_lock:
            if self.mjpeg_clients >= limit:
                return False
            self.mjpeg_clients += 1
            return True

    def register_mjpeg_client(self) -> None:
        with self._frame_lock:
            self.mjpeg_clients += 1

    def unregister_mjpeg_client(self) -> None:
        with self._frame_lock:
            self.mjpeg_clients = max(0, self.mjpeg_clients - 1)

    def set_live_display_options(
        self,
        *,
        anonymize_faces: bool | None = None,
        show_overlay: bool | None = None,
    ) -> dict[str, Any]:
        """Toggle global live MJPEG face anonymization and optional debug overlay (Admin-controlled Option A)."""
        with self._lock:
            if anonymize_faces is not None:
                self._anonymize_faces = bool(anonymize_faces)
            if show_overlay is not None:
                self._show_overlay = bool(show_overlay)
            live_anonymize = self._anonymize_faces
            live_overlay = self._show_overlay
            running = self._running
            alert_level = self._alert_level

        with self._frame_lock:
            base_frame = self._last_blurred_frame if live_anonymize else (
                self._last_raw_frame if self._last_raw_frame is not None else self._last_blurred_frame
            )
            if running and base_frame is not None:
                if self.mjpeg_clients > 0:
                    rendered = (
                        draw_live_overlay(base_frame, self._last_persons, self._last_pairs, alert_level)
                        if live_overlay
                        else base_frame
                    )
                    ok_jpg, encoded = cv2.imencode(
                        ".jpg",
                        rendered,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 75],
                    )
                    if ok_jpg:
                        self._latest_jpeg = encoded.tobytes()
                        self._latest_jpeg_valid = True
                        self.jpeg_seq += 1
                else:
                    self._latest_jpeg_valid = False
        return {
            "anonymize_faces": live_anonymize,
            "show_overlay": live_overlay,
            "stream_running": running,
        }

    def set_anonymize_faces(self, enabled: bool) -> dict[str, Any]:
        """Backward-compatible wrapper toggling live MJPEG face anonymization."""
        return self.set_live_display_options(anonymize_faces=enabled)

    def get_latest_jpeg_with_seq(self) -> tuple[bytes, int]:
        """Return (jpeg_bytes, jpeg_seq), encoding on-demand once if no MJPEG client was active."""
        with self._lock:
            live_anonymize = self._anonymize_faces
            live_overlay = self._show_overlay
            alert_level = self._alert_level
        with self._frame_lock:
            if not self._latest_jpeg_valid:
                base_frame = self._last_blurred_frame if live_anonymize else (
                    self._last_raw_frame if self._last_raw_frame is not None else self._last_blurred_frame
                )
                if base_frame is not None:
                    rendered = (
                        draw_live_overlay(base_frame, self._last_persons, self._last_pairs, alert_level)
                        if live_overlay
                        else base_frame
                    )
                    ok_jpg, encoded = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok_jpg:
                        self._latest_jpeg = encoded.tobytes()
                        self._latest_jpeg_valid = True
                        self.jpeg_seq += 1
            return self._latest_jpeg, self.jpeg_seq

    def get_latest_jpeg(self) -> bytes:
        return self.get_latest_jpeg_with_seq()[0]

    def get_latest_blurred_jpeg(self) -> bytes:
        """Encode a guaranteed 100% face-blurred, overlay-free JPEG directly from `_last_blurred_frame`."""
        with self._frame_lock:
            frame = self._last_blurred_frame
        if frame is None:
            return b""
        ok_jpg, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return encoded.tobytes() if ok_jpg else b""

    def get_snapshot_jpeg(self) -> bytes:
        """Return a guaranteed face-blurred, overlay-free JPEG snapshot."""
        return self.get_latest_blurred_jpeg()

    def get_telemetry(self) -> LiveTelemetryFrame:
        vm = psutil.virtual_memory()
        health = DeviceHealth(
            device="Jetson Orin Nano 8GB / GPU Dev",
            ram_used_mb=int(vm.used // (1024 * 1024)),
            ram_total_mb=int(vm.total // (1024 * 1024)),
            gpu_temp_c=_read_gpu_temp_c(),
            uptime_sec=int(time.monotonic() - self._started_monotonic),
        )
        with self._lock:
            return LiveTelemetryFrame(
                timestamp_utc=utc_now_iso(),
                stream_running=self._running,
                source_type=self._source_type,
                fps_actual=round(self._fps_actual, 2),
                target_fps=round(self._target_fps, 1),
                frame_latency_ms=round(self._frame_latency_ms, 1),
                tier_active=self._tier_active,
                alert_level=self._alert_level,
                scene_state=self._scene_state,
                people_count=self._people_count,
                active_pairs=self._active_pairs,
                faces_blurred_count=self._faces_blurred_count,
                motion_level=round(self._motion_level, 3),
                top_fusion_score=(
                    round(self._top_fusion_score, 4) if self._top_fusion_score is not None else None
                ),
                behavior_probs=self._behavior_probs,
                source_position_sec=(
                    round(self._source_position_sec, 2) if self._source_position_sec is not None else None
                ),
                source_duration_sec=(
                    round(self._source_duration_sec, 2) if self._source_duration_sec is not None else None
                ),
                frame_fit_mode=self._frame_fit_mode,
                tamper_ok=self._tamper_ok,
                anonymize_faces=self._anonymize_faces,
                show_overlay=self._show_overlay,
                device_health=health,
                latest_event=self._latest_event,
                shadow_mode=self.config.device.shadow_mode,
                last_frame_utc=self.last_frame_utc,
            )

    def get_telemetry_json_cached(self, min_interval_sec: float | None = None) -> str:
        """Return a shared serialized LiveTelemetryFrame JSON across all /ws/live clients.

        Reuses the latest JSON payload within `min_interval_sec` (default 0.20s active,
        0.90s idle/hibernate) unless key operational state fields changed.
        """
        with self._lock:
            running = self._running
            scene_state = self._scene_state
            latest_ev = self._latest_event
            sig = (
                running,
                latest_ev.event_id if latest_ev is not None else None,
                latest_ev.review.review_state if latest_ev is not None else None,
                latest_ev.privacy.clip_state if latest_ev is not None else None,
                self._alert_level,
                scene_state,
                self._anonymize_faces,
                self._show_overlay,
                self._tamper_ok,
                self.config.device.shadow_mode,
            )
        ttl = (
            float(min_interval_sec)
            if min_interval_sec is not None
            else (0.20 if (running and scene_state != "hibernate") else 0.90)
        )
        now = time.monotonic()
        with self._telemetry_cache_lock:
            if (
                self._telemetry_cache_json
                and self._telemetry_cache_sig == sig
                and (now - self._telemetry_cache_ts) < ttl
            ):
                return self._telemetry_cache_json
            payload = self.get_telemetry().model_dump_json()
            self._telemetry_cache_json = payload
            self._telemetry_cache_ts = time.monotonic()
            self._telemetry_cache_sig = sig
            return payload

    def _check_tamper(self, frame: np.ndarray, *, check_scene: bool = True) -> bool:
        """Return True if camera image is healthy; False if occluded/black/blank."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        std_val = float(np.std(gray))
        mean_val = float(np.mean(gray))
        if std_val < 5.0 or mean_val < 8.0 or mean_val > 248.0:
            return False
        if not check_scene:
            return True
        return self.observations.scene(gray)

    def sync_event_update(self, updated: EventRecord) -> None:
        """Keep in-memory latest_event synchronized after async MP4 or teacher review."""
        with self._lock:
            if self._latest_event is not None and self._latest_event.event_id == updated.event_id:
                self._latest_event = updated

    def _on_clip_updated(self, updated: EventRecord) -> None:
        self.sync_event_update(updated)

    def _encode(self, eid, frames, fps, full):
        path = self.db.event_media_dir(eid) / "clip.mp4"
        timing = self.evidence.timing.pop(eid, None)

        if self.db.is_disk_critical():
            updated = self.db.update_clip_state(
                eid,
                "failed",
                None,
                clip_reason="Tạm ngừng tạo clip do ổ đĩa vượt 92%.",
            )
            if updated is not None:
                self._on_clip_updated(updated)
            return

        with self._encode_queue_lock:
            if self._pending_encodes >= self._max_encode_queue:
                updated = self.db.update_clip_state(
                    eid,
                    "failed",
                    None,
                    clip_reason="Hàng đợi nén clip đầy.",
                )
                if updated is not None:
                    self._on_clip_updated(updated)
                return
            self._pending_encodes += 1

        def encode():
            acquired = False
            try:
                self._encoders.acquire()
                acquired = True
            finally:
                with self._encode_queue_lock:
                    self._pending_encodes = max(0, self._pending_encodes - 1)
            try:
                _encode_mp4_worker(frames, path, fps, eid, self.db, self._on_clip_updated, full, timing)
            finally:
                if acquired:
                    self._encoders.release()

        threading.Thread(target=encode, name="mp4-" + eid, daemon=True).start()

    def _emit_event(
        self,
        level: AlertLevel,
        event_kind: EventKind,
        scores: EventScores,
        face_blurred_ratio: float,
        onset_iso: str,
        frame_time: float | None = None,
        zone=None,
    ) -> EventRecord | None:
        # Enforce Config A yellow_daily_cap to prevent teacher alert fatigue (never suppresses RED/fall).
        if (
            level == "YELLOW_REVIEW"
            and event_kind not in ("tamper", "fall")
            and self._source_type != "video_file"
        ):
            today_yellow = self.db.count_events_today("YELLOW_REVIEW")
            if today_yellow >= self.config.ops.yellow_daily_cap:
                from backend.app.core.db import VN

                with self.db.tx() as c:
                    c.execute(
                        "INSERT INTO daily(day,limited) VALUES(?,1) ON CONFLICT(day) DO UPDATE SET limited=limited+1",
                        (str(datetime.now(VN).date()),),
                    )
                self._last_event_time = time.monotonic()
                return None

        now = time.monotonic()
        date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
        prefix = f"EVT-{date_tag}-{self.config.camera.id.replace('-', '')}-"
        n_kf = self.config.privacy.keyframes_per_event
        with self._lock:
            db_next = self.db.next_sequence_for_prefix(prefix)
            self._event_seq = max(self._event_seq + 1, db_next)
            seq = self._event_seq
            kf_frames = (
                self.evidence.sample_keyframes(frame_time, count=n_kf)
                if event_kind != "tamper"
                else []
            )
            fallback_frames = (
                [f for _, f in self.evidence.ring]
                if (event_kind != "tamper" and frame_time is None and self.evidence.ring)
                else []
            )

        event_id = f"{prefix}{seq:04d}"
        media_dir = self.db.event_media_dir(event_id)
        media_dir.mkdir(parents=True, exist_ok=True)

        # Fast-Path <= 3.0s: write 3 blurred keyframes guaranteed < 150 KB from Evidence.ring
        kf_urls: list[str] = []
        if kf_frames:
            for kf_i, fr in enumerate(kf_frames):
                jpg = encode_keyframe_jpeg(fr, max_bytes=150_000)
                (media_dir / f"kf_{kf_i}.jpg").write_bytes(jpg)
                kf_urls.append(f"/api/v1/events/{event_id}/keyframe/{kf_i}")

        msg_map = {
            "fight": f"Cần giáo viên xác minh tại {self.config.camera.name}",
            "bullying_corner": f"Cần chú ý khu vực tương tác tại {self.config.camera.name}",
            "fall": f"Cần kiểm tra hỗ trợ té ngã tại {self.config.camera.name}",
            "tamper": f"Cần kiểm tra tín hiệu camera tại {self.config.camera.name}",
        }

        if zone:
            prefix = "Phát hiện người trong vùng cấm" if zone.unknown_entry else "Có người vào vùng cấm"
            msg_map["restricted_entry"] = f"{prefix} · {zone.name} · {self.config.camera.name}"
        disk_critical = self.db.is_disk_critical()
        has_media_frames = bool(kf_frames)
        can_build_clip = self.config.privacy.async_mp4_enabled and has_media_frames and not disk_critical
        clip_state: Any = "building_async" if can_build_clip else "failed"
        clip_reason = (
            "Tạm ngừng tạo clip do ổ đĩa vượt 92%."
            if (disk_critical and self.config.privacy.async_mp4_enabled and has_media_frames)
            else None
        )
        violence = event_kind in ("fight", "bullying_corner") and frame_time is not None
        record = EventRecord(
            event_id=event_id,
            device_id=self.config.device.device_id,
            camera_id=self.config.camera.id,
            zone_type=self.config.camera.zone_type,
            zone=zone,
            level=level,
            event_kind=event_kind,
            message=msg_map[event_kind],
            scores=scores,
            timestamps=EventTimestamps(
                onset_utc=onset_iso,
                sent_utc=utc_now_iso(),
                ntp_offset_ms=getattr(self, "_offset_ms", None),
            ),
            review=EventReview(
                ack_deadline_sec=self.config.ops.ack_deadline_sec,
                review_due_hours=24,
                review_state="pending",
                training_label=None,
            ),
            privacy=EventPrivacy(
                face_blur_method=self.config.privacy.face_blur_method,
                face_blurred_ratio=round(float(np.clip(face_blurred_ratio, 0.0, 1.0)), 4),
                keyframes=kf_urls,
                protected_media=True,
                clip_state=clip_state,
                clip_reason=clip_reason,
                clip_policy="violence_8_7" if violence else "legacy_6",
                clip_url=None,
                auto_purge_days=self.config.privacy.auto_purge_days,
            ),
            model_version=self.backend.model_version,
            is_demo=self._source_type == "video_file",
            shadow_mode=self.config.device.shadow_mode,
        )
        if self.observations.shifted or not self._tamper_ok:
            record.environment = self.companion.policy["environment"]
        else:
            self.companion.annotate(record)
        self.db.insert_event(record)
        if violence and self.zones.occupied():
            self.db.link_visits(record, self.zones.occupied())

        if can_build_clip:
            if frame_time is not None:
                self.evidence.begin(event_id, frame_time, violence)
            else:
                fps = float(self.config.camera.fps)
                self._encode(event_id, fallback_frames, fps, len(fallback_frames) >= 6 * fps)

        with self._lock:
            self._latest_event = record
            if event_kind != "tamper":
                self._last_event_time = now
        return record

    def _open_capture(self, capture_target: int | str, source_type: StreamSourceType) -> cv2.VideoCapture:
        self._nvdec_active = False
        if source_type == "rtsp":
            use_nvdec = os.environ.get("CHILDWATCH_JETSON_NVDEC", "").strip().lower() in ("1", "true", "yes")
            if use_nvdec:
                try:
                    tw, th = self.config.pipeline.input_size
                    gst_pipe = build_nvdec_gstreamer_pipeline(str(capture_target), tw, th)
                    cap_gst = cv2.VideoCapture(gst_pipe, cv2.CAP_GSTREAMER)
                    if cap_gst.isOpened():
                        self._nvdec_active = True
                        return cap_gst
                    cap_gst.release()
                except Exception:
                    pass
            existing_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "").strip()
            if not existing_opts:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
            elif "stimeout;" not in existing_opts:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"{existing_opts}|stimeout;5000000"
            cap = cv2.VideoCapture(str(capture_target), cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(str(capture_target))
        else:
            cap = cv2.VideoCapture(capture_target)
        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        return cap

    def _maybe_emit_tamper_alert(self, now_sec: float, tamper_ok: bool) -> None:
        """Emit a tamper event + push notification if camera stays offline/covered >= 60s."""
        if tamper_ok:
            self._tamper_bad_since = None
            return
        if self._tamper_bad_since is None:
            self._tamper_bad_since = now_sec
            return
        threshold_sec = float(os.environ.get("CHILDWATCH_TAMPER_ALERT_SEC", "60.0"))
        cooldown_sec = 900.0  # 15 minutes anti-spam cooldown
        if (now_sec - self._tamper_bad_since) >= threshold_sec and (
            self._last_tamper_alert_time == 0.0 or (now_sec - self._last_tamper_alert_time) >= cooldown_sec
        ):
            self._last_tamper_alert_time = now_sec
            self._emit_event(
                level="YELLOW_REVIEW",
                event_kind="tamper",
                scores=EventScores(
                    dyad_gcn=0.0,
                    videomae_small=0.0,
                    fusion_score=0.0,
                    co_walking_veto=False,
                ),
                face_blurred_ratio=1.0,
                onset_iso=utc_now_iso(),
            )

    def _sync_drop_pairs(
        self,
        live_tube_ids: set[tuple[int, int]],
        active_pair_ids: set[tuple[int, int]] | None = None,
    ) -> None:
        """Synchronously drop ROI buffers and 2A/2B scheduling state for pruned or reset pairs."""
        drop_ids = (
            self.dyad_tracker.last_pruned_pairs
            | self.dyad_tracker.last_reset_pairs
            | (set(self._pair_roi_ring.keys()) - live_tube_ids)
            | (set(self._last_2a_time.keys()) - live_tube_ids)
            | (set(self._last_2a_state.keys()) - live_tube_ids)
            | (set(self._last_2b_launch_time.keys()) - live_tube_ids)
        )
        for pid in drop_ids:
            self._pair_roi_ring.pop(pid, None)
            self._last_2a_time.pop(pid, None)
            self._last_2a_state.pop(pid, None)
            self._last_2b_launch_time.pop(pid, None)
        # Hard safety cap to guarantee flat RAM even under extreme churn
        if len(self._pair_roi_ring) > 24:
            keep = active_pair_ids if active_pair_ids is not None else live_tube_ids
            for pid in list(self._pair_roi_ring.keys()):
                if pid not in keep:
                    self._pair_roi_ring.pop(pid, None)
                    self._last_2b_launch_time.pop(pid, None)
                    if len(self._pair_roi_ring) <= 24:
                        break

    def _should_crop_pair_roi(
        self,
        pair: Any,
        *,
        pending: dict[tuple[int, int], Any],
        s2a: float,
    ) -> bool:
        """Selectively crop 224x224 ROI only for close, approaching, or suspicious pairs."""
        pid = pair.pair_id
        return (
            pair.normalized_distance <= self.dyad_tracker.roi_max_distance
            or pair.bbox_iou > 0.0
            or pair.closing_speed >= 0.8
            or pid in pending
            or pid in self.co_walking_veto._windows
            or s2a >= 0.35
        )

    def _evaluate_pairs_dual_stream(
        self,
        *,
        frame: np.ndarray,
        pairs: list[Any],
        pending: dict[tuple[int, int], Any],
        pose_time: float,
        target_w: int,
        target_h: int,
        motion_energy: float,
    ) -> dict[tuple[int, int], tuple[float, float, float]]:
        """Schedule Tier 2A (adaptive stride + startup threshold) and Tier 2B (selective ROI + priority)."""
        pair_scores: dict[tuple[int, int], tuple[float, float, float]] = {}
        if not pairs:
            return pair_scores

        if self.backend._dyad_ort is None and self.backend._vmae_ort is None:
            for pair in pairs:
                fallback = min(0.85, 0.45 * motion_energy + 0.5 * pair.priority_score)
                base = round(float(np.clip(fallback, 0.0, 0.88)), 4)
                pair_scores[pair.pair_id] = (base, base, base)
            return pair_scores

        base_stride = float(self.config.pipeline.stride_sec)
        fast_stride = min(0.25, base_stride)

        suspicious_pairs: list[tuple[Any, bool]] = []
        normal_pairs: list[tuple[Any, bool]] = []
        for pair in pairs:
            pid = pair.pair_id
            prev_s2a, _prev_margin = self._last_2a_state.get(pid, (0.0, None))
            is_susp = (
                pid in pending
                or pid in self.co_walking_veto._windows
                or prev_s2a >= 0.35
            )
            if is_susp:
                suspicious_pairs.append((pair, True))
            else:
                normal_pairs.append((pair, False))

        # Step 3: Adaptive stride (0.5s normal / 0.25s suspicious), startup >= 4 frames, smooth staggering
        normal_2a_ran = 0
        pair_2a_out: dict[tuple[int, int], tuple[float, float | None]] = {}
        for pair, is_susp in (*suspicious_pairs, *normal_pairs):
            pid = pair.pair_id
            prev_s2a, prev_margin = self._last_2a_state.get(pid, (0.0, None))
            if pair.window_length < self._min_2a_frames:
                pair_2a_out[pid] = (0.0, None)
                continue
            stride = fast_stride if is_susp else base_stride
            last_t = self._last_2a_time.get(pid)
            is_due = (last_t is None) or ((pose_time - last_t) >= (stride - 1e-6))
            if is_due and self.backend._dyad_ort is not None:
                if not is_susp and normal_2a_ran >= self._max_normal_2a_per_frame:
                    pair_2a_out[pid] = (prev_s2a, prev_margin)
                    continue
                tensor = self.dyad_tracker.get_dyad_tensor(pid)
                s2a_val, margin_val = self.backend.infer_tier2a(tensor)
                cur_s2a = round(float(s2a_val), 4) if s2a_val is not None else 0.0
                self._last_2a_time[pid] = pose_time
                self._last_2a_state[pid] = (cur_s2a, margin_val)
                pair_2a_out[pid] = (cur_s2a, margin_val)
                if not is_susp:
                    normal_2a_ran += 1
            else:
                pair_2a_out[pid] = (prev_s2a, prev_margin)

        # Step 4a: Selective 224x224 BGR ROI cropping (skip BGR->RGB on main thread; converted via LUT on worker)
        if self.backend._vmae_ort is not None:
            for pair in pairs:
                pid = pair.pair_id
                cur_s2a, _margin = pair_2a_out.get(pid, (0.0, None))
                if not self._should_crop_pair_roi(pair, pending=pending, s2a=cur_s2a):
                    continue
                roi_box = self.dyad_tracker.get_pair_roi_bbox(pid, target_w, target_h)
                if roi_box is not None:
                    rx1, ry1, rx2, ry2 = roi_box
                    crop_224 = cv2.resize(frame[ry1:ry2, rx1:rx2], (224, 224), interpolation=cv2.INTER_LINEAR)
                    buf = self._pair_roi_ring.setdefault(pid, deque(maxlen=16))
                    buf.append(crop_224)

            # Step 4b: Priority-ordered Semaphore(1) dispatch with 2-tier pose_time cooldown (0.25s tier1 / 0.50s normal)
            vmae_candidates: list[tuple[tuple[int, int, float, float, float], Any, float, deque[np.ndarray]]] = []
            for pair in pairs:
                pid = pair.pair_id
                cur_s2a, cur_margin = pair_2a_out.get(pid, (0.0, None))
                if cur_margin is None:
                    continue
                roi_buf = self._pair_roi_ring.get(pid)
                if roi_buf is None or len(roi_buf) < 16:
                    continue
                is_tier1 = (
                    pid in pending
                    or pid in self.co_walking_veto._windows
                    or cur_s2a >= 0.35
                )
                last_2b = self._last_2b_launch_time.get(pid)
                wait_sec = (pose_time - last_2b) if last_2b is not None else 1e6
                min_vmae_wait = fast_stride if is_tier1 else base_stride
                if wait_sec < (min_vmae_wait - 1e-6):
                    continue
                if is_tier1:
                    in_review = 1 if (pid in pending or pid in self.co_walking_veto._windows) else 0
                    sort_key = (1, in_review, round(cur_s2a, 4), min(wait_sec, 10.0), pair.priority_score)
                else:
                    eff_prio = pair.priority_score + 0.15 * min(wait_sec, 4.0)
                    sort_key = (0, 0, round(eff_prio, 4), min(wait_sec, 10.0), pair.priority_score)
                vmae_candidates.append((sort_key, pair, cur_margin, roi_buf))

            if vmae_candidates:
                vmae_candidates.sort(key=lambda item: item[0], reverse=True)
                _sort_key, top_cand, top_margin, top_roi_buf = vmae_candidates[0]
                if self.backend.launch_tier2b(
                    pair_id=top_cand.pair_id,
                    roi_frames=top_roi_buf,
                    margin_a=top_margin,
                    occlusion_ratio=top_cand.occlusion_ratio,
                    source_time=pose_time,
                ):
                    self._last_2b_launch_time[top_cand.pair_id] = pose_time

        for pair in pairs:
            pid = pair.pair_id
            cur_s2a, _ = pair_2a_out.get(pid, (0.0, None))
            if self.backend._vmae_ort is not None:
                pair_scores[pid] = (round(cur_s2a, 4), 0.0, 0.0)
            else:
                pair_scores[pid] = (round(cur_s2a, 4), 0.0, round(cur_s2a, 4))
        return pair_scores

    def _allow_event_emission(
        self,
        *,
        pair_id: tuple[int, int] | None,
        event_kind: EventKind,
        level: AlertLevel,
        pose_time: float,
        pair_cooldown_sec: float = 6.0,
        camera_floor_sec: float = 2.0,
        prune_after_sec: float = 30.0,
    ) -> bool:
        """Two-tier cooldown: 6.0s per (pair_id, kind, level) + 2.0s camera-wide floor for distinct pairs."""
        stale_pairs = [
            k
            for k, ts in self._last_pair_event_time.items()
            if (pose_time - ts) > prune_after_sec or ts > pose_time + 1.0
        ]
        for k in stale_pairs:
            del self._last_pair_event_time[k]
        stale_kinds = [
            k
            for k, ts in self._last_kind_time.items()
            if (pose_time - ts) > prune_after_sec or ts > pose_time + 1.0
        ]
        for k in stale_kinds:
            del self._last_kind_time[k]

        cam_key = (event_kind, level)
        last_cam = self._last_kind_time.get(cam_key)
        if pair_id is None:
            if last_cam is not None and (pose_time - last_cam) < pair_cooldown_sec:
                return False
            self._last_kind_time[cam_key] = pose_time
            return True

        pair_key = (pair_id, event_kind, level)
        last_pair = self._last_pair_event_time.get(pair_key)
        if last_pair is not None and (pose_time - last_pair) < pair_cooldown_sec:
            return False
        if last_cam is not None and (pose_time - last_cam) < camera_floor_sec:
            return False

        self._last_pair_event_time[pair_key] = pose_time
        self._last_kind_time[cam_key] = pose_time
        return True

    def _step_tier3_dyads(
        self,
        *,
        frame: np.ndarray,
        persons: list[PersonPose],
        pairs: list[Any],
        pending: dict[tuple[int, int], _PendingPairState],
        corner_seen_pairs: dict[tuple[int, int], float],
        pose_time: float,
        now_sec: float,
        use_source_clock: bool,
        target_w: int,
        target_h: int,
        motion_energy: float,
    ) -> _Tier3StepResult:
        """Evaluate Tier 3 Co-Walking Veto for active and missing dyads with Safety-First semantics."""
        rank = {
            "NORMAL": 0,
            "PLAY_VETOED": 1,
            "YELLOW_WATCH": 2,
            "YELLOW_REVIEW": 3,
            "RED_CONFIRMED": 4,
        }
        current_level: AlertLevel = "NORMAL"
        triggered_kind: EventKind | None = None
        triggered_pair_id: tuple[int, int] | None = None
        trigger_time = pose_time
        top_scores = EventScores(
            dyad_gcn=0.0,
            videomae_small=0.0,
            fusion_score=0.0,
            co_walking_veto=False,
        )
        top_rank_score = 0.0
        top_mean_cos = 0.0
        best_observed_fusion: float | None = None

        yellow_thresh = self.co_walking_veto.yellow_threshold
        bullying_enabled = bool(self.config.pipeline.channels.bullying_B)

        results = self.backend.completed(
            now_sec,
            source_time=pose_time if use_source_clock else None,
        )
        current_ids = {p.pair_id for p in pairs}
        for k, value in results.items():
            ax = float(value[0])
            bx = float(value[1])
            fx = float(value[2])
            when = float(value[3])
            src_t = float(value[4]) if len(value) >= 5 else pose_time
            existing = pending.get(k)
            if existing is None:
                pending[k] = _PendingPairState(
                    latest_s2a=ax,
                    latest_s2b=bx,
                    latest_fused=fx,
                    peak_s2a=ax,
                    peak_s2b=bx,
                    peak_fused=fx,
                    last_mono=when,
                    first_pose_time=src_t,
                    corner_seen=(k in corner_seen_pairs),
                )
            else:
                prev_peak = existing.peak_fused
                existing.latest_s2a = ax
                existing.latest_s2b = bx
                existing.latest_fused = fx
                existing.last_mono = when
                if fx > existing.peak_fused:
                    existing.peak_s2a = ax
                    existing.peak_s2b = bx
                    existing.peak_fused = fx
                if prev_peak < yellow_thresh:
                    # Once yellow_threshold is crossed, never move first_pose_time forward.
                    existing.first_pose_time = src_t
                if k in corner_seen_pairs:
                    existing.corner_seen = True

        # Missing tracks (in pending OR holding open veto windows) must finish or clean up synchronously.
        missing_ids = (set(pending.keys()) | self.co_walking_veto.active_pair_ids()) - current_ids
        for k in sorted(missing_ids):
            st = pending.get(k)
            win_state = self.co_walking_veto.get_window_state(k)
            if st is not None:
                pending_age = (
                    (pose_time - st.first_pose_time) if use_source_clock else (now_sec - st.last_mono)
                )
                expired = pending_age > 8.0
                if st.peak_fused < yellow_thresh and win_state is None:
                    pending.pop(k, None)
                    self.co_walking_veto.drop(k)
                    corner_seen_pairs.pop(k, None)
                    continue
                if expired:
                    mature = (
                        win_state is not None
                        and (pose_time - win_state[1]) <= self.co_walking_veto.stale_sec
                        and (pose_time - win_state[0]) >= self.co_walking_veto.post_observe_sec
                    )
                    if not mature:
                        pending.pop(k, None)
                        self.co_walking_veto.drop(k)
                        corner_seen_pairs.pop(k, None)
                        continue
                score_for_veto = st.latest_fused if win_state is not None else st.peak_fused
                verdict = self.co_walking_veto.evaluate(
                    k, score_for_veto, pose_time, (0.0, 0.0), (0.0, 0.0), 0.0
                )
                has_corner = st.corner_seen or (k in corner_seen_pairs)
                if expired or verdict.alert_level != "YELLOW_WATCH":
                    pending.pop(k, None)
                    self.co_walking_veto.drop(k)
                    corner_seen_pairs.pop(k, None)
                if verdict.alert_level == "YELLOW_WATCH":
                    live_miss = float(np.clip(st.latest_fused, 0.0, 1.0))
                    if best_observed_fusion is None or live_miss > best_observed_fusion:
                        best_observed_fusion = live_miss
                    if (rank["YELLOW_WATCH"], live_miss) > (rank[current_level], top_rank_score):
                        current_level = "YELLOW_WATCH"
                        top_rank_score = live_miss
                elif verdict.alert_level in ("RED_CONFIRMED", "YELLOW_REVIEW") and (
                    (rank[verdict.alert_level], st.peak_fused) > (rank[current_level], top_rank_score)
                ):
                    current_level = verdict.alert_level
                    top_rank_score = st.peak_fused
                    triggered_pair_id = k
                    triggered_kind = "bullying_corner" if (has_corner and bullying_enabled) else "fight"
                    top_scores = EventScores(
                        dyad_gcn=round(float(np.clip(st.peak_s2a, 0.0, 1.0)), 4),
                        videomae_small=round(float(np.clip(st.peak_s2b, 0.0, 1.0)), 4),
                        fusion_score=round(float(np.clip(st.peak_fused, 0.0, 1.0)), 4),
                        co_walking_veto=verdict.co_walking_veto,
                    )
                    trigger_time = st.first_pose_time
            elif win_state is not None:
                win_onset, _win_last_upd, win_peak = win_state
                verdict = self.co_walking_veto.evaluate(
                    k, 0.0, pose_time, (0.0, 0.0), (0.0, 0.0), 0.0
                )
                if verdict.alert_level != "YELLOW_WATCH":
                    self.co_walking_veto.drop(k)
                    has_corner = corner_seen_pairs.pop(k, None) is not None
                else:
                    has_corner = k in corner_seen_pairs
                if verdict.alert_level == "YELLOW_WATCH":
                    live_miss = float(np.clip(win_peak, 0.0, 1.0))
                    if best_observed_fusion is None or live_miss > best_observed_fusion:
                        best_observed_fusion = live_miss
                    if (rank["YELLOW_WATCH"], live_miss) > (rank[current_level], top_rank_score):
                        current_level = "YELLOW_WATCH"
                        top_rank_score = live_miss
                elif verdict.alert_level in ("RED_CONFIRMED", "YELLOW_REVIEW") and (
                    (rank[verdict.alert_level], win_peak) > (rank[current_level], top_rank_score)
                ):
                    current_level = verdict.alert_level
                    top_rank_score = win_peak
                    triggered_pair_id = k
                    triggered_kind = "bullying_corner" if (has_corner and bullying_enabled) else "fight"
                    peak_r = round(float(np.clip(win_peak, 0.0, 1.0)), 4)
                    top_scores = EventScores(
                        dyad_gcn=peak_r,
                        videomae_small=peak_r,
                        fusion_score=peak_r,
                        co_walking_veto=verdict.co_walking_veto,
                    )
                    trigger_time = win_onset

        pair_scores = self._evaluate_pairs_dual_stream(
            frame=frame,
            pairs=pairs,
            pending=pending,
            pose_time=pose_time,
            target_w=target_w,
            target_h=target_h,
            motion_energy=motion_energy,
        )
        for top_pair in pairs:
            pid = top_pair.pair_id
            s2a, s2b, fused = pair_scores.get(pid, (0.0, 0.0, 0.0))
            corner = self.observations.corner(top_pair, persons, target_w, target_h, pose_time)
            if corner:
                corner_seen_pairs[pid] = pose_time

            st = pending.get(pid)
            win_state = self.co_walking_veto.get_window_state(pid)
            if st is not None:
                if corner:
                    st.corner_seen = True
                pending_age = (
                    (pose_time - st.first_pose_time) if use_source_clock else (now_sec - st.last_mono)
                )
                if pending_age > 8.0:
                    mature = (
                        win_state is not None
                        and (pose_time - win_state[1]) <= self.co_walking_veto.stale_sec
                        and (pose_time - win_state[0]) >= self.co_walking_veto.post_observe_sec
                    )
                    if not mature:
                        pending.pop(pid, None)
                        self.co_walking_veto.drop(pid)
                        corner_seen_pairs.pop(pid, None)
                        st = None
                        win_state = None

            if st is not None:
                eval_fused = st.latest_fused
                pair_live_score = st.latest_fused
                peak_s2a, peak_s2b, peak_fused = st.peak_s2a, st.peak_s2b, st.peak_fused
                first_time: float | None = st.first_pose_time
            else:
                eval_fused = fused
                pair_live_score = fused if fused > 0.0 else s2a
                peak_s2a, peak_s2b, peak_fused = s2a, s2b, fused
                first_time = win_state[0] if win_state is not None else None
                if win_state is not None and win_state[2] > peak_fused:
                    peak_fused = win_state[2]
                    peak_s2a = peak_fused
                    peak_s2b = peak_fused

            if best_observed_fusion is None or pair_live_score > best_observed_fusion:
                best_observed_fusion = float(np.clip(pair_live_score, 0.0, 1.0))

            decision = self.co_walking_veto.evaluate(
                pair_id=pid,
                fusion_score=eval_fused,
                timestamp_sec=pose_time,
                vel_a=top_pair.velocities[0],
                vel_b=top_pair.velocities[1],
                normalized_distance=top_pair.normalized_distance,
                fall_detected=False,
            )
            if decision.mean_cosine_similarity > top_mean_cos:
                top_mean_cos = decision.mean_cosine_similarity

            has_corner = corner or (pid in corner_seen_pairs) or (st.corner_seen if st is not None else False)
            if decision.alert_level != "YELLOW_WATCH":
                pending.pop(pid, None)
                self.co_walking_veto.drop(pid)
                if decision.alert_level != "NORMAL":
                    corner_seen_pairs.pop(pid, None)

            confirmed = decision.alert_level in ("YELLOW_REVIEW", "RED_CONFIRMED")
            rank_score = peak_fused if confirmed else eval_fused
            if (rank[decision.alert_level], rank_score) <= (rank[current_level], top_rank_score):
                continue

            current_level = decision.alert_level
            top_rank_score = rank_score
            trigger_time = first_time if first_time is not None else pose_time - decision.observed_sec
            if confirmed:
                triggered_pair_id = pid
                triggered_kind = "bullying_corner" if (has_corner and bullying_enabled) else "fight"
                top_scores = EventScores(
                    dyad_gcn=round(float(np.clip(peak_s2a, 0.0, 1.0)), 4),
                    videomae_small=round(float(np.clip(peak_s2b, 0.0, 1.0)), 4),
                    fusion_score=round(float(np.clip(peak_fused, 0.0, 1.0)), 4),
                    co_walking_veto=decision.co_walking_veto,
                )
            else:
                triggered_pair_id = None
                triggered_kind = None
                top_scores = EventScores(
                    dyad_gcn=round(float(np.clip(st.latest_s2a if st is not None else s2a, 0.0, 1.0)), 4),
                    videomae_small=round(float(np.clip(st.latest_s2b if st is not None else s2b, 0.0, 1.0)), 4),
                    fusion_score=round(float(np.clip(eval_fused, 0.0, 1.0)), 4),
                    co_walking_veto=decision.co_walking_veto,
                )

        # Synchronously prune stale veto windows and expired idle corner flags
        pruned_windows = self.co_walking_veto.prune(pose_time)
        for pid in pruned_windows:
            pending.pop(pid, None)
            corner_seen_pairs.pop(pid, None)
        active_watch = set(pending.keys()) | self.co_walking_veto.active_pair_ids()
        for pid in [
            p for p, ts in corner_seen_pairs.items() if p not in active_watch and (pose_time - ts) > 2.0
        ]:
            del corner_seen_pairs[pid]

        return _Tier3StepResult(
            alert_level=current_level,
            triggered_kind=triggered_kind,
            triggered_pair_id=triggered_pair_id,
            trigger_time=trigger_time,
            top_scores=top_scores,
            top_mean_cos=top_mean_cos,
            best_observed_fusion=best_observed_fusion,
        )

    def _run_loop(
        self,
        capture_target: int | str,
        source_type: StreamSourceType,
        preopened_cap: cv2.VideoCapture | None = None,
    ) -> None:
        is_realtime = source_type in ("rtsp", "webcam")
        cap: cv2.VideoCapture | None = None
        grabber: _FrameGrabber | None = None
        slot: LatestFrameSlot | None = None

        if is_realtime:
            if preopened_cap is not None:
                try:
                    preopened_cap.release()
                except Exception:
                    pass
            slot = LatestFrameSlot()
            grabber = _FrameGrabber(self._open_capture, capture_target, source_type, slot)
            self._grabber = grabber
            grabber.start()
        else:
            cap = (
                preopened_cap
                if (preopened_cap is not None and preopened_cap.isOpened())
                else self._open_capture(capture_target, source_type)
            )
            if not cap.isOpened():
                placeholder = self._make_placeholder_jpeg("Khong mo duoc nguon video")
                with self._lock:
                    self._tamper_ok = False
                    self._running = False
                with self._frame_lock:
                    self._latest_jpeg = placeholder
                    self._latest_jpeg_valid = True
                    self.jpeg_seq += 1
                return

        target_w, target_h = self.config.pipeline.input_size
        active_fps = float(self.config.pipeline.tier0_active_fps)
        hibernate_fps = float(self.config.pipeline.tier0_hibernate_fps)
        last_tamper_check = 0.0
        last_ai_mono = 0.0
        frame_counter = 0
        total_frames = 0
        reconnect_backoff = 1.0
        reconnecting = False
        last_seen_seq = 0
        last_new_frame_mono = time.monotonic()
        pending: dict[tuple[int, int], _PendingPairState] = {}
        corner_seen_pairs: dict[tuple[int, int], float] = {}
        source_frame = 0
        next_sample = 0.0
        media_time = 0.0
        file_fps = cap.get(cv2.CAP_PROP_FPS) if (cap is not None and source_type == "video_file") else 0.0
        file_frame_count = (
            cap.get(cv2.CAP_PROP_FRAME_COUNT) if (cap is not None and source_type == "video_file") else 0.0
        )
        source_duration = (
            round(float(file_frame_count) / float(file_fps), 2)
            if (source_type == "video_file" and file_fps > 0 and file_frame_count > 0)
            else None
        )
        with self._lock:
            self._source_duration_sec = source_duration
        static_crop: tuple[int, int, int, int] | None = None
        fps_window_start = time.monotonic()

        try:
            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                self.last_progress = loop_start

                if is_realtime:
                    assert slot is not None and grabber is not None
                    raw_frame, seq, captured_at, captured_mono, eof_or_error, _err_streak = slot.get()
                    now_mono = time.monotonic()
                    stalled = (
                        eof_or_error
                        or (not grabber.is_alive() and seq == last_seen_seq)
                        or ((now_mono - last_new_frame_mono) >= self._grabber_stall_timeout_sec)
                    )
                    if stalled:
                        reconnecting = True
                        self.last_progress = time.monotonic()
                        self.close_private()
                        self.zones.interrupt()
                        placeholder = self._make_placeholder_jpeg("Dang ket noi lai camera...")
                        with self._lock:
                            self._tamper_ok = False
                            self._fps_actual = 0.0
                            self._tier_active = "TIER_0_RECONNECTING"
                            self._scene_state = "signal_warning"
                        with self._frame_lock:
                            self._last_raw_frame = None
                            self._last_blurred_frame = None
                            self._latest_jpeg = placeholder
                            self._latest_jpeg_valid = True
                            self.jpeg_seq += 1
                        self._maybe_emit_tamper_alert(time.monotonic(), tamper_ok=False)
                        for evidence in self.evidence.update(time.monotonic()):
                            self._encode(*evidence)
                        self.evidence = Evidence()
                        self._blurred_ring._synth_idx = 0
                        self._pair_roi_ring.clear()
                        self._last_2a_time.clear()
                        self._last_2a_state.clear()
                        self._last_2b_launch_time.clear()
                        pending.clear()
                        corner_seen_pairs.clear()
                        self._last_kind_time.clear()
                        self._last_pair_event_time.clear()
                        self.backend.reset_tracking()
                        self.co_walking_veto.reset()
                        self.dyad_tracker._tracks.clear()
                        self.dyad_tracker._tubes.clear()
                        self.observations.tracks.clear()
                        self.observations.corners.clear()
                        self._prev_gray = None
                        self._motion_prev_gray = None
                        self._rate_state = "ACTIVE"
                        self._cooldown_until = 0.0
                        grabber.stop(timeout=1.0)
                        if self._stop_event.wait(timeout=reconnect_backoff):
                            break
                        self.last_progress = time.monotonic()
                        reconnect_backoff = min(5.0, reconnect_backoff * 1.5)
                        slot = LatestFrameSlot()
                        grabber = _FrameGrabber(self._open_capture, capture_target, source_type, slot)
                        self._grabber = grabber
                        grabber.start()
                        last_seen_seq = 0
                        last_new_frame_mono = time.monotonic()
                        continue

                    if raw_frame is None or seq == last_seen_seq:
                        self._stop_event.wait(timeout=0.02)
                        continue

                    last_seen_seq = seq
                    last_new_frame_mono = now_mono
                    if reconnecting or reconnect_backoff > 1.0:
                        reconnecting = False
                        reconnect_backoff = 1.0
                        with self._lock:
                            self._tamper_ok = True
                        self._maybe_emit_tamper_alert(now_mono, tamper_ok=True)
                else:
                    assert cap is not None
                    ok, raw_frame = cap.read() if cap.isOpened() else (False, None)
                    captured_at = time.time()
                    captured_mono = time.monotonic()
                    if not ok or raw_frame is None:
                        # Play once and stop cleanly when video finishes (no infinite looping)
                        break
                    if file_fps > 0:
                        media_time = source_frame / file_fps
                        source_frame += 1
                        if media_time < next_sample:
                            continue
                        next_sample += 1.0 / min(file_fps, active_fps)

                # Step 2: Single-resolution 672x384 normalization in AI Worker (no copy if already 672x384)
                orig_h, orig_w = raw_frame.shape[:2]
                cropped_bars = False
                if source_type == "video_file":
                    if static_crop is None and float(np.mean(raw_frame)) >= 18.0:
                        static_crop = detect_static_black_bar_crop(raw_frame)
                    if static_crop is not None:
                        cy1, cy2, cx1, cx2 = static_crop
                        if cy1 > 0 or cy2 < orig_h or cx1 > 0 or cx2 < orig_w:
                            cropped_bars = True
                            raw_frame = raw_frame[cy1:cy2, cx1:cx2]

                ch, cw = raw_frame.shape[:2]
                if cw == target_w and ch == target_h:
                    frame = raw_frame
                    fit_mode: FrameFitMode = "cropped_16_9" if cropped_bars else "native_16_9"
                else:
                    src_ar = float(cw) / float(max(1, ch))
                    dst_ar = float(target_w) / float(max(1, target_h))
                    fit_mode = (
                        "letterbox"
                        if abs(src_ar - dst_ar) / dst_ar > 0.05
                        else ("cropped_16_9" if cropped_bars else "native_16_9")
                    )
                    frame = fit_frame_letterbox(raw_frame, target_w, target_h)

                self.publish_private(frame)
                now_sec = captured_mono

                # Step 3: Lightweight 168x96 Motion Gate (~5 Hz in HIBERNATE, < 0.3 ms)
                gate = self.check_motion_gate(frame)
                motion_energy = gate.motion_energy

                if is_realtime and self._rate_state == "HIBERNATE":
                    hibernate_period = 1.0 / max(0.5, hibernate_fps)
                    ai_due = (now_sec - last_ai_mono) >= (hibernate_period - 0.06)
                    if gate.zone_motion_hit:
                        self._rate_state = "ACTIVE"
                        self._cooldown_until = 0.0
                    elif gate.scene_motion_hit:
                        self._rate_state = "SINGLE_CRUISE"
                        self._motion_wake_until = now_sec + 1.0
                    elif not ai_due:
                        until_ai = max(0.01, (last_ai_mono + hibernate_period - 0.05) - time.monotonic())
                        sleep_poll = min(
                            self._motion_poll_interval_sec - (time.monotonic() - loop_start),
                            until_ai,
                        )
                        if sleep_poll > 0:
                            self._stop_event.wait(timeout=sleep_poll)
                        continue

                with self._lock:
                    live_anonymize = self._anonymize_faces
                # On the very first frame, push a preview immediately only if MJPEG client is connected
                if frame_counter == 0 and len(self.evidence.ring) == 0:
                    with self._frame_lock:
                        has_clients_init = self.mjpeg_clients > 0
                    if has_clients_init:
                        quick_preview = (
                            self.privacy_blur.blur_frame(frame, anonymize=True).frame
                            if live_anonymize
                            else frame
                        )
                        ok_q, enc_q = cv2.imencode(".jpg", quick_preview, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        if ok_q:
                            with self._frame_lock:
                                self._latest_jpeg = enc_q.tobytes()
                                self._latest_jpeg_valid = True
                                self.jpeg_seq += 1

                # File playback can run slower than recording; use source media_time for kinematics/veto/fall.
                pose_time = media_time if file_fps > 0 else now_sec
                onset_iso = datetime.fromtimestamp(captured_at, timezone.utc).isoformat()
                self.last_frame_utc = onset_iso
                last_ai_mono = now_sec

                # Tier 0: periodic tamper check (disable fixed-scene shift lock on video_file)
                tamper_interval = 2.0 if source_type == "video_file" else self.config.ops.tamper_check_interval_sec
                if now_sec - last_tamper_check >= tamper_interval:
                    tamper_ok = self._check_tamper(frame, check_scene=(source_type != "video_file"))
                    last_tamper_check = now_sec
                    with self._lock:
                        self._tamper_ok = tamper_ok
                    if source_type != "video_file":
                        self._maybe_emit_tamper_alert(now_sec, tamper_ok=tamper_ok)

                # Tier 1: Pose + single-pass exclusion filter + DyadTracker (source pose_time)
                raw_persons = self.backend.infer_pose(frame, pose_time)
                persons = self.dyad_tracker.filter_excluded(raw_persons)
                pairs = self.dyad_tracker.update(persons, pose_time, already_filtered=True)

                # Immediately sync-prune expired/reset pairs from ROI ring and 2A/2B schedules
                live_tube_ids = set(self.dyad_tracker._tubes.keys())
                self._sync_drop_pairs(live_tube_ids, {p.pair_id for p in pairs})

                # Privacy: Double Face Blur runs on ALL raw detected people to guarantee 100% blur
                blur_res = self.privacy_blur.blur_frame(
                    frame,
                    pose_keypoints_list=[p.keypoints for p in raw_persons] if raw_persons else None,
                    person_bboxes=[p.bbox for p in raw_persons] if raw_persons else None,
                    anonymize=True,
                )
                blurred_frame = blur_res.frame

                # Tier 2 + Tier 3 evaluation (Observations.fall() kept untouched; reuses filtered persons)
                current_level: AlertLevel = "NORMAL"
                trigger_time = pose_time
                fallen_since = self.observations.fall(persons, pose_time)
                fall_hit = (
                    self._fall_channel_enabled
                    and self.config.pipeline.channels.fall_rule_F
                    and fallen_since is not None
                )

                top_scores = EventScores(
                    dyad_gcn=0.0,
                    videomae_small=0.0,
                    fusion_score=0.0,
                    co_walking_veto=False,
                )
                top_mean_cos = 0.0
                best_observed_fusion: float | None = None
                triggered_kind: EventKind | None = None
                triggered_pair_id: tuple[int, int] | None = None

                if fall_hit:
                    current_level = "RED_CONFIRMED"
                    triggered_kind = "fall"
                    triggered_pair_id = None
                    trigger_time = fallen_since
                    best_observed_fusion = 0.90
                    top_scores = EventScores(
                        dyad_gcn=0.0,
                        videomae_small=0.0,
                        fusion_score=0.90,
                        co_walking_veto=False,
                    )
                elif (
                    pairs
                    or pending
                    or self.backend._tier2b_scores
                    or self.co_walking_veto.has_active_windows()
                ):
                    use_source_clock = source_type == "video_file" and file_fps > 0
                    t3 = self._step_tier3_dyads(
                        frame=frame,
                        persons=persons,
                        pairs=pairs,
                        pending=pending,
                        corner_seen_pairs=corner_seen_pairs,
                        pose_time=pose_time,
                        now_sec=now_sec,
                        use_source_clock=use_source_clock,
                        target_w=target_w,
                        target_h=target_h,
                        motion_energy=motion_energy,
                    )
                    current_level = t3.alert_level
                    triggered_kind = t3.triggered_kind
                    triggered_pair_id = t3.triggered_pair_id
                    trigger_time = t3.trigger_time
                    top_scores = t3.top_scores
                    top_mean_cos = t3.top_mean_cos
                    best_observed_fusion = t3.best_observed_fusion
                elif motion_energy >= 0.78 and self.backend.mode.startswith("smoke_test"):
                    # Smoke-test high-motion event trigger when no pose model is loaded
                    current_level = "YELLOW_REVIEW"
                    triggered_kind = "fight"
                    triggered_pair_id = None
                    score_val = round(min(0.85, motion_energy), 4)
                    top_scores = EventScores(
                        dyad_gcn=score_val,
                        videomae_small=score_val,
                        fusion_score=score_val,
                        co_walking_veto=False,
                    )

                # Feed single Evidence.ring before event emission so Fast-Path keyframes read directly from it
                for evidence in self.evidence.update(pose_time, blurred_frame):
                    self._encode(*evidence)

                if self.zones.zones:
                    if not self.backend.pose_valid or self.observations.shifted or not self._tamper_ok:
                        self.zones.interrupt()
                    else:
                        def enter(visit):
                            e = self._emit_event(
                                "RED_CONFIRMED", "restricted_entry",
                                EventScores(dyad_gcn=0, videomae_small=0, fusion_score=0),
                                blur_res.face_blurred_ratio, onset_iso, pose_time, visit,
                            )
                            return e.event_id

                        def change(eid, count, stamp):
                            updated = self.db.update_visit(eid, count, stamp)
                            if updated:
                                self.sync_event_update(updated)

                        self.zones.update(persons, pose_time, onset_iso, enter, change)

                if (
                    source_type != "video_file"
                    and self._tamper_ok
                    and not self.observations.shifted
                    and self.companion.policy["consent"]
                ):
                    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    self.companion.observe(
                        gray_full,
                        persons,
                        motion_energy,
                        current_level == "NORMAL" and not self.zones.occupied() and now_sec - self._last_event_time > 30,
                        protected=blurred_frame,
                    )

                # Emit Fast-Path event with 2-tier cooldown (6s per pair + 2s camera floor for distinct pairs)
                if triggered_kind is not None and self._allow_event_emission(
                    pair_id=triggered_pair_id,
                    event_kind=triggered_kind,
                    level=current_level,
                    pose_time=pose_time,
                ):
                    self._emit_event(
                        level=current_level,
                        event_kind=triggered_kind,
                        scores=top_scores,
                        face_blurred_ratio=blur_res.face_blurred_ratio,
                        onset_iso=datetime.fromtimestamp(
                            captured_at
                            - (pose_time - trigger_time), timezone.utc
                        ).isoformat(),
                        frame_time=trigger_time,
                    )

                # Step 4: MJPEG on-demand encoding (retain 1 raw + 1 blurred slot under _frame_lock for hot admin toggle)
                with self._lock:
                    live_anonymize = self._anonymize_faces
                    live_overlay = self._show_overlay
                with self._frame_lock:
                    self._last_raw_frame = frame
                    self._last_blurred_frame = blurred_frame
                    self._last_persons = list(persons)
                    self._last_pairs = list(pairs)
                    has_mjpeg_clients = self.mjpeg_clients > 0

                if has_mjpeg_clients:
                    base_display = blurred_frame if live_anonymize else frame
                    display_frame = (
                        draw_live_overlay(base_display, persons, pairs, current_level)
                        if live_overlay
                        else base_display
                    )
                    ok_jpg, encoded = cv2.imencode(
                        ".jpg",
                        display_frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 75],
                    )
                    if ok_jpg:
                        with self._frame_lock:
                            self._latest_jpeg = encoded.tobytes()
                            self._latest_jpeg_valid = True
                            self.jpeg_seq += 1
                else:
                    with self._frame_lock:
                        self._latest_jpeg_valid = False

                frame_counter += 1
                total_frames += 1
                if total_frames % 30 == 0:
                    self.backend.prune_stale_scores(live_tube_ids, max_keep=24)
                elapsed_win = now_sec - fps_window_start
                if elapsed_win >= 1.0:
                    measured_fps = frame_counter / elapsed_win
                    frame_counter = 0
                    fps_window_start = now_sec
                else:
                    measured_fps = self._fps_actual

                proc_ms = (time.monotonic() - loop_start) * 1000.0
                self._latency_window.append(proc_ms)
                avg_latency_ms = float(np.mean(self._latency_window))

                next_target_fps = self._update_rate_state(
                    now_sec=now_sec,
                    source_type=source_type,
                    persons=persons,
                    current_level=current_level,
                    zone_motion_hit=gate.zone_motion_hit,
                    scene_motion_hit=gate.scene_motion_hit,
                    pending_pairs=bool(pending),
                )

                live_fusion = (
                    top_scores.fusion_score
                    if (current_level in ("RED_CONFIRMED", "YELLOW_REVIEW") and top_scores.fusion_score > 0.0)
                    else best_observed_fusion
                )
                live_probs = compute_behavior_likelihood(
                    fusion_score=live_fusion,
                    alert_level=current_level,
                    active_pairs=len(pairs),
                    mean_cosine=top_mean_cos,
                    yellow_threshold=self.co_walking_veto.yellow_threshold,
                    red_threshold=self.co_walking_veto.red_threshold,
                )
                if not self._tamper_ok:
                    scene_state: SceneState = "signal_warning"
                elif current_level in ("RED_CONFIRMED", "YELLOW_REVIEW"):
                    scene_state = "alerting"
                elif current_level == "YELLOW_WATCH":
                    scene_state = "verifying_behavior"
                elif pairs:
                    scene_state = "watching_pairs"
                elif self._rate_state == "HIBERNATE":
                    scene_state = "hibernate"
                else:
                    scene_state = "monitoring"

                with self._lock:
                    self._fps_actual = measured_fps
                    self._target_fps = next_target_fps
                    self._frame_latency_ms = avg_latency_ms
                    self._people_count = len(persons)
                    self._active_pairs = len(pairs)
                    self._faces_blurred_count = len(blur_res.boxes)
                    self._motion_level = float(np.clip(motion_energy, 0.0, 1.0))
                    self._top_fusion_score = live_fusion
                    self._behavior_probs = live_probs
                    self._scene_state = scene_state
                    self._frame_fit_mode = fit_mode
                    self._source_position_sec = media_time if (source_type == "video_file" and file_fps > 0) else None
                    self._alert_level = current_level
                    self._tier_active = (
                        "TIER_2_DUAL_STREAM"
                        if (self.backend.mode == "dual_stream_onnx" and pairs)
                        else ("TIER_0_HIBERNATE" if self._rate_state == "HIBERNATE" else "TIER_1_ACTIVE")
                    )

                if is_realtime and self._rate_state == "HIBERNATE":
                    hibernate_period = 1.0 / max(0.5, hibernate_fps)
                    until_ai = max(0.01, (last_ai_mono + hibernate_period - 0.05) - time.monotonic())
                    sleep_sec = min(
                        self._motion_poll_interval_sec - (time.monotonic() - loop_start),
                        until_ai,
                    )
                else:
                    sleep_sec = (1.0 / max(1.0, next_target_fps)) - (time.monotonic() - loop_start)
                if sleep_sec > 0:
                    self._stop_event.wait(timeout=sleep_sec)
        finally:
            self.close_private()
            self.co_walking_veto.reset()
            for evidence in self.evidence.update(time.monotonic()):
                self._encode(*evidence)
            if grabber is not None:
                grabber.stop(timeout=1.5)
            if cap is not None:
                cap.release()
            with self._lock:
                self._grabber = None
                self._unexpected_stop = source_type != "video_file" and not self._stop_event.is_set()
                self._running = False
                self._fps_actual = 0.0
                self._frame_latency_ms = 0.0
                self._tier_active = "TIER_0_IDLE"
                self._scene_state = "idle"
                self._motion_level = 0.0
                self._faces_blurred_count = 0
                self._top_fusion_score = None
                self._behavior_probs = None
                self._source_position_sec = None
                if source_type == "video_file":
                    self._alert_level = "NORMAL"
