"""Frame preprocessing, realtime frame grabber, overlay, and Tier 2B LUT utilities."""

from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Sequence

import cv2
import numpy as np

from backend.app.ai.dyad_tracker import PersonPose
from backend.app.core.models import AlertLevel, BehaviorLikelihood, StreamSourceType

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


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def make_placeholder_jpeg(label: str) -> bytes:
    """Render an ASCII status placeholder JPEG (OpenCV Hershey font supports ASCII only)."""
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
