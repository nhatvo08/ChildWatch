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
import os
import re
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from backend.app.ai.zones import ZoneMonitor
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
    DeviceHealth,
    EventKind,
    EventPrivacy,
    EventRecord,
    EventReview,
    EventScores,
    EventTimestamps,
    LiveTelemetryFrame,
    StreamSourceType,
)

VIDEO_SUFFIXES: tuple[str, ...] = (".mp4", ".avi", ".mkv", ".mov", ".webm")
RTSP_SCHEME_RE = re.compile(r"^rtsp://[^\s]{3,500}$", re.IGNORECASE)
RTSP_CRED_RE = re.compile(r"^(rtsp://)([^:/@\s]+):([^@\s]+)@", re.IGNORECASE)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1, 1)


def mask_source_uri(uri: str) -> str:
    """Mask embedded credentials in RTSP URIs before returning to API/logs."""
    return RTSP_CRED_RE.sub(r"\1\2:***@", uri.strip())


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
    scale_x = float(frame_w) / float(max(1, input_w))
    scale_y = float(frame_h) / float(max(1, input_h))

    cx = kept[:, 0] * scale_x
    cy = kept[:, 1] * scale_y
    bw = kept[:, 2] * scale_x
    bh = kept[:, 3] * scale_y
    x1 = np.clip(cx - 0.5 * bw, 0.0, float(frame_w))
    y1 = np.clip(cy - 0.5 * bh, 0.0, float(frame_h))
    x2 = np.clip(cx + 0.5 * bw, 0.0, float(frame_w))
    y2 = np.clip(cy + 0.5 * bh, 0.0, float(frame_h))

    boxes_xywh = [
        [float(x1[i]), float(y1[i]), float(max(1.0, x2[i] - x1[i])), float(max(1.0, y2[i] - y1[i]))]
        for i in range(len(kept))
    ]
    nms_indices = cv2.dnn.NMSBoxes(
        boxes_xywh,
        [float(s) for s in kept_scores],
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
        kp[:, 0] = np.clip(kp[:, 0] * scale_x, 0.0, float(frame_w))
        kp[:, 1] = np.clip(kp[:, 1] * scale_y, 0.0, float(frame_h))
        out_kpts.append(kp.astype(np.float32))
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
        updated = db.update_clip_state(event_id, "failed", None)
        if on_updated and updated is not None:
            on_updated(updated)


_GPU_TEMP_LOCK = threading.Lock()
_GPU_TEMP_LAST_TS: float = 0.0
_GPU_TEMP_CACHED: float | None = None


def _read_gpu_temp_c() -> float | None:
    """Read SoC/GPU temperature safely with 5-second cache (never spawns nvidia-smi per WS tick)."""
    global _GPU_TEMP_LAST_TS, _GPU_TEMP_CACHED
    now = time.monotonic()
    with _GPU_TEMP_LOCK:
        if now - _GPU_TEMP_LAST_TS < 5.0:
            return _GPU_TEMP_CACHED

    val: float | None = None
    jetson_zone = Path("/sys/devices/virtual/thermal/thermal_zone0/temp")
    if jetson_zone.is_file():
        try:
            val = round(float(jetson_zone.read_text().strip()) / 1000.0, 1)
        except Exception:
            val = None
    else:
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

    with _GPU_TEMP_LOCK:
        _GPU_TEMP_LAST_TS = now
        _GPU_TEMP_CACHED = val
    return val


class _IoUPersonTracker:
    """Zero-dependency persistent multi-person IoU tracker (avoids Ultralytics lap AutoUpdate)."""

    def __init__(self, iou_thresh: float = 0.25, max_age: int = 18) -> None:
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self._next_id = 1
        self._tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}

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

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def assign(self, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        assigned = [-1] * len(boxes)
        used_tids: set[int] = set()
        for idx, box in enumerate(boxes):
            best_tid = -1
            best_score = self.iou_thresh
            for tid, (prev_box, _age) in self._tracks.items():
                if tid in used_tids:
                    continue
                score = self._iou(box, prev_box)
                if score > best_score:
                    best_score = score
                    best_tid = tid
            if best_tid != -1:
                assigned[idx] = best_tid
                used_tids.add(best_tid)
            else:
                assigned[idx] = self._next_id
                self._next_id += 1

        next_tracks: dict[int, tuple[tuple[float, float, float, float], int]] = {}
        for tid, (prev_box, age) in self._tracks.items():
            if tid not in used_tids and age + 1 <= self.max_age:
                next_tracks[tid] = (prev_box, age + 1)
        for idx, box in enumerate(boxes):
            next_tracks[assigned[idx]] = (box, 0)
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
        self._generation = 0

        self._ort_providers: list[Any] = ["CPUExecutionProvider"]
        self._ort_provider_names: list[str] = ["CPUExecutionProvider"]
        self.pose_valid = False
        self._pose_lock = threading.Lock()
        self._pose_yolo: Any | None = None
        self._pose_device: str = "cpu"
        self._pose_half: bool = False
        self._pose_tracker = _IoUPersonTracker()
        self._pose_ort: Any | None = None
        self._dyad_ort: Any | None = None
        self._vmae_ort: Any | None = None
        self._fusion_cfg: dict[str, Any] = {
            "alpha": 0.45,
            "beta": 0.55,
            "occlusion_slope": 0.35,
            "temperature": 1.0,
            "yellow_threshold": 0.50,
            "red_threshold": 0.72,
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
            self._ort_provider_names = []
            self.mode = self.active_model_id = "dual_stream_onnx"
            self.model_version = "safecam-a-1.0.0-trt"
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
        except Exception:
            self._dyad_ort = None
            self._vmae_ort = None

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

                if pose_pt.is_file() and torch_cuda and not has_ort_cuda:
                    self._pose_yolo = YOLO(str(pose_pt), task="pose")
                    self._pose_device = "0"
                    self._pose_half = True
                elif pose_onnx.is_file():
                    self._pose_yolo = YOLO(str(pose_onnx), task="pose")
                    self._pose_device = "0" if has_ort_cuda else "cpu"
                    self._pose_half = False
                elif pose_pt.is_file():
                    self._pose_yolo = YOLO(str(pose_pt), task="pose")
                    self._pose_device = "0" if torch_cuda else "cpu"
                    self._pose_half = torch_cuda
            except Exception:
                self._pose_yolo = None

        # Pre-warm YOLO pose CUDA kernels in background so first clicked video plays in < 100ms
        if self._pose_yolo is not None or self._pose_ort is not None:
            threading.Thread(
                target=self._warmup_pose,
                name="yolo-pose-warmup",
                daemon=True,
            ).start()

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
        if self._pose_yolo is None and self._pose_ort is None:
            return
        with self._pose_lock:
            try:
                w_cfg, h_cfg = self.config.pipeline.input_size
                if self._pose_ort is not None:
                    inp_name = self._pose_ort.get_inputs()[0].name
                    dummy_t = np.zeros((1, 3, h_cfg, w_cfg), dtype=np.float32)
                    self._pose_ort.run(None, {inp_name: dummy_t})
                elif self._pose_yolo is not None:
                    dummy = np.zeros((h_cfg, w_cfg, 3), dtype=np.uint8)
                    self._pose_yolo.predict(
                        dummy,
                        imgsz=[h_cfg, w_cfg],
                        device=self._pose_device,
                        half=self._pose_half,
                        verbose=False,
                        conf=0.25,
                    )
            except Exception:
                pass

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
            self._pose_ort = self._pose_yolo = self._dyad_ort = self._vmae_ort = None
        elif model_id == "pose_fallback" and (self._pose_ort is not None or self._pose_yolo is not None):
            self._dyad_ort = self._vmae_ort = None
        elif model_id == "dual_stream_onnx" and self.mode == model_id and self._pose_ort is not None:
            return True
        else:
            return False
        self.mode = "smoke_test_" + model_id
        self.model_version = "demo-" + model_id
        self.active_model_id = model_id
        return True

    def infer_pose(self, frame: np.ndarray, timestamp_sec: float) -> list[PersonPose]:
        """Run YOLO26s-pose (672x384) via pure ONNXRuntime or Ultralytics + IoU tracker."""
        self.pose_valid = False
        if not self._pose_lock.acquire(blocking=False):
            return []
        try:
            w_cfg, h_cfg = self.config.pipeline.input_size
            if self._pose_ort is not None:
                fh, fw = frame.shape[:2]
                resized = frame if (fw == w_cfg and fh == h_cfg) else cv2.resize(frame, (w_cfg, h_cfg))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                blob = np.transpose(rgb, (2, 0, 1))[None, ...]
                inp_name = self._pose_ort.get_inputs()[0].name
                raw = self._pose_ort.run(None, {inp_name: blob})[0]
                box_tuples, kpts_list = decode_pose_onnx(raw, fw, fh, w_cfg, h_cfg, conf_thresh=0.25)
                self.pose_valid = True
                if not box_tuples:
                    return []
                tids = self._pose_tracker.assign(box_tuples)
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
                    imgsz=[h_cfg, w_cfg],
                    device=self._pose_device,
                    half=self._pose_half,
                    verbose=False,
                    conf=0.25,
                )
                persons: list[PersonPose] = []
                if results and len(results) > 0:
                    r0 = results[0]
                    boxes = r0.boxes
                    kpts = r0.keypoints
                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy()
                        box_tuples = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in xyxy]
                        tids = self._pose_tracker.assign(box_tuples)
                        kpts_data = (
                            kpts.data.cpu().numpy() if kpts is not None and kpts.data is not None else None
                        )
                        for idx, box in enumerate(box_tuples):
                            kp = (
                                kpts_data[idx].astype(np.float32)
                                if kpts_data is not None and idx < len(kpts_data)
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
            self._pose_lock.release()
        return []

    def _run_tier2b_async(
        self,
        pair_id: tuple[int, int],
        frames_16: list[np.ndarray],
        generation: int,
        started: float,
        margin_a: float,
        occ: float,
        source_time: float,
    ) -> None:
        try:
            clip = np.stack(frames_16[-16:], axis=0)
            clip = clip.astype(np.float32) / 255.0
            clip = np.transpose(clip, (3, 0, 1, 2))[None, ...]
            clip = (clip - IMAGENET_MEAN) / IMAGENET_STD
            inp_name = self._vmae_ort.get_inputs()[0].name
            logits = self._vmae_ort.run(None, {inp_name: clip.astype(np.float32)})[0][0]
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
                        started, source_time,
                    )
        except Exception:
            pass
        finally:
            self._tier2b_sem.release()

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
        s2a: float | None = None
        margin_a = None

        if self._dyad_ort is not None and dyad_tensor is not None:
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
            except Exception:
                s2a = None

        if self._vmae_ort is not None and margin_a is not None and roi_frames_16 and len(roi_frames_16) >= 16:
            if self._tier2b_sem.acquire(blocking=False):
                threading.Thread(
                    target=self._run_tier2b_async,
                    args=(
                        pair_id,
                        list(roi_frames_16[-16:]),
                        self._generation,
                        time.monotonic(),
                        margin_a,
                        occlusion_ratio, source_time,
                    ),
                    name="tier2b-videomae-small",
                    daemon=True,
                ).start()

        if self._vmae_ort is not None:
            return round(s2a or 0.0, 4), 0.0, 0.0
        if s2a is not None:
            return s2a, 0.0, s2a
        base = float(np.clip(fallback_motion_energy, 0, 0.88))
        return round(base, 4), round(base, 4), round(base, 4)

    def completed(self, now):
        """Consume each RGB result once with its original skeleton, even if the pair separated."""
        with self._tier2b_cache_lock:
            ready, self._tier2b_scores = self._tier2b_scores, {}
        return {pid: value for pid, value in ready.items() if now - value[3] <= 6.0}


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
            red_threshold=float(self.backend._fusion_cfg.get("red_threshold", 0.80)),
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_monotonic = time.monotonic()

        self._running = False
        self._source_type: StreamSourceType | None = None
        self._source_uri: str = ""
        self._anonymize_faces: bool = True
        self._fall_channel_enabled: bool = True

        self._latest_jpeg: bytes = self._make_placeholder_jpeg("Camera chưa khởi chạy")
        self._fps_actual: float = 0.0
        self._tier_active: str = "TIER_0_IDLE"
        self._alert_level: AlertLevel = "NORMAL"
        self._people_count: int = 0
        self._active_pairs: int = 0
        self._tamper_ok: bool = True
        self._latest_event: EventRecord | None = None
        self._last_event_time: float = 0.0
        self._last_kind_time = {}
        self._tamper_bad_since: float | None = None
        self._last_tamper_alert_time: float = 0.0
        self.private_clients = set()
        self.private_frame = None
        self.restricted = []
        self.zones = ZoneMonitor()
        self._encoders = threading.BoundedSemaphore(2)
        self._event_seq: int = 0
        self._nvdec_active: bool = False
        self._unexpected_stop = False

        # Fast-path frames share storage with the source-timed Evidence ring.
        max_ring = max(12, int(config.camera.fps * config.privacy.async_mp4_duration_sec))
        self._blurred_ring: deque[np.ndarray] = deque(maxlen=max_ring)
        self._pair_roi_ring: dict[tuple[int, int], deque[np.ndarray]] = {}
        self.evidence = Evidence()
        self.observations = Observations()
        self.last_frame_utc = None
        self.last_progress = time.monotonic()
        self._prev_gray: np.ndarray | None = None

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

        # Pre-open capture and immediately render frame 0 blurred so first frame displays in <50ms
        initial_cap: cv2.VideoCapture | None = None
        first_jpeg = self._make_placeholder_jpeg("Dang khoi dong luong hinh anh...")
        if source_type == "video_file":
            cap_probe = cv2.VideoCapture(capture_target)
            if cap_probe.isOpened():
                ok0, fr0 = cap_probe.read()
                if ok0 and fr0 is not None:
                    tw, th = self.config.pipeline.input_size
                    fr0_res = cv2.resize(fr0, (tw, th), interpolation=cv2.INTER_LINEAR)
                    blur0 = self.privacy_blur.blur_frame(fr0_res, anonymize=True).frame
                    ok_e, enc0 = cv2.imencode(".jpg", blur0, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok_e:
                        first_jpeg = enc0.tobytes()
                    cap_probe.set(cv2.CAP_PROP_POS_FRAMES, 0)
                initial_cap = cap_probe
            else:
                cap_probe.release()

        safe_uri = mask_source_uri(source_uri) if source_type == "rtsp" else source_uri
        with self._lock:
            self.zones = ZoneMonitor(self.restricted, self.config.pipeline.input_size)
            self._source_type = source_type
            self._source_uri = safe_uri
            self._anonymize_faces = True
            self._fall_channel_enabled = bool(fall_channel_enabled)
            self._stop_event.clear()
            self._running = True
            self._unexpected_stop = False
            self.last_progress = time.monotonic()
            self.dyad_tracker._tracks.clear()
            self.dyad_tracker._tubes.clear()
            self.evidence = Evidence()
            self.observations = Observations()
            self.companion.scene = None
            self.last_frame_utc = None
            self._latest_event = None
            self._tamper_bad_since = None
            self._last_event_time = 0
            self._last_kind_time.clear()
            self._tamper_ok = True
            self._blurred_ring.clear()
            self._pair_roi_ring.clear()
            self._prev_gray = None
            self.co_walking_veto.reset()
            self.backend.reset_tracking()
            self._latest_jpeg = first_jpeg
            self._tier_active = (
                "TIER_2_DUAL_STREAM" if self.backend.mode == "dual_stream_onnx" else "TIER_1_SMOKE_FALLBACK"
            )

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
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            if thread is None or not thread.is_alive():
                self._thread = None
            self._running = False
            self._fps_actual = 0.0
            self._tier_active = "TIER_0_IDLE"
            self._alert_level = "NORMAL"
            self._people_count = 0
            self._active_pairs = 0
            self._latest_jpeg = self._make_placeholder_jpeg("Camera dang tam dung")
        return {"stream_running": False, "stopped_at_utc": utc_now_iso()}

    def activate_model(self, model_id: str) -> tuple[bool, str]:
        if self.backend.native:
            return False, "Bộ bốn mô hình Jetson chỉ được thay khi bảo trì và khởi động lại."
        if self._running or (self._thread and self._thread.is_alive()):
            return False, "Dừng camera trước khi đổi cấu hình."
        candidate = _ModelBackend(self.config, self.paths)
        if not candidate.select(model_id):
            return False, "Không nạp đủ thành phần. Giữ nguyên bản đang dùng."
        self.backend = candidate
        return True, "Đã nạp " + model_id

    def close_private(self):
        with self._lock:
            self.private_clients.clear()
            self.private_frame = None

    def publish_private(self, frame):
        # A single transient slot, never part of the evidence or shared preview.
        with self._lock:
            if self.private_clients:
                self.private_frame = (time.perf_counter(), frame)

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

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
                tier_active=self._tier_active,
                alert_level=self._alert_level,
                people_count=self._people_count,
                active_pairs=self._active_pairs,
                tamper_ok=self._tamper_ok,
                device_health=health,
                latest_event=self._latest_event,
                shadow_mode=self.config.device.shadow_mode,
                last_frame_utc=self.last_frame_utc,
            )

    def _check_tamper(self, frame: np.ndarray) -> bool:
        """Return True if camera image is healthy; False if occluded/black/blank."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        std_val = float(np.std(gray))
        mean_val = float(np.mean(gray))
        if std_val < 5.0 or mean_val < 8.0 or mean_val > 248.0:
            return False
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

        def encode():
            with self._encoders:
                _encode_mp4_worker(frames, path, fps, eid, self.db, self._on_clip_updated, full, timing)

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
        with self._lock:
            db_next = self.db.next_sequence_for_prefix(prefix)
            self._event_seq = max(self._event_seq + 1, db_next)
            seq = self._event_seq
            frames_snapshot = list(self._blurred_ring) if event_kind != "tamper" else []

        event_id = f"{prefix}{seq:04d}"
        media_dir = self.db.event_media_dir(event_id)
        media_dir.mkdir(parents=True, exist_ok=True)

        # Fast-Path <= 3.0s: write 3 blurred keyframes guaranteed < 150 KB
        n_kf = self.config.privacy.keyframes_per_event
        kf_urls: list[str] = []
        if frames_snapshot:
            idxs = np.linspace(0, len(frames_snapshot) - 1, num=n_kf, dtype=int)
            for kf_i, fr_idx in enumerate(idxs):
                jpg = encode_keyframe_jpeg(frames_snapshot[int(fr_idx)], max_bytes=150_000)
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
        clip_state: Any = (
            "building_async" if (self.config.privacy.async_mp4_enabled and frames_snapshot) else "failed"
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

        if self.config.privacy.async_mp4_enabled and frames_snapshot:
            if frame_time is not None:
                self.evidence.begin(event_id, frame_time, violence)
            else:
                fps = float(self.config.camera.fps)
                self._encode(event_id, frames_snapshot, fps, len(frames_snapshot) >= 6 * fps)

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
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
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

    def _run_loop(
        self,
        capture_target: int | str,
        source_type: StreamSourceType,
        preopened_cap: cv2.VideoCapture | None = None,
    ) -> None:
        cap = (
            preopened_cap
            if (preopened_cap is not None and preopened_cap.isOpened())
            else self._open_capture(capture_target, source_type)
        )
        if not cap.isOpened() and source_type == "video_file":
            with self._lock:
                self._tamper_ok = False
                self._running = False
                self._latest_jpeg = self._make_placeholder_jpeg("Khong mo duoc nguon video")
            return

        target_w, target_h = self.config.pipeline.input_size
        active_fps = float(self.config.pipeline.tier0_active_fps)
        hibernate_fps = float(self.config.pipeline.tier0_hibernate_fps)
        last_tamper_check = 0.0
        frame_counter = 0
        total_frames = 0
        fail_streak = 0
        reconnect_backoff = 1.0
        pending = {}
        source_frame = 0
        next_sample = 0.0
        file_fps = cap.get(cv2.CAP_PROP_FPS) if source_type == "video_file" else 0.0
        fps_window_start = time.monotonic()

        try:
            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                self.last_progress = time.monotonic()
                ok, raw_frame = cap.read() if cap.isOpened() else (False, None)
                captured_at = time.time()
                captured_mono = time.monotonic()
                if not ok or raw_frame is None:
                    if source_type == "video_file":
                        # Play once and stop cleanly when video finishes (no infinite looping)
                        break
                    self.close_private()
                    self.zones.interrupt()
                    fail_streak += 1
                    if fail_streak >= 20 or not cap.isOpened():
                        with self._lock:
                            self._tamper_ok = False
                            self._fps_actual = 0.0
                            self._tier_active = "TIER_0_RECONNECTING"
                            self._latest_jpeg = self._make_placeholder_jpeg("Dang ket noi lai camera...")
                        self._maybe_emit_tamper_alert(time.monotonic(), tamper_ok=False)
                        for evidence in self.evidence.update(time.monotonic()):
                            self._encode(*evidence)
                        self.evidence = Evidence()
                        self._blurred_ring.clear()
                        self._pair_roi_ring.clear()
                        pending.clear()
                        self.backend.reset_tracking()
                        self.co_walking_veto.reset()
                        self.dyad_tracker._tracks.clear()
                        self.dyad_tracker._tubes.clear()
                        self.observations.tracks.clear()
                        self.observations.corners.clear()
                        cap.release()
                        if self._stop_event.wait(timeout=reconnect_backoff):
                            break
                        reconnect_backoff = min(5.0, reconnect_backoff * 1.5)
                        cap = self._open_capture(capture_target, source_type)
                        fail_streak = 0
                    else:
                        self._stop_event.wait(timeout=0.05)
                    continue

                if file_fps > 0:
                    media_time = source_frame / file_fps
                    source_frame += 1
                    if media_time < next_sample:
                        continue
                    next_sample += 1.0 / min(file_fps, active_fps)

                if fail_streak > 0 or reconnect_backoff > 1.0:
                    fail_streak = 0
                    reconnect_backoff = 1.0
                    with self._lock:
                        self._tamper_ok = True
                    self._maybe_emit_tamper_alert(time.monotonic(), tamper_ok=True)

                frame = cv2.resize(raw_frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                self.publish_private(frame)
                # On the very first frame, push a YuNet-blurred preview immediately so UI never stalls during warmup
                if frame_counter == 0 and len(self._blurred_ring) == 0:
                    quick_blur = self.privacy_blur.blur_frame(frame, anonymize=self._anonymize_faces).frame
                    ok_q, enc_q = cv2.imencode(".jpg", quick_blur, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok_q:
                        with self._lock:
                            self._latest_jpeg = enc_q.tobytes()
                now_sec = captured_mono
                onset_iso = datetime.fromtimestamp(captured_at, timezone.utc).isoformat()
                self.last_frame_utc = onset_iso

                # Tier 0: periodic tamper check
                if now_sec - last_tamper_check >= self.config.ops.tamper_check_interval_sec:
                    tamper_ok = self._check_tamper(frame)
                    last_tamper_check = now_sec
                    with self._lock:
                        self._tamper_ok = tamper_ok
                    if source_type != "video_file":
                        self._maybe_emit_tamper_alert(now_sec, tamper_ok=tamper_ok)

                # Motion energy for hibernate <-> active gating & smoke fallback
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                motion_energy = 0.0
                if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                    diff = cv2.absdiff(gray, self._prev_gray)
                    motion_energy = float(np.mean(diff)) / 64.0
                self._prev_gray = gray

                # Tier 1: Pose + DyadTracker
                persons = self.backend.infer_pose(frame, now_sec)
                pairs = self.dyad_tracker.update(persons, now_sec)

                # Privacy: Double Face Blur (YuNet U Pose Head)
                blur_res = self.privacy_blur.blur_frame(
                    frame,
                    pose_keypoints_list=[p.keypoints for p in persons] if persons else None,
                    person_bboxes=[p.bbox for p in persons] if persons else None,
                    anonymize=self._anonymize_faces,
                )
                blurred_frame = blur_res.frame

                # Tier 2 + Tier 3 evaluation
                current_level: AlertLevel = "NORMAL"
                persons = self.dyad_tracker._filter_excluded(persons)
                # File playback can run much slower than the recording. Fall speed must use source time.
                pose_time = media_time if file_fps > 0 else now_sec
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
                triggered_kind: EventKind | None = None

                if fall_hit:
                    current_level = "RED_CONFIRMED"
                    triggered_kind = "fall"
                    trigger_time = fallen_since
                    top_scores = EventScores(
                        dyad_gcn=0.0,
                        videomae_small=0.0,
                        fusion_score=0.90,
                        co_walking_veto=False,
                    )
                elif pairs or pending or self.backend._tier2b_scores:
                    start = total_frames % max(1, len(pairs))
                    results = self.backend.completed(now_sec)
                    current_ids = {p.pair_id for p in pairs}
                    for k, value in results.items():
                        if k not in pending:
                            pending[k] = value
                        elif value[2] > pending[k][2]:
                            # A stronger result must not move the first suspicious frame forward.
                            first = pending[k][4] if pending[k][2] >= self.co_walking_veto.yellow_threshold else value[4]
                            pending[k] = (*value[:4], first)
                    # Missing tracks must finish their observation window, without inventing motion.
                    for k in list(pending):
                        if k in current_ids:
                            continue
                        ax, bx, fx, when, first = pending[k]
                        if now_sec - when > 8 or fx < self.co_walking_veto.yellow_threshold:
                            del pending[k]
                            continue
                        verdict = self.co_walking_veto.evaluate(k, fx, now_sec, (0.0, 0.0), (0.0, 0.0), 0.0)
                        if verdict.alert_level != "YELLOW_WATCH":
                            del pending[k]
                        if (
                            verdict.alert_level in ("RED_CONFIRMED", "YELLOW_REVIEW")
                            and fx > top_scores.fusion_score
                        ):
                            current_level = verdict.alert_level
                            triggered_kind = "fight"
                            top_scores = EventScores(dyad_gcn=ax, videomae_small=bx, fusion_score=fx)
                            trigger_time = first
                    for top_pair in pairs[start:] + pairs[:start]:
                        pid = top_pair.pair_id
                        roi_box = self.dyad_tracker.get_pair_roi_bbox(pid, target_w, target_h)
                        if roi_box is not None:
                            rx1, ry1, rx2, ry2 = roi_box
                            crop = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2RGB)
                            crop_224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
                            buf = self._pair_roi_ring.setdefault(pid, deque(maxlen=16))
                            buf.append(crop_224)

                        s2a, s2b, fused = self.backend.score_dyad(
                            pair_id=pid,
                            source_time=pose_time,
                            dyad_tensor=self.dyad_tracker.get_dyad_tensor(pid),
                            roi_frames_16=list(self._pair_roi_ring.get(pid, ())),
                            occlusion_ratio=top_pair.occlusion_ratio,
                            fallback_motion_energy=min(
                                0.85, 0.45 * motion_energy + 0.5 * top_pair.priority_score
                            ),
                        )
                        first = None
                        if pid in pending:
                            s2a, s2b, fused, when, first = pending[pid]
                            if now_sec - when > 8:
                                pending.pop(pid)
                                continue
                        decision = self.co_walking_veto.evaluate(
                            pair_id=pid,
                            fusion_score=fused,
                            timestamp_sec=now_sec,
                            vel_a=top_pair.velocities[0],
                            vel_b=top_pair.velocities[1],
                            normalized_distance=top_pair.normalized_distance,
                            fall_detected=False,
                        )
                        if decision.alert_level != "YELLOW_WATCH":
                            pending.pop(pid, None)
                        corner = self.observations.corner(top_pair, persons, target_w, target_h, now_sec)
                        rank = {
                            "NORMAL": 0,
                            "PLAY_VETOED": 1,
                            "YELLOW_WATCH": 2,
                            "YELLOW_REVIEW": 3,
                            "RED_CONFIRMED": 4,
                        }
                        if (rank[decision.alert_level], fused) <= (
                            rank[current_level],
                            top_scores.fusion_score,
                        ):
                            continue
                        current_level = decision.alert_level
                        trigger_time = first if first is not None else pose_time - decision.observed_sec
                        top_scores = EventScores(
                            dyad_gcn=s2a,
                            videomae_small=s2b,
                            fusion_score=fused,
                            co_walking_veto=decision.co_walking_veto,
                        )
                        if current_level in ("YELLOW_REVIEW", "RED_CONFIRMED"):
                            triggered_kind = (
                                "bullying_corner"
                                if corner and self.config.pipeline.channels.bullying_B
                                else "fight"
                            )
                elif motion_energy >= 0.78 and self.backend.mode.startswith("smoke_test"):
                    # Smoke-test high-motion event trigger when no pose model is loaded
                    current_level = "YELLOW_REVIEW"
                    triggered_kind = "fight"
                    score_val = round(min(0.85, motion_energy), 4)
                    top_scores = EventScores(
                        dyad_gcn=score_val,
                        videomae_small=score_val,
                        fusion_score=score_val,
                        co_walking_veto=False,
                    )

                ok_jpg, encoded = cv2.imencode(
                    ".jpg",
                    blurred_frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 75],
                )

                frame_counter += 1
                total_frames += 1
                if total_frames % 30 == 0:
                    active_pids = {p.pair_id for p in pairs}
                    self.backend.prune_stale_scores(active_pids, max_keep=24)
                    if len(self._pair_roi_ring) > 24:
                        for stale_pid in list(self._pair_roi_ring.keys()):
                            if stale_pid not in active_pids:
                                self._pair_roi_ring.pop(stale_pid, None)
                                if len(self._pair_roi_ring) <= 24:
                                    break
                elapsed_win = now_sec - fps_window_start
                if elapsed_win >= 1.0:
                    measured_fps = frame_counter / elapsed_win
                    frame_counter = 0
                    fps_window_start = now_sec
                else:
                    measured_fps = self._fps_actual

                with self._lock:
                    self._blurred_ring.append(blurred_frame)
                    if ok_jpg:
                        self._latest_jpeg = encoded.tobytes()
                    self._fps_actual = measured_fps
                    self._people_count = len(persons)
                    self._active_pairs = len(pairs)
                    self._alert_level = current_level
                    self._tier_active = (
                        "TIER_2_DUAL_STREAM"
                        if (self.backend.mode == "dual_stream_onnx" and pairs)
                        else ("TIER_1_ACTIVE" if (self.zones.zones or persons or motion_energy > 0.05) else "TIER_0_HIBERNATE")
                    )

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

                if source_type != "video_file" and self._tamper_ok and not self.observations.shifted:
                    self.companion.observe(
                        gray,
                        persons,
                        motion_energy,
                        current_level == "NORMAL" and not self.zones.occupied() and now_sec - self._last_event_time > 30,
                        protected=blurred_frame,
                    )

                # Emit Fast-Path event with 6s cooldown to prevent duplicate spam
                if (
                    triggered_kind is not None
                    and pose_time - self._last_kind_time.get((triggered_kind, current_level), -10) >= 6.0
                ):
                    self._last_kind_time[(triggered_kind, current_level)] = pose_time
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

                target_fps = (
                    active_fps
                    if (self.zones.zones or persons or motion_energy > 0.04 or source_type == "video_file")
                    else hibernate_fps
                )
                sleep_sec = (1.0 / max(1.0, target_fps)) - (time.monotonic() - loop_start)
                if sleep_sec > 0:
                    self._stop_event.wait(timeout=sleep_sec)
        finally:
            self.close_private()
            for evidence in self.evidence.update(time.monotonic()):
                self._encode(*evidence)
            cap.release()
            with self._lock:
                self._unexpected_stop = source_type != "video_file" and not self._stop_event.is_set()
                self._running = False
                self._fps_actual = 0.0
                self._tier_active = "TIER_0_IDLE"
                if source_type == "video_file":
                    self._alert_level = "NORMAL"
