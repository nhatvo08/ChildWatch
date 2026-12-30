"""1-Camera Edge AI Pipeline Worker for ChildWatch (Full Config A).

Orchestrates Tier 0-3 runtime via focused submodules:
  - frame_ops.py: RTSP/webcam grabber, zero-copy handoff, letterbox, overlay, LUT.
  - motion_rate.py: 168x96 illumination-invariant motion gate + 4-state adaptive FPS.
  - person_tracker.py: YOLO-pose ONNX decode + global-optimal 2-pass IoU tracker.
  - model_backend.py: TensorRT / ONNXRuntime / PyTorch Direct CUDA + Tier 2B worker.
  - tier3_evaluator.py: Dual-Stream 2A/2B scheduler, Tier 3 Veto, 2-tier cooldown.
  - clip_encoder.py: Low-priority async H.264 (yuv420p + faststart) MP4 encoding.

Re-exports submodule symbols at package level for full backward compatibility.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from backend.app.ai.clip_encoder import (
    _detect_ffmpeg_sync_flag,
    _encode_mp4_worker,
    _parse_ffmpeg_sync_flag,
    _resolve_ffmpeg_exe,
)
from backend.app.ai.co_walking_veto import CoWalkingVeto
from backend.app.ai.dyad_tracker import DyadTracker, PersonPose
from backend.app.ai.frame_ops import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    RTSP_CRED_RE,
    RTSP_SCHEME_RE,
    VIDEO_SUFFIXES,
    LatestFrameSlot,
    _FrameGrabber,
    _VMAE_LUT_BGR,
    _VMAE_LUT_RGB,
    _VMAE_NORM_LUT,
    build_nvdec_gstreamer_pipeline,
    compute_behavior_likelihood,
    detect_static_black_bar_crop,
    draw_live_overlay,
    fit_frame_letterbox,
    make_placeholder_jpeg,
    mask_source_uri,
    prepare_tier2b_clip_into,
    utc_now_iso,
)
from backend.app.ai.model_backend import _ModelBackend, _supports_fast_torch_fp16
from backend.app.ai.motion_rate import (
    MOTION_GATE_H,
    MOTION_GATE_W,
    MotionGateResult,
    MotionRateController,
    RateState,
)
from backend.app.ai.person_tracker import (
    _IoUPersonTracker,
    _linear_sum_assignment_min,
    decode_pose_onnx,
)
from backend.app.ai.privacy_blur import DoubleFaceBlur, encode_keyframe_jpeg
from backend.app.ai.temporal import Evidence, Observations, fused_probability
from backend.app.ai.tier3_evaluator import (
    _PendingPairState,
    _Tier3StepResult,
    allow_event_emission,
    evaluate_pairs_dual_stream,
    should_crop_pair_roi,
    step_tier3_dyads,
    sync_drop_pairs,
)
from backend.app.ai.zones import ZoneMonitor, foot
from backend.app.core.config import (
    AppConfig,
    RuntimePaths,
    ZoneMaskConfig,
    resolve_safe_path,
)
from backend.app.core.db import EventDatabase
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
from backend.app.core.notifier import AlertNotifier

__all__ = [
    "CameraPipelineWorker",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "LatestFrameSlot",
    "MOTION_GATE_H",
    "MOTION_GATE_W",
    "MotionGateResult",
    "RateState",
    "RTSP_CRED_RE",
    "RTSP_SCHEME_RE",
    "VIDEO_SUFFIXES",
    "_FrameGrabber",
    "_IoUPersonTracker",
    "_ModelBackend",
    "_PendingPairState",
    "_Tier3StepResult",
    "_detect_ffmpeg_sync_flag",
    "_encode_mp4_worker",
    "_linear_sum_assignment_min",
    "_parse_ffmpeg_sync_flag",
    "_read_gpu_temp_c",
    "_resolve_ffmpeg_exe",
    "_supports_fast_torch_fp16",
    "build_nvdec_gstreamer_pipeline",
    "compute_behavior_likelihood",
    "decode_pose_onnx",
    "detect_static_black_bar_crop",
    "draw_live_overlay",
    "fit_frame_letterbox",
    "foot",
    "fused_probability",
    "make_placeholder_jpeg",
    "mask_source_uri",
    "prepare_tier2b_clip_into",
    "utc_now_iso",
]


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


_FFMPEG_ENV_LOCK = threading.Lock()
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
        self.backend = _ModelBackend(config, paths, clock_fn=lambda: time.monotonic())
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
            yellow_threshold=float(self.backend.fusion_cfg.get("yellow_threshold", 0.52)),
            red_threshold=float(self.backend.fusion_cfg.get("red_threshold", 0.86)),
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

        self._latest_jpeg: bytes = self._make_placeholder_jpeg("Camera chua khoi chay")
        self._latest_jpeg_valid: bool = True
        self.jpeg_seq: int = 0
        self.mjpeg_clients: int = 0
        self._last_raw_frame: np.ndarray | None = None
        self._last_blurred_frame: np.ndarray | None = None
        self._last_persons: list[PersonPose] = []
        self._last_pairs: list[Any] = []
        self._fps_actual: float = 0.0
        self._target_fps: float = float(config.pipeline.tier0_active_fps)
        self._motion_rate = MotionRateController(
            input_size=config.pipeline.input_size,
            active_fps=config.pipeline.tier0_active_fps,
            hibernate_fps=config.pipeline.tier0_hibernate_fps,
        )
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
        self._rebuild_motion_masks()

    # Backward-compatible MotionRateController state accessors
    @property
    def _rate_state(self) -> RateState:
        return self._motion_rate.rate_state

    @_rate_state.setter
    def _rate_state(self, value: RateState) -> None:
        self._motion_rate.rate_state = value

    @property
    def _cooldown_sec(self) -> float:
        return self._motion_rate.cooldown_sec

    @_cooldown_sec.setter
    def _cooldown_sec(self, value: float) -> None:
        self._motion_rate.cooldown_sec = float(value)

    @property
    def _cooldown_until(self) -> float:
        return self._motion_rate.cooldown_until

    @_cooldown_until.setter
    def _cooldown_until(self, value: float) -> None:
        self._motion_rate.cooldown_until = float(value)

    @property
    def _motion_wake_until(self) -> float:
        return self._motion_rate.motion_wake_until

    @_motion_wake_until.setter
    def _motion_wake_until(self, value: float) -> None:
        self._motion_rate.motion_wake_until = float(value)

    @property
    def _single_cruise_fps(self) -> float:
        return self._motion_rate.single_cruise_fps

    @_single_cruise_fps.setter
    def _single_cruise_fps(self, value: float) -> None:
        self._motion_rate.single_cruise_fps = float(value)

    @property
    def _motion_poll_interval_sec(self) -> float:
        return self._motion_rate.motion_poll_interval_sec

    @_motion_poll_interval_sec.setter
    def _motion_poll_interval_sec(self, value: float) -> None:
        self._motion_rate.motion_poll_interval_sec = float(value)

    @property
    def _motion_prev_gray(self) -> np.ndarray | None:
        return self._motion_rate.motion_prev_gray

    @_motion_prev_gray.setter
    def _motion_prev_gray(self, value: np.ndarray | None) -> None:
        self._motion_rate.motion_prev_gray = value

    @property
    def _watch_mask(self) -> np.ndarray:
        return self._motion_rate.watch_mask

    @_watch_mask.setter
    def _watch_mask(self, value: np.ndarray) -> None:
        self._motion_rate.watch_mask = value

    @property
    def _zone_guard_mask(self) -> np.ndarray:
        return self._motion_rate.zone_guard_mask

    @_zone_guard_mask.setter
    def _zone_guard_mask(self, value: np.ndarray) -> None:
        self._motion_rate.zone_guard_mask = value

    @staticmethod
    def _make_placeholder_jpeg(label: str) -> bytes:
        return make_placeholder_jpeg(label)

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

    def _reset_session_state(self) -> None:
        """Unified tracking, scheduling, and observation reset shared by start() and reconnect."""
        self.dyad_tracker._tracks.clear()
        self.dyad_tracker._tubes.clear()
        self.evidence = Evidence()
        self._blurred_ring._synth_idx = 0
        self.observations = Observations()
        self.companion.scene = None
        self._last_kind_time.clear()
        self._last_pair_event_time.clear()
        self._pair_roi_ring.clear()
        self._last_2a_time.clear()
        self._last_2a_state.clear()
        self._last_2b_launch_time.clear()
        self._motion_rate.reset()
        self._latency_window.clear()
        self._frame_latency_ms = 0.0
        self.co_walking_veto.reset()
        self.backend.reset_tracking()

    def start(
        self,
        source_type: StreamSourceType,
        source_uri: str,
        anonymize_faces: bool = True,
        fall_channel_enabled: bool = True,
    ) -> dict[str, Any]:
        capture_target = self._validate_source(source_type, source_uri)
        if any(z.enabled for z in self.restricted) and not self.backend.has_pose:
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
            self._reset_session_state()
            self.last_frame_utc = None
            self._latest_event = None
            self._tamper_bad_since = None
            self._last_event_time = 0.0
            self._tamper_ok = True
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
        with self._lock:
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

    def close(self) -> None:
        """Stop stream capture and release background AI worker threads cleanly."""
        self.stop()
        self.backend.close()

    def activate_model(self, model_id: str) -> tuple[bool, str]:
        if self.backend.native:
            return False, "Bộ bốn mô hình Jetson chỉ được thay khi bảo trì và khởi động lại."
        if self._running or (self._thread and self._thread.is_alive()):
            return False, "Dừng camera trước khi đổi cấu hình."
        candidate = _ModelBackend(self.config, self.paths, clock_fn=lambda: time.monotonic())
        if not candidate.select(model_id):
            candidate.close()
            return False, "Không nạp đủ thành phần. Giữ nguyên bản đang dùng."
        old_backend = self.backend
        self.backend = candidate
        self.co_walking_veto.yellow_threshold = float(
            self.backend.fusion_cfg.get("yellow_threshold", 0.52)
        )
        self.co_walking_veto.red_threshold = float(
            self.backend.fusion_cfg.get("red_threshold", 0.86)
        )
        self.co_walking_veto.reset()
        old_backend.close()
        return True, "Đã nạp " + model_id

    def _rebuild_motion_masks(self) -> None:
        self._motion_rate.rebuild_masks(
            exclude_polys=getattr(self.dyad_tracker, "_exclude_polys", ()),
            active_zones=self.zones.zones,
            restricted=self.restricted,
        )

    def check_motion_gate(self, frame_672x384: np.ndarray) -> MotionGateResult:
        return self._motion_rate.check_motion_gate(frame_672x384)

    @staticmethod
    def _person_pre_fall_ratio(person: PersonPose) -> bool:
        return MotionRateController.person_pre_fall_ratio(person)

    def _person_in_zone_guard(self, person: PersonPose) -> bool:
        return self._motion_rate.person_in_zone_guard(
            person,
            has_active_zones=bool(self.zones.zones),
        )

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
        return self._motion_rate.update_rate_state(
            now_sec=now_sec,
            source_type=source_type,
            persons=persons,
            current_level=current_level,
            zone_motion_hit=zone_motion_hit,
            scene_motion_hit=scene_motion_hit,
            pending_pairs=pending_pairs,
            has_active_zones=bool(self.zones.zones),
            zones_occupied=bool(self.zones.occupied()),
            has_pending_evidence=bool(self.evidence.pending),
            has_pending_tier2b=self.backend.has_pending_tier2b_scores(),
            has_active_veto_windows=self.co_walking_veto.has_active_windows(),
        )

    def close_private(self) -> None:
        with self._frame_lock:
            self.private_clients.clear()
            self.private_frame = None

    def publish_private(self, frame: np.ndarray) -> None:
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

    def _encode(self, eid: str, frames: list[np.ndarray], fps: float, full: bool) -> None:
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

        def encode() -> None:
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
        zone: Any = None,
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
                with self._lock:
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
            zone_prefix = "Phát hiện người trong vùng cấm" if zone.unknown_entry else "Có người vào vùng cấm"
            msg_map["restricted_entry"] = f"{zone_prefix} · {zone.name} · {self.config.camera.name}"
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
            with _FFMPEG_ENV_LOCK:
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
        """Emit a tamper event if camera stays offline/covered >= 60s (delivery.relay notifies staff)."""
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
        sync_drop_pairs(
            dyad_tracker=self.dyad_tracker,
            pair_roi_ring=self._pair_roi_ring,
            last_2a_time=self._last_2a_time,
            last_2a_state=self._last_2a_state,
            last_2b_launch_time=self._last_2b_launch_time,
            live_tube_ids=live_tube_ids,
            active_pair_ids=active_pair_ids,
        )

    def _should_crop_pair_roi(
        self,
        pair: Any,
        *,
        pending: dict[tuple[int, int], Any],
        s2a: float,
    ) -> bool:
        return should_crop_pair_roi(
            pair,
            dyad_tracker=self.dyad_tracker,
            co_walking_veto=self.co_walking_veto,
            pending=pending,
            s2a=s2a,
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
        return evaluate_pairs_dual_stream(
            backend=self.backend,
            dyad_tracker=self.dyad_tracker,
            co_walking_veto=self.co_walking_veto,
            pair_roi_ring=self._pair_roi_ring,
            last_2a_time=self._last_2a_time,
            last_2a_state=self._last_2a_state,
            last_2b_launch_time=self._last_2b_launch_time,
            base_stride=float(self.config.pipeline.stride_sec),
            min_2a_frames=self._min_2a_frames,
            max_normal_2a_per_frame=self._max_normal_2a_per_frame,
            frame=frame,
            pairs=pairs,
            pending=pending,
            pose_time=pose_time,
            target_w=target_w,
            target_h=target_h,
            motion_energy=motion_energy,
        )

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
        return allow_event_emission(
            last_kind_time=self._last_kind_time,
            last_pair_event_time=self._last_pair_event_time,
            pair_id=pair_id,
            event_kind=event_kind,
            level=level,
            pose_time=pose_time,
            pair_cooldown_sec=pair_cooldown_sec,
            camera_floor_sec=camera_floor_sec,
            prune_after_sec=prune_after_sec,
        )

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
        return step_tier3_dyads(
            backend=self.backend,
            co_walking_veto=self.co_walking_veto,
            observations=self.observations,
            bullying_enabled=bool(self.config.pipeline.channels.bullying_B),
            evaluate_pairs_fn=self._evaluate_pairs_dual_stream,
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
        yunet_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="yunet-cpu")
            if (not self.privacy_blur._native and self.privacy_blur.yunet_ready)
            else None
        )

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
                            self._last_persons = []
                            self._last_pairs = []
                            self._latest_jpeg = placeholder
                            self._latest_jpeg_valid = True
                            self.jpeg_seq += 1
                        self._maybe_emit_tamper_alert(time.monotonic(), tamper_ok=False)
                        for evidence in self.evidence.update(time.monotonic()):
                            self._encode(*evidence)
                        pending.clear()
                        corner_seen_pairs.clear()
                        with self._lock:
                            self._reset_session_state()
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

                # Single-resolution 672x384 normalization in AI Worker (no copy if already 672x384)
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

                # Lightweight 168x96 Motion Gate (~5 Hz in HIBERNATE, < 0.3 ms)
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
                with self._lock:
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
                # Overlap CPU YuNet face detection with GPU Pose (read-only frame, zero extra copy);
                # Jetson native TensorRT YuNet stays sequential on GPU to avoid SM contention.
                yunet_fut = (
                    yunet_executor.submit(self.privacy_blur.detect_yunet_faces, frame)
                    if (yunet_executor is not None and self.privacy_blur.yunet_ready)
                    else None
                )
                raw_persons = self.backend.infer_pose(frame, pose_time)
                persons = self.dyad_tracker.filter_excluded(raw_persons)
                pairs = self.dyad_tracker.update(persons, pose_time, already_filtered=True)

                # Immediately sync-prune expired/reset pairs from ROI ring and 2A/2B schedules
                live_tube_ids = set(self.dyad_tracker._tubes.keys())
                self._sync_drop_pairs(live_tube_ids, {p.pair_id for p in pairs})

                pre_yunet_boxes = None
                pre_yunet_failed = False
                if yunet_fut is not None:
                    try:
                        pre_yunet_boxes = yunet_fut.result()
                    except Exception:
                        pre_yunet_failed = True

                # Privacy: Double Face Blur runs on ALL raw detected people to guarantee 100% blur
                blur_res = self.privacy_blur.blur_frame(
                    frame,
                    pose_keypoints_list=[p.keypoints for p in raw_persons] if raw_persons else None,
                    person_bboxes=[p.bbox for p in raw_persons] if raw_persons else None,
                    anonymize=True,
                    precomputed_yunet_boxes=pre_yunet_boxes,
                    precomputed_yunet_failed=pre_yunet_failed,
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
                    or self.backend.has_pending_tier2b_scores()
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
                                "RED_CONFIRMED",
                                "restricted_entry",
                                EventScores(dyad_gcn=0, videomae_small=0, fusion_score=0),
                                blur_res.face_blurred_ratio,
                                onset_iso,
                                pose_time,
                                visit,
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
                            captured_at - (pose_time - trigger_time),
                            timezone.utc,
                        ).isoformat(),
                        frame_time=trigger_time,
                    )

                # MJPEG on-demand encoding (retain 1 raw + 1 blurred slot under _frame_lock for hot admin toggle)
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
            if yunet_executor is not None:
                yunet_executor.shutdown(wait=True, cancel_futures=True)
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
