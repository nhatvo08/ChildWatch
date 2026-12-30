"""Regression tests for modularized backend/app/ai/pipeline.py and bug fixes."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from backend.app.ai import clip_encoder, pipeline as pipeline_mod
from backend.app.ai.model_backend import _ModelBackend
from backend.app.ai.pipeline import (
    CameraPipelineWorker,
    _encode_mp4_worker,
    _parse_ffmpeg_sync_flag,
)
from backend.app.core.config import get_settings
from backend.app.core.db import EventDatabase
from backend.app.core.models import (
    EventPrivacy,
    EventRecord,
    EventReview,
    EventScores,
    EventTimestamps,
)


def _insert_dummy_event(db: EventDatabase, event_id: str) -> None:
    rec = EventRecord(
        event_id=event_id,
        device_id="dev-test",
        camera_id="CAM-01",
        zone_type="staircase_torso_scale",
        level="RED_CONFIRMED",
        event_kind="fight",
        message="Can xac minh",
        scores=EventScores(dyad_gcn=0.8, videomae_small=0.85, fusion_score=0.84, co_walking_veto=False),
        timestamps=EventTimestamps(onset_utc="2026-12-30T10:00:00.000Z", sent_utc="2026-12-30T10:00:01.000Z"),
        review=EventReview(ack_deadline_sec=60, review_due_hours=24, review_state="pending"),
        privacy=EventPrivacy(
            face_blur_method="YUNET_MIT_UNION_POSE_HEAD",
            face_blurred_ratio=1.0,
            keyframes=[],
            protected_media=True,
            clip_state="building_async",
            clip_policy="violence_8_7",
            auto_purge_days=30,
        ),
        model_version="test",
    )
    db.insert_event(rec)


def test_encode_mp4_worker_with_timing_and_missing_ffmpeg_fails_cleanly(tmp_path: Path, monkeypatch) -> None:
    """When timing is present and ffmpeg is absent, worker must NOT raise TypeError and must mark clip failed."""
    db = EventDatabase(tmp_path / "enc.db", tmp_path / "media")
    _insert_dummy_event(db, "EVT-NOFFMPEG-0001")

    monkeypatch.setattr(clip_encoder, "_resolve_ffmpeg_exe", lambda: None)

    def _boom(*_a, **_kw):
        raise AssertionError("subprocess.check_output must not be called when ffmpeg_exe is None")

    monkeypatch.setattr(clip_encoder.subprocess, "check_output", _boom)

    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]
    updated_records: list[EventRecord] = []
    _encode_mp4_worker(
        frames=frames,
        output_path=tmp_path / "media" / "EVT-NOFFMPEG-0001" / "clip.mp4",
        fps=12.0,
        event_id="EVT-NOFFMPEG-0001",
        db=db,
        on_updated=updated_records.append,
        full=True,
        timing={"pts": [0, 83, 167, 250]},
    )

    assert len(updated_records) == 1
    assert updated_records[0].privacy.clip_state == "failed"


def test_ffmpeg_sync_flag_parser_and_cache(monkeypatch) -> None:
    assert _parse_ffmpeg_sync_flag(b"ffmpeg version n4.4.2-0ubuntu0.22.04.1 Copyright") == "-vsync"
    assert _parse_ffmpeg_sync_flag(b"ffmpeg version 5.1.2-3 Copyright") == "-vsync"
    assert _parse_ffmpeg_sync_flag(b"ffmpeg version 6.1.1 Copyright") == "-fps_mode"
    assert _parse_ffmpeg_sync_flag(b"ffmpeg version N-114500-g12345 Copyright") == "-fps_mode"

    calls = 0

    def fake_check_output(cmd, timeout=4):
        nonlocal calls
        calls += 1
        return b"ffmpeg version n4.4.2 Copyright\nbuilt with gcc\n"

    monkeypatch.setattr(clip_encoder.subprocess, "check_output", fake_check_output)
    fake_exe = "/fake/bin/ffmpeg-cache-test"
    with clip_encoder._FFMPEG_SYNC_CACHE_LOCK:
        clip_encoder._FFMPEG_SYNC_FLAG_CACHE.pop(fake_exe, None)

    assert clip_encoder._detect_ffmpeg_sync_flag(fake_exe) == "-vsync"
    assert clip_encoder._detect_ffmpeg_sync_flag(fake_exe) == "-vsync"
    assert calls == 1


def test_model_backend_select_dual_stream_with_torch_pose_only() -> None:
    """Windows Dev GPU runs Pose on _pose_torch_net (_pose_ort=None); select('dual_stream_onnx') must succeed."""
    backend = object.__new__(_ModelBackend)
    backend.mode = "dual_stream_onnx"
    backend.active_model_id = "dual_stream_onnx"
    backend.model_version = "safecam-a-1.0.0"
    backend._pose_ort = None
    backend._pose_torch_net = object()
    backend._pose_yolo = None
    backend._dyad_ort = object()
    backend._vmae_ort = object()
    backend._vmae_ort_loaded = backend._vmae_ort
    backend._vmae_torch_net = None

    assert backend.has_pose is True
    assert backend.select("dual_stream_onnx") is True
    assert backend.select("pose_fallback") is True
    assert backend.mode == "smoke_test_pose_fallback"


def test_model_backend_close_drains_full_queue_without_hanging() -> None:
    """close() must drain an unstarted queued Tier 2B job so the stop sentinel fits immediately."""
    backend = object.__new__(_ModelBackend)
    backend._tier2b_sem = threading.Semaphore(1)
    backend._tier2b_job_queue = queue.Queue(maxsize=1)
    backend._tier2b_worker_lock = threading.Lock()
    backend._tier2b_closed = False
    backend._vmae_torch_net = None

    started = threading.Event()
    release_block = threading.Event()

    def _blocked_worker():
        started.set()
        release_block.wait(timeout=2.0)
        # Drain stop sentinel once unblocked
        while True:
            item = backend._tier2b_job_queue.get(timeout=2.0)
            if item is None:
                return

    t = threading.Thread(target=_blocked_worker, daemon=True)
    backend._tier2b_worker = t
    t.start()
    assert started.wait(timeout=1.0)

    # Occupy the single queue slot (as if a job was queued while worker is busy)
    assert backend._tier2b_sem.acquire(blocking=False)
    backend._tier2b_job_queue.put_nowait(("dummy_job",))
    release_block.set()

    backend.close(timeout=2.0)
    assert not t.is_alive()
    # Semaphore must remain balanced (acquirable)
    assert backend._tier2b_sem.acquire(blocking=False) is True
    backend._tier2b_sem.release()


def test_reset_session_state_clears_observations_and_companion(tmp_path: Path) -> None:
    cfg, paths, zm = get_settings()
    worker = CameraPipelineWorker(cfg, paths, zm, EventDatabase(tmp_path / "rst.db", tmp_path / "m"))
    try:
        worker.observations.shifted = True
        worker.observations.freeze_count = 5
        worker.observations.reference = np.zeros((36, 64), dtype=np.float32)
        worker.companion.scene = "dirty"
        worker._latency_window.append(42.0)
        worker._frame_latency_ms = 42.0
        worker._motion_rate.rate_state = "HIBERNATE"
        worker._motion_rate.motion_wake_until = 999.0

        worker._reset_session_state()

        assert worker.observations.shifted is False
        assert worker.observations.freeze_count == 0
        assert worker.observations.reference is None
        assert worker.companion.scene is None
        assert len(worker._latency_window) == 0
        assert worker._frame_latency_ms == 0.0
        assert worker._rate_state == "ACTIVE"
        assert worker._motion_wake_until == 0.0
    finally:
        worker.close()


def test_submodules_import_cleanly_without_circular_imports() -> None:
    """Every extracted submodule must import cleanly in an isolated Python process."""
    modules = (
        "backend.app.ai.clip_encoder",
        "backend.app.ai.person_tracker",
        "backend.app.ai.frame_ops",
        "backend.app.ai.motion_rate",
        "backend.app.ai.model_backend",
        "backend.app.ai.tier3_evaluator",
        "backend.app.ai.pipeline",
    )
    for mod_name in modules:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"Failed to import {mod_name}: {proc.stderr}"

    # Verify backward-compatible re-exports on pipeline
    for sym in (
        "CameraPipelineWorker",
        "_ModelBackend",
        "_encode_mp4_worker",
        "_IoUPersonTracker",
        "_linear_sum_assignment_min",
        "LatestFrameSlot",
        "prepare_tier2b_clip_into",
        "decode_pose_onnx",
        "fit_frame_letterbox",
        "compute_behavior_likelihood",
        "draw_live_overlay",
        "utc_now_iso",
        "_PendingPairState",
    ):
        assert hasattr(pipeline_mod, sym), f"Missing re-export {sym} on backend.app.ai.pipeline"
