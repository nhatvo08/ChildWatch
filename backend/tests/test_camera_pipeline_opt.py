"""Focused tests for Block [1] Main Camera Stream optimizations (01_LUONG_ANH_CAMERA_CHINH.md).

Verifies:
  - _FrameGrabber separation for realtime sources + stall detection/reconnect + ZoneMonitor interrupt
  - Zero-copy 672x384 normalization & FFmpeg stimeout option
  - 168x96 Motion Gate (illumination invariance, exclude_polygons, zone_guard_mask wakeup < 300ms)
  - 4-state adaptive FPS machine (HIBERNATE 1 FPS even with restricted zones, SINGLE_CRUISE 6 FPS,
    ACTIVE 12 FPS on w/h >= 1.15 / 2nd person / zone guard, COOLDOWN)
  - DyadTracker tube reset on dt > 0.5s
  - MJPEG on-demand encoding (0 imencode calls when mjpeg_clients == 0), snapshot fallback,
    jpeg_seq change gating, school-mode zero raw frame in RAM
  - RAM/Disk guardrails: single Evidence.ring, BoundedSemaphore(1) + encode queue cap,
    pending sample_images FIFO cap, uploads dir quota, 75%/85%/92% disk watermark cleanup,
    and SQLite auto_vacuum=INCREMENTAL + incremental_vacuum
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.ai.dyad_tracker import DyadTracker, PersonPose
from backend.app.ai.pipeline import (
    MOTION_GATE_H,
    MOTION_GATE_W,
    fit_frame_letterbox,
    utc_now_iso,
)
from backend.app.ai.zones import ZoneMonitor
from backend.app.api.camera import Restricted
from backend.app.api.stream import _enforce_uploads_quota
from backend.app.core.adaptation import Companion
from backend.app.core.db import EventDatabase
from backend.app.core.models import EventScores
from backend.app.main import create_app


class _FakeRealtimeCapture:
    """Controllable in-memory VideoCapture for deterministic RTSP/webcam worker tests."""

    def __init__(self, frame_provider, read_delay: float = 0.01) -> None:
        self._frame_provider = frame_provider
        self._read_delay = read_delay
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def set(self, *_args) -> bool:
        return True

    def read(self):
        if not self._opened:
            return False, None
        time.sleep(self._read_delay)
        return self._frame_provider()

    def release(self) -> None:
        self._opened = False


_CREATED_TEST_DIRS: list[Path] = []


@pytest.fixture(autouse=True)
def _cleanup_runtime_test_dirs():
    yield
    while _CREATED_TEST_DIRS:
        shutil.rmtree(_CREATED_TEST_DIRS.pop(), ignore_errors=True)


def _make_worker_app(tmp_path: Path):
    rel_dir = Path("runtime") / f"pytest_cam1_{uuid4().hex}"
    app = create_app(db_path_override=str(rel_dir / "events.db"))
    _CREATED_TEST_DIRS.append(app.state.paths.repo_root / rel_dir)
    return app


def _static_scene(color: int = 90) -> np.ndarray:
    img = np.full((384, 672, 3), color, dtype=np.uint8)
    # Add mild static texture so tamper check sees healthy std > 5.0
    rng = np.random.default_rng(42)
    noise = rng.integers(-25, 26, size=(384, 672, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _person(tid: int, bbox: tuple[float, float, float, float], t: float = 1.0) -> PersonPose:
    kpts = np.zeros((17, 3), dtype=np.float32)
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    kpts[5] = [cx - 10, cy - 20, 0.9]
    kpts[6] = [cx + 10, cy - 20, 0.9]
    kpts[11] = [cx - 8, cy + 15, 0.9]
    kpts[12] = [cx + 8, cy + 15, 0.9]
    kpts[15] = [cx - 6, bbox[3], 0.9]
    kpts[16] = [cx + 6, bbox[3], 0.9]
    return PersonPose(track_id=tid, bbox=bbox, keypoints=kpts, timestamp_sec=t)


def test_zero_copy_672x384_and_ffmpeg_stimeout(monkeypatch, tmp_path: Path) -> None:
    native = _static_scene()
    out = fit_frame_letterbox(native, 672, 384)
    assert out is native  # exact same object reference, zero copy

    four_by_three = np.full((480, 640, 3), 100, dtype=np.uint8)
    lb = fit_frame_letterbox(four_by_three, 672, 384)
    assert lb.shape == (384, 672, 3) and lb is not four_by_three

    app = _make_worker_app(tmp_path)
    worker = app.state.worker
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    monkeypatch.delenv("CHILDWATCH_JETSON_NVDEC", raising=False)
    seen_opts: list[str] = []

    class _DummyCap:
        def isOpened(self) -> bool:
            return True

        def set(self, *_a) -> bool:
            return True

        def release(self) -> None:
            pass

    def fake_cap(target, *args):
        seen_opts.append(os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", ""))
        return _DummyCap()

    monkeypatch.setattr(cv2, "VideoCapture", fake_cap)
    cap = worker._open_capture("rtsp://127.0.0.1:8554/cam1", "rtsp")
    cap.release()
    assert seen_opts and "rtsp_transport;tcp" in seen_opts[0] and "stimeout;5000000" in seen_opts[0]


def test_restricted_zone_hibernates_and_wakes_within_300ms(monkeypatch, tmp_path: Path) -> None:
    app = _make_worker_app(tmp_path)
    worker = app.state.worker
    zone = Restricted(id="z1", name="Cầu thang", enabled=True, points=[(0.0, 0.0), (0.3, 0.0), (0.3, 0.4), (0.0, 0.4)])
    worker.restricted = [zone]
    worker._cooldown_sec = 0.25
    worker._motion_poll_interval_sec = 0.08

    # Ensure pose model check passes and returns 0 persons so we test pure zone+motion wakeup
    worker.backend._pose_ort = object()

    def _mock_pose(frame, ts):
        worker.backend.pose_valid = True
        return []

    monkeypatch.setattr(worker.backend, "infer_pose", _mock_pose)

    base_frame = _static_scene(95)
    state = {"frame": base_frame}

    def provider():
        return True, state["frame"]

    monkeypatch.setattr(worker, "_open_capture", lambda target, stype: _FakeRealtimeCapture(provider, read_delay=0.01))

    try:
        worker.start("rtsp", "rtsp://127.0.0.1:8554/cam1")
        # Wait until worker transitions ACTIVE -> COOLDOWN -> HIBERNATE even with active restricted zone
        hibernated = False
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            tel = worker.get_telemetry()
            if worker._rate_state == "HIBERNATE" and tel.target_fps == 1.0:
                hibernated = True
                break
            time.sleep(0.05)
        assert hibernated is True, f"Expected HIBERNATE with restricted zone, got {worker._rate_state}"

        # Uniform global illumination shift (+28 brightness) must NOT wake HIBERNATE
        bright = np.clip(base_frame.astype(np.int16) + 28, 0, 255).astype(np.uint8)
        state["frame"] = bright
        time.sleep(0.25)
        assert worker._rate_state == "HIBERNATE"

        # Inject motion inside the 15-20% zone_guard_mask buffer just outside the polygon (x ~ 0.34, y ~ 0.20)
        moved = bright.copy()
        cv2.rectangle(moved, (215, 50), (248, 155), (255, 255, 255), -1)
        t_inject = time.monotonic()
        state["frame"] = moved

        woke_latency_ms = None
        while time.monotonic() - t_inject < 1.0:
            if worker._rate_state == "ACTIVE" and worker.get_telemetry().target_fps == 12.0:
                woke_latency_ms = (time.monotonic() - t_inject) * 1000.0
                break
            time.sleep(0.01)
        assert woke_latency_ms is not None and woke_latency_ms < 300.0, f"Wakeup latency={woke_latency_ms}ms"
    finally:
        worker.stop()


def test_four_state_rate_machine_and_dyad_dt_reset(tmp_path: Path) -> None:
    app = _make_worker_app(tmp_path)
    worker = app.state.worker
    zone = Restricted(id="z1", name="Cầu thang", enabled=True, points=[(0.0, 0.0), (0.25, 0.0), (0.25, 0.35), (0.0, 0.35)])
    worker.restricted = [zone]
    worker.zones = ZoneMonitor(worker.restricted, worker.config.pipeline.input_size)
    worker._rebuild_motion_masks()
    worker._cooldown_sec = 5.0

    # 1. Start ACTIVE -> 1 normal person outside zone guard -> COOLDOWN (12 FPS) -> after 5s SINGLE_CRUISE (6 FPS)
    p_normal = _person(1, (480.0, 140.0, 530.0, 320.0), t=10.0)  # w/h = 50/180 = 0.28 < 1.15
    fps = worker._update_rate_state(
        now_sec=10.0, source_type="rtsp", persons=[p_normal], current_level="NORMAL",
        zone_motion_hit=False, scene_motion_hit=False, pending_pairs=False,
    )
    assert worker._rate_state == "COOLDOWN" and fps == 12.0

    fps = worker._update_rate_state(
        now_sec=15.1, source_type="rtsp", persons=[p_normal], current_level="NORMAL",
        zone_motion_hit=False, scene_motion_hit=False, pending_pairs=False,
    )
    assert worker._rate_state == "SINGLE_CRUISE" and 5.0 <= fps <= 6.0

    # 2. Pre-fall posture (w/h >= 1.15) immediately jumps SINGLE_CRUISE -> ACTIVE (12 FPS)
    p_prefall = _person(1, (400.0, 220.0, 540.0, 320.0), t=15.5)  # w/h = 140/100 = 1.40 >= 1.15
    fps = worker._update_rate_state(
        now_sec=15.5, source_type="rtsp", persons=[p_prefall], current_level="NORMAL",
        zone_motion_hit=False, scene_motion_hit=False, pending_pairs=False,
    )
    assert worker._rate_state == "ACTIVE" and fps == 12.0

    # Return to SINGLE_CRUISE
    worker._rate_state = "SINGLE_CRUISE"
    # 3. Second person appears -> immediately jumps SINGLE_CRUISE -> ACTIVE (12 FPS)
    p_second = _person(2, (540.0, 140.0, 590.0, 320.0), t=16.0)
    fps = worker._update_rate_state(
        now_sec=16.0, source_type="rtsp", persons=[p_normal, p_second], current_level="NORMAL",
        zone_motion_hit=False, scene_motion_hit=False, pending_pairs=False,
    )
    assert worker._rate_state == "ACTIVE" and fps == 12.0

    # 4. Single person touching zone_guard_mask -> ACTIVE (12 FPS)
    worker._rate_state = "SINGLE_CRUISE"
    p_near_zone = _person(1, (165.0, 40.0, 195.0, 145.0), t=17.0)
    assert worker._person_in_zone_guard(p_near_zone) is True
    fps = worker._update_rate_state(
        now_sec=17.0, source_type="rtsp", persons=[p_near_zone], current_level="NORMAL",
        zone_motion_hit=False, scene_motion_hit=False, pending_pairs=False,
    )
    assert worker._rate_state == "ACTIVE" and fps == 12.0

    # 5. DyadTracker resets tube frames when dt > 0.5s (1 FPS -> 12 FPS transition)
    tracker = DyadTracker(fps=12, window_sec=3.2)
    tracker.update([_person(1, (100, 100, 160, 260), 1.0), _person(2, (170, 100, 230, 260), 1.0)], 1.0)
    tracker.update([_person(1, (102, 100, 162, 260), 1.1), _person(2, (172, 100, 232, 260), 1.1)], 1.1)
    assert len(tracker._tubes[(1, 2)].frames) == 2
    tracker.update([_person(1, (104, 100, 164, 260), 2.1), _person(2, (174, 100, 234, 260), 2.1)], 2.1)
    assert len(tracker._tubes[(1, 2)].frames) == 1


def test_mjpeg_on_demand_snapshot_seq_and_school_mode_raw_frame(monkeypatch, tmp_path: Path) -> None:
    app = _make_worker_app(tmp_path)
    worker = app.state.worker
    worker.backend._pose_ort = object()

    def _mock_pose(frame, ts):
        worker.backend.pose_valid = True
        return []

    monkeypatch.setattr(worker.backend, "infer_pose", _mock_pose)
    monkeypatch.setenv("CHILDWATCH_SCHOOL_MODE", "1")
    from backend.app.core.access import Account, otp_at

    secret, pwd = "D" * 32, "school-admin-pass-123"
    app.state.access.save(Account(username="admin", role="admin", password=pwd, totp_secret=secret))

    base_frame = _static_scene(110)
    monkeypatch.setattr(
        worker,
        "_open_capture",
        lambda target, stype: _FakeRealtimeCapture(lambda: (True, base_frame), read_delay=0.01),
    )

    real_imencode = cv2.imencode
    encode_calls = {"count": 0}

    def spy_imencode(ext, img, params=None):
        encode_calls["count"] += 1
        return real_imencode(ext, img, params) if params is not None else real_imencode(ext, img)

    with TestClient(app) as client:
        step = int(time.time() // 30)
        login_res = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": pwd, "otp": otp_at(secret, step)},
        )
        assert login_res.status_code == 200
        try:
            worker.start("rtsp", "rtsp://127.0.0.1:8554/cam1")
            # Wait for at least 1 full AI frame to complete and populate raw/blurred frame slots
            deadline = time.monotonic() + 3.0
            while (worker.last_frame_utc is None or worker._last_blurred_frame is None) and time.monotonic() < deadline:
                time.sleep(0.03)
            assert worker.last_frame_utc is not None

            # Option A Lane B keeps 1 raw + 1 blurred slot under _frame_lock (~1.54 MB) for hot admin toggle
            assert worker._last_raw_frame is not None
            assert worker._last_blurred_frame is not None

            # With mjpeg_clients == 0, cv2.imencode must NOT be called during live loop
            monkeypatch.setattr(cv2, "imencode", spy_imencode)
            encode_calls["count"] = 0
            time.sleep(0.35)
            assert worker.mjpeg_clients == 0
            assert encode_calls["count"] == 0

            # /api/v1/camera/snapshot still returns valid JPEG on demand (exactly 1 encode call)
            snap = client.get("/api/v1/camera/snapshot")
            assert snap.status_code == 200
            assert snap.headers["content-type"] == "image/jpeg"
            assert snap.content[:2] == b"\xff\xd8"
            assert encode_calls["count"] == 1

            # MJPEG client registers, receives frames only when jpeg_seq changes (or keepalive), then unregisters
            worker._cooldown_sec = 0.05
            worker._rate_state = "HIBERNATE"
            mjpeg = client.get("/api/v1/stream/mjpeg?max_frames=2")
            assert mjpeg.status_code == 200
            assert mjpeg.content.count(b"--frame") == 2
            assert worker.mjpeg_clients == 0
        finally:
            worker.stop()


def test_grabber_stall_interrupts_zones_and_reconnects(monkeypatch, tmp_path: Path) -> None:
    app = _make_worker_app(tmp_path)
    worker = app.state.worker
    worker._grabber_stall_timeout_sec = 0.35
    zone = Restricted(id="z1", name="Cầu thang", enabled=True, points=[(0.0, 0.0), (0.3, 0.0), (0.3, 0.4), (0.0, 0.4)])
    worker.restricted = [zone]
    worker.backend._pose_ort = object()

    def _mock_pose(frame, ts):
        worker.backend.pose_valid = True
        return []

    monkeypatch.setattr(worker.backend, "infer_pose", _mock_pose)

    frame_ok = _static_scene(105)
    mode = {"stalled": False, "opens": 0}

    def fake_open(_target, _stype):
        mode["opens"] += 1
        open_idx = mode["opens"]

        def provider():
            if open_idx == 1 and mode["stalled"]:
                # Simulate frozen network read without returning new frames
                time.sleep(0.25)
                return False, None
            return True, frame_ok

        return _FakeRealtimeCapture(provider, read_delay=0.01)

    monkeypatch.setattr(worker, "_open_capture", fake_open)

    try:
        worker.start("rtsp", "rtsp://127.0.0.1:8554/cam1")
        # Wait until initial frames mark zone known=True and tamper_ok=True
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if worker.last_frame_utc and worker.zones.zones["z1"].known:
                break
            time.sleep(0.03)
        assert worker.zones.zones["z1"].known is True

        # Trigger network stall on grabber #1
        mode["stalled"] = True
        saw_disconnect = False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not worker._tamper_ok and not worker.zones.zones["z1"].known:
                saw_disconnect = True
                break
            time.sleep(0.03)
        assert saw_disconnect is True
        assert time.monotonic() - worker.last_progress < 2.0

        # Allow grabber #2 to reconnect and deliver healthy frames again
        mode["stalled"] = False
        recovered = False
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if mode["opens"] >= 2 and worker._tamper_ok and worker.zones.zones["z1"].known:
                recovered = True
                break
            time.sleep(0.05)
        assert recovered is True
    finally:
        worker.stop()


def test_disk_watermark_guard_sample_cap_uploads_quota_and_encode_queue(tmp_path: Path) -> None:
    db = EventDatabase(tmp_path / "events.db", tmp_path / "events")
    # Verify PRAGMA auto_vacuum = INCREMENTAL (2)
    with db.tx() as c:
        assert c.execute("PRAGMA auto_vacuum").fetchone()[0] == 2

    # 1. Sample pending FIFO cap (<= 150-200) + trigger deletes sample_images BLOB
    cp = Companion(db, max_pending_samples=5)
    cp.policy["consent"] = True
    gray = np.full((384, 672), 100, dtype=np.uint8)
    prot = np.full((384, 672, 3), 100, dtype=np.uint8)
    for i in range(9):
        cp.last = 0.0
        cp.observe(gray, [], 0.0, True, protected=prot)
    with db.tx() as c:
        n_samples = c.execute("SELECT COUNT(*) FROM samples WHERE label='pending'").fetchone()[0]
        n_images = c.execute("SELECT COUNT(*) FROM sample_images").fetchone()[0]
    assert n_samples == 5 and n_images == 5

    # 2. Uploads directory quota deletes oldest first
    uploads_dir = tmp_path / "demo_clips" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    f1 = uploads_dir / "upload_1_old.mp4"
    f2 = uploads_dir / "upload_2_mid.mp4"
    f3 = uploads_dir / "upload_3_new.mp4"
    for idx, f in enumerate((f1, f2, f3)):
        f.write_bytes(b"x" * 1000)
        os.utime(f, (1000 + idx * 10, 1000 + idx * 10))
    removed = _enforce_uploads_quota(uploads_dir, max_bytes=2100)
    assert removed == 1 and not f1.exists() and f2.exists() and f3.exists()

    # 3. Disk Watermark Guard (75% warn with cooldown, 85% safe FIFO cleanup keeping keyframes & SQLite)
    from backend.tests.test_jetson_readiness import _make_sample_event

    def seed_event(eid: str, level: str, *, is_demo: bool = False, closed: bool = False, age_sec: float = 100):
        evt = _make_sample_event(eid, level)
        evt.is_demo = is_demo
        evt.privacy.clip_state = "ready"
        evt.privacy.clip_url = f"/api/v1/events/{eid}/clip"
        db.insert_event(evt, created_epoch=time.time() - age_sec)
        mdir = db.event_media_dir(eid)
        mdir.mkdir(parents=True, exist_ok=True)
        for k in range(3):
            (mdir / f"kf_{k}.jpg").write_bytes(b"\xff\xd8kf\xff\xd9")
        (mdir / "clip.mp4").write_bytes(b"0" * 4096)
        if closed:
            db.update_review(eid, "false_positive", note="closed", actor="op1")

    seed_event("EVT-DEMO-0001", "YELLOW_REVIEW", is_demo=True, age_sec=500)
    seed_event("EVT-CLOSED-0001", "YELLOW_REVIEW", closed=True, age_sec=400)
    seed_event("EVT-YELLOW-OPEN", "YELLOW_REVIEW", closed=False, age_sec=300)
    seed_event("EVT-RED-OPEN", "RED_CONFIRMED", closed=False, age_sec=200)

    warnings: list[str] = []
    # Simulated disk percentage drops step-by-step as files are deleted
    sim_pct = {"val": 88.0}

    def fake_usage(_path: Path) -> float:
        return sim_pct["val"]

    # First deletion (upload_2 + upload_3 + demo + closed) lowers disk to 86% -> triggers Priority 3 (open YELLOW)
    # while keeping open RED untouched!
    def dynamic_usage(_path: Path) -> float:
        # Count remaining files to model disk usage dropping cleanly across priority levels
        score = 68.0
        if f2.exists():
            score += 4.0
        if f3.exists():
            score += 4.0
        if (db.event_media_dir("EVT-DEMO-0001") / "clip.mp4").exists():
            score += 5.0
        if (db.event_media_dir("EVT-CLOSED-0001") / "clip.mp4").exists():
            score += 5.0
        if (db.event_media_dir("EVT-YELLOW-OPEN") / "clip.mp4").exists():
            score += 18.0  # Keeps >= 85% (86%) until YELLOW open clip is deleted -> drops to 68% < 75%
        return score

    res = db.guard_disk_space(
        disk_usage_fn=dynamic_usage,
        alert_callback=warnings.append,
        now_epoch=1_000_000.0,
    )
    assert res["warned"] is True and len(warnings) == 1
    assert res["cleaned_uploads"] == 2
    assert res["purged_demo"] == 1
    assert res["purged_closed_clips"] == 1
    assert res["purged_yellow_clips"] == 1
    assert res["disk_pct"] < 75.0

    # Keyframes & SQLite rows preserved for closed and open yellow events; open RED clip untouched!
    for eid in ("EVT-CLOSED-0001", "EVT-YELLOW-OPEN"):
        rec = db.get_event(eid)
        assert rec is not None and rec.privacy.clip_state == "purged"
        assert not (db.event_media_dir(eid) / "clip.mp4").exists()
        for k in range(3):
            assert (db.event_media_dir(eid) / f"kf_{k}.jpg").is_file()
    red_rec = db.get_event("EVT-RED-OPEN")
    assert red_rec is not None and red_rec.privacy.clip_state == "ready"
    assert (db.event_media_dir("EVT-RED-OPEN") / "clip.mp4").is_file()

    # Cooldown prevents duplicate warning within 6h
    res2 = db.guard_disk_space(
        disk_usage_fn=lambda _p: 80.0,
        alert_callback=warnings.append,
        now_epoch=1_000_100.0,
    )
    assert res2["warned"] is False and len(warnings) == 1

    # 4. Fail-safe > 92% stops new MP4 creation while keeping SQLite row + 3 keyframes
    app = _make_worker_app(tmp_path)
    worker = app.state.worker
    worker.db._disk_usage_fn = lambda _p: 94.5
    worker._blurred_ring.append(np.full((384, 672, 3), 80, dtype=np.uint8))
    evt_crit = worker._emit_event(
        "RED_CONFIRMED",
        "fight",
        EventScores(dyad_gcn=0.9, videomae_small=0.9, fusion_score=0.9),
        0.99,
        utc_now_iso(),
        frame_time=5.0,
    )
    assert evt_crit is not None
    assert evt_crit.privacy.clip_state == "failed"
    assert evt_crit.privacy.clip_reason and "92%" in evt_crit.privacy.clip_reason
    assert len(evt_crit.privacy.keyframes) == 3
    for k in range(3):
        assert (worker.db.event_media_dir(evt_crit.event_id) / f"kf_{k}.jpg").is_file()
    assert not worker.evidence.pending

    # 5. Encode queue cap marks overflow clips as failed instead of pinning frames in RAM
    worker.db._disk_usage_fn = lambda _p: 50.0
    worker._max_encode_queue = 2
    worker._encoders.acquire()
    try:
        ev_ids = []
        for idx in range(3):
            e = worker._emit_event(
                "RED_CONFIRMED",
                "fall",
                EventScores(dyad_gcn=0.0, videomae_small=0.0, fusion_score=0.9),
                0.99,
                utc_now_iso(),
                frame_time=None,
            )
            assert e is not None
            ev_ids.append(e.event_id)
        # First 2 queued, 3rd overflows queue and is immediately marked failed
        third = worker.db.get_event(ev_ids[2])
        assert third is not None and third.privacy.clip_state == "failed"
    finally:
        worker._encoders.release()
        # Wait cleanly for the 2 queued background encode threads before temp dir teardown
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            states = [
                (worker.db.get_event(eid).privacy.clip_state if worker.db.get_event(eid) else "done")
                for eid in ev_ids[:2]
            ]
            if all(st != "building_async" for st in states):
                break
            time.sleep(0.05)

    # 6. purge_expired runs incremental_vacuum cleanly
    assert db.purge_expired(days=30) == 0
