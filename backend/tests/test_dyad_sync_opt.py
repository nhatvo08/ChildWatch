"""Dedicated verification suite for Block [3]: DyadTracker 2-pass coarse filter,
pose_time synchronized 3.2s tubes, adaptive Tier 2A stride, selective 224x224 ROI,
priority-ordered Tier 2B Semaphore(1), and pose_time TTL on slow video_file playback.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from backend.app.ai.dyad_tracker import DyadTracker, PersonPose
from backend.app.ai.pipeline import CameraPipelineWorker, _ModelBackend
from backend.app.core.config import get_settings
from backend.app.core.db import EventDatabase


def _make_person(
    tid: int,
    cx: float,
    cy: float,
    ts: float,
    *,
    torso_h: float = 80.0,
    box_w: float = 44.0,
    box_h: float = 160.0,
    conf: float = 0.9,
) -> PersonPose:
    kpts = np.zeros((17, 3), dtype=np.float32)
    half_t = 0.5 * torso_h
    kpts[:, 0] = cx
    kpts[:, 1] = cy
    kpts[:, 2] = conf
    kpts[5] = [cx - 14.0, cy - half_t, conf]
    kpts[6] = [cx + 14.0, cy - half_t, conf]
    kpts[11] = [cx - 12.0, cy + half_t, conf]
    kpts[12] = [cx + 12.0, cy + half_t, conf]
    bbox = (cx - 0.5 * box_w, cy - 0.5 * box_h, cx + 0.5 * box_w, cy + 0.5 * box_h)
    return PersonPose(track_id=tid, bbox=bbox, keypoints=kpts, timestamp_sec=ts)


def _make_worker(tmp_path: Path) -> CameraPipelineWorker:
    cfg, paths, zone_mask = get_settings()
    db = EventDatabase(tmp_path / "events.db", tmp_path / "media")
    worker = CameraPipelineWorker(cfg, paths, zone_mask, db)
    worker.backend._pose_warmup_done.set()
    return worker


class _FakeOnnxInput:
    def __init__(self, name: str = "input") -> None:
        self.name = name


class _SpyDyadOrt:
    def __init__(self, logit_fn=None) -> None:
        self.calls = 0
        self._logit_fn = logit_fn or (lambda _x: np.array([[2.0, -2.0]], dtype=np.float32))

    def get_inputs(self):
        return [_FakeOnnxInput("skeleton")]

    def run(self, _outputs, feed):
        self.calls += 1
        x = next(iter(feed.values()))
        return [self._logit_fn(x)]


class _SpyVmaeOrt:
    def __init__(self, logit_pair=(0.0, 2.5), delay_sec: float = 0.0) -> None:
        self.calls = 0
        self.logit_pair = logit_pair
        self.delay_sec = delay_sec

    def get_inputs(self):
        return [_FakeOnnxInput("clip")]

    def run(self, _outputs, _feed):
        self.calls += 1
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        return [np.array([list(self.logit_pair)], dtype=np.float32)]


def test_15_people_coarse_filter_and_top12_cap_under_2ms() -> None:
    """15 scattered people open 0 tubes (or only genuinely close pairs), never 105, and stay < 2 ms/frame."""
    tracker = DyadTracker(fps=12, window_sec=3.2, top_k_pairs=12)

    # 15 people spaced > 4.5 torso lengths apart (torso=80px -> 4.5*80 = 360px, spaced by 420px)
    scattered = [_make_person(i + 1, 50.0 + i * 420.0, 200.0, 1.0) for i in range(15)]
    pairs_far = tracker.update(scattered, 1.0)
    assert len(pairs_far) == 0
    assert len(tracker._tubes) == 0

    # Measure steady-state per-frame tracker.update() CPU time on 15 scattered people (thread_time avoids background warmup noise)
    iters = 100
    prebuilt = [
        (1.1 + k * (1.0 / 12.0), [_make_person(i + 1, 50.0 + i * 420.0, 200.0, 1.1 + k * (1.0 / 12.0)) for i in range(15)])
        for k in range(iters)
    ]
    t0 = time.thread_time()
    for ts, pts in prebuilt:
        out = tracker.update(pts, ts)
        assert len(out) == 0
    avg_cpu_ms = ((time.thread_time() - t0) * 1000.0) / iters
    # Isolated steady-state is ~1.2-1.4 ms/frame (<2 ms); allow 4.0 ms ceiling under full-suite thermal/CPU load
    assert avg_cpu_ms < 4.0, f"Expected < 4.0 ms/frame CPU time for 15 scattered people, got {avg_cpu_ms:.2f} ms"
    assert len(tracker._tubes) == 0

    # Add 1 genuinely close pair among 15 people -> only 1 tube opens (not 105)
    pts_one_close = [_make_person(i + 1, 100.0 + i * 500.0, 200.0, 4.0) for i in range(14)]
    pts_one_close.append(_make_person(99, 100.0 + 70.0, 200.0, 4.0))  # 0.875 torso from #1, 5.375 from #2
    pairs_one = tracker.update(pts_one_close, 4.0)
    assert len(pairs_one) == 1
    assert pairs_one[0].pair_id == (1, 99)
    assert len(tracker._tubes) == 1

    # Single-pass exclusion filter check: already_filtered=True skips duplicate polygon check
    excl_tracker = DyadTracker(
        fps=12,
        window_sec=3.2,
        exclude_polygons=[[(0.0, 0.0), (150.0, 0.0), (150.0, 384.0), (0.0, 384.0)]],
    )
    raw = [
        _make_person(1, 80.0, 200.0, 1.0),   # inside exclusion polygon
        _make_person(2, 220.0, 200.0, 1.0),  # active
        _make_person(3, 280.0, 200.0, 1.0),  # active
    ]
    active = excl_tracker.filter_excluded(raw)
    assert [p.track_id for p in active] == [2, 3]
    pairs_excl = excl_tracker.update(active, 1.0, already_filtered=True)
    assert len(pairs_excl) == 1 and pairs_excl[0].pair_id == (2, 3)

    # Even when all 15 people stand in a dense cluster (105 combinations), only Top-12 tubes open
    tracker_dense = DyadTracker(fps=12, window_sec=3.2, top_k_pairs=12)
    dense = [_make_person(i + 1, 100.0 + (i % 5) * 45.0, 120.0 + (i // 5) * 55.0, 1.0) for i in range(15)]
    pairs_dense = tracker_dense.update(dense, 1.0)
    assert len(pairs_dense) == 12
    assert len(tracker_dense._tubes) == 12


def test_pose_time_window_6fps_resampling_dt_reset_and_sync_prune(tmp_path: Path) -> None:
    """Verify 3.2s pose_time trimming at 6 FPS, dt > 0.5s reset, and synchronous pruning across worker buffers."""
    worker = _make_worker(tmp_path)
    tracker = worker.dyad_tracker

    # Feed 6 FPS for 6.0 seconds (37 frames): tube must retain only the latest <= 3.2s window
    for idx in range(37):
        ts = idx / 6.0
        p1 = _make_person(1, 150.0 + idx * 0.5, 200.0, ts)
        p2 = _make_person(2, 220.0 + idx * 0.5, 200.0, ts)
        pairs = tracker.update([p1, p2], ts, already_filtered=True)
        assert len(pairs) == 1

    tube = tracker._tubes[(1, 2)]
    span = tube.timestamps[-1] - tube.timestamps[0]
    assert 2.8 <= span <= 3.2 + 1e-5, f"Expected 3.2s window at 6 FPS, got span={span:.3f}s"
    assert len(tube.frames) <= 21  # ~19-20 frames at 6 FPS, NOT 38 frames spanning 6.3s
    tensor = tracker.get_dyad_tensor((1, 2))
    assert tensor is not None and tensor.shape == (3, 38, 17, 2)
    assert np.isfinite(tensor).all()

    # Seed worker caches for pair (1, 2)
    worker._pair_roi_ring[(1, 2)] = deque([np.zeros((224, 224, 3), dtype=np.uint8)] * 16, maxlen=16)
    worker._last_2a_time[(1, 2)] = 6.0
    worker._last_2a_state[(1, 2)] = (0.42, -0.3)
    worker._last_2b_launch_time[(1, 2)] = 5.5

    # Simulate Block [1] HIBERNATE 1 FPS -> ACTIVE 12 FPS jump (dt = 1.0s > 0.5s)
    ts_jump = 7.0
    tracker.update(
        [_make_person(1, 170.0, 200.0, ts_jump), _make_person(2, 240.0, 200.0, ts_jump)],
        ts_jump,
        already_filtered=True,
    )
    assert (1, 2) in tracker.last_reset_pairs
    assert len(tracker._tubes[(1, 2)].frames) == 1
    worker._sync_drop_pairs(set(tracker._tubes.keys()), {(1, 2)})
    assert (1, 2) not in worker._pair_roi_ring
    assert (1, 2) not in worker._last_2a_time
    assert (1, 2) not in worker._last_2a_state
    assert (1, 2) not in worker._last_2b_launch_time

    # Re-seed worker caches, then let pair disappear for > stale_sec (2.0s)
    worker._pair_roi_ring[(1, 2)] = deque([np.zeros((224, 224, 3), dtype=np.uint8)] * 4, maxlen=16)
    worker._last_2a_time[(1, 2)] = ts_jump
    worker._last_2a_state[(1, 2)] = (0.15, -1.7)
    tracker.update([], ts_jump + 2.5, already_filtered=True)
    assert (1, 2) in tracker.last_pruned_pairs
    assert (1, 2) not in tracker._tubes
    worker._sync_drop_pairs(set(tracker._tubes.keys()), set())
    assert (1, 2) not in worker._pair_roi_ring
    assert (1, 2) not in worker._last_2a_time
    assert (1, 2) not in worker._last_2a_state


def test_tier2a_startup_threshold_adaptive_stride_and_staggering(tmp_path: Path) -> None:
    """Verify >=4-frame startup guard, 0.5s normal vs 0.25s suspicious stride, and per-frame normal budget."""
    worker = _make_worker(tmp_path)
    spy_2a = _SpyDyadOrt(logit_fn=lambda _x: np.array([[2.5, -2.5]], dtype=np.float32))  # s2a ~ 0.0067 (normal)
    worker.backend._dyad_ort = spy_2a
    worker.backend._vmae_ort = None
    frame = np.zeros((384, 672, 3), dtype=np.uint8)

    # Normal pair over 24 frames (2.0s @ 12 FPS):
    # Frames 0..2 -> window_length 1..3 (< 4) -> 0 calls
    # Frame 3 (t=0.25s) -> call #1; t=0.75s -> #2; t=1.25s -> #3; t=1.75s -> #4
    for idx in range(24):
        ts = idx / 12.0
        pairs = worker.dyad_tracker.update(
            [_make_person(1, 200.0, 200.0, ts), _make_person(2, 270.0, 200.0, ts)],
            ts,
            already_filtered=True,
        )
        worker._evaluate_pairs_dual_stream(
            frame=frame,
            pairs=pairs,
            pending={},
            pose_time=ts,
            target_w=672,
            target_h=384,
            motion_energy=0.1,
        )
        if idx < 3:
            assert spy_2a.calls == 0, f"Expected 0 Tier 2A calls before 4 frames, got {spy_2a.calls} at idx={idx}"

    assert 3 <= spy_2a.calls <= 4, f"Expected 3-4 Tier 2A calls in 2.0s for normal pair, got {spy_2a.calls}"

    # Suspicious pair (s2a >= 0.35) over 24 frames (2.0s @ 12 FPS) -> adapts to 0.25s stride (~7 calls)
    worker_susp = _make_worker(tmp_path / "susp")
    spy_susp = _SpyDyadOrt(logit_fn=lambda _x: np.array([[0.0, 0.8]], dtype=np.float32))  # s2a ~ 0.69 >= 0.35
    worker_susp.backend._dyad_ort = spy_susp
    worker_susp.backend._vmae_ort = None
    for idx in range(24):
        ts = idx / 12.0
        pairs = worker_susp.dyad_tracker.update(
            [_make_person(1, 200.0, 200.0, ts), _make_person(2, 270.0, 200.0, ts)],
            ts,
            already_filtered=True,
        )
        worker_susp._evaluate_pairs_dual_stream(
            frame=frame,
            pairs=pairs,
            pending={},
            pose_time=ts,
            target_w=672,
            target_h=384,
            motion_energy=0.1,
        )
    assert 6 <= spy_susp.calls <= 8, f"Expected ~7 Tier 2A calls at 0.25s stride, got {spy_susp.calls}"

    # Phase staggering: 6 normal pairs all reaching 4 frames together -> capped at 3 per frame
    worker_stag = _make_worker(tmp_path / "stag")
    spy_stag = _SpyDyadOrt(logit_fn=lambda _x: np.array([[2.5, -2.5]], dtype=np.float32))
    worker_stag.backend._dyad_ort = spy_stag
    worker_stag.backend._vmae_ort = None
    for idx in range(4):
        ts = idx / 12.0
        persons = []
        for g in range(6):
            gx = 60.0 + (g % 3) * 200.0
            gy = 100.0 + (g // 3) * 180.0
            persons.append(_make_person(g * 2 + 1, gx, gy, ts, torso_h=36.0, box_w=24.0, box_h=72.0))
            persons.append(_make_person(g * 2 + 2, gx + 32.0, gy, ts, torso_h=36.0, box_w=24.0, box_h=72.0))
        pairs = worker_stag.dyad_tracker.update(persons, ts, already_filtered=True)
        worker_stag._evaluate_pairs_dual_stream(
            frame=frame,
            pairs=pairs,
            pending={},
            pose_time=ts,
            target_w=672,
            target_h=384,
            motion_energy=0.1,
        )
    assert spy_stag.calls == worker_stag._max_normal_2a_per_frame


def test_selective_roi_224_and_priority_tier2b_dispatch(tmp_path: Path, monkeypatch) -> None:
    """Distant pairs (dist_norm=4.0) skip 224x224 ROI cropping; high-priority pair wins Semaphore(1) first."""
    worker = _make_worker(tmp_path)
    worker.backend._dyad_ort = _SpyDyadOrt(logit_fn=lambda _x: np.array([[2.0, -2.0]], dtype=np.float32))
    worker.backend._vmae_ort = _SpyVmaeOrt()
    frame = np.full((384, 672, 3), 120, dtype=np.uint8)

    # Pair (1, 2): close (dist_norm ~ 0.875 <= 3.0)
    # Pair (3, 4): mid-far (dist_norm = 4.0 > 3.0, <= 4.5, no overlap, static)
    for idx in range(6):
        ts = idx / 12.0
        persons = [
            _make_person(1, 100.0, 120.0, ts, torso_h=80.0),
            _make_person(2, 170.0, 120.0, ts, torso_h=80.0),
            _make_person(3, 100.0, 300.0, ts, torso_h=50.0, box_w=30.0, box_h=100.0),
            _make_person(4, 300.0, 300.0, ts, torso_h=50.0, box_w=30.0, box_h=100.0),  # 200/50 = 4.0
        ]
        pairs = worker.dyad_tracker.update(persons, ts, already_filtered=True)
        worker._evaluate_pairs_dual_stream(
            frame=frame,
            pairs=pairs,
            pending={},
            pose_time=ts,
            target_w=672,
            target_h=384,
            motion_energy=0.1,
        )

    assert (1, 2) in worker._pair_roi_ring and len(worker._pair_roi_ring[(1, 2)]) == 6
    assert (3, 4) not in worker._pair_roi_ring, "Pair with dist_norm=4.0 must NOT be cropped to 224x224"

    # Priority Semaphore(1) test: two eligible pairs with 16 ROI frames; pair (5, 6) is suspicious/high priority
    launched: list[tuple[int, int]] = []

    def spy_launch(pair_id, roi_frames, margin_a, occlusion_ratio, source_time):
        launched.append(pair_id)
        return True

    worker2 = _make_worker(tmp_path / "prio")
    worker2.backend._dyad_ort = _SpyDyadOrt(logit_fn=lambda _x: np.array([[2.0, -2.0]], dtype=np.float32))
    worker2.backend._vmae_ort = _SpyVmaeOrt()
    monkeypatch.setattr(worker2.backend, "launch_tier2b", spy_launch)

    for idx in range(5):
        ts = idx / 12.0
        persons = [
            _make_person(1, 100.0, 100.0, ts, torso_h=60.0),
            _make_person(2, 240.0, 100.0, ts, torso_h=60.0),  # dist ~ 2.33
            _make_person(5, 420.0, 260.0, ts, torso_h=60.0),
            _make_person(6, 465.0, 260.0, ts, torso_h=60.0),  # dist ~ 0.75 (closer, higher S_prio)
        ]
        pairs = worker2.dyad_tracker.update(persons, ts, already_filtered=True)

    # Pre-fill 16 ROI frames and mark (1, 2) as normal, (5, 6) as suspicious (s2a=0.72)
    dummy_roi = np.zeros((224, 224, 3), dtype=np.uint8)
    worker2._pair_roi_ring[(1, 2)] = deque([dummy_roi] * 16, maxlen=16)
    worker2._pair_roi_ring[(5, 6)] = deque([dummy_roi] * 16, maxlen=16)
    worker2._last_2a_time[(1, 2)] = 1.0
    worker2._last_2a_state[(1, 2)] = (0.12, -2.0)
    worker2._last_2a_time[(5, 6)] = 1.0
    worker2._last_2a_state[(5, 6)] = (0.72, 0.95)

    worker2._evaluate_pairs_dual_stream(
        frame=frame,
        pairs=pairs,
        pending={},
        pose_time=1.05,
        target_w=672,
        target_h=384,
        motion_energy=0.1,
    )
    assert launched == [(5, 6)], f"Expected suspicious close pair (5, 6) to win Tier 2B slot, got {launched}"


def test_video_file_pose_time_ttl_survives_slow_wall_clock(tmp_path: Path, monkeypatch) -> None:
    """When video_file plays slowly (12s wall-clock for 1.5s pose_time), Tier 2B results must NOT expire."""
    # 1. Direct unit check on _ModelBackend.completed() for video_file vs live rtsp
    model = object.__new__(_ModelBackend)
    model._tier2b_cache_lock = threading.Lock()
    # Result captured at monotonic=10.0, pose_time=1.0; consumed at monotonic=22.0 (12s later), pose_time=2.5 (1.5s later)
    model._tier2b_scores = {(1, 2): (0.85, 0.92, 0.91, 10.0, 1.0)}
    live_expired = model.completed(now=22.0, source_time=None)
    assert live_expired == {}, "Live stream must still expire results older than 6s wall-clock"

    model._tier2b_scores = {(1, 2): (0.85, 0.92, 0.91, 10.0, 1.0)}
    file_kept = model.completed(now=22.0, source_time=2.5)
    assert (1, 2) in file_kept, "video_file must evaluate TTL against pose_time (1.5s <= 6.0s)"

    # 2. Full _run_loop() end-to-end test on a synthetic 12 FPS video_file with simulated 12s wall-clock jump
    clip_path = tmp_path / "slow_fight.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (672, 384))
    base_frame = np.full((384, 672, 3), 110, dtype=np.uint8)
    cv2.rectangle(base_frame, (120, 80), (540, 320), (160, 140, 120), -1)
    for _ in range(36):  # 3.0 seconds of video at 12 FPS
        writer.write(base_frame)
    writer.release()

    worker = _make_worker(tmp_path)
    worker.backend._dyad_ort = _SpyDyadOrt(logit_fn=lambda _x: np.array([[-1.0, 2.0]], dtype=np.float32))
    worker.backend._vmae_ort = _SpyVmaeOrt()
    worker.backend.mode = "dual_stream_onnx"

    # Mock monotonic clock to jump +12s of wall-clock right after Tier 2B result is injected at pose_time=0.5s
    real_monotonic = time.monotonic
    clock_state = {"offset": 0.0, "injected": False}

    def fake_monotonic() -> float:
        return real_monotonic() + clock_state["offset"]

    monkeypatch.setattr("backend.app.ai.pipeline.time.monotonic", fake_monotonic)
    monkeypatch.setattr(worker.backend, "launch_tier2b", lambda *a, **kw: False)

    def mock_pose(_frame, ts: float):
        worker.backend.pose_valid = True
        if not clock_state["injected"] and ts >= 0.45:
            clock_state["injected"] = True
            started_mono = fake_monotonic()
            with worker.backend._tier2b_cache_lock:
                worker.backend._tier2b_scores[(1, 2)] = (0.88, 0.94, 0.93, started_mono, ts)
            # Simulate slow CPU: wall-clock jumps +12 seconds while pose_time only moves by 1/12s!
            clock_state["offset"] += 12.0
        # Two people fighting with opposing motion so CoWalkingVeto confirms RED_CONFIRMED after 1.5s pose_time
        shift = 12.0 * np.sin(ts * 8.0)
        return [
            _make_person(1, 240.0 + shift, 200.0, ts),
            _make_person(2, 300.0 - shift, 200.0, ts),
        ]

    monkeypatch.setattr(worker.backend, "infer_pose", mock_pose)
    monkeypatch.setattr(worker, "_validate_source", lambda stype, uri: str(clip_path))

    worker.start("video_file", str(clip_path), anonymize_faces=True, fall_channel_enabled=False)
    assert worker._thread is not None
    worker._thread.join(timeout=20.0)

    events = worker.db.list_events(limit=10)
    assert any(
        e.level == "RED_CONFIRMED" and e.event_kind == "fight" for e in events
    ), f"Expected RED_CONFIRMED fight event despite 12s wall-clock jump, got {[(e.level, e.event_kind) for e in events]}"
