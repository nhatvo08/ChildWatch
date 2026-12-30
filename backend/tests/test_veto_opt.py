"""Dedicated verification suite for Block [5] — Tier 3 Co-Walking Veto (Safety-First).

Covers:
  - Safety-First hard lock: peak >= 0.86 and severe impact >= 0.92 NEVER vetoed
  - Yellow band (0.52 <= peak < 0.86) strict 5-condition Veto vs. stationary / separating / missing tracks
  - Anti-hang _windows lifecycle (pending 8.0s expiration, pose_fallback missing tracks) & FPS drop to HIBERNATE
  - Preserving `bullying_corner` label when track disappears at end of 1.5s window
  - Two-tier cooldown by `pair_id` (6.0s per pair + 2.0s camera floor + instant YELLOW->RED escalation + 30s pruning)
  - Separation of `latest` (live telemetry) vs. `peak` (EventScores + first_pose_time) & `activate_model()` sync.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.app.ai.co_walking_veto import CoWalkingVeto
from backend.app.ai.dyad_tracker import DyadPairState, PersonPose
from backend.app.ai.pipeline import (
    CameraPipelineWorker,
    _ModelBackend,
    _PendingPairState,
)
from backend.app.core.config import get_settings
from backend.app.core.db import EventDatabase


def _make_worker(tmp_path: Path, name: str = "veto") -> CameraPipelineWorker:
    cfg, paths, zm = get_settings()
    worker = CameraPipelineWorker(
        cfg,
        paths,
        zm,
        EventDatabase(tmp_path / f"{name}.db", tmp_path / f"{name}_media"),
    )
    worker.backend._pose_warmup_done.set()
    return worker


def _make_person(
    tid: int,
    bbox: tuple[float, float, float, float],
    ts: float,
) -> PersonPose:
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 0] = cx
    kpts[:, 1] = cy
    kpts[:, 2] = 0.9
    kpts[5] = [cx - 12.0, cy - 30.0, 0.9]
    kpts[6] = [cx + 12.0, cy - 30.0, 0.9]
    kpts[11] = [cx - 10.0, cy + 25.0, 0.9]
    kpts[12] = [cx + 10.0, cy + 25.0, 0.9]
    return PersonPose(track_id=tid, bbox=bbox, keypoints=kpts, timestamp_sec=ts)


def _make_pair(
    pair_id: tuple[int, int],
    *,
    vel_a: tuple[float, float] = (20.0, 0.0),
    vel_b: tuple[float, float] = (20.0, 0.0),
    norm_dist: float = 0.8,
    priority: float = 0.8,
    window_length: int = 16,
) -> DyadPairState:
    return DyadPairState(
        pair_id=pair_id,
        priority_score=priority,
        normalized_distance=norm_dist,
        closing_speed=0.5,
        relative_speed=float(np.hypot(vel_a[0] - vel_b[0], vel_a[1] - vel_b[1])),
        bbox_iou=0.1,
        occlusion_ratio=0.1,
        window_length=window_length,
        centroids=((200.0, 200.0), (260.0, 200.0)),
        velocities=(vel_a, vel_b),
        union_bbox=(150.0, 100.0, 310.0, 300.0),
    )


def test_safety_first_hard_lock_peak_red_and_severe_impact() -> None:
    """Peak >= 0.86 or severe impact >= 0.92 MUST NEVER be vetoed even if score drops and pair co-walks."""
    veto = CoWalkingVeto()
    assert veto.yellow_threshold == 0.52
    assert veto.red_threshold == 0.86
    assert veto.severe_impact_threshold == 0.92
    assert veto.min_motion_samples == 3

    # Case 1: peak = 0.88 at onset, then drops to 0.20 while co-walking with cosine ~ 1.0 for 1.5s -> RED_CONFIRMED
    d0 = veto.evaluate((1, 2), 0.88, 10.0, (25.0, 2.0), (24.0, 2.5), 0.6)
    assert d0.alert_level == "YELLOW_WATCH"
    for dt in (0.3, 0.6, 0.9, 1.2):
        di = veto.evaluate((1, 2), 0.20, 10.0 + dt, (25.0, 2.0), (24.0, 2.5), 0.6)
        assert di.alert_level == "YELLOW_WATCH"
    d_end = veto.evaluate((1, 2), 0.20, 11.55, (25.0, 2.0), (24.0, 2.5), 0.6)
    assert d_end.alert_level == "RED_CONFIRMED"
    assert d_end.co_walking_veto is False
    assert d_end.mean_cosine_similarity >= 0.95
    assert veto.has_active_windows() is False

    # Case 2: severe impact spike = 0.94 mid-window then drops to 0.15 with co-walking -> RED_CONFIRMED
    veto.evaluate((3, 4), 0.60, 20.0, (22.0, 0.0), (22.0, 0.0), 0.7)
    veto.evaluate((3, 4), 0.94, 20.4, (22.0, 0.0), (22.0, 0.0), 0.7)
    veto.evaluate((3, 4), 0.15, 20.8, (22.0, 0.0), (22.0, 0.0), 0.7)
    veto.evaluate((3, 4), 0.15, 21.2, (22.0, 0.0), (22.0, 0.0), 0.7)
    d_sev = veto.evaluate((3, 4), 0.15, 21.6, (22.0, 0.0), (22.0, 0.0), 0.7)
    assert d_sev.alert_level == "RED_CONFIRMED"
    assert d_sev.co_walking_veto is False

    # Case 3: non-finite score handled defensively without crash
    d_nan = veto.evaluate((5, 6), float("nan"), 30.0, (0.0, 0.0), (0.0, 0.0), 1.0)
    assert d_nan.alert_level == "NORMAL"


def test_yellow_band_five_conditions_veto_vs_safety_first_review() -> None:
    """Yellow band [0.52, 0.86): Veto ONLY when all 5 co-walking criteria hold; otherwise YELLOW_REVIEW."""
    veto = CoWalkingVeto()

    # 1. Clear co-walking (>=3 samples, cos >= 0.70, ratio >= 0.45, <0.86, no >=0.92) -> PLAY_VETOED
    for step in range(5):
        dec = veto.evaluate((1, 2), 0.68, 1.0 + step * 0.4, (20.0, 1.0), (18.0, 2.0), 0.9)
    assert dec.alert_level == "PLAY_VETOED"
    assert dec.co_walking_veto is True

    # No suppression cooldown after PLAY_VETOED: immediate real fight right after still confirms!
    for step in range(5):
        dec_after = veto.evaluate((1, 2), 0.90, 2.8 + step * 0.4, (20.0, 0.0), (-18.0, 0.0), 0.5)
    assert dec_after.alert_level == "RED_CONFIRMED"
    assert dec_after.co_walking_veto is False

    # 2. Stationary after contact (|v| < 4.0 px/s -> 0 motion samples) -> YELLOW_REVIEW (never vetoed)
    for step in range(5):
        dec_still = veto.evaluate((3, 4), 0.68, 10.0 + step * 0.4, (1.5, 0.5), (1.0, 0.5), 0.7)
    assert dec_still.alert_level == "YELLOW_REVIEW"
    assert dec_still.co_walking_veto is False

    # 3. Separating in opposite directions (cos < 0) -> YELLOW_REVIEW (never vetoed)
    for step in range(5):
        dec_sep = veto.evaluate((5, 6), 0.68, 20.0 + step * 0.4, (25.0, 0.0), (-25.0, 0.0), 1.4)
    assert dec_sep.alert_level == "YELLOW_REVIEW"
    assert dec_sep.co_walking_veto is False
    assert dec_sep.mean_cosine_similarity < 0.0

    # 4. Missing tracks (zero velocity after onset) -> YELLOW_REVIEW (fail-safe)
    veto.evaluate((7, 8), 0.72, 30.0, (20.0, 0.0), (20.0, 0.0), 0.6)
    for step in range(1, 5):
        dec_miss = veto.evaluate((7, 8), 0.72, 30.0 + step * 0.4, (0.0, 0.0), (0.0, 0.0), 0.0)
    assert dec_miss.alert_level == "YELLOW_REVIEW"
    assert dec_miss.co_walking_veto is False


def test_anti_hang_windows_and_fps_drop_to_hibernate(tmp_path: Path) -> None:
    """Expired pending (8.0s) and pose_fallback missing tracks must clear _windows and allow HIBERNATE 1 FPS."""
    worker = _make_worker(tmp_path, "antihang")
    frame = np.full((384, 672, 3), 90, dtype=np.uint8)
    try:
        worker._cooldown_sec = 2.0
        worker.backend._dyad_ort = None
        worker.backend._vmae_ort = None

        # Part A: pending expires at 8.0s before window matures -> both pending and _windows dropped cleanly
        pending: dict[tuple[int, int], _PendingPairState] = {
            (1, 2): _PendingPairState(
                latest_s2a=0.65,
                latest_s2b=0.70,
                latest_fused=0.68,
                peak_s2a=0.65,
                peak_s2b=0.70,
                peak_fused=0.68,
                last_mono=10.0,
                first_pose_time=10.0,
            )
        }
        corner_seen: dict[tuple[int, int], float] = {(1, 2): 10.0}
        worker.co_walking_veto.evaluate((1, 2), 0.68, 10.0, (0.0, 0.0), (0.0, 0.0), 0.6)
        assert worker.co_walking_veto.has_active_windows() is True

        # At now_sec = 18.5 (pending_age = 8.5s > 8.0s) while pose_time = 10.8 (< 1.5s observed)
        res_exp = worker._step_tier3_dyads(
            frame=frame,
            persons=[],
            pairs=[],
            pending=pending,
            corner_seen_pairs=corner_seen,
            pose_time=10.8,
            now_sec=18.5,
            use_source_clock=False,
            target_w=672,
            target_h=384,
            motion_energy=0.0,
        )
        assert res_exp.alert_level == "NORMAL"
        assert pending == {}
        assert corner_seen == {}
        assert worker.co_walking_veto.has_active_windows() is False

        # Verify 4-state rate machine cleanly drops ACTIVE -> COOLDOWN -> HIBERNATE (1 FPS)
        worker._rate_state = "ACTIVE"
        fps_cd = worker._update_rate_state(
            now_sec=18.5,
            source_type="rtsp",
            persons=[],
            current_level="NORMAL",
            zone_motion_hit=False,
            scene_motion_hit=False,
            pending_pairs=bool(pending),
        )
        assert worker._rate_state == "COOLDOWN" and fps_cd == 12.0
        fps_hib = worker._update_rate_state(
            now_sec=21.0,
            source_type="rtsp",
            persons=[],
            current_level="NORMAL",
            zone_motion_hit=False,
            scene_motion_hit=False,
            pending_pairs=bool(pending),
        )
        assert worker._rate_state == "HIBERNATE" and fps_hib == 1.0

        # Part B: pose_fallback opens window without pending, then person leaves frame -> still finalizes & clears
        worker.co_walking_veto.reset()
        worker.co_walking_veto.evaluate((9, 10), 0.72, 30.0, (10.0, 0.0), (-10.0, 0.0), 0.6)
        assert worker.co_walking_veto.has_active_windows() is True
        pending_empty: dict[tuple[int, int], _PendingPairState] = {}
        # Mid-window missing track holds YELLOW_WATCH
        res_mid = worker._step_tier3_dyads(
            frame=frame,
            persons=[],
            pairs=[],
            pending=pending_empty,
            corner_seen_pairs={},
            pose_time=30.8,
            now_sec=30.8,
            use_source_clock=False,
            target_w=672,
            target_h=384,
            motion_energy=0.0,
        )
        assert res_mid.alert_level == "YELLOW_WATCH"
        assert res_mid.triggered_kind is None
        assert worker.co_walking_veto.has_active_windows() is True
        # End of 1.5s window: finalizes YELLOW_REVIEW and empties _windows so camera can hibernate
        res_done = worker._step_tier3_dyads(
            frame=frame,
            persons=[],
            pairs=[],
            pending=pending_empty,
            corner_seen_pairs={},
            pose_time=31.6,
            now_sec=31.6,
            use_source_clock=False,
            target_w=672,
            target_h=384,
            motion_energy=0.0,
        )
        assert res_done.alert_level == "YELLOW_REVIEW"
        assert res_done.triggered_kind == "fight"
        assert res_done.triggered_pair_id == (9, 10)
        assert res_done.top_scores.fusion_score == 0.72
        assert worker.co_walking_veto.has_active_windows() is False

        worker._rate_state = "ACTIVE"
        worker._update_rate_state(
            now_sec=32.0,
            source_type="rtsp",
            persons=[],
            current_level="NORMAL",
            zone_motion_hit=False,
            scene_motion_hit=False,
            pending_pairs=False,
        )
        fps_hib2 = worker._update_rate_state(
            now_sec=34.5,
            source_type="rtsp",
            persons=[],
            current_level="NORMAL",
            zone_motion_hit=False,
            scene_motion_hit=False,
            pending_pairs=False,
        )
        # Part C: pending expires at 8.0s when window is already mature (>=1.5s, not stale) -> still finalizes event!
        worker.co_walking_veto.reset()
        worker.co_walking_veto.evaluate((11, 12), 0.90, 40.0, (20.0, 0.0), (-20.0, 0.0), 0.5)
        pending_mature: dict[tuple[int, int], _PendingPairState] = {
            (11, 12): _PendingPairState(
                latest_s2a=0.85,
                latest_s2b=0.92,
                latest_fused=0.90,
                peak_s2a=0.85,
                peak_s2b=0.92,
                peak_fused=0.90,
                last_mono=30.0,
                first_pose_time=40.0,
            )
        }
        res_mature = worker._step_tier3_dyads(
            frame=frame,
            persons=[],
            pairs=[],
            pending=pending_mature,
            corner_seen_pairs={},
            pose_time=41.6,
            now_sec=41.6,  # now_sec - last_mono = 11.6s > 8.0s, but window is mature (1.6s) and fresh (1.6s <= 4.0s)
            use_source_clock=False,
            target_w=672,
            target_h=384,
            motion_energy=0.0,
        )
        assert res_mature.alert_level == "RED_CONFIRMED"
        assert res_mature.triggered_pair_id == (11, 12)
        assert res_mature.top_scores.fusion_score == 0.90
        assert pending_mature == {}
        assert worker.co_walking_veto.has_active_windows() is False
    finally:
        worker.backend.close()


def test_bullying_corner_preserved_on_missing_tracks(tmp_path: Path, monkeypatch) -> None:
    """Pair flagged as cornering inside 1.5s window keeps `bullying_corner` even if missing at window end."""
    worker = _make_worker(tmp_path, "corner")
    frame = np.full((384, 672, 3), 90, dtype=np.uint8)
    try:
        monkeypatch.setattr(worker, "_evaluate_pairs_dual_stream", lambda **kw: {(1, 2): (0.7, 0.0, 0.0)})
        monkeypatch.setattr(worker.observations, "corner", lambda *a, **kw: True)

        pending: dict[tuple[int, int], _PendingPairState] = {}
        corner_seen: dict[tuple[int, int], float] = {}
        pair = _make_pair((1, 2), vel_a=(2.0, 0.0), vel_b=(25.0, 0.0), norm_dist=0.9)
        persons = [
            _make_person(1, (10.0, 120.0, 60.0, 300.0), 5.0),
            _make_person(2, (65.0, 120.0, 120.0, 300.0), 5.0),
        ]

        # At t=5.0s: VideoMAE result arrives (0.76) while pair is active and cornering
        with worker.backend._tier2b_cache_lock:
            worker.backend._tier2b_scores[(1, 2)] = (0.72, 0.80, 0.76, 5.0, 5.0)
        r1 = worker._step_tier3_dyads(
            frame=frame,
            persons=persons,
            pairs=[pair],
            pending=pending,
            corner_seen_pairs=corner_seen,
            pose_time=5.0,
            now_sec=5.0,
            use_source_clock=True,
            target_w=672,
            target_h=384,
            motion_energy=0.2,
        )
        assert r1.alert_level == "YELLOW_WATCH"
        assert pending[(1, 2)].corner_seen is True

        # At t=6.6s (after 1.5s): pair disappears from frame (missing tracks!)
        r2 = worker._step_tier3_dyads(
            frame=frame,
            persons=[],
            pairs=[],
            pending=pending,
            corner_seen_pairs=corner_seen,
            pose_time=6.6,
            now_sec=6.6,
            use_source_clock=True,
            target_w=672,
            target_h=384,
            motion_energy=0.0,
        )
        assert r2.alert_level == "YELLOW_REVIEW"
        assert r2.triggered_kind == "bullying_corner"
        assert r2.triggered_pair_id == (1, 2)
        assert r2.trigger_time == 5.0
        assert pending == {}
        assert corner_seen == {}
        assert worker.co_walking_veto.has_active_windows() is False
    finally:
        worker.backend.close()


def test_two_tier_cooldown_by_pair_id_and_escalation(tmp_path: Path) -> None:
    """Two distinct pairs 2.5s apart both emit; same pair blocked for 6s; YELLOW->RED escalates immediately."""
    worker = _make_worker(tmp_path, "cooldown")
    try:
        # Pair (1, 2) RED at t=10.0 -> allowed
        assert worker._allow_event_emission(
            pair_id=(1, 2), event_kind="fight", level="RED_CONFIRMED", pose_time=10.0
        ) is True

        # Distinct pair (3, 4) RED at t=12.5 (+2.5s >= 2.0s camera floor) -> allowed
        assert worker._allow_event_emission(
            pair_id=(3, 4), event_kind="fight", level="RED_CONFIRMED", pose_time=12.5
        ) is True

        # Distinct pair (5, 6) RED at t=13.5 (+1.0s < 2.0s camera floor) -> blocked
        assert worker._allow_event_emission(
            pair_id=(5, 6), event_kind="fight", level="RED_CONFIRMED", pose_time=13.5
        ) is False

        # Same pair (1, 2) RED at t=13.0 (+3.0s < 6.0s per-pair cooldown) -> blocked
        assert worker._allow_event_emission(
            pair_id=(1, 2), event_kind="fight", level="RED_CONFIRMED", pose_time=13.0
        ) is False

        # Same pair (1, 2) RED at t=16.1 (+6.1s >= 6.0s and +3.6s >= 2.0s) -> allowed
        assert worker._allow_event_emission(
            pair_id=(1, 2), event_kind="fight", level="RED_CONFIRMED", pose_time=16.1
        ) is True

        # Same pair (7, 8) YELLOW_REVIEW at t=25.0, then upgrades to RED_CONFIRMED at t=26.0 -> instant!
        assert worker._allow_event_emission(
            pair_id=(7, 8), event_kind="fight", level="YELLOW_REVIEW", pose_time=25.0
        ) is True
        assert worker._allow_event_emission(
            pair_id=(7, 8), event_kind="fight", level="RED_CONFIRMED", pose_time=26.0
        ) is True

        # Non-pair event (fall) keeps 6.0s camera cooldown
        assert worker._allow_event_emission(
            pair_id=None, event_kind="fall", level="RED_CONFIRMED", pose_time=30.0
        ) is True
        assert worker._allow_event_emission(
            pair_id=None, event_kind="fall", level="RED_CONFIRMED", pose_time=33.0
        ) is False

        # Stale entries (> 30s old) are pruned automatically to keep RAM flat 24/7
        assert worker._allow_event_emission(
            pair_id=(9, 10), event_kind="fight", level="RED_CONFIRMED", pose_time=70.0
        ) is True
        assert ((1, 2), "fight", "RED_CONFIRMED") not in worker._last_pair_event_time
        assert ("fall", "RED_CONFIRMED") not in worker._last_kind_time
    finally:
        worker.backend.close()


def test_latest_vs_peak_separation_and_activate_model_threshold_sync(tmp_path: Path, monkeypatch) -> None:
    """Live telemetry drops with `latest`, EventScores preserves `peak` + `first_pose_time`, and `activate_model` syncs thresholds."""
    worker = _make_worker(tmp_path, "latest_peak")
    frame = np.full((384, 672, 3), 90, dtype=np.uint8)
    try:
        # Check unified default fallback thresholds when fusion_config.json is absent
        raw_backend = object.__new__(_ModelBackend)
        raw_backend._fusion_cfg = {
            "yellow_threshold": 0.52,
            "red_threshold": 0.86,
        }
        assert worker.co_walking_veto.yellow_threshold == float(
            worker.backend._fusion_cfg.get("yellow_threshold", 0.52)
        )
        assert worker.co_walking_veto.red_threshold == float(
            worker.backend._fusion_cfg.get("red_threshold", 0.86)
        )

        monkeypatch.setattr(worker, "_evaluate_pairs_dual_stream", lambda **kw: {(1, 2): (0.4, 0.0, 0.0)})
        monkeypatch.setattr(worker.observations, "corner", lambda *a, **kw: False)

        pending: dict[tuple[int, int], _PendingPairState] = {}
        corner_seen: dict[tuple[int, int], float] = {}
        pair = _make_pair((1, 2), vel_a=(22.0, 0.0), vel_b=(22.0, 0.0), norm_dist=0.7)
        persons = [
            _make_person(1, (200.0, 120.0, 250.0, 300.0), 2.0),
            _make_person(2, (260.0, 120.0, 310.0, 300.0), 2.0),
        ]

        # Frame 1 (t=2.0): strong fight score 0.88 arrives -> opens window, latest=0.88, peak=0.88
        with worker.backend._tier2b_cache_lock:
            worker.backend._tier2b_scores[(1, 2)] = (0.82, 0.91, 0.88, 2.0, 2.0)
        r1 = worker._step_tier3_dyads(
            frame=frame,
            persons=persons,
            pairs=[pair],
            pending=pending,
            corner_seen_pairs=corner_seen,
            pose_time=2.0,
            now_sec=2.0,
            use_source_clock=True,
            target_w=672,
            target_h=384,
            motion_energy=0.3,
        )
        assert r1.alert_level == "YELLOW_WATCH"
        assert r1.best_observed_fusion == 0.88
        assert pending[(1, 2)].first_pose_time == 2.0

        # Frame 2 (t=2.6): newer VideoMAE score drops to 0.20 -> live telemetry drops to 0.20, peak stays 0.88
        with worker.backend._tier2b_cache_lock:
            worker.backend._tier2b_scores[(1, 2)] = (0.25, 0.18, 0.20, 2.6, 2.6)
        r2 = worker._step_tier3_dyads(
            frame=frame,
            persons=persons,
            pairs=[pair],
            pending=pending,
            corner_seen_pairs=corner_seen,
            pose_time=2.6,
            now_sec=2.6,
            use_source_clock=True,
            target_w=672,
            target_h=384,
            motion_energy=0.1,
        )
        assert r2.alert_level == "YELLOW_WATCH"
        assert r2.best_observed_fusion == 0.20
        assert pending[(1, 2)].latest_fused == 0.20
        assert pending[(1, 2)].peak_fused == 0.88
        assert pending[(1, 2)].first_pose_time == 2.0

        # Frame 3 (t=3.0) & Frame 4 (t=3.6 >= 1.5s): even with co-walking & low latest=0.20 -> RED_CONFIRMED with peak!
        worker._step_tier3_dyads(
            frame=frame,
            persons=persons,
            pairs=[pair],
            pending=pending,
            corner_seen_pairs=corner_seen,
            pose_time=3.0,
            now_sec=3.0,
            use_source_clock=True,
            target_w=672,
            target_h=384,
            motion_energy=0.1,
        )
        r_final = worker._step_tier3_dyads(
            frame=frame,
            persons=persons,
            pairs=[pair],
            pending=pending,
            corner_seen_pairs=corner_seen,
            pose_time=3.6,
            now_sec=3.6,
            use_source_clock=True,
            target_w=672,
            target_h=384,
            motion_energy=0.1,
        )
        assert r_final.alert_level == "RED_CONFIRMED"
        assert r_final.triggered_kind == "fight"
        assert r_final.triggered_pair_id == (1, 2)
        assert r_final.top_scores.dyad_gcn == 0.82
        assert r_final.top_scores.videomae_small == 0.91
        assert r_final.top_scores.fusion_score == 0.88
        assert r_final.top_scores.co_walking_veto is False
        assert r_final.trigger_time == 2.0
        assert pending == {}
        assert worker.co_walking_veto.has_active_windows() is False

        # Verify activate_model() syncs thresholds from new backend & resets stale windows
        worker.co_walking_veto.yellow_threshold = 0.33
        worker.co_walking_veto.red_threshold = 0.77
        worker.co_walking_veto.evaluate((4, 5), 0.50, 10.0, (0.0, 0.0), (0.0, 0.0), 0.5)
        assert worker.co_walking_veto.has_active_windows() is True

        ok, msg = worker.activate_model("motion_fallback")
        assert ok is True, msg
        assert worker.co_walking_veto.has_active_windows() is False
        assert worker.co_walking_veto.yellow_threshold == float(
            worker.backend._fusion_cfg.get("yellow_threshold", 0.52)
        )
        assert worker.co_walking_veto.red_threshold == float(
            worker.backend._fusion_cfg.get("red_threshold", 0.86)
        )
    finally:
        worker.backend.close()
