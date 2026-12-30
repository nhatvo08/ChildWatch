"""Tier 2 Dual-Stream scheduling, two-tier event cooldown, and Tier 3 Veto evaluation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.app.ai.co_walking_veto import CoWalkingVeto
from backend.app.ai.dyad_tracker import DyadTracker, PersonPose
from backend.app.ai.model_backend import _ModelBackend
from backend.app.ai.temporal import Observations
from backend.app.core.models import AlertLevel, EventKind, EventScores

ALERT_RANK: dict[AlertLevel, int] = {
    "NORMAL": 0,
    "PLAY_VETOED": 1,
    "YELLOW_WATCH": 2,
    "YELLOW_REVIEW": 3,
    "RED_CONFIRMED": 4,
}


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


def _build_scores(s2a: float, s2b: float, fused: float, veto_flag: bool) -> EventScores:
    return EventScores(
        dyad_gcn=round(float(np.clip(s2a, 0.0, 1.0)), 4),
        videomae_small=round(float(np.clip(s2b, 0.0, 1.0)), 4),
        fusion_score=round(float(np.clip(fused, 0.0, 1.0)), 4),
        co_walking_veto=veto_flag,
    )


def _resolve_confirmed_kind(has_corner: bool, bullying_enabled: bool) -> EventKind:
    return "bullying_corner" if (has_corner and bullying_enabled) else "fight"


def _is_mature_veto_window(
    win_state: tuple[float, float, float] | None,
    pose_time: float,
    veto: CoWalkingVeto,
) -> bool:
    return (
        win_state is not None
        and (pose_time - win_state[1]) <= veto.stale_sec
        and (pose_time - win_state[0]) >= veto.post_observe_sec
    )


class _Tier3Accumulator:
    """Single source of truth for ranking Tier 3 outcomes across missing and active dyads."""

    def __init__(self, initial_trigger_time: float) -> None:
        self.alert_level: AlertLevel = "NORMAL"
        self.triggered_kind: EventKind | None = None
        self.triggered_pair_id: tuple[int, int] | None = None
        self.trigger_time: float = initial_trigger_time
        self.top_scores: EventScores = EventScores(
            dyad_gcn=0.0,
            videomae_small=0.0,
            fusion_score=0.0,
            co_walking_veto=False,
        )
        self.top_rank_score: float = 0.0
        self.top_mean_cos: float = 0.0
        self.best_observed_fusion: float | None = None

    def observe_live(self, score: float) -> float:
        clipped = float(np.clip(score, 0.0, 1.0))
        if self.best_observed_fusion is None or clipped > self.best_observed_fusion:
            self.best_observed_fusion = clipped
        return clipped

    def consider_missing_verdict(
        self,
        *,
        pair_id: tuple[int, int],
        alert_level: AlertLevel,
        veto_flag: bool,
        live_score: float,
        peak_s2a: float,
        peak_s2b: float,
        peak_fused: float,
        onset_time: float,
        has_corner: bool,
        bullying_enabled: bool,
    ) -> None:
        if alert_level == "YELLOW_WATCH":
            live_miss = self.observe_live(live_score)
            if (ALERT_RANK["YELLOW_WATCH"], live_miss) > (
                ALERT_RANK[self.alert_level],
                self.top_rank_score,
            ):
                self.alert_level = "YELLOW_WATCH"
                self.top_rank_score = live_miss
        elif alert_level in ("RED_CONFIRMED", "YELLOW_REVIEW") and (
            (ALERT_RANK[alert_level], peak_fused)
            > (ALERT_RANK[self.alert_level], self.top_rank_score)
        ):
            self.alert_level = alert_level
            self.top_rank_score = peak_fused
            self.triggered_pair_id = pair_id
            self.triggered_kind = _resolve_confirmed_kind(has_corner, bullying_enabled)
            self.top_scores = _build_scores(peak_s2a, peak_s2b, peak_fused, veto_flag)
            self.trigger_time = onset_time

    def consider_active_verdict(
        self,
        *,
        pair_id: tuple[int, int],
        alert_level: AlertLevel,
        veto_flag: bool,
        eval_fused: float,
        latest_s2a: float,
        latest_s2b: float,
        peak_s2a: float,
        peak_s2b: float,
        peak_fused: float,
        trigger_time: float,
        has_corner: bool,
        bullying_enabled: bool,
    ) -> None:
        confirmed = alert_level in ("YELLOW_REVIEW", "RED_CONFIRMED")
        rank_score = peak_fused if confirmed else eval_fused
        if (ALERT_RANK[alert_level], rank_score) <= (
            ALERT_RANK[self.alert_level],
            self.top_rank_score,
        ):
            return

        self.alert_level = alert_level
        self.top_rank_score = rank_score
        self.trigger_time = trigger_time
        if confirmed:
            self.triggered_pair_id = pair_id
            self.triggered_kind = _resolve_confirmed_kind(has_corner, bullying_enabled)
            self.top_scores = _build_scores(peak_s2a, peak_s2b, peak_fused, veto_flag)
        else:
            self.triggered_pair_id = None
            self.triggered_kind = None
            self.top_scores = _build_scores(latest_s2a, latest_s2b, eval_fused, veto_flag)

    def build(self) -> _Tier3StepResult:
        return _Tier3StepResult(
            alert_level=self.alert_level,
            triggered_kind=self.triggered_kind,
            triggered_pair_id=self.triggered_pair_id,
            trigger_time=self.trigger_time,
            top_scores=self.top_scores,
            top_mean_cos=self.top_mean_cos,
            best_observed_fusion=self.best_observed_fusion,
        )


def sync_drop_pairs(
    *,
    dyad_tracker: DyadTracker,
    pair_roi_ring: dict[tuple[int, int], deque[np.ndarray]],
    last_2a_time: dict[tuple[int, int], float],
    last_2a_state: dict[tuple[int, int], tuple[float, float | None]],
    last_2b_launch_time: dict[tuple[int, int], float],
    live_tube_ids: set[tuple[int, int]],
    active_pair_ids: set[tuple[int, int]] | None = None,
) -> None:
    """Synchronously drop ROI buffers and 2A/2B scheduling state for pruned or reset pairs."""
    drop_ids = (
        dyad_tracker.last_pruned_pairs
        | dyad_tracker.last_reset_pairs
        | (set(pair_roi_ring.keys()) - live_tube_ids)
        | (set(last_2a_time.keys()) - live_tube_ids)
        | (set(last_2a_state.keys()) - live_tube_ids)
        | (set(last_2b_launch_time.keys()) - live_tube_ids)
    )
    for pid in drop_ids:
        pair_roi_ring.pop(pid, None)
        last_2a_time.pop(pid, None)
        last_2a_state.pop(pid, None)
        last_2b_launch_time.pop(pid, None)
    # Hard safety cap to guarantee flat RAM even under extreme churn
    if len(pair_roi_ring) > 24:
        keep = active_pair_ids if active_pair_ids is not None else live_tube_ids
        for pid in list(pair_roi_ring.keys()):
            if pid not in keep:
                pair_roi_ring.pop(pid, None)
                last_2b_launch_time.pop(pid, None)
                if len(pair_roi_ring) <= 24:
                    break


def should_crop_pair_roi(
    pair: Any,
    *,
    dyad_tracker: DyadTracker,
    co_walking_veto: CoWalkingVeto,
    pending: dict[tuple[int, int], Any],
    s2a: float,
) -> bool:
    """Selectively crop 224x224 ROI only for close, approaching, or suspicious pairs."""
    pid = pair.pair_id
    return (
        pair.normalized_distance <= dyad_tracker.roi_max_distance
        or pair.bbox_iou > 0.0
        or pair.closing_speed >= 0.8
        or pid in pending
        or co_walking_veto.get_window_state(pid) is not None
        or s2a >= 0.35
    )


def evaluate_pairs_dual_stream(
    *,
    backend: _ModelBackend,
    dyad_tracker: DyadTracker,
    co_walking_veto: CoWalkingVeto,
    pair_roi_ring: dict[tuple[int, int], deque[np.ndarray]],
    last_2a_time: dict[tuple[int, int], float],
    last_2a_state: dict[tuple[int, int], tuple[float, float | None]],
    last_2b_launch_time: dict[tuple[int, int], float],
    base_stride: float,
    min_2a_frames: int,
    max_normal_2a_per_frame: int,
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

    if not backend.has_dyad and not backend.has_vmae:
        for pair in pairs:
            fallback = min(0.85, 0.45 * motion_energy + 0.5 * pair.priority_score)
            base = round(float(np.clip(fallback, 0.0, 0.88)), 4)
            pair_scores[pair.pair_id] = (base, base, base)
        return pair_scores

    fast_stride = min(0.25, float(base_stride))
    active_veto_ids = co_walking_veto.active_pair_ids()

    suspicious_pairs: list[tuple[Any, bool]] = []
    normal_pairs: list[tuple[Any, bool]] = []
    for pair in pairs:
        pid = pair.pair_id
        prev_s2a, _prev_margin = last_2a_state.get(pid, (0.0, None))
        is_susp = pid in pending or pid in active_veto_ids or prev_s2a >= 0.35
        if is_susp:
            suspicious_pairs.append((pair, True))
        else:
            normal_pairs.append((pair, False))

    # Adaptive stride (0.5s normal / 0.25s suspicious), startup >= 4 frames, smooth staggering
    normal_2a_ran = 0
    pair_2a_out: dict[tuple[int, int], tuple[float, float | None]] = {}
    for pair, is_susp in (*suspicious_pairs, *normal_pairs):
        pid = pair.pair_id
        prev_s2a, prev_margin = last_2a_state.get(pid, (0.0, None))
        if pair.window_length < min_2a_frames:
            pair_2a_out[pid] = (0.0, None)
            continue
        stride = fast_stride if is_susp else base_stride
        last_t = last_2a_time.get(pid)
        is_due = (last_t is None) or ((pose_time - last_t) >= (stride - 1e-6))
        if is_due and backend.has_dyad:
            if not is_susp and normal_2a_ran >= max_normal_2a_per_frame:
                pair_2a_out[pid] = (prev_s2a, prev_margin)
                continue
            tensor = dyad_tracker.get_dyad_tensor(pid)
            s2a_val, margin_val = backend.infer_tier2a(tensor)
            cur_s2a = round(float(s2a_val), 4) if s2a_val is not None else 0.0
            last_2a_time[pid] = pose_time
            last_2a_state[pid] = (cur_s2a, margin_val)
            pair_2a_out[pid] = (cur_s2a, margin_val)
            if not is_susp:
                normal_2a_ran += 1
        else:
            pair_2a_out[pid] = (prev_s2a, prev_margin)

    # Selective 224x224 BGR ROI cropping (skip BGR->RGB on main thread; converted via LUT on worker)
    if backend.has_vmae:
        for pair in pairs:
            pid = pair.pair_id
            cur_s2a, _margin = pair_2a_out.get(pid, (0.0, None))
            if not should_crop_pair_roi(
                pair,
                dyad_tracker=dyad_tracker,
                co_walking_veto=co_walking_veto,
                pending=pending,
                s2a=cur_s2a,
            ):
                continue
            roi_box = dyad_tracker.get_pair_roi_bbox(pid, target_w, target_h)
            if roi_box is not None:
                rx1, ry1, rx2, ry2 = roi_box
                crop_224 = cv2.resize(frame[ry1:ry2, rx1:rx2], (224, 224), interpolation=cv2.INTER_LINEAR)
                buf = pair_roi_ring.setdefault(pid, deque(maxlen=16))
                buf.append(crop_224)

        # Priority-ordered Semaphore(1) dispatch with 2-tier pose_time cooldown (0.25s tier1 / 0.50s normal)
        vmae_candidates: list[tuple[tuple[int, int, float, float, float], Any, float, deque[np.ndarray]]] = []
        for pair in pairs:
            pid = pair.pair_id
            cur_s2a, cur_margin = pair_2a_out.get(pid, (0.0, None))
            if cur_margin is None:
                continue
            roi_buf = pair_roi_ring.get(pid)
            if roi_buf is None or len(roi_buf) < 16:
                continue
            is_tier1 = pid in pending or pid in active_veto_ids or cur_s2a >= 0.35
            last_2b = last_2b_launch_time.get(pid)
            wait_sec = (pose_time - last_2b) if last_2b is not None else 1e6
            min_vmae_wait = fast_stride if is_tier1 else base_stride
            if wait_sec < (min_vmae_wait - 1e-6):
                continue
            if is_tier1:
                in_review = 1 if (pid in pending or pid in active_veto_ids) else 0
                sort_key = (1, in_review, round(cur_s2a, 4), min(wait_sec, 10.0), pair.priority_score)
            else:
                eff_prio = pair.priority_score + 0.15 * min(wait_sec, 4.0)
                sort_key = (0, 0, round(eff_prio, 4), min(wait_sec, 10.0), pair.priority_score)
            vmae_candidates.append((sort_key, pair, cur_margin, roi_buf))

        if vmae_candidates:
            vmae_candidates.sort(key=lambda item: item[0], reverse=True)
            _sort_key, top_cand, top_margin, top_roi_buf = vmae_candidates[0]
            if backend.launch_tier2b(
                pair_id=top_cand.pair_id,
                roi_frames=top_roi_buf,
                margin_a=top_margin,
                occlusion_ratio=top_cand.occlusion_ratio,
                source_time=pose_time,
            ):
                last_2b_launch_time[top_cand.pair_id] = pose_time

    for pair in pairs:
        pid = pair.pair_id
        cur_s2a, _ = pair_2a_out.get(pid, (0.0, None))
        if backend.has_vmae:
            pair_scores[pid] = (round(cur_s2a, 4), 0.0, 0.0)
        else:
            pair_scores[pid] = (round(cur_s2a, 4), 0.0, round(cur_s2a, 4))
    return pair_scores


def allow_event_emission(
    *,
    last_kind_time: dict[tuple[EventKind, AlertLevel], float],
    last_pair_event_time: dict[tuple[tuple[int, int], EventKind, AlertLevel], float],
    pair_id: tuple[int, int] | None,
    event_kind: EventKind,
    level: AlertLevel,
    pose_time: float,
    pair_cooldown_sec: float = 6.0,
    camera_floor_sec: float = 2.0,
    prune_after_sec: float = 30.0,
) -> bool:
    """Two-tier cooldown: 6.0s per (pair_id, kind, level) + 2.0s camera-wide floor for distinct pairs."""
    for k in [
        k for k, ts in last_pair_event_time.items() if (pose_time - ts) > prune_after_sec or ts > pose_time + 1.0
    ]:
        del last_pair_event_time[k]
    for k in [
        k for k, ts in last_kind_time.items() if (pose_time - ts) > prune_after_sec or ts > pose_time + 1.0
    ]:
        del last_kind_time[k]

    cam_key = (event_kind, level)
    last_cam = last_kind_time.get(cam_key)
    if pair_id is None:
        if last_cam is not None and (pose_time - last_cam) < pair_cooldown_sec:
            return False
        last_kind_time[cam_key] = pose_time
        return True

    pair_key = (pair_id, event_kind, level)
    last_pair = last_pair_event_time.get(pair_key)
    if last_pair is not None and (pose_time - last_pair) < pair_cooldown_sec:
        return False
    if last_cam is not None and (pose_time - last_cam) < camera_floor_sec:
        return False

    last_pair_event_time[pair_key] = pose_time
    last_kind_time[cam_key] = pose_time
    return True


def step_tier3_dyads(
    *,
    backend: _ModelBackend,
    co_walking_veto: CoWalkingVeto,
    observations: Observations,
    bullying_enabled: bool,
    evaluate_pairs_fn: Any,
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
    acc = _Tier3Accumulator(initial_trigger_time=pose_time)
    yellow_thresh = co_walking_veto.yellow_threshold

    results = backend.completed(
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
    missing_ids = (set(pending.keys()) | co_walking_veto.active_pair_ids()) - current_ids
    for k in sorted(missing_ids):
        st = pending.get(k)
        win_state = co_walking_veto.get_window_state(k)
        if st is not None:
            pending_age = (pose_time - st.first_pose_time) if use_source_clock else (now_sec - st.last_mono)
            expired = pending_age > 8.0
            if st.peak_fused < yellow_thresh and win_state is None:
                pending.pop(k, None)
                co_walking_veto.drop(k)
                corner_seen_pairs.pop(k, None)
                continue
            if expired and not _is_mature_veto_window(win_state, pose_time, co_walking_veto):
                pending.pop(k, None)
                co_walking_veto.drop(k)
                corner_seen_pairs.pop(k, None)
                continue
            score_for_veto = st.latest_fused if win_state is not None else st.peak_fused
            verdict = co_walking_veto.evaluate(k, score_for_veto, pose_time, (0.0, 0.0), (0.0, 0.0), 0.0)
            has_corner = st.corner_seen or (k in corner_seen_pairs)
            if expired or verdict.alert_level != "YELLOW_WATCH":
                pending.pop(k, None)
                co_walking_veto.drop(k)
                corner_seen_pairs.pop(k, None)
            acc.consider_missing_verdict(
                pair_id=k,
                alert_level=verdict.alert_level,
                veto_flag=verdict.co_walking_veto,
                live_score=st.latest_fused,
                peak_s2a=st.peak_s2a,
                peak_s2b=st.peak_s2b,
                peak_fused=st.peak_fused,
                onset_time=st.first_pose_time,
                has_corner=has_corner,
                bullying_enabled=bullying_enabled,
            )
        elif win_state is not None:
            win_onset, _win_last_upd, win_peak = win_state
            verdict = co_walking_veto.evaluate(k, 0.0, pose_time, (0.0, 0.0), (0.0, 0.0), 0.0)
            if verdict.alert_level != "YELLOW_WATCH":
                co_walking_veto.drop(k)
                has_corner = corner_seen_pairs.pop(k, None) is not None
            else:
                has_corner = k in corner_seen_pairs
            acc.consider_missing_verdict(
                pair_id=k,
                alert_level=verdict.alert_level,
                veto_flag=verdict.co_walking_veto,
                live_score=win_peak,
                peak_s2a=win_peak,
                peak_s2b=win_peak,
                peak_fused=win_peak,
                onset_time=win_onset,
                has_corner=has_corner,
                bullying_enabled=bullying_enabled,
            )

    pair_scores = evaluate_pairs_fn(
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
        corner = observations.corner(top_pair, persons, target_w, target_h, pose_time)
        if corner:
            corner_seen_pairs[pid] = pose_time

        st = pending.get(pid)
        win_state = co_walking_veto.get_window_state(pid)
        if st is not None:
            if corner:
                st.corner_seen = True
            pending_age = (pose_time - st.first_pose_time) if use_source_clock else (now_sec - st.last_mono)
            if pending_age > 8.0 and not _is_mature_veto_window(win_state, pose_time, co_walking_veto):
                pending.pop(pid, None)
                co_walking_veto.drop(pid)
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

        acc.observe_live(pair_live_score)

        decision = co_walking_veto.evaluate(
            pair_id=pid,
            fusion_score=eval_fused,
            timestamp_sec=pose_time,
            vel_a=top_pair.velocities[0],
            vel_b=top_pair.velocities[1],
            normalized_distance=top_pair.normalized_distance,
            fall_detected=False,
        )
        if decision.mean_cosine_similarity > acc.top_mean_cos:
            acc.top_mean_cos = decision.mean_cosine_similarity

        has_corner = corner or (pid in corner_seen_pairs) or (st.corner_seen if st is not None else False)
        if decision.alert_level != "YELLOW_WATCH":
            pending.pop(pid, None)
            co_walking_veto.drop(pid)
            if decision.alert_level != "NORMAL":
                corner_seen_pairs.pop(pid, None)

        acc.consider_active_verdict(
            pair_id=pid,
            alert_level=decision.alert_level,
            veto_flag=decision.co_walking_veto,
            eval_fused=eval_fused,
            latest_s2a=st.latest_s2a if st is not None else s2a,
            latest_s2b=st.latest_s2b if st is not None else s2b,
            peak_s2a=peak_s2a,
            peak_s2b=peak_s2b,
            peak_fused=peak_fused,
            trigger_time=first_time if first_time is not None else pose_time - decision.observed_sec,
            has_corner=has_corner,
            bullying_enabled=bullying_enabled,
        )

    # Synchronously prune stale veto windows and expired idle corner flags
    for pid in co_walking_veto.prune(pose_time):
        pending.pop(pid, None)
        corner_seen_pairs.pop(pid, None)
    active_watch = set(pending.keys()) | co_walking_veto.active_pair_ids()
    for pid in [p for p, ts in corner_seen_pairs.items() if p not in active_watch and (pose_time - ts) > 2.0]:
        del corner_seen_pairs[pid]

    return acc.build()
