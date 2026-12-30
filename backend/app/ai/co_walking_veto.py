"""Tier 3 Co-Walking Veto module for ChildWatch (Full Config A).

Reduces false positives from playful pushing, hugging, or walking together by
observing post-incident kinematics for `post_observe_sec` (default 1.5s) and
checking velocity cosine similarity (`>= 0.70`) along with speed alignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

AlertLevelLiteral = Literal[
    "NORMAL",
    "YELLOW_WATCH",
    "YELLOW_REVIEW",
    "RED_CONFIRMED",
    "PLAY_VETOED",
]


@dataclass(frozen=True, slots=True)
class VetoDecision:
    """Output of Tier 3 Co-Walking Veto for a tracked dyad pair."""

    pair_id: tuple[int, int]
    alert_level: AlertLevelLiteral
    co_walking_veto: bool
    mean_cosine_similarity: float
    observed_sec: float
    reason: str


@dataclass(slots=True)
class _ObservationWindow:
    pair_id: tuple[int, int]
    onset_sec: float
    last_update_sec: float
    peak_fusion_score: float
    cosine_samples: list[float] = field(default_factory=list)
    speed_ratio_samples: list[float] = field(default_factory=list)
    distance_samples: list[float] = field(default_factory=list)
    severe_impact_seen: bool = False


def compute_velocity_cosine(
    vel_a: tuple[float, float],
    vel_b: tuple[float, float],
    min_speed: float = 4.0,
) -> tuple[float | None, float]:
    """Return (cosine_similarity, speed_ratio) or (None, 0.0) if nearly stationary."""
    va = np.array([vel_a[0], vel_a[1]], dtype=np.float64)
    vb = np.array([vel_b[0], vel_b[1]], dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < min_speed or nb < min_speed:
        return None, 0.0
    cos_sim = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    speed_ratio = min(na, nb) / max(na, nb)
    return cos_sim, speed_ratio


class CoWalkingVeto:
    """Stateful 1.5s post-incident veto filter for Tier 3 alert confirmation."""

    def __init__(
        self,
        enabled: bool = True,
        post_observe_sec: float = 1.5,
        cosine_similarity_min: float = 0.70,
        min_speed_px_per_sec: float = 4.0,
        min_speed_ratio: float = 0.45,
        yellow_threshold: float = 0.52,
        red_threshold: float = 0.86,
        stale_sec: float = 4.0,
        severe_impact_threshold: float = 0.92,
        min_motion_samples: int = 3,
    ) -> None:
        self.enabled = bool(enabled)
        self.post_observe_sec = float(post_observe_sec)
        self.cosine_similarity_min = float(cosine_similarity_min)
        self.min_speed_px_per_sec = float(min_speed_px_per_sec)
        self.min_speed_ratio = float(min_speed_ratio)
        self.yellow_threshold = float(yellow_threshold)
        self.red_threshold = float(red_threshold)
        self.stale_sec = float(stale_sec)
        self.severe_impact_threshold = float(severe_impact_threshold)
        self.min_motion_samples = max(1, int(min_motion_samples))
        self._windows: dict[tuple[int, int], _ObservationWindow] = {}

    def evaluate(
        self,
        pair_id: tuple[int, int],
        fusion_score: float,
        timestamp_sec: float,
        vel_a: tuple[float, float],
        vel_b: tuple[float, float],
        normalized_distance: float,
        fall_detected: bool = False,
    ) -> VetoDecision:
        """Evaluate a dyad's fusion score and apply 1.5s Co-Walking Veto logic."""
        self._prune_stale(timestamp_sec)
        raw_score = float(fusion_score)
        score = float(np.clip(raw_score, 0.0, 1.0)) if np.isfinite(raw_score) else 0.0

        # Immediate fall channel safety override: never veto a confirmed fall.
        if fall_detected:
            self._windows.pop(pair_id, None)
            return VetoDecision(
                pair_id=pair_id,
                alert_level="RED_CONFIRMED",
                co_walking_veto=False,
                mean_cosine_similarity=0.0,
                observed_sec=0.0,
                reason="fall_channel_override",
            )

        if score < self.yellow_threshold and pair_id not in self._windows:
            return VetoDecision(
                pair_id=pair_id,
                alert_level="NORMAL",
                co_walking_veto=False,
                mean_cosine_similarity=0.0,
                observed_sec=0.0,
                reason="below_threshold",
            )

        if not self.enabled:
            self._windows.pop(pair_id, None)
            level: AlertLevelLiteral = (
                "RED_CONFIRMED"
                if (score >= self.red_threshold or score >= self.severe_impact_threshold)
                else "YELLOW_REVIEW"
            )
            return VetoDecision(
                pair_id=pair_id,
                alert_level=level,
                co_walking_veto=False,
                mean_cosine_similarity=0.0,
                observed_sec=0.0,
                reason="veto_disabled",
            )

        win = self._windows.get(pair_id)
        if win is None:
            win = _ObservationWindow(
                pair_id=pair_id,
                onset_sec=timestamp_sec,
                last_update_sec=timestamp_sec,
                peak_fusion_score=score,
            )
            self._windows[pair_id] = win

        win.last_update_sec = timestamp_sec
        win.peak_fusion_score = max(win.peak_fusion_score, score)
        if score >= self.severe_impact_threshold:
            win.severe_impact_seen = True

        cos_sim, speed_ratio = compute_velocity_cosine(
            vel_a, vel_b, min_speed=self.min_speed_px_per_sec
        )
        if cos_sim is not None:
            win.cosine_samples.append(cos_sim)
            win.speed_ratio_samples.append(speed_ratio)
        win.distance_samples.append(float(normalized_distance))

        observed_sec = max(0.0, timestamp_sec - win.onset_sec)
        mean_cos = float(np.mean(win.cosine_samples)) if win.cosine_samples else 0.0
        mean_ratio = float(np.mean(win.speed_ratio_samples)) if win.speed_ratio_samples else 0.0

        # Still inside the 1.5s observation window: hold at YELLOW_WATCH unless already finished.
        if observed_sec < self.post_observe_sec:
            return VetoDecision(
                pair_id=pair_id,
                alert_level="YELLOW_WATCH",
                co_walking_veto=False,
                mean_cosine_similarity=round(mean_cos, 4),
                observed_sec=round(observed_sec, 3),
                reason="observing_post_incident",
            )

        # Observation window completed -> decide veto vs confirmed alert (Safety-First hard lock).
        self._windows.pop(pair_id, None)

        co_walking_detected = (
            len(win.cosine_samples) >= self.min_motion_samples
            and mean_cos >= self.cosine_similarity_min
            and mean_ratio >= self.min_speed_ratio
            and score < self.red_threshold
            and win.peak_fusion_score < self.red_threshold
            and not win.severe_impact_seen
        )

        if co_walking_detected:
            return VetoDecision(
                pair_id=pair_id,
                alert_level="PLAY_VETOED",
                co_walking_veto=True,
                mean_cosine_similarity=round(mean_cos, 4),
                observed_sec=round(observed_sec, 3),
                reason="co_walking_vetoed",
            )

        final_level: AlertLevelLiteral = (
            "RED_CONFIRMED"
            if (win.peak_fusion_score >= self.red_threshold or win.severe_impact_seen)
            else "YELLOW_REVIEW"
        )
        return VetoDecision(
            pair_id=pair_id,
            alert_level=final_level,
            co_walking_veto=False,
            mean_cosine_similarity=round(mean_cos, 4),
            observed_sec=round(observed_sec, 3),
            reason="confirmed_after_observation",
        )

    def prune(self, now_sec: float) -> set[tuple[int, int]]:
        """Remove observation windows older than `stale_sec` and return removed pair IDs."""
        stale = {
            pid for pid, win in self._windows.items() if now_sec - win.last_update_sec > self.stale_sec
        }
        for pid in stale:
            self._windows.pop(pid, None)
        return stale

    def drop(self, pair_id: tuple[int, int]) -> bool:
        """Explicitly remove an observation window for `pair_id`."""
        return self._windows.pop(pair_id, None) is not None

    def active_pair_ids(self) -> set[tuple[int, int]]:
        """Return a snapshot of pair IDs currently holding open observation windows."""
        return set(self._windows.keys())

    def has_active_windows(self) -> bool:
        """Return True if any pair currently has an open 1.5s observation window."""
        return bool(self._windows)

    def get_window_state(self, pair_id: tuple[int, int]) -> tuple[float, float, float] | None:
        """Return (onset_sec, last_update_sec, peak_fusion_score) for an open window, or None."""
        win = self._windows.get(pair_id)
        if win is None:
            return None
        return win.onset_sec, win.last_update_sec, win.peak_fusion_score

    def _prune_stale(self, now_sec: float) -> None:
        self.prune(now_sec)

    def reset(self) -> None:
        self._windows.clear()
