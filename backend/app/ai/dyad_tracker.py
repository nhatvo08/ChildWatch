"""DyadTube(min_id, max_id) tracker with Torso-Scale / Homography normalization & Top-12 S_prio.

Maintains canonical 2-person interaction tubes over a 3.2-second sliding window
for Tier 2A (DyadGCN-Lite) and union ROI extraction (+25% margin) for Tier 2B
(VideoMAE-v2-Small).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Sequence

import cv2
import numpy as np

from backend.app.ai.zones import foot

# COCO-17 torso reference indices
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12


@dataclass(slots=True)
class PersonPose:
    """Single tracked person pose observation in one video frame."""

    track_id: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    keypoints: np.ndarray  # shape (17, 3) -> [x, y, conf]
    timestamp_sec: float


@dataclass(slots=True)
class DyadPairState:
    """Instantaneous metrics for a canonical (min_id, max_id) interacting pair."""

    pair_id: tuple[int, int]
    priority_score: float
    normalized_distance: float
    closing_speed: float
    relative_speed: float
    bbox_iou: float
    occlusion_ratio: float
    window_length: int
    centroids: tuple[tuple[float, float], tuple[float, float]]
    velocities: tuple[tuple[float, float], tuple[float, float]]
    union_bbox: tuple[float, float, float, float]


@dataclass(slots=True)
class _TrackHistory:
    last_timestamp: float
    last_centroid: tuple[float, float]
    velocity: tuple[float, float] = (0.0, 0.0)
    torso_scale: float = 80.0


@dataclass(slots=True)
class _DyadTubeBuffer:
    pair_id: tuple[int, int]
    max_frames: int
    window_sec: float = 3.2
    gap_reset_sec: float = 0.5
    last_seen_sec: float = 0.0
    timestamps: deque[float] = field(default_factory=deque)
    frames: deque[np.ndarray] = field(default_factory=deque)
    union_bboxes: deque[tuple[float, float, float, float]] = field(default_factory=deque)
    occlusion_ratios: deque[float] = field(default_factory=deque)

    def append(
        self,
        timestamp_sec: float,
        normalized_pair_kpts: np.ndarray,
        union_bbox: tuple[float, float, float, float],
        occlusion_ratio: float,
    ) -> bool:
        was_reset = False
        if self.frames and (
            (timestamp_sec - self.last_seen_sec) > self.gap_reset_sec
            or timestamp_sec < self.last_seen_sec
        ):
            self.timestamps.clear()
            self.frames.clear()
            self.union_bboxes.clear()
            self.occlusion_ratios.clear()
            was_reset = True
        self.last_seen_sec = timestamp_sec
        self.timestamps.append(timestamp_sec)
        self.frames.append(normalized_pair_kpts)
        self.union_bboxes.append(union_bbox)
        self.occlusion_ratios.append(occlusion_ratio)
        cutoff = timestamp_sec - self.window_sec
        while len(self.frames) > 1 and (
            len(self.frames) > self.max_frames or self.timestamps[0] < cutoff - 1e-6
        ):
            self.timestamps.popleft()
            self.frames.popleft()
            self.union_bboxes.popleft()
            self.occlusion_ratios.popleft()
        return was_reset


def canonical_pair_id(id_a: int, id_b: int) -> tuple[int, int]:
    """Canonical ordering (min_id, max_id) so a dyad never duplicates as (b, a)."""
    return (id_a, id_b) if id_a < id_b else (id_b, id_a)


def _bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _compute_torso_scale(pose: PersonPose, min_conf: float = 0.25) -> float:
    """Compute torso length (shoulder midpoint to hip midpoint) in pixels."""
    kpts = pose.keypoints
    if kpts is not None and kpts.shape == (17, 3):
        shoulders = [
            kpts[idx, :2] for idx in (L_SHOULDER, R_SHOULDER) if float(kpts[idx, 2]) >= min_conf
        ]
        hips = [
            kpts[idx, :2] for idx in (L_HIP, R_HIP) if float(kpts[idx, 2]) >= min_conf
        ]
        if shoulders and hips:
            sh_mid = np.mean(shoulders, axis=0)
            hip_mid = np.mean(hips, axis=0)
            torso = float(np.linalg.norm(sh_mid - hip_mid))
            if torso >= 8.0:
                return torso

    bbox_h = max(12.0, pose.bbox[3] - pose.bbox[1])
    return 0.35 * bbox_h


def _compute_centroid(pose: PersonPose, min_conf: float = 0.25) -> tuple[float, float]:
    """Use torso midpoint when visible, otherwise bbox center."""
    kpts = pose.keypoints
    if kpts is not None and kpts.shape == (17, 3):
        pts = [
            kpts[idx, :2]
            for idx in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
            if float(kpts[idx, 2]) >= min_conf
        ]
        if len(pts) >= 2:
            mid = np.mean(pts, axis=0)
            return (float(mid[0]), float(mid[1]))
    return (0.5 * (pose.bbox[0] + pose.bbox[2]), 0.5 * (pose.bbox[1] + pose.bbox[3]))


def _point_in_polygons(
    point: tuple[float, float],
    polygons: Sequence[np.ndarray],
) -> bool:
    for poly in polygons:
        if len(poly) >= 3 and cv2.pointPolygonTest(poly, point, False) >= 0:
            return True
    return False


class DyadTracker:
    """Track interacting 2-person DyadTubes and rank Top-K pairs by `S_prio`."""

    def __init__(
        self,
        fps: int = 12,
        window_sec: float = 3.2,
        top_k_pairs: int = 12,
        stale_sec: float = 2.0,
        exclude_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
        homography_matrix: np.ndarray | None = None,
        max_pair_distance: float = 4.5,
        gap_reset_sec: float = 0.5,
        roi_max_distance: float = 3.0,
    ) -> None:
        self.fps = max(1, int(fps))
        self.window_sec = float(window_sec)
        self.max_frames = max(4, int(round(self.fps * self.window_sec)))
        self.top_k_pairs = max(1, int(top_k_pairs))
        self.stale_sec = float(stale_sec)
        self.max_pair_distance = float(max_pair_distance)
        self.gap_reset_sec = float(gap_reset_sec)
        self.roi_max_distance = float(roi_max_distance)
        self._exclude_polys: list[np.ndarray] = [
            np.asarray(poly, dtype=np.float32).reshape((-1, 1, 2))
            for poly in (exclude_polygons or [])
            if len(poly) >= 3
        ]
        self._homography: np.ndarray | None = (
            np.asarray(homography_matrix, dtype=np.float64)
            if homography_matrix is not None
            else None
        )
        self._tracks: dict[int, _TrackHistory] = {}
        self._tubes: dict[tuple[int, int], _DyadTubeBuffer] = {}
        self.last_pruned_pairs: set[tuple[int, int]] = set()
        self.last_reset_pairs: set[tuple[int, int]] = set()

    def _project_point(self, pt: tuple[float, float]) -> tuple[float, float]:
        if self._homography is None or self._homography.shape != (3, 3):
            return pt
        vec = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
        proj = self._homography @ vec
        denom = proj[2] if abs(proj[2]) > 1e-6 else 1.0
        return (float(proj[0] / denom), float(proj[1] / denom))

    def filter_excluded(self, persons: Sequence[PersonPose]) -> list[PersonPose]:
        """Filter out people whose foot point lies inside any configured exclusion polygon."""
        if not self._exclude_polys:
            return list(persons)
        kept: list[PersonPose] = []
        for person in persons:
            foot_pt = foot(person)
            if not _point_in_polygons(foot_pt, self._exclude_polys):
                kept.append(person)
        return kept

    def _filter_excluded(self, persons: Sequence[PersonPose]) -> list[PersonPose]:
        return self.filter_excluded(persons)

    def _update_track_kinematics(self, persons: Sequence[PersonPose]) -> dict[int, _TrackHistory]:
        for person in persons:
            centroid = _compute_centroid(person)
            torso = _compute_torso_scale(person)
            prev = self._tracks.get(person.track_id)
            if prev is None:
                self._tracks[person.track_id] = _TrackHistory(
                    last_timestamp=person.timestamp_sec,
                    last_centroid=centroid,
                    velocity=(0.0, 0.0),
                    torso_scale=torso,
                )
            else:
                dt = max(1e-3, person.timestamp_sec - prev.last_timestamp)
                vx = (centroid[0] - prev.last_centroid[0]) / dt
                vy = (centroid[1] - prev.last_centroid[1]) / dt
                # Exponential smoothing for velocity stability
                smooth_vx = 0.6 * vx + 0.4 * prev.velocity[0]
                smooth_vy = 0.6 * vy + 0.4 * prev.velocity[1]
                prev.last_timestamp = person.timestamp_sec
                prev.last_centroid = centroid
                prev.velocity = (smooth_vx, smooth_vy)
                prev.torso_scale = 0.5 * torso + 0.5 * prev.torso_scale
        return self._tracks

    def _normalize_pair_keypoints(
        self,
        person_a: PersonPose,
        person_b: PersonPose,
        mid_x: float,
        mid_y: float,
        scale: float,
    ) -> np.ndarray:
        """Normalize (2, 17, 3) keypoints around pair midpoint and torso scale."""
        denom = max(12.0, scale)
        arr = np.zeros((2, 17, 3), dtype=np.float32)
        for slot, person in enumerate((person_a, person_b)):
            kpts = person.keypoints
            if kpts is not None and kpts.shape == (17, 3):
                arr[slot, :, 0] = (kpts[:, 0] - mid_x) / denom
                arr[slot, :, 1] = (kpts[:, 1] - mid_y) / denom
                arr[slot, :, 2] = np.clip(kpts[:, 2], 0.0, 1.0)
        return arr

    def update(
        self,
        persons: Sequence[PersonPose],
        timestamp_sec: float,
        already_filtered: bool = False,
    ) -> list[DyadPairState]:
        """Update active tracks and dyad tubes via 2-pass coarse filter + Top-K tube open."""
        active_persons = list(persons) if already_filtered else self.filter_excluded(persons)
        self._update_track_kinematics(active_persons)

        by_id = {p.track_id: p for p in active_persons}
        sorted_ids = sorted(by_id.keys())
        shortlist: list[
            tuple[
                float,
                tuple[int, int],
                PersonPose,
                PersonPose,
                _TrackHistory,
                _TrackHistory,
                tuple[float, float],
                tuple[float, float],
                float,
                float,
                float,
                float,
                float,
            ]
        ] = []

        # Pass 1: ultra-lightweight coarse filter (skip distant non-approaching pairs before tube/kpt work)
        for i in range(len(sorted_ids)):
            for j in range(i + 1, len(sorted_ids)):
                id_a, id_b = sorted_ids[i], sorted_ids[j]
                pair_id = canonical_pair_id(id_a, id_b)
                p_a, p_b = by_id[pair_id[0]], by_id[pair_id[1]]
                tr_a, tr_b = self._tracks[pair_id[0]], self._tracks[pair_id[1]]

                c_a = tr_a.last_centroid
                c_b = tr_b.last_centroid
                scale = max(12.0, 0.5 * (tr_a.torso_scale + tr_b.torso_scale))

                dx = c_b[0] - c_a[0]
                dy = c_b[1] - c_a[1]
                dist_px = max(1e-3, math.hypot(dx, dy))
                if self._homography is not None:
                    pa = self._project_point(c_a)
                    pb = self._project_point(c_b)
                    dist_norm = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                else:
                    dist_norm = dist_px / scale

                rvx = tr_b.velocity[0] - tr_a.velocity[0]
                rvy = tr_b.velocity[1] - tr_a.velocity[1]
                rel_speed = math.hypot(rvx, rvy) / scale
                # Positive closing speed means the two people are approaching each other.
                closing_speed = max(0.0, -((dx * rvx + dy * rvy) / dist_px) / scale)
                iou = _bbox_iou(p_a.bbox, p_b.bbox)

                if dist_norm > self.max_pair_distance and iou <= 0.0 and closing_speed < 0.8:
                    continue

                # Priority score S_prio favors close, overlapping, fast-closing pairs
                proximity_term = 1.0 / (1.0 + max(0.0, dist_norm))
                closing_term = min(1.0, closing_speed / 3.0)
                energy_term = min(1.0, rel_speed / 4.0)
                s_prio = (
                    0.45 * proximity_term
                    + 0.25 * iou
                    + 0.20 * closing_term
                    + 0.10 * energy_term
                )
                shortlist.append(
                    (
                        s_prio,
                        pair_id,
                        p_a,
                        p_b,
                        tr_a,
                        tr_b,
                        c_a,
                        c_b,
                        scale,
                        dist_norm,
                        closing_speed,
                        rel_speed,
                        iou,
                    )
                )

        # Pass 2: rank by S_prio, take Top-K, THEN normalize 17 keypoints & open/append tube buffers
        shortlist.sort(key=lambda item: (-item[0], item[1]))
        top_shortlist = shortlist[: self.top_k_pairs]
        candidates: list[DyadPairState] = []
        reset_pairs: set[tuple[int, int]] = set()

        for (
            s_prio,
            pair_id,
            p_a,
            p_b,
            tr_a,
            tr_b,
            c_a,
            c_b,
            scale,
            dist_norm,
            closing_speed,
            rel_speed,
            iou,
        ) in top_shortlist:
            union_bbox = (
                min(p_a.bbox[0], p_b.bbox[0]),
                min(p_a.bbox[1], p_b.bbox[1]),
                max(p_a.bbox[2], p_b.bbox[2]),
                max(p_a.bbox[3], p_b.bbox[3]),
            )
            low_conf_a = float(np.mean(p_a.keypoints[:, 2] < 0.25)) if p_a.keypoints.shape == (17, 3) else 1.0
            low_conf_b = float(np.mean(p_b.keypoints[:, 2] < 0.25)) if p_b.keypoints.shape == (17, 3) else 1.0
            occlusion_ratio = round(0.5 * (low_conf_a + low_conf_b), 4)

            mid_x = 0.5 * (c_a[0] + c_b[0])
            mid_y = 0.5 * (c_a[1] + c_b[1])
            norm_kpts = self._normalize_pair_keypoints(p_a, p_b, mid_x, mid_y, scale)

            tube = self._tubes.get(pair_id)
            if tube is None:
                tube = _DyadTubeBuffer(
                    pair_id=pair_id,
                    max_frames=self.max_frames,
                    window_sec=self.window_sec,
                    gap_reset_sec=self.gap_reset_sec,
                )
                self._tubes[pair_id] = tube
            if tube.append(timestamp_sec, norm_kpts, union_bbox, occlusion_ratio):
                reset_pairs.add(pair_id)

            candidates.append(
                DyadPairState(
                    pair_id=pair_id,
                    priority_score=round(float(s_prio), 4),
                    normalized_distance=round(float(dist_norm), 4),
                    closing_speed=round(float(closing_speed), 4),
                    relative_speed=round(float(rel_speed), 4),
                    bbox_iou=round(float(iou), 4),
                    occlusion_ratio=occlusion_ratio,
                    window_length=len(tube.frames),
                    centroids=(c_a, c_b),
                    velocities=(tr_a.velocity, tr_b.velocity),
                    union_bbox=union_bbox,
                )
            )

        pruned_pairs = self._prune_stale(timestamp_sec)
        self.last_reset_pairs = reset_pairs
        self.last_pruned_pairs = pruned_pairs
        return candidates

    def _prune_stale(self, now_sec: float) -> set[tuple[int, int]]:
        stale_tracks = [
            tid for tid, hist in self._tracks.items() if now_sec - hist.last_timestamp > self.stale_sec
        ]
        for tid in stale_tracks:
            del self._tracks[tid]

        stale_tubes = [
            pid for pid, tube in self._tubes.items() if now_sec - tube.last_seen_sec > self.stale_sec
        ]
        for pid in stale_tubes:
            del self._tubes[pid]
        return set(stale_tubes)

    def get_dyad_tensor(self, pair_id: tuple[int, int]) -> np.ndarray | None:
        """Return (3, T, 17, 2) float32 tensor ready for DyadGCN-Lite (pose_time resampled/padded)."""
        tube = self._tubes.get(pair_id)
        if tube is None or not tube.frames:
            return None
        seq = np.stack(list(tube.frames), axis=0)  # (T_cur, 2, 17, 3)
        t_cur = seq.shape[0]
        if t_cur < self.max_frames:
            if t_cur >= 2 and len(tube.timestamps) == t_cur:
                ts = np.asarray(tube.timestamps, dtype=np.float64)
                span = float(ts[-1] - ts[0])
            else:
                ts = None
                span = 0.0
            if ts is not None and span >= 0.5:
                target_ts = np.linspace(ts[0], ts[-1], num=self.max_frames, dtype=np.float64)
                right = np.clip(np.searchsorted(ts, target_ts, side="left"), 0, t_cur - 1)
                left = np.clip(right - 1, 0, t_cur - 1)
                choose_left = np.abs(target_ts - ts[left]) <= np.abs(ts[right] - target_ts)
                sample_idx = np.where(choose_left, left, right)
                seq = seq[sample_idx]
            else:
                pad = np.repeat(seq[:1], self.max_frames - t_cur, axis=0)
                seq = np.concatenate([pad, seq], axis=0)
        elif t_cur > self.max_frames:
            seq = seq[-self.max_frames:]
        # Transpose (T, M=2, V=17, C=3) -> (C=3, T, V=17, M=2)
        return np.transpose(seq, (3, 0, 2, 1)).astype(np.float32)

    def get_pair_roi_bbox(
        self,
        pair_id: tuple[int, int],
        frame_width: int,
        frame_height: int,
        margin_ratio: float = 0.25,
    ) -> tuple[int, int, int, int] | None:
        """Return latest union ROI expanded by +25% margin for Tier 2B VideoMAE-v2-Small."""
        tube = self._tubes.get(pair_id)
        if tube is None or not tube.union_bboxes:
            return None
        x1, y1, x2, y2 = tube.union_bboxes[-1]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        mx = w * margin_ratio
        my = h * margin_ratio
        cx1 = max(0, int(round(x1 - mx)))
        cy1 = max(0, int(round(y1 - my)))
        cx2 = min(frame_width, int(round(x2 + mx)))
        cy2 = min(frame_height, int(round(y2 + my)))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        return (cx1, cy1, cx2, cy2)

    def get_mean_occlusion(self, pair_id: tuple[int, int]) -> float:
        tube = self._tubes.get(pair_id)
        if tube is None or not tube.occlusion_ratios:
            return 1.0
        return float(np.mean(list(tube.occlusion_ratios)))
