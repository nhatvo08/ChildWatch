"""Tier 0 lightweight 168x96 motion gate and 4-state adaptive FPS rate controller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from backend.app.ai.dyad_tracker import PersonPose
from backend.app.ai.zones import ZoneMonitor, foot
from backend.app.core.models import AlertLevel, StreamSourceType

MOTION_GATE_W = 168
MOTION_GATE_H = 96
RateState = Literal["HIBERNATE", "SINGLE_CRUISE", "ACTIVE", "COOLDOWN"]


@dataclass(frozen=True, slots=True)
class MotionGateResult:
    """Lightweight 168x96 motion gate result (zone guard band + full watch mask)."""

    zone_motion_hit: bool
    scene_motion_hit: bool
    zone_ratio: float
    scene_ratio: float
    motion_energy: float


class MotionRateController:
    """Encapsulates illumination-invariant motion gating and 4-state FPS adaptation."""

    def __init__(
        self,
        *,
        input_size: tuple[int, int],
        active_fps: float,
        hibernate_fps: float,
        single_cruise_fps: float = 6.0,
        cooldown_sec: float = 6.0,
        motion_poll_interval_sec: float = 0.20,
    ) -> None:
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.active_fps = float(active_fps)
        self.hibernate_fps = float(hibernate_fps)
        self.single_cruise_fps = float(single_cruise_fps)
        self.cooldown_sec = float(cooldown_sec)
        self.motion_poll_interval_sec = float(motion_poll_interval_sec)

        self.rate_state: RateState = "ACTIVE"
        self.cooldown_until: float = 0.0
        self.motion_wake_until: float = 0.0
        self.motion_prev_gray: np.ndarray | None = None
        self.watch_mask: np.ndarray = np.full((MOTION_GATE_H, MOTION_GATE_W), 255, dtype=np.uint8)
        self.zone_guard_mask: np.ndarray = np.zeros((MOTION_GATE_H, MOTION_GATE_W), dtype=np.uint8)

    def reset(self) -> None:
        self.rate_state = "ACTIVE"
        self.cooldown_until = 0.0
        self.motion_wake_until = 0.0
        self.motion_prev_gray = None

    def rebuild_masks(
        self,
        exclude_polys: Sequence[Any],
        active_zones: dict[Any, Any],
        restricted: Sequence[Any],
    ) -> None:
        """Precompute 168x96 watch_mask (excl. polygons) and dilated zone_guard_mask (15-20%)."""
        tw, th = self.input_size
        sx = float(MOTION_GATE_W) / float(max(1, tw))
        sy = float(MOTION_GATE_H) / float(max(1, th))
        watch = np.full((MOTION_GATE_H, MOTION_GATE_W), 255, dtype=np.uint8)
        for poly in exclude_polys:
            arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if len(arr) >= 3:
                scaled = np.round(arr * np.array([sx, sy], dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(watch, [scaled], 0)

        zone_guard = np.zeros((MOTION_GATE_H, MOTION_GATE_W), dtype=np.uint8)
        zones_map = active_zones
        if not zones_map and restricted:
            zones_map = ZoneMonitor(restricted, self.input_size).zones
        if zones_map:
            for occ in zones_map.values():
                arr = np.asarray(occ.contour, dtype=np.float32).reshape(-1, 2)
                if len(arr) >= 3:
                    scaled = np.round(arr * np.array([sx, sy], dtype=np.float32)).astype(np.int32)
                    cv2.fillPoly(zone_guard, [scaled], 255)
            # Dilate ~10 px radius at 168x96 (~15-20% buffer around restricted polygons)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            zone_guard = cv2.dilate(zone_guard, kernel, iterations=1)
            zone_guard = cv2.bitwise_and(zone_guard, watch)
        self.watch_mask = watch
        self.zone_guard_mask = zone_guard

    def check_motion_gate(self, frame_672x384: np.ndarray) -> MotionGateResult:
        """Ultra-lightweight 168x96 motion gate resistant to uniform lighting shifts."""
        small = cv2.resize(frame_672x384, (MOTION_GATE_W, MOTION_GATE_H), interpolation=cv2.INTER_AREA)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_small, (3, 3), 0)
        prev = self.motion_prev_gray
        self.motion_prev_gray = blurred
        if prev is None or prev.shape != blurred.shape:
            return MotionGateResult(False, False, 0.0, 0.0, 0.0)

        diff_signed = blurred.astype(np.int16) - prev.astype(np.int16)
        watch_bool = self.watch_mask > 0
        if np.any(watch_bool):
            global_shift = int(np.median(diff_signed[watch_bool]))
        else:
            global_shift = int(np.median(diff_signed))
        abs_diff = np.abs(diff_signed - global_shift)
        changed = abs_diff > 18

        zone_bool = self.zone_guard_mask > 0
        if np.any(zone_bool):
            zone_ratio = float(np.mean(changed[zone_bool]))
            zone_motion_hit = zone_ratio >= 0.015
        else:
            zone_ratio = 0.0
            zone_motion_hit = False

        if np.any(watch_bool):
            scene_ratio = float(np.mean(changed[watch_bool]))
            scene_motion_hit = scene_ratio >= 0.012
            motion_energy = float(np.mean(abs_diff[watch_bool])) / 64.0
        else:
            scene_ratio = 0.0
            scene_motion_hit = False
            motion_energy = 0.0

        return MotionGateResult(
            zone_motion_hit=zone_motion_hit,
            scene_motion_hit=scene_motion_hit,
            zone_ratio=zone_ratio,
            scene_ratio=scene_ratio,
            motion_energy=motion_energy,
        )

    @staticmethod
    def person_pre_fall_ratio(person: PersonPose) -> bool:
        x1, y1, x2, y2 = person.bbox
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        return (w / h) >= 1.15

    def person_in_zone_guard(self, person: PersonPose, *, has_active_zones: bool) -> bool:
        if not has_active_zones or not np.any(self.zone_guard_mask):
            return False
        tw, th = self.input_size
        sx = float(MOTION_GATE_W) / float(max(1, tw))
        sy = float(MOTION_GATE_H) / float(max(1, th))
        fx, fy = foot(person)
        x1, y1, x2, y2 = person.bbox
        probe_pts = (
            (fx, fy),
            (x1, y2),
            (x2, y2),
            (0.5 * (x1 + x2), 0.5 * (y1 + y2)),
        )
        for px, py in probe_pts:
            gx = int(np.clip(round(px * sx), 0, MOTION_GATE_W - 1))
            gy = int(np.clip(round(py * sy), 0, MOTION_GATE_H - 1))
            if self.zone_guard_mask[gy, gx] > 0:
                return True
        return False

    def update_rate_state(
        self,
        *,
        now_sec: float,
        source_type: StreamSourceType,
        persons: list[PersonPose],
        current_level: AlertLevel,
        zone_motion_hit: bool,
        scene_motion_hit: bool,
        pending_pairs: bool,
        has_active_zones: bool,
        zones_occupied: bool,
        has_pending_evidence: bool,
        has_pending_tier2b: bool,
        has_active_veto_windows: bool,
    ) -> float:
        """4-state adaptive FPS machine: HIBERNATE (1) <-> SINGLE_CRUISE (6) <-> ACTIVE/COOLDOWN (12)."""
        active_trigger = (
            source_type == "video_file"
            or len(persons) >= 2
            or any(self.person_pre_fall_ratio(p) for p in persons)
            or any(self.person_in_zone_guard(p, has_active_zones=has_active_zones) for p in persons)
            or zone_motion_hit
            or zones_occupied
            or has_pending_evidence
            or pending_pairs
            or has_pending_tier2b
            or has_active_veto_windows
            or current_level != "NORMAL"
        )

        if active_trigger:
            self.rate_state = "ACTIVE"
            self.cooldown_until = 0.0
            return self.active_fps

        if self.rate_state == "ACTIVE":
            self.rate_state = "COOLDOWN"
            self.cooldown_until = now_sec + self.cooldown_sec
            return self.active_fps

        if self.rate_state == "COOLDOWN":
            if now_sec < self.cooldown_until:
                return self.active_fps
            if len(persons) == 1:
                self.rate_state = "SINGLE_CRUISE"
                return self.single_cruise_fps
            if scene_motion_hit:
                self.rate_state = "SINGLE_CRUISE"
                self.motion_wake_until = now_sec + 1.0
                return self.single_cruise_fps
            self.rate_state = "HIBERNATE"
            return self.hibernate_fps

        if self.rate_state == "SINGLE_CRUISE":
            if len(persons) == 1:
                return self.single_cruise_fps
            if scene_motion_hit:
                self.motion_wake_until = now_sec + 1.0
                return self.single_cruise_fps
            if now_sec < self.motion_wake_until:
                return self.single_cruise_fps
            self.rate_state = "HIBERNATE"
            return self.hibernate_fps

        # HIBERNATE
        if len(persons) == 1:
            self.rate_state = "SINGLE_CRUISE"
            return self.single_cruise_fps
        if scene_motion_hit:
            self.rate_state = "SINGLE_CRUISE"
            self.motion_wake_until = now_sec + 1.0
            return self.single_cruise_fps
        return self.hibernate_fps
