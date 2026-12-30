"""Tier 1 YOLO-pose ONNX decoder and global-optimal 2-pass person tracker.

Zero external dependencies beyond NumPy and OpenCV (pure-NumPy Hungarian solver).
"""

from __future__ import annotations

import math

import cv2
import numpy as np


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
    same_size = frame_w == input_w and frame_h == input_h
    if same_size:
        cx = kept[:, 0]
        cy = kept[:, 1]
        bw = kept[:, 2]
        bh = kept[:, 3]
    else:
        scale_x = float(frame_w) / float(max(1, input_w))
        scale_y = float(frame_h) / float(max(1, input_h))
        cx = kept[:, 0] * scale_x
        cy = kept[:, 1] * scale_y
        bw = kept[:, 2] * scale_x
        bh = kept[:, 3] * scale_y

    half_w = 0.5 * bw
    half_h = 0.5 * bh
    x1 = np.clip(cx - half_w, 0.0, float(frame_w))
    y1 = np.clip(cy - half_h, 0.0, float(frame_h))
    x2 = np.clip(cx + half_w, 0.0, float(frame_w))
    y2 = np.clip(cy + half_h, 0.0, float(frame_h))

    boxes_xywh = np.column_stack(
        (x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1))
    ).tolist()
    nms_indices = cv2.dnn.NMSBoxes(
        boxes_xywh,
        kept_scores.tolist(),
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
        if same_size:
            np.clip(kp[:, 0], 0.0, float(frame_w), out=kp[:, 0])
            np.clip(kp[:, 1], 0.0, float(frame_h), out=kp[:, 1])
        else:
            kp[:, 0] = np.clip(kp[:, 0] * scale_x, 0.0, float(frame_w))
            kp[:, 1] = np.clip(kp[:, 1] * scale_y, 0.0, float(frame_h))
        out_kpts.append(kp)
    return out_boxes, out_kpts


def _linear_sum_assignment_min(cost_matrix: np.ndarray) -> tuple[list[int], list[int]]:
    """Exact minimum-cost linear assignment (Hungarian algorithm, zero external dependencies)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] == 0 or cost.shape[1] == 0:
        return [], []
    n_rows, n_cols = cost.shape
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    inf = 1e18

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = inf
            j1 = 0
            cur_row = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(cur_row[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind: list[int] = []
    col_ind: list[int] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r = int(p[j]) - 1
            c = j - 1
            if transposed:
                row_ind.append(c)
                col_ind.append(r)
            else:
                row_ind.append(r)
                col_ind.append(c)
    return row_ind, col_ind


class _IoUPersonTracker:
    """Zero-dependency global-optimal 2-pass person tracker with age tiers & damped inertia."""

    def __init__(
        self,
        iou_thresh: float = 0.25,
        max_age: int = 12,
        short_lost_age: int = 6,
        dist_thresh: float = 0.75,
        velocity_damping: float = 0.7,
        max_dt_inertia: float = 0.5,
    ) -> None:
        self.iou_thresh = float(iou_thresh)
        self.max_age = int(max_age)
        self.short_lost_age = int(short_lost_age)
        self.dist_thresh = float(dist_thresh)
        self.velocity_damping = float(velocity_damping)
        self.max_dt_inertia = float(max_dt_inertia)
        self._next_id = 1
        self._last_timestamp_sec: float | None = None
        # tid -> (bbox, age, vx, vy, last_seen_ts)
        self._tracks: dict[int, tuple[tuple[float, float, float, float], int, float, float, float]] = {}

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

    def _predict_box(
        self,
        prev_box: tuple[float, float, float, float],
        age: int,
        vx: float,
        vy: float,
        dt: float,
        inertia_allowed: bool,
    ) -> tuple[float, float, float, float]:
        if not inertia_allowed or age < 1 or age > self.short_lost_age or (vx == 0.0 and vy == 0.0):
            return prev_box
        # Geometric damped displacement across missed frames, capped at 0.5 * max(bw, bh)
        steps = sum(self.velocity_damping ** k for k in range(1, age + 1))
        dx = vx * dt * steps
        dy = vy * dt * steps
        pbw = max(1.0, prev_box[2] - prev_box[0])
        pbh = max(1.0, prev_box[3] - prev_box[1])
        max_shift = 0.5 * max(pbw, pbh)
        mag = math.hypot(dx, dy)
        if mag > max_shift and mag > 1e-6:
            scale = max_shift / mag
            dx *= scale
            dy *= scale
        return (prev_box[0] + dx, prev_box[1] + dy, prev_box[2] + dx, prev_box[3] + dy)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_timestamp_sec = None

    def assign(
        self,
        boxes: list[tuple[float, float, float, float]],
        timestamp_sec: float | None = None,
    ) -> list[int]:
        default_dt = 1.0 / 12.0
        if timestamp_sec is None:
            cur_ts = (self._last_timestamp_sec + default_dt) if self._last_timestamp_sec is not None else 0.0
            dt = default_dt
        else:
            cur_ts = float(timestamp_sec)
            dt = (cur_ts - self._last_timestamp_sec) if self._last_timestamp_sec is not None else default_dt
        self._last_timestamp_sec = cur_ts

        # Guard for Block [1] 4-state FPS transitions (e.g. HIBERNATE 1 FPS -> ACTIVE 12 FPS)
        inertia_allowed = 0.0 < dt <= self.max_dt_inertia
        if not inertia_allowed and self._tracks:
            self._tracks = {
                tid: (bbox, age, 0.0, 0.0, last_ts)
                for tid, (bbox, age, _vx, _vy, last_ts) in self._tracks.items()
            }

        n_boxes = len(boxes)
        assigned = [-1] * n_boxes
        used_tids: set[int] = set()
        big_cost = 1e6

        predicted_boxes: dict[int, tuple[float, float, float, float]] = {}
        for tid, (bbox, age, vx, vy, last_ts) in self._tracks.items():
            elapsed = cur_ts - last_ts
            step_dt = min(self.max_dt_inertia, elapsed / float(max(1, age + 1))) if elapsed > 0.0 else dt
            allow_track_inertia = inertia_allowed and (0.0 < elapsed <= 1.0)
            predicted_boxes[tid] = self._predict_box(bbox, age, vx, vy, step_dt, allow_track_inertia)

        def _run_iou_pass(box_indices: list[int], track_ids: list[int], use_predicted: bool) -> None:
            if not box_indices or not track_ids:
                return
            cost = np.full((len(box_indices), len(track_ids)), big_cost, dtype=np.float64)
            iou_vals = np.zeros((len(box_indices), len(track_ids)), dtype=np.float64)
            for ri, b_idx in enumerate(box_indices):
                b = boxes[b_idx]
                for ci, tid in enumerate(track_ids):
                    ref_box = predicted_boxes[tid] if use_predicted else self._tracks[tid][0]
                    score = self._iou(b, ref_box)
                    iou_vals[ri, ci] = score
                    if score > self.iou_thresh:
                        cost[ri, ci] = 1.0 - score
            rows, cols = _linear_sum_assignment_min(cost)
            for ri, ci in zip(rows, cols):
                if iou_vals[ri, ci] > self.iou_thresh:
                    b_idx = box_indices[ri]
                    tid = track_ids[ci]
                    assigned[b_idx] = tid
                    used_tids.add(tid)

        # Pass 1a: Global-optimal IoU matching against active tracks (age <= 1)
        active_tids = [tid for tid, tr in self._tracks.items() if tr[1] <= 1]
        _run_iou_pass(list(range(n_boxes)), active_tids, use_predicted=False)

        # Pass 1b: Global-optimal IoU matching against short-lost tracks (2 <= age <= 6)
        unmatched_boxes = [i for i in range(n_boxes) if assigned[i] == -1]
        short_lost_tids = [
            tid for tid, tr in self._tracks.items() if tid not in used_tids and 2 <= tr[1] <= self.short_lost_age
        ]
        _run_iou_pass(unmatched_boxes, short_lost_tids, use_predicted=True)

        # Pass 2: Global-optimal center-distance fallback against predicted boxes (age <= 6)
        unmatched_boxes = [i for i in range(n_boxes) if assigned[i] == -1]
        fallback_tids = [
            tid for tid, tr in self._tracks.items() if tid not in used_tids and tr[1] <= self.short_lost_age
        ]
        if unmatched_boxes and fallback_tids:
            cost = np.full((len(unmatched_boxes), len(fallback_tids)), big_cost, dtype=np.float64)
            dist_vals = np.full((len(unmatched_boxes), len(fallback_tids)), self.dist_thresh + 1.0, dtype=np.float64)
            for ri, b_idx in enumerate(unmatched_boxes):
                box = boxes[b_idx]
                cx = 0.5 * (box[0] + box[2])
                cy = 0.5 * (box[1] + box[3])
                bw = max(1.0, box[2] - box[0])
                bh = max(1.0, box[3] - box[1])
                for ci, tid in enumerate(fallback_tids):
                    pbox = predicted_boxes[tid]
                    pcx = 0.5 * (pbox[0] + pbox[2])
                    pcy = 0.5 * (pbox[1] + pbox[3])
                    pbw = max(1.0, pbox[2] - pbox[0])
                    pbh = max(1.0, pbox[3] - pbox[1])
                    ref = max(bw, bh, pbw, pbh)
                    norm_dist = math.hypot(cx - pcx, cy - pcy) / ref
                    dist_vals[ri, ci] = norm_dist
                    if norm_dist < self.dist_thresh:
                        cost[ri, ci] = norm_dist
            rows, cols = _linear_sum_assignment_min(cost)
            for ri, ci in zip(rows, cols):
                if dist_vals[ri, ci] < self.dist_thresh:
                    b_idx = unmatched_boxes[ri]
                    tid = fallback_tids[ci]
                    assigned[b_idx] = tid
                    used_tids.add(tid)

        # Assign new IDs to remaining unmatched detections
        for idx in range(n_boxes):
            if assigned[idx] == -1:
                assigned[idx] = self._next_id
                self._next_id += 1

        next_tracks: dict[int, tuple[tuple[float, float, float, float], int, float, float, float]] = {}
        for tid, (prev_box, age, vx, vy, last_ts) in self._tracks.items():
            if tid not in used_tids and age + 1 <= self.max_age:
                next_tracks[tid] = (prev_box, age + 1, vx, vy, last_ts)

        for idx, box in enumerate(boxes):
            tid = assigned[idx]
            prev = self._tracks.get(tid)
            if prev is not None and inertia_allowed:
                prev_box, _prev_age, old_vx, old_vy, last_ts = prev
                track_dt = cur_ts - last_ts
                if 1e-4 < track_dt <= self.max_dt_inertia:
                    cx = 0.5 * (box[0] + box[2])
                    cy = 0.5 * (box[1] + box[3])
                    pcx = 0.5 * (prev_box[0] + prev_box[2])
                    pcy = 0.5 * (prev_box[1] + prev_box[3])
                    vx_new = (cx - pcx) / track_dt
                    vy_new = (cy - pcy) / track_dt
                    vx = 0.6 * vx_new + 0.4 * old_vx
                    vy = 0.6 * vy_new + 0.4 * old_vy
                else:
                    vx, vy = 0.0, 0.0
            else:
                vx, vy = 0.0, 0.0
            next_tracks[tid] = (box, 0, vx, vy, cur_ts)

        self._tracks = next_tracks
        return assigned
