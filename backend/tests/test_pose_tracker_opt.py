"""Focused tests for Block [2] YOLO26s-pose & 2-pass Tracker (02_YOLO_POSE_VA_TRACKER_2_VONG.md).

Verifies:
  - Smart FP16 hardware detection (_supports_fast_torch_fp16) & env override
  - Contiguous blobFromImage & decode_pose_onnx numerical parity (< 1e-5)
  - Warmup lock handling (frame 0 never silently dropped to pose_valid=False)
  - Exact Hungarian assignment (_linear_sum_assignment_min)
  - Upgraded _IoUPersonTracker: anti-ID-switch on close/reordered detections,
    damped inertia recovery across 3-5 frame occlusion, 15 scattered people
    stability (< 2 ms/frame), age tiering (> 6 frames never steals new person),
    and Block [1] HIBERNATE->ACTIVE dt > 0.5s inertia reset.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.app.ai.pipeline import (
    _IoUPersonTracker,
    _ModelBackend,
    _linear_sum_assignment_min,
    _supports_fast_torch_fp16,
    decode_pose_onnx,
)


def test_supports_fast_torch_fp16_hardware_and_override(monkeypatch) -> None:
    monkeypatch.delenv("CHILDWATCH_POSE_FP16", raising=False)
    # GTX 16xx (Turing without Tensor Cores) MUST stay FP32 (False)
    assert _supports_fast_torch_fp16("NVIDIA GeForce GTX 1650", (7, 5)) is False
    assert _supports_fast_torch_fp16("NVIDIA GeForce GTX 1660 SUPER", (7, 5)) is False
    assert _supports_fast_torch_fp16("NVIDIA GeForce GTX 1630", (7, 5)) is False
    assert _supports_fast_torch_fp16("NVIDIA GeForce GTX 1060", (6, 1)) is False

    # Tensor Core GPUs (RTX 20/30/40+, Jetson Orin Ampere SM 8.7) return True
    assert _supports_fast_torch_fp16("NVIDIA GeForce RTX 2060", (7, 5)) is True
    assert _supports_fast_torch_fp16("NVIDIA GeForce RTX 3060", (8, 6)) is True
    assert _supports_fast_torch_fp16("Orin", (8, 7)) is True

    # Environment overrides take precedence
    monkeypatch.setenv("CHILDWATCH_POSE_FP16", "1")
    assert _supports_fast_torch_fp16("NVIDIA GeForce GTX 1650", (7, 5)) is True
    monkeypatch.setenv("CHILDWATCH_POSE_FP16", "0")
    assert _supports_fast_torch_fp16("NVIDIA GeForce RTX 3060", (8, 6)) is False


def test_blob_and_decode_pose_onnx_contiguous_and_parity() -> None:
    rng = np.random.default_rng(123)
    frame = rng.integers(0, 256, size=(384, 672, 3), dtype=np.uint8)

    # New C++ blobFromImage vs legacy cvtColor/astype/transpose
    blob = cv2.dnn.blobFromImage(frame, scalefactor=1.0 / 255.0, size=(672, 384), swapRB=True, crop=False)
    legacy = np.transpose(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    assert blob.shape == (1, 3, 384, 672)
    assert blob.dtype == np.float32
    assert blob.flags["C_CONTIGUOUS"] is True
    assert float(np.max(np.abs(blob - legacy))) < 1e-5

    # Synthetic YOLO-pose output [1, 56, 3]
    raw = np.zeros((1, 56, 3), dtype=np.float32)
    # Person 1 (conf 0.90)
    raw[0, 0:5, 0] = [200.0, 180.0, 80.0, 160.0, 0.90]
    raw[0, 5:, 0] = np.tile(np.array([200.0, 150.0, 0.85], dtype=np.float32), 17)
    # Low-conf noise (conf 0.10 -> filtered)
    raw[0, 0:5, 1] = [50.0, 50.0, 20.0, 40.0, 0.10]
    # Person 2 (conf 0.80)
    raw[0, 0:5, 2] = [480.0, 200.0, 90.0, 180.0, 0.80]
    raw[0, 5:, 2] = np.tile(np.array([480.0, 170.0, 0.92], dtype=np.float32), 17)

    # Same-size fast path (672x384)
    boxes_same, kpts_same = decode_pose_onnx(raw, 672, 384, 672, 384, conf_thresh=0.25)
    assert len(boxes_same) == 2 and len(kpts_same) == 2
    assert boxes_same[0] == pytest.approx((160.0, 100.0, 240.0, 260.0), abs=1e-4)
    assert boxes_same[1] == pytest.approx((435.0, 110.0, 525.0, 290.0), abs=1e-4)
    assert float(np.max(np.abs(kpts_same[0][:, 0] - 200.0))) < 1e-4

    # Scaled path (1344x768 -> 2x)
    boxes_2x, kpts_2x = decode_pose_onnx(raw, 1344, 768, 672, 384, conf_thresh=0.25)
    assert len(boxes_2x) == 2
    assert boxes_2x[0] == pytest.approx((320.0, 200.0, 480.0, 520.0), abs=1e-4)
    assert float(np.max(np.abs(kpts_2x[0][:, 0] - 400.0))) < 1e-4


def test_warmup_pose_does_not_drop_first_frame() -> None:
    mb = object.__new__(_ModelBackend)
    mb.config = SimpleNamespace(pipeline=SimpleNamespace(input_size=(672, 384)))
    mb.pose_valid = False
    mb._pose_lock = threading.Lock()
    mb._pose_warmup_done = threading.Event()
    mb._pose_warmup_wait_sec = 2.0
    mb._pose_yolo = None
    mb._pose_torch_net = None
    mb._pose_tracker = _IoUPersonTracker()

    raw_person = np.zeros((1, 56, 1), dtype=np.float32)
    raw_person[0, 0:5, 0] = [300.0, 200.0, 80.0, 180.0, 0.92]

    class _SlowFirstOrt:
        def __init__(self) -> None:
            self.calls = 0

        def get_inputs(self):
            return [SimpleNamespace(name="images")]

        def run(self, _outs, _feed):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.18)  # Simulate slow warmup holding _pose_lock
                return [np.zeros((1, 56, 1), dtype=np.float32)]
            return [raw_person]

    mb._pose_ort = _SlowFirstOrt()
    t_warm = threading.Thread(target=mb._warmup_pose, daemon=True)
    t_warm.start()
    time.sleep(0.03)  # Ensure warmup thread acquired _pose_lock first

    frame = np.zeros((384, 672, 3), dtype=np.uint8)
    persons = mb.infer_pose(frame, 0.0)
    t_warm.join(timeout=2.0)

    assert mb._pose_warmup_done.is_set() is True
    assert mb.pose_valid is True
    assert len(persons) == 1
    assert persons[0].track_id == 1


def test_hungarian_assignment_exact_optimality() -> None:
    # Square matrix where greedy fails:
    # row 0 prefers col 0 (cost 0.1) slightly over col 1 (cost 0.2),
    # row 1 ONLY matches col 0 well (cost 0.15) vs col 1 (cost 0.95).
    # Optimal total = 0.2 + 0.15 = 0.35 (vs greedy 0.1 + 0.95 = 1.05).
    cost = np.array([[0.10, 0.20], [0.15, 0.95]], dtype=np.float64)
    rows, cols = _linear_sum_assignment_min(cost)
    pairs = dict(zip(rows, cols))
    assert pairs == {0: 1, 1: 0}

    # Rectangular n > m and n < m
    rect_wide = np.array([[5.0, 1.0, 4.0], [2.0, 3.0, 9.0]], dtype=np.float64)
    r_w, c_w = _linear_sum_assignment_min(rect_wide)
    assert dict(zip(r_w, c_w)) == {0: 1, 1: 0}

    rect_tall = rect_wide.T
    r_t, c_t = _linear_sum_assignment_min(rect_tall)
    assert dict(zip(r_t, c_t)) == {1: 0, 0: 1}

    assert _linear_sum_assignment_min(np.zeros((0, 3))) == ([], [])


def test_tracker_anti_id_switch_occlusion_15_people_age_tier_and_dt_guard() -> None:
    # 1. Anti-ID-switch when 2 overlapping people swap detection order in input list
    # Box A (left) and Box B (right) are close; at t1 Box B shifts left overlapping both A and B,
    # while Box A shifts slightly left. Greedy order [B_new, A_new] would let B_new steal ID 1 if IoU(B_new, A_old) > IoU(B_new, B_old);
    # Global Hungarian maximizes total IoU and keeps IDs consistent!
    tr = _IoUPersonTracker()
    a0 = (100.0, 100.0, 180.0, 260.0)
    b0 = (150.0, 100.0, 230.0, 260.0)
    ids0 = tr.assign([a0, b0], timestamp_sec=0.0)
    assert ids0 == [1, 2]

    # At t1, detections arrive in swapped order [b1, a1] where b1 slightly favors a0 greedily (overlap 42 vs 40)
    # while a1 ONLY overlaps a0 strongly!
    a1 = (88.0, 100.0, 168.0, 260.0)
    b1 = (128.0, 100.0, 208.0, 260.0)
    ids1 = tr.assign([b1, a1], timestamp_sec=1.0 / 12.0)
    assert ids1 == [2, 1], f"Expected global optimal [2, 1], got {ids1}"

    # 2. Short occlusion recovery (4 missed frames) while moving rapidly (360 px/s = 30 px/frame)
    tr_occ = _IoUPersonTracker()
    dt = 1.0 / 12.0
    # Build smooth velocity over 5 visible frames (person 60x160 moving +30 px/frame)
    for k in range(5):
        x = 50.0 + k * 30.0
        ids = tr_occ.assign([(x, 100.0, x + 60.0, 260.0)], timestamp_sec=k * dt)
        assert ids == [1]
    # Occluded for 4 frames (k = 5, 6, 7, 8)
    for k in range(5, 9):
        assert tr_occ.assign([], timestamp_sec=k * dt) == []
    # Reappears at k = 9 at x = 50 + 9*30 = 320 (shifted 150px from last seen x=170;
    # raw norm_dist = 150/160 = 0.9375 > 0.75, ONLY damped inertia brings norm_dist < 0.75!)
    ids_reappear = tr_occ.assign([(320.0, 100.0, 380.0, 260.0)], timestamp_sec=9 * dt)
    assert ids_reappear == [1], f"Expected reconnected ID 1 via damped inertia, got {ids_reappear}"

    # 3. 15 scattered people stability + localized pushing pair + < 2 ms/frame runtime
    tr15 = _IoUPersonTracker()
    base_positions = [
        (30.0 + (i % 5) * 125.0, 20.0 + (i // 5) * 120.0) for i in range(15)
    ]
    init_boxes = [(x, y, x + 44.0, y + 96.0) for x, y in base_positions]
    init_ids = tr15.assign(init_boxes, timestamp_sec=0.0)
    assert init_ids == list(range(1, 16))

    rng = np.random.default_rng(99)
    assign_times_ms: list[float] = []
    for step in range(1, 41):
        boxes_step: list[tuple[float, float, float, float]] = []
        for idx, (bx, by) in enumerate(base_positions):
            # Pair (0, 1) performs localized pushing oscillation; others walk smoothly
            if idx == 0:
                dx = 8.0 * np.sin(step * 0.4)
                dy = 3.0 * np.cos(step * 0.4)
            elif idx == 1:
                dx = -8.0 * np.sin(step * 0.4)
                dy = -3.0 * np.cos(step * 0.4)
            else:
                dx = 1.5 * step * (1 if idx % 2 == 0 else -1) * 0.25
                dy = 0.8 * np.sin(step * 0.2 + idx)
            boxes_step.append((bx + dx, by + dy, bx + dx + 44.0, by + dy + 96.0))
        # Shuffle detection order every frame to stress-test global assignment
        perm = rng.permutation(15)
        shuffled = [boxes_step[int(p)] for p in perm]
        t0 = time.perf_counter()
        got = tr15.assign(shuffled, timestamp_sec=step * dt)
        assign_times_ms.append((time.perf_counter() - t0) * 1000.0)
        expected = [int(p) + 1 for p in perm]
        assert got == expected, f"Step {step}: ID mismatch {got} != {expected}"
    assert float(np.mean(assign_times_ms)) < 2.0

    # 4. Age tiering: track lost > 6 frames must NOT steal ID of a new person at the same position
    tr_age = _IoUPersonTracker()
    box_spot = (200.0, 100.0, 260.0, 260.0)
    assert tr_age.assign([box_spot], timestamp_sec=0.0) == [1]
    for k in range(1, 8):  # 7 empty frames -> track 1 reaches age == 7 (> 6)
        tr_age.assign([], timestamp_sec=k * dt)
    assert tr_age._tracks[1][1] == 7
    assert tr_age.assign([box_spot], timestamp_sec=8 * dt) == [2]

    # 5. Block [1] HIBERNATE (1 FPS) -> ACTIVE (12 FPS) dt = 1.0s > 0.5s resets velocity & disables inertia
    tr_hib = _IoUPersonTracker()
    for k in range(4):
        x = 100.0 + k * 25.0
        tr_hib.assign([(x, 100.0, x + 60.0, 260.0)], timestamp_sec=k * dt)
    # Track 1 currently has strong positive vx (~300 px/s)
    assert tr_hib._tracks[1][2] > 150.0
    # Simulate 1 frame gap with dt = 1.0s (HIBERNATE 1 FPS jump): velocity MUST reset to 0 and not extrapolate
    tr_hib.assign([], timestamp_sec=3 * dt + 1.0)
    assert tr_hib._tracks[1][2] == 0.0 and tr_hib._tracks[1][3] == 0.0
    pred = tr_hib._predict_box(
        tr_hib._tracks[1][0], tr_hib._tracks[1][1], tr_hib._tracks[1][2], tr_hib._tracks[1][3], 1.0, False
    )
    assert pred == tr_hib._tracks[1][0]
