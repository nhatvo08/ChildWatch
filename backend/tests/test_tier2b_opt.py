"""Dedicated verification suite for Block [4] — Tier 2B VideoMAE-v2-Small + Fusion:
- Zero-alloc LUT + C_CONTIGUOUS (1, 3, 16, 224, 224) preprocessing parity (< 1e-5) vs legacy NumPy
- 2-tier pose_time cooldown for Tier 2B launches (0.25s tier1 vs 0.50s normal)
- Single persistent daemon worker thread (same thread ident), Semaphore(1) non-blocking guard, generation drop
- Error safety (_tier2b_error_count + Semaphore release + worker survival) & clean close()
- PyTorch Direct CUDA vs ONNX parity (< 0.01 prob & fused_probability) when CUDA + checkpoint exist.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.ai.dyad_tracker import PersonPose
from backend.app.ai.pipeline import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    CameraPipelineWorker,
    _ModelBackend,
    prepare_tier2b_clip_into,
)
from backend.app.ai.temporal import fused_probability
from backend.app.core.config import get_settings
from backend.app.core.db import EventDatabase


def _make_person(tid: int, cx: float, cy: float, ts: float) -> PersonPose:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 0] = cx
    kpts[:, 1] = cy
    kpts[:, 2] = 0.9
    kpts[5] = [cx - 14.0, cy - 40.0, 0.9]
    kpts[6] = [cx + 14.0, cy - 40.0, 0.9]
    kpts[11] = [cx - 12.0, cy + 40.0, 0.9]
    kpts[12] = [cx + 12.0, cy + 40.0, 0.9]
    return PersonPose(tid, (cx - 24.0, cy - 80.0, cx + 24.0, cy + 80.0), kpts, ts)


class _FakeInp:
    name = "clip"


class _MockOrt:
    def __init__(self, fn) -> None:
        self._fn = fn

    def get_inputs(self):
        return [_FakeInp()]

    def get_providers(self):
        return ["MockExecutionProvider"]

    def run(self, _outputs, feed):
        clip = next(iter(feed.values()))
        return [self._fn(clip)]


def _wait_sem_free(backend: _ModelBackend, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if backend._tier2b_sem.acquire(blocking=False):
            backend._tier2b_sem.release()
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for Tier 2B Semaphore(1) to release")


def test_lut_preprocessing_parity_and_c_contiguous() -> None:
    rng = np.random.default_rng(2026)
    bgr_frames = [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(16)]
    rgb_frames = [cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) for fr in bgr_frames]

    # Legacy reference calculation
    ref = np.stack(rgb_frames, axis=0).astype(np.float32) / 255.0
    ref = np.transpose(ref, (3, 0, 1, 2))[None, ...]
    ref = ((ref - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    buf = np.empty((1, 3, 16, 224, 224), dtype=np.float32)
    scratch = np.empty((224, 224, 3), dtype=np.float32)

    out_bgr = prepare_tier2b_clip_into(bgr_frames, buf, bgr_input=True, scratch_f32=scratch)
    assert out_bgr is buf
    assert out_bgr.shape == (1, 3, 16, 224, 224)
    assert out_bgr.dtype == np.float32
    assert out_bgr.flags.c_contiguous is True
    assert float(np.max(np.abs(out_bgr - ref))) < 1e-5

    out_rgb = prepare_tier2b_clip_into(rgb_frames, buf, bgr_input=False, scratch_f32=scratch)
    assert out_rgb.flags.c_contiguous is True
    assert float(np.max(np.abs(out_rgb - ref))) < 1e-5


def test_tier2b_two_tier_pose_time_cooldown(tmp_path: Path, monkeypatch) -> None:
    cfg, paths, zm = get_settings()
    frame = np.full((384, 672, 3), 100, dtype=np.uint8)
    dummy_roi = np.zeros((224, 224, 3), dtype=np.uint8)

    # 1. Suspicious pair (is_tier1, s2a=0.70) over 24 frames (2.0s @ 12 FPS) -> 7-8 launches (>= 0.25s spacing)
    w_t1 = CameraPipelineWorker(cfg, paths, zm, EventDatabase(tmp_path / "t1.db", tmp_path / "m1"))
    w_t1.backend._pose_warmup_done.set()
    w_t1.backend._vmae_ort = _MockOrt(lambda _x: np.array([[0.0, 2.0]], dtype=np.float32))
    w_t1.backend._dyad_ort = _MockOrt(lambda _x: np.array([[0.0, 0.85]], dtype=np.float32))  # s2a ~ 0.70

    t1_times: list[float] = []
    monkeypatch.setattr(
        w_t1.backend,
        "launch_tier2b",
        lambda *, pair_id, roi_frames, margin_a, occlusion_ratio, source_time, **kw: (t1_times.append(source_time) or True),
    )

    try:
        for idx in range(24):
            ts = idx / 12.0
            pairs = w_t1.dyad_tracker.update(
                [_make_person(1, 200.0, 200.0, ts), _make_person(2, 265.0, 200.0, ts)],
                ts,
                already_filtered=True,
            )
            # Pre-seed 16 ROI frames once tube reaches 4 frames so cooldown alone governs launch rate
            if idx >= 3 and len(w_t1._pair_roi_ring.get((1, 2), ())) < 16:
                w_t1._pair_roi_ring[(1, 2)] = deque([dummy_roi] * 16, maxlen=16)
            w_t1._evaluate_pairs_dual_stream(
                frame=frame,
                pairs=pairs,
                pending={},
                pose_time=ts,
                target_w=672,
                target_h=384,
                motion_energy=0.1,
            )
        assert 6 <= len(t1_times) <= 8, f"Expected 6-8 tier1 launches in 2.0s (0.25s cooldown), got {len(t1_times)}"
        for prev_t, cur_t in zip(t1_times, t1_times[1:]):
            assert (cur_t - prev_t) >= 0.25 - 1e-5
    finally:
        w_t1.backend.close()

    # 2. Normal pair (s2a=0.10) over 24 frames (2.0s @ 12 FPS) -> 3-4 launches (>= 0.50s spacing)
    w_norm = CameraPipelineWorker(cfg, paths, zm, EventDatabase(tmp_path / "n1.db", tmp_path / "m2"))
    w_norm.backend._pose_warmup_done.set()
    w_norm.backend._vmae_ort = _MockOrt(lambda _x: np.array([[1.0, -1.0]], dtype=np.float32))
    w_norm.backend._dyad_ort = _MockOrt(lambda _x: np.array([[2.2, 0.0]], dtype=np.float32))  # s2a ~ 0.10

    norm_times: list[float] = []
    monkeypatch.setattr(
        w_norm.backend,
        "launch_tier2b",
        lambda *, pair_id, roi_frames, margin_a, occlusion_ratio, source_time, **kw: (norm_times.append(source_time) or True),
    )

    try:
        for idx in range(24):
            ts = idx / 12.0
            pairs = w_norm.dyad_tracker.update(
                [_make_person(1, 200.0, 200.0, ts), _make_person(2, 265.0, 200.0, ts)],
                ts,
                already_filtered=True,
            )
            if idx >= 3 and len(w_norm._pair_roi_ring.get((1, 2), ())) < 16:
                w_norm._pair_roi_ring[(1, 2)] = deque([dummy_roi] * 16, maxlen=16)
            w_norm._evaluate_pairs_dual_stream(
                frame=frame,
                pairs=pairs,
                pending={},
                pose_time=ts,
                target_w=672,
                target_h=384,
                motion_energy=0.1,
            )
        assert 3 <= len(norm_times) <= 4, f"Expected 3-4 normal launches in 2.0s (0.50s cooldown), got {len(norm_times)}"
        for prev_t, cur_t in zip(norm_times, norm_times[1:]):
            assert (cur_t - prev_t) >= 0.50 - 1e-5
    finally:
        w_norm.backend.close()


def test_single_persistent_worker_semaphore_generation_and_error_recovery() -> None:
    cfg, paths, _ = get_settings()
    backend = _ModelBackend(cfg, paths)
    backend._pose_warmup_done.set()

    seen_tids: list[int] = []
    gate = threading.Event()
    in_flight = threading.Event()
    mode = {"behavior": "fast"}

    def fake_vmae(clip: np.ndarray) -> np.ndarray:
        assert clip.flags.c_contiguous is True
        seen_tids.append(threading.get_ident())
        if mode["behavior"] == "block":
            in_flight.set()
            gate.wait(timeout=3.0)
        elif mode["behavior"] == "fail":
            raise RuntimeError("simulated tier2b failure")
        return np.array([[0.0, 2.2]], dtype=np.float32)

    backend._vmae_ort = _MockOrt(fake_vmae)
    frames = [np.full((224, 224, 3), 80, dtype=np.uint8) for _ in range(16)]

    try:
        # 1. Three consecutive jobs run on the exact same persistent worker thread ident
        for k in range(3):
            assert backend.launch_tier2b((1, 2), frames, 0.5, 0.1, float(k)) is True
            _wait_sem_free(backend)
            res = backend.completed(time.monotonic())
            assert (1, 2) in res
        assert len(seen_tids) == 3 and len(set(seen_tids)) == 1

        # 2. Non-blocking Semaphore(1) rejection while busy + generation drop on reset_tracking()
        mode["behavior"] = "block"
        gate.clear()
        in_flight.clear()
        assert backend.launch_tier2b((3, 4), frames, 0.5, 0.1, 10.0) is True
        assert in_flight.wait(timeout=2.0)
        # While busy, second call returns False immediately
        assert backend.launch_tier2b((5, 6), frames, 0.5, 0.1, 10.1) is False
        # Reset tracking mid-flight -> stale result must NOT be written into _tier2b_scores
        backend.reset_tracking()
        gate.set()
        _wait_sem_free(backend)
        assert backend.completed(time.monotonic()) == {}

        # 3. Error safety: exception increments _tier2b_error_count, releases Semaphore(1), worker survives
        mode["behavior"] = "fail"
        err_before = backend._tier2b_error_count
        assert backend.launch_tier2b((7, 8), frames, 0.5, 0.1, 20.0) is True
        _wait_sem_free(backend)
        assert backend._tier2b_error_count == err_before + 1

        mode["behavior"] = "fast"
        assert backend.launch_tier2b((7, 8), frames, 0.5, 0.1, 21.0) is True
        _wait_sem_free(backend)
        assert (7, 8) in backend.completed(time.monotonic())
        assert len(set(seen_tids)) == 1

        # 4. Clean close() stops the persistent worker thread
        worker_ref = backend._tier2b_worker
        assert worker_ref is not None and worker_ref.is_alive()
        backend.close(timeout=2.0)
        assert not worker_ref.is_alive()
        assert backend.launch_tier2b((7, 8), frames, 0.5, 0.1, 22.0) is False
    finally:
        gate.set()
        backend.close(timeout=2.0)


def test_pytorch_cuda_vs_onnx_parity_on_real_clip() -> None:
    """When CUDA + checkpoint + ONNX are available on Dev machine, verify < 0.01 probability & fusion parity."""
    cfg, paths, _ = get_settings()
    backend = _ModelBackend(cfg, paths)
    backend._pose_warmup_done.set()
    try:
        if backend._vmae_torch_net is None or backend._vmae_ort is None:
            pytest.skip("PyTorch CUDA VideoMAE or ONNX session not present in this environment")

        clip_path = paths.demo_clips_dir / "demo_fight_01.mp4"
        if not clip_path.is_file():
            pytest.skip("demo_fight_01.mp4 not present")

        cap = cv2.VideoCapture(str(clip_path))
        frames: list[np.ndarray] = []
        while len(frames) < 16:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(cv2.resize(fr, (224, 224), interpolation=cv2.INTER_LINEAR))
        cap.release()
        assert len(frames) == 16

        buf = np.empty((1, 3, 16, 224, 224), dtype=np.float32)
        clip = prepare_tier2b_clip_into(frames, buf, bgr_input=True)

        # Run ONNXRuntime reference
        inp_name = backend._vmae_ort.get_inputs()[0].name
        logits_ort = np.asarray(backend._vmae_ort.run(None, {inp_name: clip})[0][0], dtype=np.float32)
        # Run PyTorch Direct CUDA via _infer_tier2b_logits
        logits_pt = backend._infer_tier2b_logits(clip)

        def _prob_and_margin(logits: np.ndarray) -> tuple[float, float]:
            ex = np.exp(logits - np.max(logits))
            return float(ex[1] / np.sum(ex)), float(logits[1] - logits[0])

        p_ort, m_ort = _prob_and_margin(logits_ort)
        p_pt, m_pt = _prob_and_margin(logits_pt)
        f_ort = fused_probability(0.6, m_ort, 0.15, backend._fusion_cfg)
        f_pt = fused_probability(0.6, m_pt, 0.15, backend._fusion_cfg)

        assert abs(p_pt - p_ort) < 0.01, f"Prob parity exceeded 0.01: pt={p_pt:.5f} ort={p_ort:.5f}"
        assert abs(f_pt - f_ort) < 0.01, f"Fusion parity exceeded 0.01: pt={f_pt:.5f} ort={f_ort:.5f}"
    finally:
        backend.close()


def test_lifespan_closes_tier2b_worker_cleanly() -> None:
    """Exiting FastAPI lifespan must call worker.backend.close() while worker.stop() keeps backend reusable."""
    import shutil
    import uuid
    from fastapi.testclient import TestClient
    from backend.app.main import create_app

    _, paths, _ = get_settings()
    tmp_dir = paths.runtime_dir / f"_tmp_lifespan_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_dir / "events_queue.db"
    frames = [np.full((224, 224, 3), 64, dtype=np.uint8) for _ in range(16)]

    try:
        app = create_app(db_path_override=str(db_path))
        worker = app.state.worker
        worker.backend._pose_warmup_done.set()
        worker.backend._vmae_torch_net = None
        worker.backend._vmae_ort = _MockOrt(lambda _x: np.array([[0.1, 1.5]], dtype=np.float32))

        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            assert worker.backend.launch_tier2b((1, 2), frames, 0.4, 0.1, 1.0) is True
            _wait_sem_free(worker.backend)
            worker_ref = worker.backend._tier2b_worker
            assert worker_ref is not None and worker_ref.is_alive()

            # CameraPipelineWorker.stop() must NOT close backend (so camera stop/start still works)
            worker.stop()
            assert worker.backend._tier2b_closed is False
            assert worker_ref.is_alive()

        # After TestClient exits lifespan, worker.backend.close() must have terminated the worker thread
        assert worker.backend._tier2b_closed is True
        assert not worker_ref.is_alive()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_dedup_audit_blocks_rwf2000_cross_label_and_3digit_suffix_leakage() -> None:
    """Verify dedup_audit strips 3+ digit suffixes, omits label for rwf2000, preserves airtlab label, and catches leaks."""
    from training.scripts import dedup_audit

    # 3+ digit suffix + cross-label rwf2000 must normalize to the exact same stem
    s_fight = dedup_audit.normalize_source_stem("rwf2000", 1, Path("Fight/asdasda_107.avi"))
    s_nonfight = dedup_audit.normalize_source_stem("rwf2000", 0, Path("NonFight/asdasda_110.avi"))
    assert s_fight == "rwf2000:asdasda"
    assert s_nonfight == "rwf2000:asdasda"

    yt_fight = dedup_audit.normalize_source_stem("rwf2000", 1, Path("Fight/0Ow4cotKOuw_0.avi"))
    yt_nonfight = dedup_audit.normalize_source_stem("rwf2000", 0, Path("NonFight/0Ow4cotKOuw_1.avi"))
    assert yt_fight == yt_nonfight == "rwf2000:0ow4cotkouw"

    # AIRTLab must keep label_int separation while still pairing cam1/cam2
    air_v1 = dedup_audit.normalize_source_stem("airtlab", 1, Path("violent/1_cam1.mp4"))
    air_v2 = dedup_audit.normalize_source_stem("airtlab", 1, Path("violent/1_cam2.mp4"))
    air_nv1 = dedup_audit.normalize_source_stem("airtlab", 0, Path("non-violent/1_cam1.mp4"))
    assert air_v1 == air_v2 == "airtlab:1:1"
    assert air_nv1 == "airtlab:0:1"
    assert air_nv1 != air_v1

    # verify_zero_leakage must catch cross-label rwf2000 leakage even if source_stem had old label-prefixed format
    leaky_records = [
        {
            "dataset_id": "rwf2000",
            "relative_path": "datasets/rwf2000/train/Fight/asdasda_107.avi",
            "source_stem": "rwf2000:1:asdasda_107",
            "sha256": "a" * 64,
            "label": 1,
            "split": "train",
        },
        {
            "dataset_id": "rwf2000",
            "relative_path": "datasets/rwf2000/val/NonFight/asdasda_110.avi",
            "source_stem": "rwf2000:0:asdasda_110",
            "sha256": "b" * 64,
            "label": 0,
            "split": "locked_test",
        },
    ]
    with pytest.raises(RuntimeError, match="LEAKAGE DETECTED"):
        dedup_audit.verify_zero_leakage(leaky_records)

    # Clean records split via stratified_group_split must pass verify_zero_leakage with 0 leakage
    clean_records = []
    for idx in range(12):
        base = f"ytvid{idx:02d}"
        for lbl, folder, suf in ((1, "Fight", 107), (0, "NonFight", 110)):
            rel = f"datasets/rwf2000/{folder}/{base}_{suf}.avi"
            clean_records.append(
                {
                    "dataset_id": "rwf2000",
                    "relative_path": rel,
                    "source_stem": dedup_audit.normalize_source_stem("rwf2000", lbl, Path(rel)),
                    "sha256": f"{idx:02x}{lbl}" + "0" * 61,
                    "label": lbl,
                    "split": "pending",
                }
            )
    dedup_audit.stratified_group_split(clean_records, seed=42)
    audit = dedup_audit.verify_zero_leakage(clean_records)
    assert audit["total_leakage"] == 0
    assert audit["rwf2000_train_test_labelfree"] == 0
    assert audit["rwf2000_train_val_labelfree"] == 0
    assert audit["rwf2000_val_test_labelfree"] == 0


def test_extract_pose_cache_imgsz_force_and_fp16_guard(monkeypatch) -> None:
    """Verify extract_pose_cache passes imgsz=(384,672), exposes --force, and disables FP16 on non-TensorCore GPUs."""
    from training.scripts import extract_pose_cache

    args_default = extract_pose_cache.build_arg_parser().parse_args([])
    args_force = extract_pose_cache.build_arg_parser().parse_args(["--force"])
    assert args_default.force is False
    assert args_force.force is True

    # Device / FP16 guard
    assert extract_pose_cache.resolve_device("cpu") == ("cpu", False)
    monkeypatch.setattr(extract_pose_cache.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(extract_pose_cache, "_supports_fast_torch_fp16", lambda: False)
    assert extract_pose_cache.resolve_device("auto") == ("0", False)
    monkeypatch.setattr(extract_pose_cache, "_supports_fast_torch_fp16", lambda: True)
    assert extract_pose_cache.resolve_device("auto") == ("0", True)

    # imgsz=(384, 672) verification without hitting disk video or real YOLO weights
    captured_kwargs: list[dict] = []

    class _FakeRes:
        boxes = None
        keypoints = None

    class _FakeYolo:
        def predict(self, chunk, **kwargs):
            captured_kwargs.append(kwargs)
            return [_FakeRes() for _ in chunk]

    monkeypatch.setattr(
        extract_pose_cache,
        "_read_sampled_frames",
        lambda _p, _n: [np.zeros((384, 672, 3), dtype=np.uint8) for _ in range(4)],
    )
    extract_pose_cache.extract_clip_dyad(
        yolo_model=_FakeYolo(),
        video_path=Path("dummy.mp4"),
        batch_size=4,
        use_half=False,
        device="cpu",
    )
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["imgsz"] == (384, 672)


def test_train_2a_filters_invalid_samples_and_selects_by_roc_auc(tmp_path: Path) -> None:
    """Verify PoseCacheDataset drops has_pair=False & all-zero tensors, logs stats, and prefers val_roc_auc."""
    from training.scripts import train_2a_dyadgcn

    valid_t = np.full((3, 38, 17, 2), 0.25, dtype=np.float16)
    zero_t = np.zeros((3, 38, 17, 2), dtype=np.float16)

    np.savez_compressed(tmp_path / "good.npz", tensor=valid_t, has_pair=np.bool_(True))
    np.savez_compressed(tmp_path / "nopair.npz", tensor=valid_t, has_pair=np.bool_(False))
    np.savez_compressed(tmp_path / "allzero.npz", tensor=zero_t, has_pair=np.bool_(True))

    records = [
        {"clip_id": "good", "label": 1},
        {"clip_id": "nopair", "label": 0},
        {"clip_id": "allzero", "label": 1},
        {"clip_id": "missing", "label": 0},
    ]
    ds = train_2a_dyadgcn.PoseCacheDataset(records, augment=False, cache_dir=tmp_path)
    assert len(ds) == 1
    assert ds.filter_stats == {
        "total_records": 4,
        "kept": 1,
        "dropped_missing_npz": 1,
        "dropped_no_pair": 1,
        "dropped_all_zero": 1,
        "dropped_corrupt": 0,
    }

    # Checkpoint selection: higher val_roc_auc must beat degenerate high-F1 / high-FPR epoch
    degenerate = {"f1": 0.72, "fpr": 0.85, "roc_auc": 0.51}
    discriminative = {"f1": 0.64, "fpr": 0.22, "roc_auc": 0.82}
    assert train_2a_dyadgcn.is_better_val_checkpoint(discriminative, degenerate) is True
    assert train_2a_dyadgcn.is_better_val_checkpoint(degenerate, discriminative) is False

    # Same roc_auc tie-breaker prefers fpr <= 0.35
    tie_high_fpr = {"f1": 0.75, "fpr": 0.45, "roc_auc": 0.82}
    assert train_2a_dyadgcn.is_better_val_checkpoint(discriminative, tie_high_fpr) is True


def test_train_fusion_fpr_calibrated_yellow_and_airtlab_report() -> None:
    """Verify fit_fusion_on_val calibrates yellow_threshold by FPR budget (< red) and reports airtlab hard-neg FPR."""
    from training.scripts import train_fusion

    # 100 negatives (20 airtlab hard-negatives + 80 standard) and 100 positives
    neg_scores_2b = np.concatenate([np.linspace(-2.5, 0.2, 80), np.linspace(-1.0, 0.8, 20)]).astype(np.float32)
    pos_scores_2b = np.linspace(0.3, 4.0, 100).astype(np.float32)
    logits_2b = np.concatenate([neg_scores_2b, pos_scores_2b])
    logits_2a = (0.6 * logits_2b).astype(np.float32)
    occlusion = np.full(200, 0.2, dtype=np.float32)
    labels = np.array([0] * 100 + [1] * 100, dtype=np.int64)

    val_records = (
        [{"dataset_id": "rwf2000", "label": 0} for _ in range(80)]
        + [{"dataset_id": "airtlab", "label": 0} for _ in range(20)]
        + [{"dataset_id": "rwf2000", "label": 1} for _ in range(100)]
    )
    cfg = train_fusion.fit_fusion_on_val(
        {"labels": labels, "logits_2a": logits_2a, "logits_2b": logits_2b, "occlusion": occlusion},
        val_records=val_records,
        yellow_fpr_budget=0.08,
    )
    assert cfg["yellow_threshold"] < cfg["red_threshold"]
    assert cfg["val_yellow_fpr"] <= 0.08
    assert cfg["val_airtlab_hard_neg_samples"] == 20
    assert cfg["val_airtlab_hard_neg_fpr_yellow"] is not None
    assert cfg["val_airtlab_hard_neg_fpr_red"] is not None
    assert 0.0 <= cfg["val_airtlab_hard_neg_fpr_red"] <= cfg["val_airtlab_hard_neg_fpr_yellow"] <= 1.0

    # Extreme cleanly-separated case: yellow_threshold must STILL stay strictly below red_threshold
    easy_cfg = train_fusion.fit_fusion_on_val(
        {
            "labels": np.array([0] * 20 + [1] * 20, dtype=np.int64),
            "logits_2a": np.array([-4.0] * 20 + [4.0] * 20, dtype=np.float32),
            "logits_2b": np.array([-4.0] * 20 + [4.0] * 20, dtype=np.float32),
            "occlusion": np.full(40, 0.1, dtype=np.float32),
        }
    )
    assert easy_cfg["yellow_threshold"] < easy_cfg["red_threshold"]
