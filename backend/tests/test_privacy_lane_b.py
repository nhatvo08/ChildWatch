"""Dedicated verification suite for Block [3] Lane B — Double Face Blur Option A:
- merge_union_boxes: anti-ballooning (IoU 0.30 / 0.54) + same-face merge (>=0.55) + containment suppression (>=0.85)
- Bounded GaussianBlur kernel [15..31] & fast fail-closed full-frame blur
- YuNet preallocated reusable float32 (1, 3, 640, 640) buffer with identical outputs
- Admin-only RBAC on POST /api/v1/stream/privacy & anonymize_faces=False in both Dev & School Mode + audit chain
- Global MJPEG/WS propagation to operators while Snapshot, 3 Keyframes, Async MP4 & Companion sample_images stay 100% blurred & overlay-free.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.ai.dyad_tracker import PersonPose
from backend.app.ai.privacy_blur import (
    DoubleFaceBlur,
    FaceBox,
    _apply_strong_region_blur,
    merge_union_boxes,
)
from backend.app.ai.trt_pack import YUNET_OUTPUTS
from backend.app.ai.yunet import YuNet
from backend.app.core.access import Account, otp_at
from backend.app.core.config import get_repo_root
from backend.app.core.models import EventScores
from backend.app.main import create_app


def _make_person_with_head(tid: int, cx: float, cy: float, ts: float = 0.0) -> PersonPose:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [cx, cy - 50.0, 0.95]  # nose
    kpts[1] = [cx - 10.0, cy - 56.0, 0.95]
    kpts[2] = [cx + 10.0, cy - 56.0, 0.95]
    kpts[5] = [cx - 26.0, cy - 15.0, 0.95]  # L shoulder
    kpts[6] = [cx + 26.0, cy - 15.0, 0.95]  # R shoulder
    kpts[11] = [cx - 20.0, cy + 55.0, 0.95]
    kpts[12] = [cx + 20.0, cy + 55.0, 0.95]
    return PersonPose(
        track_id=tid,
        bbox=(cx - 35.0, cy - 85.0, cx + 35.0, cy + 125.0),
        keypoints=kpts,
        timestamp_sec=ts,
    )


def _high_freq_frame(width: int = 672, height: int = 384) -> np.ndarray:
    """Create a deterministic grayscale frame with sharp high-contrast features in the head region."""
    rng = np.random.default_rng(1234)
    base = np.full((height, width), 120, dtype=np.int16)
    noise = rng.integers(-28, 29, size=(height, width), dtype=np.int16)
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    # Sharp alternating 3-pixel vertical stripes across the scene (survives mp4v, destroyed by 1/8 pixelate + GaussianBlur)
    stripes = ((np.arange(width) // 3) % 2).astype(np.uint8) * 210 + 20
    gray[55:130, 160:330] = stripes[None, 160:330]
    return np.stack([gray, gray, gray], axis=-1)


def _make_pattern_video(path: Path, frames: int = 24, fps: float = 12.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (672, 384))
    assert writer.isOpened()
    base = _high_freq_frame(672, 384)
    for i in range(frames):
        fr = base.copy()
        shift = (i % 4) * 2
        cv2.circle(fr, (420 + shift, 280), 8, (190, 190, 190), -1)
        writer.write(fr)
    writer.release()


def test_merge_union_boxes_anti_ballooning_and_containment_suppression() -> None:
    # 1. Adjacent faces with IoU ~ 0.30 -> MUST stay 2 separate boxes
    b1 = FaceBox(100, 100, 200, 200, source="pose_head")  # 100x100
    # Overlap width 54, height 85 => inter=4590, union=15410 => IoU = 0.298
    b2 = FaceBox(146, 115, 246, 215, source="pose_head")
    merged_030 = merge_union_boxes([b1, b2])
    assert len(merged_030) == 2

    # 2. Adjacent faces with IoU ~ 0.54 (< 0.55) -> MUST stay 2 separate boxes
    # Overlap width 70, height 100 => inter=7000, union=13000 => IoU = 0.5385
    b3 = FaceBox(130, 100, 230, 200, source="pose_head")
    merged_054 = merge_union_boxes([b1, b3])
    assert len(merged_054) == 2

    # 3. Same face with IoU >= 0.55 & union_area <= 1.5*(A+B) -> merged into 1 union box
    # Overlap width 75, height 100 => inter=7500, union=12500 => IoU = 0.60
    b4 = FaceBox(125, 100, 225, 200, source="yunet")
    merged_same = merge_union_boxes([b1, b4])
    assert len(merged_same) == 1
    assert merged_same[0] == FaceBox(100, 100, 225, 200, source="union")

    # 4. Containment suppression: small YuNet box inside larger Pose Head Box (IoU < 0.55, inter/min >= 0.85)
    pose_outer = FaceBox(100, 80, 200, 180, source="pose_head")  # area = 10,000
    yunet_inner = FaceBox(130, 110, 170, 150, source="yunet")    # area = 1,600 (IoU = 0.16, containment = 1.0)
    assert len(merge_union_boxes([yunet_inner, pose_outer])) == 1
    assert merge_union_boxes([yunet_inner, pose_outer])[0] == FaceBox(100, 80, 200, 180, source="union")
    assert len(merge_union_boxes([pose_outer, yunet_inner])) == 1

    # 5. Order-independent containment: >= 2 disjoint small YuNet boxes inside 1 larger Pose Head Box arriving LAST
    yunet_left = FaceBox(108, 92, 138, 128, source="yunet")   # area = 1,080
    yunet_right = FaceBox(158, 92, 188, 128, source="yunet")  # area = 1,080 (disjoint from yunet_left)
    merged_multi_nested = merge_union_boxes([yunet_left, yunet_right, pose_outer])
    assert len(merged_multi_nested) == 1, f"Expected all nested YuNet boxes swallowed, got {merged_multi_nested}"
    assert merged_multi_nested[0] == FaceBox(100, 80, 200, 180, source="union")

    # Confirm DoubleFaceBlur does not double-count faces_blurred_count when YuNet is nested inside Pose Head
    blur = DoubleFaceBlur(yunet_onnx_path=None, fail_closed=True)
    blur._detector = object()  # mark yunet_ready=True
    blur.detect_yunet_faces = lambda _fr: [FaceBox(182, 62, 218, 98, source="yunet")]  # inside person head
    person = _make_person_with_head(1, 200.0, 130.0)
    res = blur.blur_frame(_high_freq_frame(), pose_keypoints_list=[person.keypoints], person_bboxes=[person.bbox])
    assert res.fail_closed_triggered is False
    assert len(res.boxes) == 1, f"Nested YuNet + Pose Head must merge into 1 box, got {res.boxes}"
    assert res.face_blurred_ratio == 1.0


def test_bounded_gaussian_kernel_fail_closed_and_yunet_buffer_reuse(monkeypatch) -> None:
    # 1. Verify GaussianBlur kernel is strictly capped in [15, 31] even for full-frame fail-closed 672x384
    seen_kernels: list[tuple[int, int]] = []
    real_gb = cv2.GaussianBlur

    def spy_gb(src, ksize, sigmaX, *args, **kwargs):
        seen_kernels.append(tuple(ksize))
        return real_gb(src, ksize, sigmaX, *args, **kwargs)

    monkeypatch.setattr(cv2, "GaussianBlur", spy_gb)
    frame = _high_freq_frame(672, 384)
    before_std = float(np.std(frame))
    blur = DoubleFaceBlur(yunet_onnx_path=None, fail_closed=True)
    t0 = time.perf_counter()
    res = blur.blur_frame(frame, pose_keypoints_list=None, anonymize=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.fail_closed_triggered is True
    assert res.face_blurred_ratio == 1.0
    assert seen_kernels and all(15 <= kx <= 31 and 15 <= ky <= 31 and kx % 2 == 1 and ky % 2 == 1 for kx, ky in seen_kernels)
    assert float(np.std(res.frame)) < before_std * 0.45, "Fail-closed blur must heavily destroy high-frequency detail"
    assert elapsed_ms < 250.0, f"Full-frame fail-closed blur should stay fast with capped kernel, got {elapsed_ms:.1f} ms"

    # 2. Verify YuNet reuses the exact same preallocated float32 (1, 3, 640, 640) buffer across calls
    seen_blob_ids: list[int] = []

    class _FakeSession:
        def run(self, names, feed):
            blob = feed["input"]
            seen_blob_ids.append(id(blob))
            assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
            # Return valid zero outputs with one face at stride 32 cell (2, 2)
            out = {}
            for stride in (8, 16, 32):
                size = 640 // stride
                out[f"cls_{stride}"] = np.zeros((1, size * size, 1), dtype=np.float32)
                out[f"obj_{stride}"] = np.zeros((1, size * size, 1), dtype=np.float32)
                out[f"bbox_{stride}"] = np.zeros((1, size * size, 4), dtype=np.float32)
                out[f"kps_{stride}"] = np.zeros((1, size * size, 10), dtype=np.float32)
            out["cls_32"][0, 2 * 20 + 2, 0] = 0.9
            out["obj_32"][0, 2 * 20 + 2, 0] = 0.9
            out["bbox_32"][0, 2 * 20 + 2, :] = [0.5, 0.5, 0.2, 0.2]
            return [out[n] for n in names]

    yn = YuNet(_FakeSession(), threshold=0.25, nms=0.3)
    det1 = yn.detect(np.full((384, 672, 3), 90, dtype=np.uint8))
    det2 = yn.detect(np.full((384, 672, 3), 120, dtype=np.uint8))
    assert len(seen_blob_ids) == 2 and seen_blob_ids[0] == seen_blob_ids[1] == id(yn._blob)
    assert len(det1) == 1 and det1 == det2


_CREATED_TEST_DIRS: list[Path] = []


@pytest.fixture(autouse=True)
def _cleanup_runtime_test_dirs():
    yield
    while _CREATED_TEST_DIRS:
        shutil.rmtree(_CREATED_TEST_DIRS.pop(), ignore_errors=True)


def _make_lane_b_app():
    rel_dir = Path("runtime") / f"pytest_lane_b_{uuid4().hex}"
    app = create_app(db_path_override=str(rel_dir / "events.db"))
    _CREATED_TEST_DIRS.append(app.state.paths.repo_root / rel_dir)
    return app


def test_admin_rbac_school_mode_audit_and_global_live_broadcast(monkeypatch) -> None:
    app = _make_lane_b_app()
    secret_a = "B" * 32
    secret_nocam = "C" * 32
    app.state.access.save(
        Account(username="adm", role="admin", camera_access=True, password="admin-password-123", totp_secret=secret_a)
    )
    app.state.access.save(
        Account(username="adm_nocam", role="admin", camera_access=False, password="admin-password-123", totp_secret=secret_nocam)
    )
    app.state.access.save(
        Account(username="op1", role="operator", camera_access=True, password="operator-password-123")
    )
    app.state.access.save(
        Account(username="brd1", role="board", camera_access=True, password="board-password-123")
    )

    def _login(client: TestClient, username: str, password: str, secret: str = "") -> None:
        payload = {"username": username, "password": password}
        if secret:
            payload["otp"] = otp_at(secret, int(time.time() // 30))
        res = client.post("/api/v1/auth/login", json=payload)
        assert res.status_code == 200, res.text

    with TestClient(app) as admin_c, TestClient(app) as op_c, TestClient(app) as board_c, TestClient(app) as nocam_c:
        _login(admin_c, "adm", "admin-password-123", secret_a)
        _login(op_c, "op1", "operator-password-123")
        _login(board_c, "brd1", "board-password-123")
        _login(nocam_c, "adm_nocam", "admin-password-123", secret_nocam)

        for school_mode in ("0", "1"):
            monkeypatch.setenv("CHILDWATCH_SCHOOL_MODE", school_mode)

            # operator, board, and admin without camera_access are ALWAYS blocked 403
            for blocked in (op_c, board_c, nocam_c):
                assert blocked.post("/api/v1/stream/privacy", json={"anonymize_faces": False}).status_code == 403
                assert blocked.post("/api/v1/stream/privacy", json={"show_overlay": True}).status_code == 403

            # operator cannot pass anonymize_faces=False to /stream/start either
            assert (
                op_c.post(
                    "/api/v1/stream/start",
                    json={
                        "source_type": "rtsp",
                        "source_uri": app.state.worker.config.camera.rtsp_local,
                        "anonymize_faces": False,
                        "fall_channel_enabled": True,
                    },
                ).status_code
                == 403
            )

            # admin with camera_access succeeds 200 in BOTH Dev and School Mode
            r_off = admin_c.post("/api/v1/stream/privacy", json={"anonymize_faces": False, "show_overlay": True})
            assert r_off.status_code == 200
            assert r_off.json()["anonymize_faces"] is False
            assert r_off.json()["show_overlay"] is True

            # Global effect: operator reading WS /ws/live & MJPEG receives the updated global state
            with op_c.websocket_connect("/ws/live") as ws:
                msg = ws.receive_json()
                assert msg["anonymize_faces"] is False
                assert msg["show_overlay"] is True
            mjpeg = op_c.get("/api/v1/stream/mjpeg?max_frames=1")
            assert mjpeg.status_code == 200 and b"--frame" in mjpeg.content

            # Restore defaults
            r_on = admin_c.post("/api/v1/stream/privacy", json={"anonymize_faces": True, "show_overlay": False})
            assert r_on.status_code == 200
            assert r_on.json()["anonymize_faces"] is True
            assert r_on.json()["show_overlay"] is False

        # Verify tamper-evident hash chain audit log recorded exactly 1 clean entry per successful privacy change
        audit = admin_c.get("/api/v1/audit?limit=50")
        assert audit.status_code == 200
        body = audit.json()
        assert body["valid"] is True
        privacy_entries = [e for e in body["entries"] if e["action"] == "stream_privacy"]
        assert len(privacy_entries) == 4
        assert any("anonymize=False,overlay=True" in e["result"] for e in privacy_entries)
        duplicate_post_200 = [
            e
            for e in body["entries"]
            if e["action"] == "POST" and e["target"] == "/stream/privacy" and e["result"] == "200"
        ]
        assert duplicate_post_200 == [], f"Guard must not emit duplicate POST /stream/privacy 200 rows: {duplicate_post_200}"


def test_snapshot_keyframes_mp4_and_companion_always_blurred_and_overlay_free(tmp_path: Path, monkeypatch) -> None:
    """Even when Admin sets anonymize_faces=False & show_overlay=True, Snapshot + all evidence stay 100% blurred & clean."""
    repo = get_repo_root()
    clip_dir = repo / "runtime" / "demo_clips" / "uploads"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_path = clip_dir / f"test_lane_b_privacy_{int(time.time() * 1000)}.mp4"
    _make_pattern_video(clip_path, frames=30, fps=12.0)

    try:
        app = _make_lane_b_app()
        worker = app.state.worker
        worker.backend._pose_warmup_done.set()
        person = _make_person_with_head(1, 200.0, 140.0)
        worker.backend._pose_ort = object()

        def _mock_pose(_frame, ts):
            worker.backend.pose_valid = True
            return [
                _make_person_with_head(1, 200.0, 140.0, ts),
                _make_person_with_head(2, 290.0, 140.0, ts),
            ]

        monkeypatch.setattr(worker.backend, "infer_pose", _mock_pose)
        # Ensure YuNet is ready with deterministic face box at person #1 head
        worker.privacy_blur._detector = object()
        monkeypatch.setattr(
            worker.privacy_blur,
            "detect_yunet_faces",
            lambda _fr: [FaceBox(175, 65, 225, 115, source="yunet")],
        )

        secret = "D" * 32
        app.state.access.save(
            Account(username="adm", role="admin", camera_access=True, password="admin-password-123", totp_secret=secret)
        )

        with TestClient(app) as client:
            login = client.post(
                "/api/v1/auth/login",
                json={"username": "adm", "password": "admin-password-123", "otp": otp_at(secret, int(time.time() // 30))},
            )
            assert login.status_code == 200

            # Start synthetic video with anonymize_faces=False, then turn show_overlay=True
            # First verify start() does NOT populate _last_blurred_frame with pre-Pose preview frame 0
            pose_gate = __import__("threading").Event()

            def _gated_pose(fr, ts):
                pose_gate.wait(timeout=3.0)
                return _mock_pose(fr, ts)

            monkeypatch.setattr(worker.backend, "infer_pose", _gated_pose)
            rel_uri = str(clip_path.relative_to(repo)).replace("\\", "/")
            r_start = client.post(
                "/api/v1/stream/start",
                json={
                    "source_type": "video_file",
                    "source_uri": rel_uri,
                    "anonymize_faces": False,
                    "fall_channel_enabled": False,
                },
            )
            assert r_start.status_code == 200
            # Before Pose finishes frame 0, snapshot MUST refuse (409) and _last_blurred_frame MUST stay None
            assert worker._last_blurred_frame is None
            assert worker.get_latest_blurred_jpeg() == b""
            assert client.get("/api/v1/camera/snapshot").status_code == 409
            # Release Pose gate so full YuNet U Pose Head Box runs
            pose_gate.set()
            r_ov = client.post("/api/v1/stream/privacy", json={"anonymize_faces": False, "show_overlay": True})
            assert r_ov.status_code == 200

            # Wait for frames to populate _last_raw_frame, _last_blurred_frame, and Evidence.ring
            deadline = time.monotonic() + 5.0
            while (worker.last_frame_utc is None or len(worker.evidence.ring) < 3) and time.monotonic() < deadline:
                time.sleep(0.03)
            assert worker.last_frame_utc is not None
            assert worker._last_raw_frame is not None and worker._last_blurred_frame is not None

            # 1. GET /api/v1/camera/snapshot MUST be blurred & overlay-free (unlike live MJPEG)
            snap_res = client.get("/api/v1/camera/snapshot")
            assert snap_res.status_code == 200
            snap_img = cv2.imdecode(np.frombuffer(snap_res.content, np.uint8), cv2.IMREAD_COLOR)
            assert snap_img is not None and snap_img.shape == (384, 672, 3)

            live_jpg, _ = worker.get_latest_jpeg_with_seq()
            live_img = cv2.imdecode(np.frombuffer(live_jpg, np.uint8), cv2.IMREAD_COLOR)
            assert live_img is not None

            def _edge_energy(patch: np.ndarray) -> float:
                g = patch.astype(np.float32)
                return float(np.mean(np.abs(np.diff(g, axis=1))))

            # Interior of head box (strictly inside [181..219, 66..114]): snapshot destroys sharp stripes, live preserves them
            snap_edge = _edge_energy(snap_img[76:104, 186:214])
            live_edge = _edge_energy(live_img[76:104, 186:214])
            assert live_edge > 25.0, f"Live unblurred MJPEG head interior should preserve sharp stripes, got edge_energy={live_edge:.2f}"
            assert snap_edge < live_edge * 0.25 and snap_edge < 12.0, (
                f"Snapshot head interior must be strongly blurred vs live ({live_edge:.2f}), got {snap_edge:.2f}"
            )

            # Green person bbox border has high G-R color channel diff in live overlay, near-zero in clean grayscale snapshot
            snap_chroma = float(np.mean(np.abs(snap_img[:, :, 1].astype(np.float32) - snap_img[:, :, 2].astype(np.float32))))
            live_chroma = float(np.mean(np.abs(live_img[:, :, 1].astype(np.float32) - live_img[:, :, 2].astype(np.float32))))
            assert live_chroma > snap_chroma + 0.3, "Live MJPEG with show_overlay=True should contain colored overlay absent from snapshot"

            # 2. Emit event & verify 3 keyframes (< 150 KB) + Async MP4 are 100% blurred & overlay-free
            evt = worker._emit_event(
                level="RED_CONFIRMED",
                event_kind="fight",
                scores=EventScores(dyad_gcn=0.85, videomae_small=0.90, fusion_score=0.89),
                face_blurred_ratio=1.0,
                onset_iso="2026-12-30T00:00:00Z",
                frame_time=None,
            )
            assert evt is not None and len(evt.privacy.keyframes) == 3
            for idx in range(3):
                kf_res = client.get(f"/api/v1/events/{evt.event_id}/keyframe/{idx}")
                assert kf_res.status_code == 200 and 0 < len(kf_res.content) < 150_000
                kf_img = cv2.imdecode(np.frombuffer(kf_res.content, np.uint8), cv2.IMREAD_COLOR)
                assert kf_img is not None
                assert _edge_energy(kf_img[76:104, 186:214]) < live_edge * 0.25, f"Keyframe {idx} head interior must be blurred"
                kf_chroma = float(np.mean(np.abs(kf_img[:, :, 1].astype(np.float32) - kf_img[:, :, 2].astype(np.float32))))
                assert kf_chroma < live_chroma - 0.3, f"Keyframe {idx} must not contain live overlay"

            # Wait for async MP4 to complete and verify first decoded frame is blurred & overlay-free
            clip_deadline = time.monotonic() + 10.0
            clip_res = None
            while time.monotonic() < clip_deadline:
                clip_res = client.get(f"/api/v1/events/{evt.event_id}/clip")
                if clip_res.status_code == 200:
                    break
                time.sleep(0.1)
            assert clip_res is not None and clip_res.status_code == 200
            mp4_path = tmp_path / "decoded_clip.mp4"
            mp4_path.write_bytes(clip_res.content)
            cap_v = cv2.VideoCapture(str(mp4_path))
            ok_v, fr_v = cap_v.read()
            cap_v.release()
            assert ok_v and fr_v is not None
            assert _edge_energy(fr_v[76:104, 186:214]) < live_edge * 0.25, "Async MP4 clip head interior must be blurred"

            # 3. Companion.observe(..., protected=blurred_frame) saves only blurred thumbnails in sample_images
            with worker.db.tx() as c:
                worker.companion.policy["consent"] = True
            gray = cv2.cvtColor(worker._last_raw_frame, cv2.COLOR_BGR2GRAY)
            worker.companion.last = 0.0
            worker.companion.observe(gray, [person], 0.05, True, protected=worker._last_blurred_frame)
            with worker.db.tx() as c:
                row = c.execute("SELECT jpeg FROM sample_images ORDER BY id DESC LIMIT 1").fetchone()
            assert row is not None
            thumb = cv2.imdecode(np.frombuffer(row[0], np.uint8), cv2.IMREAD_COLOR)
            assert thumb is not None and thumb.shape == (192, 336, 3)
            # Compare Companion thumbnail directly against resized raw frame (must be strongly blurred & overlay-free)
            raw_thumb = cv2.resize(worker._last_raw_frame, (336, 192), interpolation=cv2.INTER_AREA)
            assert _edge_energy(thumb[38:52, 93:107]) < _edge_energy(raw_thumb[38:52, 93:107]) * 0.5, (
                "Companion thumbnail must be blurred compared to raw frame"
            )
            thumb_chroma = float(np.mean(np.abs(thumb[:, :, 1].astype(np.float32) - thumb[:, :, 2].astype(np.float32))))
            assert thumb_chroma < live_chroma - 0.3, "Companion thumbnail must not contain live overlay"

            client.post("/api/v1/stream/stop")
    finally:
        clip_path.unlink(missing_ok=True)
