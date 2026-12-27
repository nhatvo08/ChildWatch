"""Security, stability, and Jetson+Mobile readiness tests for ChildWatch Full Config A."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.ai.pipeline import (
    CameraPipelineWorker,
    build_nvdec_gstreamer_pipeline,
    decode_pose_onnx,
    mask_source_uri,
)
from backend.app.core.config import get_repo_root, get_settings
from backend.app.core.db import EventDatabase
from backend.app.core.models import (
    EventPrivacy,
    EventRecord,
    EventReview,
    EventScores,
    EventTimestamps,
)
from backend.app.core.notifier import AlertNotifier, validate_outbound_url
from backend.app.main import create_app


def _make_sample_event(event_id: str, level: str = "YELLOW_REVIEW") -> EventRecord:
    return EventRecord(
        event_id=event_id,
        device_id="orin-nano-demo-01",
        camera_id="CAM-01",
        zone_type="staircase_torso_scale",
        level=level,  # type: ignore[arg-type]
        event_kind="fight",
        message="Cần giáo viên xác minh tại Khu vực Giám sát Chính",
        scores=EventScores(dyad_gcn=0.72, videomae_small=0.76, fusion_score=0.74, co_walking_veto=False),
        timestamps=EventTimestamps(
            onset_utc="2026-12-27T04:00:00.000Z",
            sent_utc="2026-12-27T04:00:01.000Z",
            ntp_offset_ms=0,
        ),
        review=EventReview(ack_deadline_sec=60, review_due_hours=24, review_state="pending"),
        privacy=EventPrivacy(
            face_blur_method="YUNET_MIT_UNION_POSE_HEAD",
            face_blurred_ratio=0.98,
            keyframes=[],
            clip_state="ready",
            clip_url=None,
            auto_purge_days=30,
        ),
        model_version="safecam-a-1.0.0",
    )


def test_rtsp_credential_masking() -> None:
    masked = mask_source_uri("rtsp://admin:SuperSecret99@192.168.1.50:554/Streaming/Channels/101")
    assert "SuperSecret99" not in masked
    assert masked == "rtsp://admin:***@192.168.1.50:554/Streaming/Channels/101"
    assert mask_source_uri("rtsp://127.0.0.1:8554/cam1") == "rtsp://127.0.0.1:8554/cam1"


def test_notifier_ssrf_guard_and_zero_secret_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # SSRF / unsafe scheme checks
    for bad_url in (
        "file:///etc/passwd",
        "ftp://192.168.1.10/upload",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "javascript:alert(1)",
    ):
        with pytest.raises(ValueError):
            validate_outbound_url(bad_url)

    assert validate_outbound_url("http://192.168.1.100:8090/childwatch").startswith("http://")
    assert validate_outbound_url("https://ntfy.sh/childwatch-topic").startswith("https://")

    # Configure fake tokens in env and ensure API status never exposes them
    monkeypatch.setenv("CHILDWATCH_TELEGRAM_BOT_TOKEN", "999999:SUPER_SECRET_BOT_TOKEN")
    monkeypatch.setenv("CHILDWATCH_TELEGRAM_CHAT_ID", "-1009876543210")
    monkeypatch.setenv("CHILDWATCH_NTFY_URL", "http://192.168.1.100:8090/private-topic")
    monkeypatch.setenv("CHILDWATCH_WEBHOOK_URL", "https://school.example.local/hook")
    monkeypatch.setenv("CHILDWATCH_WEBHOOK_SECRET", "MY_HMAC_SECRET_KEY")

    notifier = AlertNotifier()
    status = notifier.get_status()
    assert status["enabled_count"] == 3
    assert status["channels"] == {"telegram": True, "ntfy": True, "webhook": True}
    serialized = str(status)
    assert "SUPER_SECRET_BOT_TOKEN" not in serialized
    assert "MY_HMAC_SECRET_KEY" not in serialized
    assert "private-topic" not in serialized

    app = create_app(db_path_override=str(get_repo_root() / "runtime" / f"test_notif_{tmp_path.name}.db"))
    try:
        with TestClient(app) as client:
            res = client.get("/api/v1/notifications/status")
            assert res.status_code == 200
            body = res.json()
            assert body["enabled_count"] == 3
            assert "SUPER_SECRET_BOT_TOKEN" not in res.text
            assert "MY_HMAC_SECRET_KEY" not in res.text
    finally:
        db_file = get_repo_root() / "runtime" / f"test_notif_{tmp_path.name}.db"
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_file}{suffix}").unlink(missing_ok=True)


def test_pure_onnx_pose_decoder_on_synthetic_and_real_model() -> None:
    # Synthetic [1, 56, 2] pose tensor with 1 strong person detection
    raw = np.zeros((1, 56, 2), dtype=np.float32)
    raw[0, 0, 0] = 336.0  # cx
    raw[0, 1, 0] = 192.0  # cy
    raw[0, 2, 0] = 120.0  # w
    raw[0, 3, 0] = 240.0  # h
    raw[0, 4, 0] = 0.88   # score
    raw[0, 5, 0] = 336.0  # nose x
    raw[0, 6, 0] = 110.0  # nose y
    raw[0, 7, 0] = 0.95   # nose conf
    raw[0, 4, 1] = 0.05   # low-conf anchor ignored

    boxes, kpts = decode_pose_onnx(raw, frame_w=672, frame_h=384, input_w=672, input_h=384)
    assert len(boxes) == 1
    assert len(kpts) == 1
    assert kpts[0].shape == (17, 3)
    assert abs(boxes[0][0] - 276.0) < 1e-3
    assert abs(kpts[0][0, 1] - 110.0) < 1e-3

    # Verify real ONNXRuntime pose model file runs cleanly without Ultralytics
    pose_onnx = get_repo_root() / "models" / "onnx" / "pose_672x384.onnx"
    if pose_onnx.is_file():
        import onnxruntime as ort

        sess = ort.InferenceSession(str(pose_onnx), providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 384, 672), dtype=np.float32)})[0]
        b2, k2 = decode_pose_onnx(out, frame_w=672, frame_h=384, input_w=672, input_h=384)
        assert isinstance(b2, list) and isinstance(k2, list)


def test_yellow_daily_cap_and_optional_auth_and_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "cap_test.db"
    db = EventDatabase(db_path=db_file, media_root=tmp_path / "events")
    for idx in range(3):
        db.insert_event(_make_sample_event(f"EVT-20261227-CAM01-{idx + 1:04d}", level="YELLOW_REVIEW"))
    db.insert_event(_make_sample_event("EVT-20261227-CAM01-0099", level="RED_CONFIRMED"))
    assert db.count_events_today("YELLOW_REVIEW") == 3
    assert db.count_events_today("RED_CONFIRMED") == 1
    assert db.count_events_today() == 4

    # Test optional Bearer auth token + Permissions-Policy header
    monkeypatch.setenv("CHILDWATCH_AUTH_TOKEN", "test-secret-lan-token-1234567890")
    rel_db = f"runtime/test_auth_{tmp_path.name}.db"
    app = create_app(db_path_override=rel_db)
    try:
        with TestClient(app) as client:
            # /health stays accessible for systemd/Docker healthchecks
            h_res = client.get("/health")
            assert h_res.status_code == 200
            assert "microphone=()" in h_res.headers.get("permissions-policy", "")

            # /api/* blocked without valid token
            unauth = client.get("/api/v1/events")
            assert unauth.status_code == 401

            # /api/* succeeds with valid Bearer token
            authed = client.get(
                "/api/v1/events",
                headers={"Authorization": "Bearer test-secret-lan-token-1234567890"},
            )
            assert authed.status_code == 200
    finally:
        db_file = get_repo_root() / rel_db
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_file}{suffix}").unlink(missing_ok=True)


def test_jetson_deploy_pack_files_complete() -> None:
    root = get_repo_root()
    expected = [
        root / "deploy" / "jetson" / "mediamtx.yml",
        root / "deploy" / "jetson" / "02_build_trt_engines.sh",
        root / "deploy" / "jetson" / "install_jetson.sh",
        root / "deploy" / "jetson" / "verify_jetson_live.sh",
        root / "deploy" / "jetson" / "requirements-jetson.txt",
        root / "deploy" / "jetson" / "env.example",
        root / "deploy" / "jetson" / "README.md",
        root / "deploy" / "jetson" / "ntfy" / "server.yml",
        root / "deploy" / "jetson" / "systemd" / "ntfy.service",
        root / "deploy" / "jetson" / "systemd" / "mediamtx.service",
        root / "deploy" / "jetson" / "systemd" / "safecam.service",
        root / "frontend" / "public" / "manifest.webmanifest",
    ]
    for path in expected:
        assert path.is_file(), f"Missing required Jetson/PWA deployment file: {path}"

    pyproject_text = (root / "backend" / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.10"' in pyproject_text
    assert "platform_machine != 'aarch64'" in pyproject_text


def test_nvdec_gstreamer_pipeline_and_injection_guard() -> None:
    pipe = build_nvdec_gstreamer_pipeline("rtsp://127.0.0.1:8554/cam1", width=672, height=384)
    assert "nvv4l2decoder" in pipe
    assert "width=672,height=384" in pipe
    assert "protocols=tcp" in pipe

    for bad_uri in (
        "http://127.0.0.1:8554/cam1",
        "rtsp://127.0.0.1:8554/cam1 ! fakesink",
        "rtsp://127.0.0.1:8554/cam1\n! sh",
    ):
        with pytest.raises(ValueError):
            build_nvdec_gstreamer_pipeline(bad_uri)


def test_lan_ntfy_attaches_blurred_keyframe_and_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHILDWATCH_PUBLIC_URL", "http://192.168.1.100:8000")
    monkeypatch.setenv("CHILDWATCH_NTFY_URL", "http://127.0.0.1:8090/childwatch-cam01")
    monkeypatch.delenv("CHILDWATCH_AUTH_TOKEN", raising=False)

    notifier = AlertNotifier()
    ev = _make_sample_event("EVT-20261228-CAM01-0001", level="RED_CONFIRMED")
    ev.privacy.keyframes = ["/api/v1/events/EVT-20261228-CAM01-0001/keyframe/0"]

    headers = notifier._build_ntfy_headers("ChildWatch - Can xac minh", urgent=True, event=ev)
    assert headers["Priority"] == "high"
    assert headers["Click"] == "http://192.168.1.100:8000/events/"
    assert "http://192.168.1.100:8000/events/" in headers["Actions"]
    assert headers["Attach"] == "http://192.168.1.100:8000/api/v1/events/EVT-20261228-CAM01-0001/keyframe/0"
    assert headers["Filename"] == "EVT-20261228-CAM01-0001_blurred.jpg"


def test_tamper_offline_60s_emits_event_with_cooldown(tmp_path: Path) -> None:
    cfg, paths, mask = get_settings()
    db = EventDatabase(db_path=tmp_path / "tamper.db", media_root=tmp_path / "events")
    worker = CameraPipelineWorker(config=cfg, paths=paths, zone_mask=mask, db=db)

    # First unhealthy mark starts timer (no event yet)
    worker._maybe_emit_tamper_alert(100.0, tamper_ok=False)
    assert db.count_events() == 0

    # At +59s: still below 60s threshold
    worker._maybe_emit_tamper_alert(159.0, tamper_ok=False)
    assert db.count_events() == 0

    # At +61s: emits 1 tamper event
    worker._maybe_emit_tamper_alert(161.0, tamper_ok=False)
    assert db.count_events() == 1
    events = db.list_events(limit=5)
    assert events[0].event_kind == "tamper"
    assert events[0].level == "YELLOW_REVIEW"

    # At +120s (within 15-min cooldown): must NOT spam duplicate
    worker._maybe_emit_tamper_alert(220.0, tamper_ok=False)
    assert db.count_events() == 1

    # Recovery resets tamper timer
    worker._maybe_emit_tamper_alert(230.0, tamper_ok=True)
    assert worker._tamper_bad_since is None
