"""Comprehensive tests for EPIC-04a: Stream, WS /ws/live, Events, Keyframes <150KB, MP4 & SQLite."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_repo_root
from backend.app.core.models import EventScores
from backend.app.main import create_app


def _make_synthetic_video(path: Path, frames: int = 24) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (672, 384))
    for i in range(frames):
        img = np.full((384, 672, 3), 30, dtype=np.uint8)
        # Alternating high-contrast moving rectangles
        x = (i * 25) % 500
        cv2.rectangle(img, (x, 80), (x + 120, 320), (220, 180, 120), -1)
        cv2.circle(img, (x + 60, 120), 28, (240, 200, 180), -1)
        writer.write(img)
    writer.release()


@pytest.fixture()
def test_client(tmp_path: Path):
    repo = get_repo_root()
    test_runtime_dir = repo / "runtime" / f"pytest_ep4a_{int(time.time() * 1000)}"
    test_runtime_dir.mkdir(parents=True, exist_ok=True)
    db_rel = str((test_runtime_dir / "events_test.db").relative_to(repo))
    app = create_app(db_path_override=db_rel)
    try:
        with TestClient(app) as client:
            yield client, app, test_runtime_dir
    finally:
        import shutil

        shutil.rmtree(test_runtime_dir, ignore_errors=True)


def test_stream_lifecycle_mjpeg_samples_and_ws(test_client) -> None:
    client, app, test_dir = test_client
    video_path = test_dir / "synth_fight.mp4"
    _make_synthetic_video(video_path)
    rel_video = str(video_path.relative_to(get_repo_root())).replace("\\", "/")

    # Path traversal rejected
    bad = client.post(
        "/api/v1/stream/start",
        json={
            "source_type": "video_file",
            "source_uri": "../../Windows/win.ini",
            "anonymize_faces": True,
            "fall_channel_enabled": True,
        },
    )
    assert bad.status_code == 400

    # Start valid local video_file
    resp = client.post(
        "/api/v1/stream/start",
        json={
            "source_type": "video_file",
            "source_uri": rel_video,
            "anonymize_faces": True,
            "fall_channel_enabled": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["stream_running"] is True
    assert body["source_type"] == "video_file"

    time.sleep(0.4)

    # MJPEG stream returns valid multipart JPEG bytes
    mjpeg = client.get("/api/v1/stream/mjpeg?max_frames=2")
    assert mjpeg.status_code == 200
    assert "multipart/x-mixed-replace" in mjpeg.headers["content-type"]
    assert b"--frame" in mjpeg.content and b"image/jpeg" in mjpeg.content

    # WS /ws/live returns Schema 2 telemetry frame
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["stream_running"] is True
        assert msg["source_type"] == "video_file"
        assert "device_health" in msg
        assert msg["device_health"]["ram_total_mb"] > 0

    # Samples endpoint responds cleanly
    samples = client.get("/api/v1/stream/samples")
    assert samples.status_code == 200
    assert "samples" in samples.json()

    # Upload invalid file type rejected
    bad_up = client.post(
        "/api/v1/stream/upload",
        files={"file": ("evil.exe", b"not-a-video", "application/octet-stream")},
    )
    assert bad_up.status_code == 400

    # Upload valid local MP4 succeeds and appears in samples
    up_resp = client.post(
        "/api/v1/stream/upload",
        files={"file": ("teacher_test.mp4", video_path.read_bytes(), "video/mp4")},
    )
    assert up_resp.status_code == 200
    up_data = up_resp.json()
    assert up_data["category"] == "upload"
    assert up_data["path"].startswith("runtime/demo_clips/uploads/")
    uploaded_file = get_repo_root() / up_data["path"]
    assert uploaded_file.is_file()
    uploaded_file.unlink(missing_ok=True)

    # Stop stream
    stop_res = client.post("/api/v1/stream/stop")
    assert stop_res.status_code == 200
    assert stop_res.json()["stream_running"] is False


def test_events_fast_path_keyframes_async_mp4_review_and_purge(test_client) -> None:
    client, app, _ = test_client
    worker = app.state.worker
    db = app.state.db

    # Populate blurred ring buffer directly and emit a Fast-Path event
    for idx in range(6 * worker.config.camera.fps):
        fr = np.full((384, 672, 3), 40 + idx * 2, dtype=np.uint8)
        worker._blurred_ring.append(fr)

    evt = worker._emit_event(
        level="RED_CONFIRMED",
        event_kind="fight",
        scores=EventScores(
            dyad_gcn=0.86,
            videomae_small=0.89,
            fusion_score=0.88,
            co_walking_veto=False,
        ),
        face_blurred_ratio=0.98,
        onset_iso="2026-12-26T07:15:10.120Z",
    )

    # 1. GET /api/v1/events returns Schema 1 v2.0
    listed = client.get("/api/v1/events?level=RED_CONFIRMED&limit=10")
    assert listed.status_code == 200
    items = listed.json()
    assert len(items) == 1
    assert items[0]["schema_version"] == "2.0"
    assert items[0]["type"] == "event.created"
    assert items[0]["event_id"] == evt.event_id
    assert len(items[0]["privacy"]["keyframes"]) == 3

    # 2. All 3 keyframes exist, are valid JPEG, and strictly < 150 KB
    for idx in (0, 1, 2):
        kf = client.get(f"/api/v1/events/{evt.event_id}/keyframe/{idx}")
        assert kf.status_code == 200
        assert kf.headers["content-type"] == "image/jpeg"
        assert 100 < len(kf.content) < 150_000

    # Invalid keyframe index rejected
    assert client.get(f"/api/v1/events/{evt.event_id}/keyframe/5").status_code == 400

    # 3. Wait up to 10s for Async MP4 6s worker to finish encoding
    clip_ready = False
    for _ in range(40):
        rec = db.get_event(evt.event_id)
        if rec and rec.privacy.clip_state == "ready":
            clip_ready = True
            break
        time.sleep(0.25)
    assert clip_ready is True

    clip_resp = client.get(f"/api/v1/events/{evt.event_id}/clip")
    assert clip_resp.status_code == 200
    assert clip_resp.headers["content-type"] == "video/mp4"
    assert len(clip_resp.content) > 256

    # 4. POST /api/v1/events/{id}/review updates SQLite, worker._latest_event, summary, and feedback_labels.jsonl
    rev = client.post(
        f"/api/v1/events/{evt.event_id}/review",
        json={"review_state": "confirmed_violence", "note": "Giám thị xác nhận"},
    )
    assert rev.status_code == 200
    rev_body = rev.json()
    assert rev_body["review"]["review_state"] == "confirmed_violence"
    assert rev_body["review"]["training_label"] == "fight"

    # Worker in-memory latest_event stays synchronized (no stale WS overwrite)
    tel_after = worker.get_telemetry()
    assert tel_after.latest_event is not None
    assert tel_after.latest_event.review.review_state == "confirmed_violence"

    # Summary endpoint + feedback_labels.jsonl reflect reviewed event
    sum_resp = client.get("/api/v1/events/summary")
    assert sum_resp.status_code == 200
    sum_data = sum_resp.json()
    assert sum_data["confirmed_violence"] == 1
    assert sum_data["feedback_file_exists"] is True

    # Next sequence survives restart without overwriting existing event_id
    prefix = evt.event_id.rsplit("-", 1)[0] + "-"
    assert db.next_sequence_for_prefix(prefix) > 1

    # 5. Auto-purge 30 days deletes old events & media safely
    old_evt = evt.model_copy(update={"event_id": "EVT-20250101-CAM1-9999"})
    db.insert_event(old_evt, created_epoch=time.time() - 35 * 86400)
    purged = db.purge_expired(days=30)
    assert purged == 1
    assert db.get_event("EVT-20250101-CAM1-9999") is None
    assert db.get_event(evt.event_id) is not None
