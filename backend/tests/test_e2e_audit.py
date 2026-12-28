"""E2E audit tests for ChildWatch (EPIC-05 + EPIC-06):
1. Zero technical jargon / model names / raw enums / API paths in '/' and '/events' UI source.
2. FastAPI static serving of '/', '/events/', '/training/' from frontend/out/.
3. Clean Jetson runtime packaging without training/datasets/node_modules/.venv.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_repo_root
from backend.app.main import create_app

FORBIDDEN_UI_TERMS: tuple[str, ...] = (
    "yolo",
    "dyadgcn",
    "videomae",
    "yunet",
    "onnx",
    "tensorrt",
    "tier 0",
    "tier 1",
    "tier 2",
    "tier 3",
    "fps",
    "gpu",
    "vram",
    "/api/",
    "red_confirmed",
    "yellow_review",
    "play_vetoed",
    "yellow_watch",
)


def test_zero_tech_jargon_in_operator_pages() -> None:
    root = get_repo_root()
    operator_files = [
        root / "frontend" / "src" / "app" / "page.tsx",
        root / "frontend" / "src" / "app" / "events" / "page.tsx",
        root / "frontend" / "src" / "components" / "AppShell.tsx",
    ]
    violations: list[str] = []
    for path in operator_files:
        assert path.is_file(), f"Missing operator UI file: {path}"
        content = path.read_text(encoding="utf-8")
        lowered = content.lower()
        for term in FORBIDDEN_UI_TERMS:
            if term in lowered:
                violations.append(f"{path.name}: contains forbidden term '{term}'")
    assert violations == [], f"Operator UI jargon violations: {violations}"


def test_fastapi_serves_all_three_static_pages() -> None:
    root = get_repo_root()
    out_index = root / "frontend" / "out" / "index.html"
    if not out_index.is_file():
        return  # Skip only before frontend static export is built

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["frontend_out_mounted"] is True

        for route in ("/", "/events/", "/training/", "/accounts/", "/reports/"):
            resp = client.get(route)
            assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"
            assert "text/html" in resp.headers.get("content-type", "")


def test_jetson_packager_excludes_dev_and_training_dirs(tmp_path: Path) -> None:
    import sys

    root = get_repo_root()
    deploy_dir = root / "deploy" / "jetson"
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))

    import package_for_jetson  # type: ignore[import-not-found]

    manifest = package_for_jetson.build_bundle(tmp_path)
    archive = tmp_path / "childwatch_jetson_runtime.tar.gz"
    sums = tmp_path / "SHA256SUMS"
    assert archive.is_file() and sums.is_file()
    assert manifest["file_count"] > 0

    with tarfile.open(archive, "r:gz") as tf:
        names = tf.getnames()
    for route in ("accounts", "reports", "training", "events"):
        assert f"childwatch-runtime/frontend/out/{route}/index.html" in names
    for name in names:
        assert not name.startswith("childwatch-runtime/training/")
        assert "/backend/training/" not in name
        assert "/.env" not in name
        assert "/datasets/" not in name
        assert "node_modules" not in name
        assert ".venv" not in name
        assert "/checkpoints/" not in name
        assert "_legacy_archive" not in name


def test_real_demo_clips_dual_stream_e2e() -> None:
    """Run 1 real fight demo clip and 1 real playful demo clip through FastAPI live stream."""
    import time

    root = get_repo_root()
    demo_dir = root / "runtime" / "demo_clips"
    fight_clip = demo_dir / "demo_fight_01.mp4"
    playful_clip = demo_dir / "demo_playful_01.mp4"
    if not (fight_clip.is_file() and playful_clip.is_file()):
        return

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["inference_pack_ready"]["onnx"] is True
        assert health["pipeline_mode"] == "dual_stream_onnx"

        for clip_path in (fight_clip, playful_clip):
            rel = str(clip_path.relative_to(root)).replace("\\", "/")
            r_start = client.post(
                "/api/v1/stream/start",
                json={
                    "source_type": "video_file",
                    "source_uri": rel,
                    "anonymize_faces": True,
                    "fall_channel_enabled": True,
                },
            )
            assert r_start.status_code == 200
            assert r_start.json()["stream_running"] is True
            assert r_start.json()["mode"] == "dual_stream_onnx"

            time.sleep(0.8)
            mjpeg = client.get("/api/v1/stream/mjpeg?max_frames=2")
            assert mjpeg.status_code == 200
            assert b"--frame" in mjpeg.content and b"image/jpeg" in mjpeg.content

            with client.websocket_connect("/ws/live") as ws:
                frame = ws.receive_json()
                assert frame["stream_running"] is True
                assert frame["source_type"] == "video_file"

            r_stop = client.post("/api/v1/stream/stop")
            assert r_stop.status_code == 200
            assert r_stop.json()["stream_running"] is False
