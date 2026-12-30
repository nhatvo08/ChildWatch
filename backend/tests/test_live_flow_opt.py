"""Dedicated verification suite for Block [6] — Chốt Phiếu & Live UI:
- Lazy PEP 562 `backend.app.main:app` (zero double model load on `from backend.app.main import create_app`)
  and clean `worker.backend.close()` on lifespan shutdown
- 3-phase `Access.login` / `Access.save` releasing `db._lock` during `scrypt` + atomic TOTP replay guard
- Non-blocking `POST /api/v1/stream/upload` offloaded via `asyncio.to_thread` + concurrent upload 409 cap
- Live client caps: MJPEG (429), WS /ws/live (1013 + shared telemetry JSON cache), WS /ws/private (4429 + audit)
- Non-blocking `_read_gpu_temp_c()` cache-first refresh when `nvidia-smi` is slow.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.ai import pipeline as pipeline_mod
from backend.app.api import stream as stream_api
from backend.app.core import access as access_mod
from backend.app.core.access import Account, otp_at
from backend.app.core.config import get_settings
from backend.app.core.models import (
    EventPrivacy,
    EventRecord,
    EventReview,
    EventScores,
    EventTimestamps,
)
from backend.app.main import create_app


def _make_temp_db_dir() -> Path:
    _, paths, _ = get_settings()
    tmp_dir = paths.runtime_dir / f"_tmp_b6_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir


def _dummy_event(event_id: str) -> EventRecord:
    now = "2026-12-30T06:00:00Z"
    return EventRecord(
        event_id=event_id,
        device_id="jetson_orin_nano_01",
        camera_id="cam_01",
        zone_type="hallway",
        level="YELLOW_REVIEW",
        event_kind="fight",
        message="Cần xác minh hành vi",
        scores=EventScores(
            dyad_gcn=0.45,
            videomae_small=0.55,
            fusion_score=0.56,
            co_walking_veto=False,
        ),
        timestamps=EventTimestamps(onset_utc=now, sent_utc=now),
        privacy=EventPrivacy(
            face_blur_method="YUNET_MIT_UNION_POSE_HEAD",
            face_blurred_ratio=1.0,
            clip_state="building_async",
            protected_media=False,
            auto_purge_days=30,
        ),
        review=EventReview(review_state="pending"),
    )


def test_lazy_main_app_no_double_load_and_lifespan_close() -> None:
    """Importing `create_app` must NOT eagerly load models; `main.app` loads once; lifespan closes Tier 2B worker."""
    script = r"""
from unittest.mock import patch
from fastapi import FastAPI
import backend.app.ai.pipeline as pmod

init_calls = []
orig_init = pmod._ModelBackend.__init__
def tracked_init(self, *args, **kwargs):
    init_calls.append(1)
    return orig_init(self, *args, **kwargs)

with patch.object(pmod._ModelBackend, "__init__", tracked_init):
    import backend.app.main as m
    from backend.app.main import create_app
    assert m._default_app is None, f"Expected _default_app=None on import, got {m._default_app}"
    assert len(init_calls) == 0, f"Expected 0 model loads on import, got {len(init_calls)}"
    a1 = m.app
    a2 = m.app
    assert isinstance(a1, FastAPI)
    assert a1 is a2
    assert len(init_calls) == 1, f"Expected exactly 1 model load via m.app, got {len(init_calls)}"
    a1.state.worker.backend.close()
print("LAZY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LAZY_OK" in proc.stdout

    tmp_dir = _make_temp_db_dir()
    try:
        app = create_app(db_path_override=str(tmp_dir / "events.db"))
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert app.state.worker.backend._tier2b_closed is False
        assert app.state.worker.backend._tier2b_closed is True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_scrypt_does_not_hold_db_lock_and_atomic_totp_replay_protection(monkeypatch) -> None:
    """`scrypt` runs outside db._lock (<0.08s insert_event during 0.25s derive) and blocks concurrent OTP replay."""
    tmp_dir = _make_temp_db_dir()
    secret = "C" * 32
    pwd = "strong-test-password-123"
    real_derive = access_mod.derive

    try:
        app = create_app(db_path_override=str(tmp_dir / "events.db"))
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1000)) as client:
            app.state.access.save(
                Account(username="admin", role="admin", password=pwd, totp_secret=secret)
            )

            # Part 1: Verify db.insert_event is NOT blocked while scrypt runs for 0.25s
            entered = threading.Event()

            def slow_derive(password: str, salt: str) -> str:
                entered.set()
                time.sleep(0.25)
                return real_derive(password, salt)

            monkeypatch.setattr(access_mod, "derive", slow_derive)
            step1 = int(time.time() // 30) - 1
            otp1 = otp_at(secret, step1)

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    client.post,
                    "/api/v1/auth/login",
                    json={"username": "admin", "password": pwd, "otp": otp1},
                )
                assert entered.wait(timeout=3.0), "derive() was not invoked"
                t0 = time.monotonic()
                app.state.db.insert_event(_dummy_event("evt_nonblock_01"))
                insert_dt = time.monotonic() - t0
                resp = fut.result(timeout=5.0)
                assert resp.status_code == 200
                assert insert_dt < 0.08, f"db.insert_event blocked by scrypt: {insert_dt:.3f}s"

            # Part 2: Concurrent replay of the EXACT SAME TOTP step -> exactly one 200 and one 401
            barrier = threading.Barrier(2, timeout=3.0)

            def synced_derive(password: str, salt: str) -> str:
                res = real_derive(password, salt)
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    pass
                return res

            monkeypatch.setattr(access_mod, "derive", synced_derive)
            step2 = int(time.time() // 30) + 1
            otp2 = otp_at(secret, step2)

            def do_login() -> int:
                r = client.post(
                    "/api/v1/auth/login",
                    json={"username": "admin", "password": pwd, "otp": otp2},
                )
                return r.status_code

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(do_login)
                f2 = pool.submit(do_login)
                statuses = sorted([f1.result(timeout=10.0), f2.result(timeout=10.0)])
            assert statuses == [200, 401], f"Expected exactly one 200 and one 401 on OTP replay, got {statuses}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_upload_offloaded_nonblocking_and_concurrent_upload_returns_409(monkeypatch) -> None:
    """Slow video probe during upload must not block /health, and a concurrent upload must receive 409."""
    tmp_dir = _make_temp_db_dir()
    uploaded_paths: list[Path] = []
    probe_started = threading.Event()

    def slow_probe(target: Path) -> bool:
        uploaded_paths.append(target)
        probe_started.set()
        time.sleep(0.25)
        return True

    monkeypatch.setattr(stream_api, "_probe_video_readable", slow_probe)

    async def _run() -> None:
        app = create_app(db_path_override=str(tmp_dir / "events.db"))
        try:
            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 1000))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as ac:
                t1 = asyncio.create_task(
                    ac.post(
                        "/api/v1/stream/upload",
                        files={"file": ("clip_one.mp4", b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024, "video/mp4")},
                    )
                )
                # Wait until Upload 1 enters slow_probe on the worker thread
                deadline = time.monotonic() + 3.0
                while not probe_started.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert probe_started.is_set(), "Upload 1 did not reach _probe_video_readable"

                # Event loop must remain responsive for /health while upload 1 is probing
                h0 = time.monotonic()
                health_resp = await ac.get("/health")
                health_dt = time.monotonic() - h0
                assert health_resp.status_code == 200
                assert health_dt < 0.12, f"/health was blocked by upload: {health_dt:.3f}s"

                # Concurrent second upload must be rejected with 409 Conflict immediately
                r2 = await ac.post(
                    "/api/v1/stream/upload",
                    files={"file": ("clip_two.mp4", b"\x00\x00\x00\x18ftypmp42" + b"1" * 1024, "video/mp4")},
                )
                assert r2.status_code == 409

                r1 = await t1
                assert r1.status_code == 200
        finally:
            app.state.worker.stop()
            app.state.worker.backend.close()

    try:
        asyncio.run(_run())
    finally:
        for p in uploaded_paths:
            p.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_live_client_caps_and_shared_telemetry_json_cache(monkeypatch) -> None:
    """Verify caps for MJPEG (429), WS /ws/live (1013 + shared cache), and WS /ws/private (4429 + audit)."""
    tmp_dir = _make_temp_db_dir()
    try:
        monkeypatch.setenv("CHILDWATCH_MAX_MJPEG_CLIENTS", "1")
        monkeypatch.setenv("CHILDWATCH_MAX_WS_LIVE_CLIENTS", "2")
        monkeypatch.setenv("CHILDWATCH_MAX_PRIVATE_CLIENTS", "1")

        app = create_app(db_path_override=str(tmp_dir / "events.db"))
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1000)) as client:
            worker = app.state.worker

            # 1. MJPEG cap = 1 -> 429 when full, 200 after release
            assert worker.try_register_mjpeg_client(1) is True
            try:
                resp_429 = client.get("/api/v1/stream/mjpeg?max_frames=1")
                assert resp_429.status_code == 429
            finally:
                worker.unregister_mjpeg_client()

            resp_200 = client.get("/api/v1/stream/mjpeg?max_frames=1")
            assert resp_200.status_code == 200
            assert worker.mjpeg_clients == 0

            # 2. WS /ws/live cap = 2 + Shared Telemetry JSON Cache (1 build for 2 simultaneous clients)
            telemetry_calls = 0
            orig_get_telemetry = worker.get_telemetry

            def counting_get_telemetry():
                nonlocal telemetry_calls
                telemetry_calls += 1
                return orig_get_telemetry()

            monkeypatch.setattr(worker, "get_telemetry", counting_get_telemetry)
            # Clear cache so the first client triggers build #1
            with worker._telemetry_cache_lock:
                worker._telemetry_cache_json = ""
                worker._telemetry_cache_ts = 0.0
                worker._telemetry_cache_sig = None

            with client.websocket_connect("/ws/live") as ws1:
                msg1 = json.loads(ws1.receive_text())
                assert "scene_state" in msg1
                with client.websocket_connect("/ws/live") as ws2:
                    msg2 = json.loads(ws2.receive_text())
                    assert msg2["timestamp_utc"] == msg1["timestamp_utc"]
                    assert telemetry_calls == 1, f"Expected shared cache (1 build), got {telemetry_calls}"

                    # 3rd client exceeds limit=2 -> closed with 1013
                    with pytest.raises(WebSocketDisconnect) as exc_info:
                        with client.websocket_connect("/ws/live") as ws3:
                            ws3.receive_text()
                    assert exc_info.value.code == 1013

            # After closing ws1 & ws2, a new client can connect again
            with client.websocket_connect("/ws/live") as ws_again:
                assert "timestamp_utc" in json.loads(ws_again.receive_text())

        # 3. WS /ws/private cap = 1 -> 4429 + audit 'private_denied' with result='limit'
        tmp_dir_priv = _make_temp_db_dir()
        try:
            app_priv = create_app(db_path_override=str(tmp_dir_priv / "events.db"))
            secret = "D" * 32
            pwd = "private-admin-password-123"
            with TestClient(app_priv, base_url="https://localhost", client=("127.0.0.1", 1000)) as pclient:
                app_priv.state.access.save(
                    Account(username="admin", role="admin", password=pwd, totp_secret=secret, clear_live=True)
                )
                step = int(time.time() // 30)
                login_resp = pclient.post(
                    "/api/v1/auth/login",
                    json={"username": "admin", "password": pwd, "otp": otp_at(secret, step - 1)},
                )
                assert login_resp.status_code == 200

                w = app_priv.state.worker
                w._running = True
                w._source_type = "rtsp"
                sentinel = object()
                with w._frame_lock:
                    w.private_clients.add(sentinel)
                try:
                    with pytest.raises(WebSocketDisconnect) as priv_exc:
                        with pclient.websocket_connect(
                            "wss://localhost/ws/private",
                            headers={"origin": "https://localhost"},
                        ) as pws:
                            pws.send_json(
                                {
                                    "reason": "Kiểm tra sự cố khẩn",
                                    "password": pwd,
                                    "otp": otp_at(secret, step),
                                }
                            )
                            pws.receive_json()
                    assert priv_exc.value.code == 4429
                finally:
                    with w._frame_lock:
                        w.private_clients.discard(sentinel)
                    w._running = False

                audit_resp = pclient.get("/api/v1/audit?limit=20")
                assert audit_resp.status_code == 200
                entries = audit_resp.json()["entries"]
                assert any(
                    e["action"] == "private_denied" and e["result"] == "limit"
                    for e in entries
                ), f"Expected private_denied/limit in audit entries, got {entries}"
        finally:
            shutil.rmtree(tmp_dir_priv, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_read_gpu_temp_nonblocking_when_nvidia_smi_is_slow(monkeypatch) -> None:
    """When nvidia-smi takes 0.30s on non-Jetson dev host, _read_gpu_temp_c() must return cached value in <0.05s."""
    done = threading.Event()

    class _FakeProc:
        returncode = 0
        stdout = "58\n"

    def slow_run(*args, **kwargs):
        time.sleep(0.30)
        done.set()
        return _FakeProc()

    orig_is_file = Path.is_file

    def fake_is_file(self: Path) -> bool:
        if "thermal_zone0" in str(self):
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", fake_is_file)
    monkeypatch.setattr(pipeline_mod.subprocess, "run", slow_run)

    with pipeline_mod._GPU_TEMP_LOCK:
        saved_ts = pipeline_mod._GPU_TEMP_LAST_TS
        saved_cached = pipeline_mod._GPU_TEMP_CACHED
        saved_refreshing = pipeline_mod._GPU_TEMP_REFRESHING
        pipeline_mod._GPU_TEMP_LAST_TS = 0.0
        pipeline_mod._GPU_TEMP_CACHED = 51.5
        pipeline_mod._GPU_TEMP_REFRESHING = False

    try:
        t0 = time.monotonic()
        val = pipeline_mod._read_gpu_temp_c()
        dt = time.monotonic() - t0
        assert val == 51.5
        assert dt < 0.05, f"_read_gpu_temp_c() blocked caller for {dt:.3f}s"

        assert done.wait(timeout=2.0), "Background nvidia-smi refresh did not complete"
        # Wait briefly for finally block to publish refreshed cache
        deadline = time.monotonic() + 1.0
        while pipeline_mod._GPU_TEMP_REFRESHING and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pipeline_mod._read_gpu_temp_c() == 58.0
    finally:
        done.wait(timeout=2.0)
        with pipeline_mod._GPU_TEMP_LOCK:
            pipeline_mod._GPU_TEMP_LAST_TS = saved_ts
            pipeline_mod._GPU_TEMP_CACHED = saved_cached
            pipeline_mod._GPU_TEMP_REFRESHING = saved_refreshing
