import time
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.api import stream
from backend.app.core.access import Account, otp_at
from backend.app.main import create_app


def test_private_live_is_separate_and_revoked(monkeypatch):
    secret, pwd = "B" * 32, "temporary for test"
    app = create_app(db_path_override=f"runtime/{uuid4().hex}/db.sqlite")
    address = "https://localhost"
    with TestClient(app, base_url=address, client=("127.0.0.1", 1000)) as client:
        access = app.state.access
        w = app.state.worker

        def connect(url="wss://localhost/ws/private", origin=address):
            return client.websocket_connect(url, headers={"origin": origin})

        def denied(*args, **kwargs):
            with pytest.raises(WebSocketDisconnect):
                with connect(*args, **kwargs) as ws:
                    ws.receive_json()

        denied()
        data = dict(username="admin", role="admin", password=pwd, totp_secret=secret)
        access.save(Account(**data, clear_live=True))
        step = int(time.time() // 30)
        otp = otp_at(secret,step-1)
        login = dict(username="admin",password=pwd,otp=otp)
        assert client.post("/api/v1/auth/login",json=login).is_success
        denied("ws://localhost/ws/private")
        denied(origin="https://other")
        assert client.post("/api/v1/auth/users",json=dict(data,role="board",clear_live=True)).status_code == 422
        auth = dict(password=pwd,otp=otp,reason="Kiểm tra cảnh báo")
        w._running, w._source_type = True, "webcam"
        shared = w.get_latest_jpeg()
        with connect() as ws:
            ws.send_json(auth)
            assert ws.receive()["code"] == 4401
        # A synthetic checkerboard in the private slot must not appear in any saved frame.
        raw = np.repeat((((np.indices((64,96)).sum(0)%2)*255).astype(np.uint8))[:,:,None],3,axis=2)
        def fail_detection(_):
            raise RuntimeError("synthetic detector fault")
        monkeypatch.setattr(w.privacy_blur, "detect_yunet_faces", fail_detection)
        protected = w.privacy_blur.blur_frame(raw).frame
        with connect() as private, client.websocket_connect("wss://localhost/ws/live") as other:
            private.send_json(dict(auth,otp=otp_at(secret,step)))
            assert 290 < private.receive_json()["expires_at"] - time.time() <= 300
            w.publish_private(raw)
            frame = cv2.imdecode(np.frombuffer(private.receive_bytes(), np.uint8), cv2.IMREAD_COLOR)
            assert frame.std() > 90 and protected.std() < 10
            assert w.get_latest_jpeg() == shared and not w.evidence.ring
            assert other.receive_json()["stream_running"]
            from backend.app.core.models import EventScores
            from backend.app.ai.pipeline import utc_now_iso
            w._blurred_ring.append(protected)
            w.config.device.shadow_mode = True
            for i in range(121):
                list(w.evidence.update(i/12,protected))
            event = w._emit_event("RED_CONFIRMED","fight",EventScores(
                dyad_gcn=1,videomae_small=1,fusion_score=1),1,utc_now_iso(),8)
            assert event.privacy.clip_state == "building_async"
            for i in range(121,181):
                for args in w.evidence.update(i/12,protected):
                    w._encode(*args)
            access.save(Account(**data,clear_live=False))
            assert private.receive()["code"] == 4403
        assert w.private_frame is None and not w.private_clients
        assert client.post("/api/v1/auth/login", json=dict(login,otp=otp_at(secret,step+1))).is_success
        denied()
        audit = client.get("/api/v1/audit")
        assert audit.json()["valid"] and pwd not in audit.text
        assert "private_start" in audit.text and "revoked" in audit.text
        folder = w.db.event_media_dir(event.event_id)
        assert len(list(folder.glob("*.jpg"))) == 3
        for path in folder.glob("*.jpg"):
            assert cv2.imread(str(path)).std() < 10
        for _ in range(100):
            if w.db.get_event(event.event_id).privacy.clip_state != "building_async":
                break
            time.sleep(.1)
        assert w.db.get_event(event.event_id).privacy.clip_state == "ready"
        cap = cv2.VideoCapture(str(folder/"clip.mp4"))
        for i in range(180):
            ok, saved = cap.read()
            assert ok and saved.std() < 10
        cap.release()


def test_private_expiry(monkeypatch):
    secret, pwd = "C" * 32, "temporary for test"
    app = create_app(db_path_override=f"runtime/{uuid4().hex}/db.sqlite")
    with TestClient(app,base_url="https://localhost",client=("127.0.0.1", 1000)) as client:
        app.state.access.save(Account(username="admin",role="admin",password=pwd,totp_secret=secret,clear_live=True))
        step = int(time.time() // 30)
        assert client.post("/api/v1/auth/login",json=dict(username="admin",password=pwd,otp=otp_at(secret,step))).is_success
        w = app.state.worker
        w._running, w._source_type = True, "rtsp"
        monkeypatch.setattr(stream,"PRIVATE_SECONDS",.12)
        with client.websocket_connect("wss://localhost/ws/private", headers={"origin":"https://localhost"}) as ws:
            ws.send_json(dict(password=pwd,otp=otp_at(secret,step+1),reason="Kiểm tra thời hạn"))
            assert "expires_at" in ws.receive_json()
            assert ws.receive()["code"] == 4408
        assert not w.private_clients
