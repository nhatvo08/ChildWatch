"""One-camera access, escalation, hand-off and retention, with isolated transports."""

import time
from uuid import uuid4

from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.core.access import otp_at, Access
from backend.app.core.db import EventDatabase
from backend.app.core.delivery import schedule, flush, lan_url
from backend.app.api.operations import iso
from backend.tests.test_jetson_readiness import _make_sample_event


def test_session_roles_duty_and_manual_review(monkeypatch):
    secret = "A" * 32
    pwd = "temporary in test"
    monkeypatch.setenv("CHILDWATCH_ADMIN_PASSWORD", pwd)
    monkeypatch.setenv("CHILDWATCH_ADMIN_TOTP", secret)
    app = create_app(db_path_override=f"runtime/{uuid4().hex}/db.sqlite")
    base = "/api/v1"
    with TestClient(app) as admin, TestClient(app, raise_server_exceptions=True) as user:

        def login(who):
            return user.post(base + "/auth/login", json={"username": who, "password": pwd})

        assert user.get(base + "/events").status_code == 401
        assert (
            admin.post(base + "/auth/login", json={"username": "admin", "password": pwd}).status_code == 401
        )
        credentials = dict(username="admin", password=pwd, otp=otp_at(secret, int(time.time() // 30)))
        assert admin.post(base + "/auth/login", json=credentials).status_code == 200
        assert user.post(base + "/auth/login", json=credentials).status_code == 401
        for name in ("one", "two", "boss"):
            r = admin.post(
                base + "/auth/users",
                json=dict(
                    username=name,
                    role="board" if name == "boss" else "operator",
                    camera_access=name != "boss",
                    password=pwd,
                ),
            )
            assert r.status_code == 200 and pwd not in r.text
        now = time.time()
        payload = dict(starts_at=iso(now - 1), ends_at=iso(now + 120), primary="one", backup="two")
        assert admin.post(base + "/duty", json=payload).status_code == 200
        assert admin.post(base + "/duty", json=payload).status_code == 409
        monkeypatch.setenv("CHILDWATCH_NTFY_URL", "https://10.20.30.40/desk")
        monkeypatch.setenv("CHILDWATCH_NTFY_USER_one", "https://10.20.30.40/solo")
        monkeypatch.delenv("CHILDWATCH_NTFY_USER_two", raising=False)
        routes = admin.get(base + "/duty/channels")
        assert "10.20" not in routes.text and "solo" not in routes.text
        assert routes.json()["channels"]["one"]["route"] == "personal"
        assert routes.json()["channels"]["two"]["route"] == "desk"
        monkeypatch.setenv("CHILDWATCH_SCHOOL_MODE", "1")
        assert not any(admin.get(base + "/auth/me").json()["capabilities"].values())
        for path in ("/notifications/test", "/stream/upload", "/training/jobs"):
            assert admin.post(base + path, json={}).status_code == 403
        monkeypatch.delenv("CHILDWATCH_SCHOOL_MODE")
        assert login("one").json()["lan_route"] == "personal"
        assert user.get(base + "/duty/channels").status_code == 403
        assert user.get(base + "/events/alerts").json() == []
        assert user.get(base + "/auth/users").status_code == 403
        assert user.get(base + "/reports").status_code == 403
        incident = user.post(
            base + "/events/missed", json=dict(onset_utc=iso(now), event_kind="fight", note="test")
        )
        assert incident.is_success
        eid = incident.json()["event_id"]
        uri = base + "/events/" + eid + "/review"
        assert user.post(uri, json=dict(review_state="acknowledged")).json()["review"]["ack_by"] == "one"
        assert user.get(base + "/events/page?state=open").json()["total"] == 1
        assert user.post(uri, json=dict(review_state="uncertain", related=True)).is_success
        final = dict(review_state="confirmed_violence", verified_kind="fall")
        assert user.post(uri, json=final).status_code == 409
        assert login("two").is_success
        assert user.post(uri, json=final).json()["review"]["training_label"] == "fall"
        assert user.get(base + "/events/page?kind=fall&state=closed&report=true").json()["total"] == 1
        assert login("boss").is_success
        assert user.get(base + "/events/alerts").status_code == 403
        assert user.get(base + "/reports").json()["rows"][0]["missed"] == 1
        assert user.get(base + "/events").status_code == 403
        assert admin.post(uri, json=dict(review_state="false_positive", note="trùng")).is_success
        assert admin.get(base + "/reports").json()["rows"][0]["missed"] == 0
        assert admin.post(
            base + "/auth/users", json=dict(username="boss", role="board", enabled=False)
        ).is_success
        assert user.get(base + "/reports").status_code == 401
        assert admin.get(base + "/audit").json()["valid"]
        assert admin.post(base + "/auth/logout", json={}).is_success
        assert admin.get(base + "/auth/users").status_code == 401


def test_durable_delivery_and_retention(tmp_path):
    db = EventDatabase(tmp_path / "db", tmp_path / "events")
    Access(db)
    now = time.time()
    for name in ["live", "demo", "quiet", "tech"]:
        e = _make_sample_event(name, "RED_CONFIRMED")
        e.is_demo = name == "demo"
        e.shadow_mode = name == "quiet"
        if name == "tech":
            e.event_kind = "tamper"
        db.insert_event(e, now)
    schedule(db, now + 61)
    schedule(db, now + 62)
    received = []

    def send(user, msg, eid):
        if eid:
            received.append((user, msg, eid))
        return False

    flush(db, now + 62, send)
    # With no shift, the initial alert still waiting subsumes both desk reminders.
    assert len(received) == 2
    assert {e[2] for e in received} == {"live", "tech"}
    assert not db.get_event("live").review.escalated
    db.update_review("live", "acknowledged")
    received.clear()
    flush(db, now + 72, send)
    assert len(received) == 1 and "Gửi bù" in received[0][1]
    assert not lan_url("https://example.com/x")
    assert lan_url("https://10.20.30.1/x")
    assert db.purge_expired(30, now + 31 * 86400) == 4
    with db.tx() as c:
        assert not c.execute("SELECT 1 FROM history WHERE event_id='live'").fetchone()
    assert not (tmp_path / "feedback_labels.jsonl").read_text()
