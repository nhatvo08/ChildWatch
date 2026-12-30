"""Offline LAN regression cases. No sockets, external topics or production accounts required."""
import hashlib
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.app.api.operations import pending_alerts
from backend.app.api.training import audit_status
from backend.app.core import delivery
from backend.app.core.access import Access
from backend.app.core.db import EventDatabase
from backend.app.core.lan import topic_url
from backend.tests.test_jetson_readiness import _make_sample_event


NOW = datetime(2026, 12, 29, 2, tzinfo=timezone.utc).timestamp()
HOST = "https://192.168.20.11"


@pytest.fixture
def shift(tmp_path, monkeypatch):
    for key in ("URL", "USER_one", "USER_two", "TECH_URL", "BOARD_URL"):
        monkeypatch.delenv("CHILDWATCH_NTFY_" + key, raising=False)
    db = EventDatabase(tmp_path / "lan.sqlite", tmp_path / "events")
    Access(db)
    with db.tx() as c:
        c.executemany(
            "INSERT INTO accounts(username, role, enabled, camera_access) VALUES(?,'operator',1,1)",
            [("one",), ("two",)],
        )
        c.execute("INSERT INTO duty VALUES (1,?,?,'one','two')", (NOW - 10, NOW + 3600))
    return db


def send_at(db, seconds):
    messages = []

    def receive(who, msg, eid):
        messages.append((who, msg))
        return bool(topic_url(who))

    delivery.flush(db, NOW + seconds, receive)
    return messages


@pytest.mark.parametrize("same", [True, False])
def test_shift_channels_and_deadline(shift, monkeypatch, same):
    monkeypatch.setenv("CHILDWATCH_NTFY_USER_one", HOST + "/one")
    monkeypatch.setenv("CHILDWATCH_NTFY_USER_two", HOST + (":443/one/" if same else "/two"))
    shift.insert_event(_make_sample_event("EVENT01", "RED_CONFIRMED"), NOW)
    assert [who for who, _ in send_at(shift, 0)] == ["user:one"]
    delivery.schedule(shift, NOW + 59)
    assert not send_at(shift, 59)
    delivery.schedule(shift, NOW + 60)
    expected = ["user:one"] if same else ["user:one", "user:two"]
    assert [who for who, _ in send_at(shift, 60)] == expected
    assert shift.get_event("EVENT01").review.escalated == (not same)
    delivery.schedule(shift, NOW + 65)
    assert not send_at(shift, 65)


def test_desk_fallback_and_revocation(shift, monkeypatch):
    monkeypatch.setenv("CHILDWATCH_NTFY_URL", HOST + "/desk")
    monkeypatch.setenv("CHILDWATCH_NTFY_USER_one", "http://192.168.20.11/invalid")
    shift.insert_event(_make_sample_event("EVENT02", "RED_CONFIRMED"), NOW)
    assert [u for u, _ in send_at(shift, 0)] == ["desk"]
    with shift.tx() as c:
        assert c.execute("SELECT 1 FROM history WHERE action='fallback'").fetchone()
        c.execute("UPDATE accounts SET camera_access=0 WHERE username='one'")
    monkeypatch.setenv("CHILDWATCH_NTFY_USER_one", HOST + "/one")
    delivery.schedule(shift, NOW + 60)
    assert [u for u, _ in send_at(shift, 60)] == ["desk"]


def test_retry_and_ack_cancel(shift, monkeypatch):
    for eid in ("EVENT03", "EVENT04"):
        shift.insert_event(_make_sample_event(eid, "RED_CONFIRMED"), NOW)
    assert len(send_at(shift, 0)) == 2
    shift.update_review("EVENT03", "acknowledged", actor="one")
    monkeypatch.setenv("CHILDWATCH_NTFY_USER_one", HOST + "/one")
    assert not send_at(shift, 4)
    [(user, msg)] = send_at(shift, 5)
    assert user == "user:one" and "Gửi bù" in msg and "EVENT04" in msg
    assert not send_at(shift, 10)


def test_snapshot_privacy_and_quiet_mode(shift):
    state = SimpleNamespace(db=shift, config=SimpleNamespace(device=SimpleNamespace(shadow_mode=False)))
    req = SimpleNamespace(app=SimpleNamespace(state=state))
    for eid in ["live", "acked", "manual", "yellow", "demo", "muted", "tech"]:
        e = _make_sample_event(eid, "YELLOW_REVIEW" if eid == "yellow" else "RED_CONFIRMED")
        if eid == "tech":
            e.event_kind = "tamper"
        if eid == "manual":
            e.origin = "manual"
        e.shadow_mode = eid == "muted"
        e.is_demo = eid == "demo"
        shift.insert_event(e, NOW)
    shift.update_review("acked", "acknowledged", actor="one")
    rows = pending_alerts(req)
    assert [r["event_id"] for r in rows] == ["tech", "live"]
    assert set(rows[0]) == {"event_id", "event_kind", "zone_name", "onset_utc"}
    state.config.device.shadow_mode = True
    assert [r["event_id"] for r in pending_alerts(req)] == ["tech"]
    delivery.schedule(shift, NOW + 61, quiet=True)
    assert [who for who, _ in send_at(shift, 61)] == ["tech"]


def test_text_only_and_internal_link(monkeypatch):
    monkeypatch.setenv("CHILDWATCH_PUBLIC_URL", HOST)
    monkeypatch.setenv("CHILDWATCH_NTFY_URL", HOST + ":8443/desk")
    monkeypatch.setenv("CHILDWATCH_NTFY_TOKEN", "fixture")
    opener = MagicMock()
    opener.open.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(delivery.urllib.request, "build_opener", lambda *_: opener)
    assert delivery.deliver("desk", "Thử", "EVENT05")
    req = opener.open.call_args.args[0]
    assert req.full_url == HOST + ":8443/desk"
    assert req.get_header("Click") == HOST + "/events/?id=EVENT05"
    assert req.get_header("Authorization") == "Bearer fixture"
    assert req.data.decode() == "Thử" and not req.has_header("Attach")
    monkeypatch.setenv("CHILDWATCH_NTFY_URL", "https://example.org/desk")
    assert not delivery.deliver("desk", "Thử", "EVENT05")
    opener.open.assert_called_once()


def test_audit_requires_matching_split_and_hash():
    clips = [dict(split=s, source_stem=s, relative_path=s, sha256=str(i) * 64, label=1)
             for i, s in enumerate(("train", "val", "locked_test"))]
    manifest = dict(schema_version="2.0", clips=clips, split_counts={c["split"]: {"total": 1} for c in clips})
    assert audit_status(manifest) == "unknown"
    manifest["leakage_audit"] = dict.fromkeys(
        ("train_val_stem", "train_test_stem", "val_test_stem", "train_test_sha256",
         "val_test_sha256", "total_leakage"), 0)
    assert audit_status(manifest) == "unknown"
    manifest["locked_test_sha256"] = hashlib.sha256(("locked_test|" + "2" * 64 + "|1\n").encode()).hexdigest()
    assert audit_status(manifest) == "verified"
    clips[1]["sha256"] = "0" * 64
    assert audit_status(manifest) == "overlap"
