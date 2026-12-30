from uuid import uuid4
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.core.adaptation import fit, improves


def test_learning_is_separate_grouped_and_fail_closed():
    rows = [dict(id=str((d, y)), day=d, x=[y], y=y, version="v1") for d in range(3) for y in [0, 1]]
    m = fit(rows, 1, None, "local")
    assert m["improved"] and m["candidate"]["recall"] == 1 and m["candidate"]["fpr"] == 0
    assert m["train"] == 4 and m["holdout"] == 2
    assert not improves(None, m["candidate"])
    assert not improves(m["baseline"], m["candidate"])
    with pytest.raises(ValueError):
        fit(rows, 2, None, "local")
    with pytest.raises(ValueError):
        fit(rows[:-1], 1, None, "local")


def test_camera_adaptation_gates():
    app = create_app(db_path_override=f"runtime/{uuid4().hex}/db.sqlite")
    url = "/api/v1/camera"
    with TestClient(app) as client:
        cp = app.state.worker.companion
        frame = np.zeros((100, 100), np.uint8)
        cp.observe(frame, [], 0, True)
        assert client.get(url).json()["pending"] == []
        policy = {"minimum": 3, "consent": True, "reference": ""}
        assert client.post(url + "/policy", json=policy).status_code == 422
        policy.update(reference="TEST-ONLY")
        assert client.post(url + "/policy", json=policy).is_success
        cp.observe(frame, [], 0, True)
        sample = client.get(url).json()["pending"][0]["id"]
        assert client.post(url + "/normal/" + sample + "?accept=true").is_success
        assert client.post(url + "/normal/" + sample + "?accept=true").status_code == 409

        def decide(action):
            return client.post(url + "/decision", json=dict(action=action, reason="test"))

        assert decide("train").status_code == 409
        assert decide("approve").status_code == 409
        assert decide("quiet").is_success
        assert decide("live").status_code == 409
        assert client.get(url).json()["quiet"]
        assert decide("rollback").json()["version"] == "default"
        assert (
            client.post(url + "/geometry", json={"points": [[0, 0], [4, 4], [8, 8], [22, 22]]}).status_code
            == 422
        )
        assert client.post(
            url + "/geometry", json={"points": [[0, 0], [400, 0], [400, 350], [1, 350]]}
        ).is_success
        assert app.state.worker.dyad_tracker._homography is not None
        assert client.post(url + "/policy", json=dict(policy, move=True)).is_success
        assert client.get(url).json()["profile"] == {}
        assert app.state.worker.dyad_tracker._homography is None
        assert client.post(url + "/policy", json=dict(policy, consent=False)).is_success
        with app.state.db.tx() as c:
            assert not c.execute("SELECT 1 FROM samples").fetchone()


def test_compare_seven_distinct_days_and_withdrawal(tmp_path):
    from backend.app.core.adaptation import Companion, put
    from backend.app.core.db import EventDatabase
    from backend.tests.test_jetson_readiness import _make_sample_event

    db = EventDatabase(tmp_path / "queue.db", tmp_path / "events")
    cp = Companion(db)
    rows = []
    for day in range(3):
        for y in range(2):
            eid = f"SRC-{day}-{y}"
            e = _make_sample_event(eid)
            db.insert_event(e)
            record = db.update_review(eid, "confirmed_violence" if y else "false_positive", actor="one")
            with db.tx() as c:
                c.execute(
                    "INSERT INTO samples VALUES(?,?,?,?,?,?)", (eid, "default", day, "[1]", "event", None)
                )
            rows.append(dict(id=eid, day=day, x=[y], y=y, version=record.review.reviewed_at_utc))
    with db.tx() as c:
        cp.policy.update(consent=True, minimum=1, reference="test")
        put(c, "policy", cp.policy)
        cp.trial = fit(rows, 1, None, "default")
        put(c, "trial", cp.trial)
        fresh = [dict(id=f"new-{y}", x=[y], y=y, at=cp.trial["created"] + 1) for y in range(2)]
        for day in range(7):
            assert not cp.compare(c, fresh)["can_publish"]
            c.execute("INSERT INTO observations VALUES(?,?,?,?)", (str(day), "default", cp.trial["id"], 3600))
        assert cp.compare(c, fresh)["can_publish"]
        assert not cp.compare(c, fresh[:1])["can_publish"]
    db.update_review("SRC-0-1", "false_positive", "correction", actor="two", admin=True)
    with db.tx() as c:
        cp.invalidate(c)
        assert cp.trial is None


def test_readiness_matches_split_and_comparison():
    from backend.app.core.adaptation import readiness, measure
    rows = [dict(day=i, y=y) for i in range(3) for y in (0,1)]
    assert not readiness(rows, 0)["ready"]
    assert not readiness(rows, 2)["ready"]
    assert not readiness(rows[:-1], 1)["ready"]
    assert readiness(rows, 1) == dict(days=3, ready=True, train=dict(positive=2, negative=2),
                                     holdout=dict(positive=1, negative=1))
    assert measure(None, rows)["false_positive"] == measure(None, rows)["correct"] == 3


def test_protected_examples_expiry_and_stale_decision():
    import time
    app = create_app(db_path_override=f"runtime/{uuid4().hex}/db.sqlite")
    url = "/api/v1/camera"
    with TestClient(app) as client:
        cp = app.state.worker.companion
        frame = np.zeros((384,672), np.uint8)
        policy = dict(minimum=1,consent=True,reference="TEST")
        cp.observe(frame, [], 0, True, frame)
        assert not client.get(url).json()["pending"]
        assert client.post(url+"/policy",json=policy).is_success
        for action in ("review","purge","withdraw"):
            cp.last = 0
            cp.observe(frame, [], 0, True, frame)
            sample = client.get(url).json()["pending"][0]
            image = client.get(sample["thumbnail"])
            assert image.content.startswith(b"\xff\xd8") and image.headers["cache-control"] == "no-store"
            if action == "review":
                assert client.post(url+"/normal/"+sample["id"]+"?accept=true").is_success
            elif action == "purge":
                cp.db.purge_expired(30,time.time()+31*86400)
            else:
                assert client.post(url+"/policy",json=dict(policy,consent=False)).is_success
            assert client.get(sample["thumbnail"]).status_code == 404
            with cp.db.tx() as c:
                assert not c.execute("SELECT 1 FROM sample_images").fetchone()
        assert client.post(url+"/decision",json=dict(action="reject",reason="test",
                                                       expected_trial="stale")).status_code == 409
