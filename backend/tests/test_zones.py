from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from backend.app.ai.dyad_tracker import PersonPose
from backend.app.ai.zones import ZoneMonitor
from backend.app.api.camera import Restricted
from backend.app.main import create_app
from backend.app.ai.pipeline import utc_now_iso
from backend.app.core.models import EventScores, ZoneVisit

zone = dict(id="z1", name="Cầu thang", enabled=True, points=[[0, 0], [.5, 0], [.5, .5], [0, .5]])


def test_boundary_reentry_and_camera_loss():
    watch = ZoneMonitor([Restricted(**zone)], (100, 100))
    p = PersonPose(1, (10, 10, 30, 50), np.zeros((17, 3)), 0)
    q = PersonPose(2, (55, 10, 65, 60), np.zeros((17, 3)), 0)
    q.keypoints[15:17] = [50, 50, .9]
    visits, counts = [], []

    def add(v):
        visits.append(v)
        return str(len(visits))

    def tick(t, *people):
        watch.update(people, t, str(t), add, lambda eid,n,s: counts.append((eid,n)))

    tick(0, p)
    assert len(visits) == 1 and visits[0].unknown_entry
    tick(.5, q)
    tick(1, p, q)
    tick(2)
    watch.interrupt()
    tick(6)
    tick(7, p)
    assert len(visits) == 1
    tick(8)
    tick(10)
    tick(10.1, p)
    assert len(visits) == 2 and not visits[1].unknown_entry
    assert counts == [("1",2),("1",1),("1",0)]


def test_geometry_version_restore_and_move():
    app = create_app(db_path_override=f"runtime/{uuid4().hex}/db.sqlite")
    base = "/api/v1/camera"
    with TestClient(app) as client:
        def save(**kwargs):
            return client.post(base+"/geometry", json=dict({"version":0,"environment":"default","restricted":[zone]}, **kwargs))
        assert save(polygons=[[[0,0],[120,0],[120,100]]]).status_code == 422
        assert save(restricted=[zone, dict(zone,id="z2",name="Hai")]).status_code == 422
        for pts in ([[0,0],[1,1],[1,0],[0,1]], [[0,0],[1,1],[2,0]]):
            assert save(restricted=[dict(zone,points=pts)]).status_code == 422
        assert save().is_success
        assert save().status_code == 409
        assert save(version=1,restricted=[]).is_success
        assert client.post(base+"/geometry/restore",json=dict(version=2,environment="default")).json()["restricted"] == [zone]
        assert client.post(base+"/policy",json=dict(consent=False,minimum=0,reference="",move=True)).is_success
        assert save().status_code == 409
        assert not client.get(base).json()["geometry"]["restricted"]


def test_independent_alerts_and_report():
    app = create_app(db_path_override=f"runtime/{uuid4().hex}/db.sqlite")
    with TestClient(app) as client:
        w = app.state.worker
        w.zones = ZoneMonitor([Restricted(**zone)])
        w.config.device.shadow_mode = False
        w.config.privacy.async_mp4_enabled = False
        w._blurred_ring.append(np.zeros((96,96,3),np.uint8))
        scores = EventScores(dyad_gcn=0,videomae_small=0,fusion_score=0)
        stamp = utc_now_iso()
        visit = ZoneVisit(id="z1",name="Cầu thang",count=1,unknown_entry=False)
        e = w._emit_event("RED_CONFIRMED","restricted_entry",scores,1,stamp,10,visit)
        w.zones.zones["z1"].event_id = e.event_id
        w.db.count_events_today = lambda *args: 100000
        assert not w._emit_event("YELLOW_REVIEW","fight",scores,1,stamp,10)
        assert w._emit_event("RED_CONFIRMED","fall",scores,1,stamp,10)
        fight = w._emit_event("RED_CONFIRMED","fight",scores,1,stamp,10)
        assert fight.linked_ids == [e.event_id]
        link = "/api/v1/events/"+e.event_id
        def review(state):
            return client.post(link+"/review", json={"review_state":state})
        assert review("confirmed_violence").status_code == 409
        assert review("acknowledged").is_success
        assert client.get("/api/v1/events/page?kind=restricted_entry&state=open").json()["total"] == 1
        w.db.update_visit(e.event_id,0,stamp)
        assert review("confirmed_entry").json()["review"]["training_label"] is None
        report = client.get("/api/v1/reports").json()
        assert report["zones"][0]["confirmed"] == report["zones"][0]["linked"] == 1
        assert report["rows"][0]["confirmed_violence"] == 0
        assert client.get(link).json()["zone"]["exited_utc"] == stamp
        assert client.get("/api/v1/events/page").json()["summary"]["confirmed_entry"] == 1
        assert not w.companion.rows()[0]
