import cv2
import numpy as np
import pytest

from backend.app.ai.temporal import Evidence
from backend.app.ai.pipeline import _encode_mp4_worker
from backend.app.core.db import EventDatabase
from backend.app.core.adaptation import usable_clip
from backend.tests.test_jetson_readiness import _make_sample_event


@pytest.mark.parametrize("delay", [0, 2, 5, 7.5])
def test_delayed_source_time(delay):
    ev = Evidence()
    done = []
    for i in range(230):
        done.extend(ev.update(i / 12, i))
        if i == (10 + delay) * 12:
            ev.begin("a", 10, True)
        if i == 144:
            ev.begin("b", 12, True)
    assert [v[0] for v in done] == ["a", "b"]
    for n, (eid, frames, fps, full) in enumerate(done):
        assert full and frames == list(range(24 + n * 24, 204 + n * 24))
        assert len(frames) / fps == 15
        assert ev.timing[eid]["clip_before_sec"] == 8


def test_gap_and_early_stop():
    ev = Evidence()
    for i in range(24, 84):
        if 36 <= i < 60:
            continue
        list(ev.update(i / 12, i))
        if i == 72:
            ev.begin("test", 6, True)
    _, frames, fps, full = list(ev.update(7))[0]
    assert not full and len(frames) / fps == pytest.approx(3)
    assert ev.timing["test"]["clip_gaps_sec"] == [(-3, -1)]
    assert ev.timing["test"]["clip_before_sec"] == 2


@pytest.mark.parametrize("slow", [False, True])
def test_real_mp4(tmp_path, slow):
    db = EventDatabase(tmp_path / "db", tmp_path / "media")
    e = _make_sample_event("test", "RED_CONFIRMED")
    e.privacy.clip_policy = "violence_8_7"
    db.insert_event(e)
    ev = Evidence()
    for i in range(181):
        if slow and i < 72 and i % 12:
            continue
        done = list(ev.update(i / 12, np.full((64, 96, 3), i, np.uint8)))
        if i == 120:
            ev.begin("test", 8, True)
    eid, frames, fps, full = done[0]
    path = db.event_media_dir(eid) / "clip.mp4"
    _encode_mp4_worker(frames, path, fps, eid, db, full=full, timing=ev.timing[eid])
    p = db.get_event(eid).privacy
    assert p.clip_state == "ready" and p.clip_duration_sec == 15
    assert p.clip_before_sec == 8 and p.clip_after_sec == 7
    video = cv2.VideoCapture(str(path))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == len(frames)
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS) == pytest.approx(15, abs=.08)
    for i in range(len(frames)):
        ok, frame = video.read()
        assert ok
        if i == (30 if slow else 96):
            assert video.get(cv2.CAP_PROP_POS_MSEC) == pytest.approx(8000, abs=5)
    video.release()
    assert usable_clip(path, p)
    p.clip_gaps_sec = [(1, 2)]
    assert not usable_clip(path, p)
