import numpy as np
import pytest
from backend.app.ai.dyad_tracker import PersonPose
from backend.app.ai.temporal import Evidence, Observations, fused_probability
from backend.app.ai.privacy_blur import DoubleFaceBlur


def test_logit_fusion_and_clipping():
    cfg = dict(beta=0.85, occlusion_slope=0.35, temperature=1.011)
    a, b = np.log(0.1 / 0.9), np.log(0.95 / 0.05)
    for occ, w in [(0, 0.85), (0.6, 0.90)]:
        assert fused_probability(a, b, occ, cfg) == pytest.approx(
            1 / (1 + np.exp(-((1 - w) * a + w * b) / 1.011))
        )
    assert fused_probability(a, b, 0, cfg) > 0.88


def test_fall_requires_recent_drop_and_persistent_pose():
    def pose(t, standing):
        return [PersonPose(1, (0, 10, 55, 200) if standing else (0, 130, 180, 200), np.zeros((17, 3)), t)]

    obs = Observations()
    for t in [0, 0.3, 0.6, 1, 1.5]:
        assert obs.fall(pose(t, False), t) is None
    assert obs.fall(pose(2, True), 2) is None
    for t in (2.1, 2.2, 2.4):
        assert obs.fall(pose(t, False), t) is None
    assert obs.fall(pose(2.6, False), 2.6) == 2


def test_full_partial_and_privacy(monkeypatch):
    ev = Evidence()
    for i in range(37):
        list(ev.update(i / 12, i))
    ev.begin("event", 3)
    done = []
    for i in range(37, 73):
        done.extend(ev.update(i / 12, i))
    _, frames, fps, full = done[0]
    assert full and frames[0] == 0 and frames[-1] == 72 and len(frames) / fps == 6
    ev.begin("short", 6)
    assert not list(ev.update(6.4))[0][-1]
    blur = DoubleFaceBlur()

    def broken(_):
        raise RuntimeError()

    monkeypatch.setattr(blur, "detect_yunet_faces", broken)
    assert blur.blur_frame(np.zeros((100, 100, 3), np.uint8), anonymize=False).fail_closed_triggered


def test_completed_rgb_results_once_and_expiry():
    import threading
    from backend.app.ai.pipeline import _ModelBackend

    model = object.__new__(_ModelBackend)
    model._tier2b_cache_lock = threading.Lock()
    model._tier2b_scores = {(1, 2): (0.7, 0.9, 0.84, 15), (2, 3): (0.4, 0.5, 0.48, 1)}
    assert list(model.completed(18)) == [(1, 2)]
    assert not model.completed(19)
