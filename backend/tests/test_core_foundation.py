"""Foundation verification tests for ChildWatch (Full Config A — EPIC-00).

Validates Config A hard guardrails, path-traversal protection, GET /health,
Double Face Blur (YuNet U Pose Head + fail-closed + <150 KB JPEG),
DyadTracker canonical tubes, and Tier 3 Co-Walking Veto.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.ai.co_walking_veto import CoWalkingVeto
from backend.app.ai.dyad_tracker import DyadTracker, PersonPose
from backend.app.ai.privacy_blur import DoubleFaceBlur, encode_keyframe_jpeg
from backend.app.core.config import (
    ChannelsConfig,
    PipelineConfig,
    PrivacyConfig,
    get_settings,
    resolve_safe_path,
)
from backend.app.main import create_app


def test_config_a_guardrails_enforced() -> None:
    cfg, paths, zone_mask = get_settings()
    assert cfg.device.device_id == "orin-nano-demo-01"
    assert cfg.camera.fps == 12
    assert cfg.pipeline.input_size == (672, 384)
    assert cfg.pipeline.tier2b_videomae_small_enabled is True
    assert cfg.pipeline.channels.weapon_W is False
    assert cfg.privacy.audio_enabled is False
    assert cfg.privacy.auto_purge_days == 30
    assert paths.config_file.is_file()
    assert zone_mask.camera_id == "CAM-01"

    with pytest.raises(ValueError):
        ChannelsConfig(weapon_W=True)
    with pytest.raises(ValueError):
        PrivacyConfig(audio_enabled=True)
    with pytest.raises(ValueError):
        PipelineConfig(tier2b_videomae_small_enabled=False)


def test_path_traversal_blocked() -> None:
    with pytest.raises(ValueError):
        resolve_safe_path("../../Windows/System32/drivers/etc/hosts")


def test_health_endpoint_and_security_headers() -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["profile"] == "Full Config A"
    assert data["weapon_channel_enabled"] is False
    assert data["audio_enabled"] is False
    assert data["tier2b_videomae_small_enabled"] is True
    assert set(data["models"].keys()) == {
        "pose_672x384",
        "dyadgcn_lite",
        "videomae_v2_small",
        "yunet_mit",
    }
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "SAMEORIGIN"


def test_double_face_blur_and_keyframe_budget() -> None:
    frame = np.random.randint(0, 255, (384, 672, 3), dtype=np.uint8)
    blur = DoubleFaceBlur(yunet_onnx_path=None, fail_closed=True)

    # Fail-closed when no YuNet & no pose detections supplied
    fc = blur.blur_frame(frame, pose_keypoints_list=None, anonymize=True)
    assert fc.fail_closed_triggered is True
    assert fc.face_blurred_ratio == 1.0

    # Pose Head Box coverage
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [200, 120, 0.9]
    kpts[5] = [175, 160, 0.9]
    kpts[6] = [225, 160, 0.9]
    res = blur.blur_frame(frame, pose_keypoints_list=[kpts], anonymize=True)
    assert res.fail_closed_triggered is False
    assert res.pose_head_count == 1
    assert res.face_blurred_ratio >= 0.95

    jpg = encode_keyframe_jpeg(res.frame, max_bytes=150_000)
    assert 0 < len(jpg) < 150_000


def test_dyad_tracker_and_co_walking_veto() -> None:
    tracker = DyadTracker(fps=12, window_sec=3.2, top_k_pairs=12)
    kpts1 = np.zeros((17, 3), dtype=np.float32)
    kpts1[:, 2] = 0.9
    kpts1[5] = [180, 150, 0.9]
    kpts1[6] = [220, 150, 0.9]
    kpts1[11] = [185, 230, 0.9]
    kpts1[12] = [215, 230, 0.9]
    kpts2 = kpts1.copy()
    kpts2[:, 0] += 70

    pairs = tracker.update(
        [
            PersonPose(track_id=10, bbox=(160, 100, 240, 320), keypoints=kpts1, timestamp_sec=1.0),
            PersonPose(track_id=4, bbox=(230, 100, 310, 320), keypoints=kpts2, timestamp_sec=1.0),
        ],
        timestamp_sec=1.0,
    )
    assert len(pairs) == 1
    assert pairs[0].pair_id == (4, 10)
    tensor = tracker.get_dyad_tensor((4, 10))
    assert tensor is not None and tensor.shape == (3, 38, 17, 2)

    veto = CoWalkingVeto(enabled=True, post_observe_sec=1.5, cosine_similarity_min=0.70)
    for step in range(6):
        dec_play = veto.evaluate((4, 10), 0.62, 1.0 + step * 0.35, (20.0, 2.0), (19.0, 2.5), 1.0)
    assert dec_play.alert_level == "PLAY_VETOED"
    assert dec_play.co_walking_veto is True

    veto.reset()
    for step in range(6):
        dec_fight = veto.evaluate((4, 10), 0.86, 5.0 + step * 0.35, (20.0, 0.0), (-20.0, 1.0), 0.5)
    assert dec_fight.alert_level == "RED_CONFIRMED"
    assert dec_fight.co_walking_veto is False
