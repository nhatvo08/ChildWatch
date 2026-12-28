from datetime import datetime, timezone
import pytest
from deploy.jetson.gate import MODELS, failures
from deploy.jetson.stage_release import policy
from deploy.jetson.package_for_jetson import should_include
from pathlib import Path


def test_gate_rejects_partial_fallback_and_stale():
    d = dict(
        models={m: dict(onnx=True) for m in MODELS},
        session_providers={name: ["TensorrtExecutionProvider"] for name in ("pose", "dyad", "video")},
        pipeline_mode="dual_stream_onnx",
        yunet_ready=True,
        last_frame_utc=datetime.now(timezone.utc).isoformat(),
        auth_mode="accounts",
        nvdec_active=True,
        camera_ok=True,
        clock_offset_ms=4,
    )
    assert failures(d) == ["No per-model FP16 execution proof for all 4 models"]
    d.update(verified_trt_fp16=list(MODELS))
    assert not failures(d)
    d["session_providers"]["video"] = ["CPUExecutionProvider"]
    d["models"]["yunet_mit"]["onnx"] = False
    d["clock_offset_ms"] = None
    assert len(failures(d)) == 3


def test_bundle_and_release_gates():
    assert should_include(Path("frontend/out/training/index.html"))
    for item in (
        "backend/.env.dev",
        "training/scripts/train.py",
        "backend/dev.key",
        "deploy/jetson/secrets.env",
    ):
        assert not should_include(Path(item))
    m = dict(
        target="orin-nano-8gb-1cam",
        version=2,
        licenses_approved=True,
        inventory=["app"],
        max_unresolved_cvss=6,
    )
    policy(m, 1, False)
    for bad in (
        dict(version=1),
        dict(target="other"),
        dict(licenses_approved=False),
        dict(max_unresolved_cvss=7),
    ):
        with pytest.raises(ValueError):
            policy(dict(m, **bad), 1, False)
    with pytest.raises(ValueError):
        policy(m, 3, True)
    policy(dict(m, authorized_rollback_from=3), 3, True)
