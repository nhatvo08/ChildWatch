"""Inspect observed runtime state; provider lists alone never prove FP16 execution."""

from datetime import datetime, timezone
import json
import sys

MODELS = {"pose_672x384", "dyadgcn_lite", "videomae_v2_small", "yunet_mit"}


def failures(data):
    reasons = []
    models = data.get("models", {})
    if set(models) != MODELS or not all(m.get("onnx") is True for m in models.values()):
        reasons.append("Missing ONNX artifacts")
    providers = data.get("session_providers", {})
    for name in ("pose", "dyad", "video"):
        if not providers.get(name) or providers[name][0] != "TensorrtExecutionProvider":
            reasons.append("TensorRT session missing: " + name)
    if data.get("pipeline_mode") != "dual_stream_onnx" or not data.get("yunet_ready"):
        reasons.append("Pipeline incomplete")
    if data.get("auth_mode") != "accounts":
        reasons.append("Personal accounts not configured")
    if not data.get("nvdec_active") or not data.get("camera_ok"):
        reasons.append("Camera or NVDEC unavailable")
    try:
        stamp = datetime.fromisoformat(data["last_frame_utc"].replace("Z", "+00:00"))
        if not 0 <= (datetime.now(timezone.utc) - stamp).total_seconds() < 5:
            raise ValueError()
    except (KeyError, TypeError, ValueError, AttributeError):
        reasons.append("Stale camera frame")
    offset = data.get("clock_offset_ms")
    if not isinstance(offset, (int, float)) or abs(offset) > 100:
        reasons.append("Clock unknown or offset above 100 ms")
    # The current YuNet implementation uses OpenCV. Never mark all four accelerated by inference.
    verified = data.get("verified_trt_fp16", [])
    if set(verified) != MODELS:
        reasons.append("No per-model FP16 execution proof for all 4 models")
    return reasons


if __name__ == "__main__":
    problems = failures(json.load(sys.stdin))
    for reason in problems:
        print("[BLOCKED]", reason)
    sys.exit(int(bool(problems)))
