"""Inspect observed runtime state; provider lists alone never prove FP16 execution."""

from datetime import datetime, timezone
import json
import re
import sys

MODELS = {"pose_672x384", "dyadgcn_lite", "videomae_v2_small", "yunet_mit"}


def failures(data, manifest=None):
    reasons = []
    models = data.get("models", {})
    if set(models) != MODELS or not all(m.get("onnx") is True for m in models.values()):
        reasons.append("Missing ONNX artifacts")
    providers = data.get("session_providers", {})
    for name in ("pose", "dyad", "video", "yunet"):
        if providers.get(name) != ["TensorRT"]:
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
    evidence = data.get("trt_execution", {})
    verified = data.get("verified_trt_fp16", [])
    if not isinstance(verified, list) or len(verified) != 4 or any(n not in verified for n in MODELS):
        reasons.append("No per-model FP16 execution proof for all 4 models")
    for name in sorted(MODELS):
        record = evidence.get(name, {})
        if manifest is not None and record.get("engine_sha256") != manifest["engines"].get(name):
            reasons.append("Loaded plan differs from installed plan: " + name)
        if not (models.get(name, {}).get("trt") is True
                and all(type(record.get(k)) is int and record[k] > 0
                        for k in ("successful_runs", "fp16_layers"))
                and record.get("errors") == 0
                and re.fullmatch("[0-9a-f]{64}", str(record.get("engine_sha256", "")))):
            reasons.append("Missing or invalid FP16 execution: " + name)
    return reasons


if __name__ == "__main__":
    from pathlib import Path

    index = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else None
    problems = failures(json.load(sys.stdin), index)
    for reason in problems:
        print("[BLOCKED]", reason)
    sys.exit(int(bool(problems)))
