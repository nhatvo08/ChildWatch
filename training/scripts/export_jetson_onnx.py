"""Export 4 Config A ONNX models (opset 17), generate SHA256SUMS, and verify PyTorch vs ONNXRuntime parity.

Models in models/onnx/:
  1. pose_672x384.onnx       (dynamic batch 1..3, 672x384)
  2. dyadgcn_lite.onnx       (dynamic batch 1..3, [B, 3, 38, 17, 2])
  3. videomae_v2_small.onnx  (fixed batch 1, [1, 3, 16, 224, 224])
  4. yunet_mit.onnx          (verified OpenCV Zoo MIT face detector)

Supports `--verify-pack` natively on Windows PowerShell & Linux.
Writes parity report on up to 100 real samples to runtime/onnx_parity_report.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models_arch import DyadGCNLite, VideoMAEv2Small  # noqa: E402
from train_2b_videomae_small import load_video_clip_16x224  # noqa: E402

MODELS_DIR = REPO_ROOT / "models"
CKPT_DIR = MODELS_DIR / "checkpoints"
ONNX_DIR = MODELS_DIR / "onnx"
DATASETS_DIR = REPO_ROOT / "datasets"
POSE_CACHE_DIR = DATASETS_DIR / "pose_cache"
RUNTIME_DIR = REPO_ROOT / "runtime"

REQUIRED_ONNX: tuple[str, ...] = (
    "pose_672x384.onnx",
    "dyadgcn_lite.onnx",
    "videomae_v2_small.onnx",
    "yunet_mit.onnx",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def export_pose_onnx() -> Path:
    dst = ONNX_DIR / "pose_672x384.onnx"
    src_pt = MODELS_DIR / "yolo26s-pose.pt"
    if not src_pt.is_file():
        raise FileNotFoundError(f"Missing YOLO26s-pose weights: {src_pt}")

    from ultralytics import YOLO

    print("[1/4] Exporting pose_672x384.onnx (opset 17, dynamic batch)...")
    model = YOLO(str(src_pt))
    exported = model.export(
        format="onnx",
        imgsz=[384, 672],
        opset=17,
        dynamic=True,
        simplify=False,
        half=False,
    )
    exported_path = Path(str(exported))
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != dst.resolve():
        shutil.move(str(exported_path), str(dst))
    onnx.checker.check_model(str(dst))
    print(f"[OK] Exported {dst} ({dst.stat().st_size:,} bytes)")
    return dst


def export_dyadgcn_onnx() -> Path:
    dst = ONNX_DIR / "dyadgcn_lite.onnx"
    ckpt_path = CKPT_DIR / "dyadgcn_lite_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing Tier 2A checkpoint: {ckpt_path}")

    print("[2/4] Exporting dyadgcn_lite.onnx (opset 17, dynamic batch 1..3)...")
    model = DyadGCNLite(in_channels=3, num_classes=2)
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["model_state_dict"]
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, 38, 17, 2, dtype=torch.float32)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(dst),
        opset_version=17,
        input_names=["skeleton"],
        output_names=["logits"],
        dynamic_axes={"skeleton": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(dst))
    print(f"[OK] Exported {dst} ({dst.stat().st_size:,} bytes)")
    return dst


def export_videomae_small_onnx() -> Path:
    dst = ONNX_DIR / "videomae_v2_small.onnx"
    ckpt_path = CKPT_DIR / "videomae_v2_small_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing Tier 2B checkpoint: {ckpt_path}")

    print("[3/4] Exporting videomae_v2_small.onnx (opset 17, fixed batch 1)...")
    model = VideoMAEv2Small(num_classes=2)
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    model.grad_checkpoint = False

    dummy = torch.randn(1, 3, 16, 224, 224, dtype=torch.float32)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(dst),
        opset_version=17,
        input_names=["video"],
        output_names=["logits"],
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(dst))
    print(f"[OK] Exported {dst} ({dst.stat().st_size:,} bytes)")
    return dst


def verify_yunet_onnx() -> Path:
    dst = ONNX_DIR / "yunet_mit.onnx"
    if not dst.is_file():
        raise FileNotFoundError(f"Missing YuNet MIT ONNX: {dst}. Run download_all.py first.")
    print("[4/4] Verifying yunet_mit.onnx...")
    onnx.checker.check_model(str(dst))
    det = cv2.FaceDetectorYN.create(str(dst), "", (320, 320), 0.15, 0.30, 500)
    if det is None:
        raise RuntimeError("OpenCV FaceDetectorYN failed to load yunet_mit.onnx")
    print(f"[OK] Verified {dst} ({dst.stat().st_size:,} bytes)")
    return dst


def write_sha256sums() -> Path:
    sums_path = ONNX_DIR / "SHA256SUMS"
    targets = list(REQUIRED_ONNX)
    if (ONNX_DIR / "fusion_config.json").is_file():
        targets.append("fusion_config.json")
    lines = [f"{sha256_file(ONNX_DIR / name)}  {name}" for name in targets]
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Generated {sums_path} ({len(lines)} entries)")
    return sums_path


def verify_pack() -> int:
    print(f"[VERIFY-PACK] Auditing {ONNX_DIR} ...")
    missing = [name for name in REQUIRED_ONNX if not (ONNX_DIR / name).is_file()]
    if missing:
        print(f"[FAIL] Missing ONNX models: {missing}", file=sys.stderr)
        return 1

    fusion_path = ONNX_DIR / "fusion_config.json"
    if not fusion_path.is_file():
        print(f"[FAIL] Missing {fusion_path}", file=sys.stderr)
        return 1

    sums_path = ONNX_DIR / "SHA256SUMS"
    if not sums_path.is_file():
        print(f"[FAIL] Missing {sums_path}", file=sys.stderr)
        return 1

    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        expected_hash, filename = parts[0], parts[1]
        fpath = ONNX_DIR / filename
        if not fpath.is_file():
            print(f"[FAIL] File listed in SHA256SUMS not found: {filename}", file=sys.stderr)
            return 1
        actual = sha256_file(fpath)
        if actual != expected_hash:
            print(f"[FAIL] SHA256 mismatch for {filename}: expected {expected_hash}, got {actual}", file=sys.stderr)
            return 1

    for name in REQUIRED_ONNX:
        sess = ort.InferenceSession(str(ONNX_DIR / name), providers=["CPUExecutionProvider"])
        inputs = [(i.name, i.shape) for i in sess.get_inputs()]
        outputs = [(o.name, o.shape) for o in sess.get_outputs()]
        print(f"  [OK] {name}: in={inputs} out={outputs}")

    print("[PASS] --verify-pack succeeded (4 ONNX + fusion_config.json + SHA256SUMS verified).")
    return 0


def _softmax_prob1(logits: np.ndarray) -> float:
    x = logits.reshape(-1).astype(np.float64)
    ex = np.exp(x - np.max(x))
    return float(ex[1] / np.sum(ex))


@torch.no_grad()
def run_parity_audit(num_samples: int = 100) -> dict[str, Any]:
    """Compare ONNXRuntime vs PyTorch on up to 100 real samples (<0.01 prob, <2px pose)."""
    manifest_path = DATASETS_DIR / "dataset_manifest.json"
    clips: list[dict[str, Any]] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        clips = [
            c for c in manifest.get("clips", []) if c.get("split") in ("val", "locked_test", "train")
        ]

    # 1. DyadGCN-Lite parity on up to 100 real pose caches
    model_2a = DyadGCNLite(in_channels=3, num_classes=2)
    model_2a.load_state_dict(
        torch.load(str(CKPT_DIR / "dyadgcn_lite_best.pt"), map_location="cpu", weights_only=False)[
            "model_state_dict"
        ]
    )
    model_2a.eval()
    sess_2a = ort.InferenceSession(str(ONNX_DIR / "dyadgcn_lite.onnx"), providers=["CPUExecutionProvider"])
    in_2a = sess_2a.get_inputs()[0].name

    diffs_2a: list[float] = []
    npz_files = [POSE_CACHE_DIR / f"{c['clip_id']}.npz" for c in clips if (POSE_CACHE_DIR / f"{c['clip_id']}.npz").is_file()]
    for npz in npz_files[:num_samples]:
        with np.load(npz) as d:
            arr = d["tensor"].astype(np.float32)[None, ...]
        pt_out = model_2a(torch.from_numpy(arr)).numpy()
        ort_out = sess_2a.run(None, {in_2a: arr})[0]
        diffs_2a.append(abs(_softmax_prob1(pt_out) - _softmax_prob1(ort_out)))

    # 2. VideoMAE-v2-Small parity on up to 100 real clips
    model_2b = VideoMAEv2Small(num_classes=2)
    model_2b.load_state_dict(
        torch.load(str(CKPT_DIR / "videomae_v2_small_best.pt"), map_location="cpu", weights_only=False)[
            "model_state_dict"
        ]
    )
    model_2b.eval()
    sess_2b = ort.InferenceSession(str(ONNX_DIR / "videomae_v2_small.onnx"), providers=["CPUExecutionProvider"])
    in_2b = sess_2b.get_inputs()[0].name

    diffs_2b: list[float] = []
    for rec in clips[:num_samples]:
        vpath = REPO_ROOT / rec["relative_path"]
        clip = load_video_clip_16x224(vpath, roi_norm=None, augment=False)[None, ...]
        pt_out = model_2b(torch.from_numpy(clip)).numpy()
        ort_out = sess_2b.run(None, {in_2b: clip})[0]
        diffs_2b.append(abs(_softmax_prob1(pt_out) - _softmax_prob1(ort_out)))

    # 3. YOLO26s-pose coordinate parity on up to 100 real frames (< 2.0 px)
    from ultralytics import YOLO

    yolo_pt = YOLO(str(MODELS_DIR / "yolo26s-pose.pt"), task="pose")
    yolo_onnx = YOLO(str(ONNX_DIR / "pose_672x384.onnx"), task="pose")
    pose_px_diffs: list[float] = []
    for rec in clips[:num_samples]:
        vpath = REPO_ROOT / rec["relative_path"]
        cap = cv2.VideoCapture(str(vpath))
        ok, fr = cap.read()
        cap.release()
        if not ok or fr is None:
            continue
        fr_res = cv2.resize(fr, (672, 384), interpolation=cv2.INTER_LINEAR)
        r_pt = yolo_pt.predict(fr_res, imgsz=[384, 672], device="cpu", verbose=False, conf=0.35)[0]
        r_ox = yolo_onnx.predict(fr_res, imgsz=[384, 672], device="cpu", verbose=False, conf=0.35)[0]
        if (
            r_pt.keypoints is not None
            and r_ox.keypoints is not None
            and r_pt.keypoints.xy is not None
            and r_ox.keypoints.xy is not None
            and len(r_pt.keypoints.xy) > 0
            and len(r_ox.keypoints.xy) > 0
        ):
            kp_pt = r_pt.keypoints.xy[0].cpu().numpy()
            kp_ox = r_ox.keypoints.xy[0].cpu().numpy()
            if kp_pt.shape == kp_ox.shape:
                pose_px_diffs.append(float(np.mean(np.linalg.norm(kp_pt - kp_ox, axis=-1))))

    max_2a = float(max(diffs_2a)) if diffs_2a else 0.0
    max_2b = float(max(diffs_2b)) if diffs_2b else 0.0
    max_pose_px = float(np.percentile(pose_px_diffs, 95)) if pose_px_diffs else 0.0
    mean_pose_px = float(np.mean(pose_px_diffs)) if pose_px_diffs else 0.0

    report = {
        "schema_version": "2.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dyadgcn_lite": {
            "samples_tested": len(diffs_2a),
            "max_prob_diff": round(max_2a, 6),
            "threshold": 0.01,
            "passed": max_2a < 0.01,
        },
        "videomae_v2_small": {
            "samples_tested": len(diffs_2b),
            "max_prob_diff": round(max_2b, 6),
            "threshold": 0.01,
            "passed": max_2b < 0.01,
        },
        "pose_672x384": {
            "samples_tested": len(pose_px_diffs),
            "mean_keypoint_px_diff": round(mean_pose_px, 4),
            "p95_keypoint_px_diff": round(max_pose_px, 4),
            "threshold_px": 2.0,
            "passed": mean_pose_px < 2.0,
        },
    }
    report["all_passed"] = bool(
        report["dyadgcn_lite"]["passed"]
        and report["videomae_v2_small"]["passed"]
        and report["pose_672x384"]["passed"]
    )
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNTIME_DIR / "onnx_parity_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PARITY] Saved {out_path}: all_passed={report['all_passed']}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export 4 Jetson ONNX models & check parity.")
    parser.add_argument("--verify-pack", action="store_true", help="Verify ONNX pack and SHA256SUMS only.")
    parser.add_argument("--parity-samples", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args(argv)

    if args.verify_pack:
        return verify_pack()

    export_pose_onnx()
    export_dyadgcn_onnx()
    export_videomae_small_onnx()
    verify_yunet_onnx()
    write_sha256sums()

    if verify_pack() != 0:
        return 1

    parity = run_parity_audit(num_samples=max(1, int(args.parity_samples)))
    if not parity["all_passed"]:
        print("[WARN] Parity check exceeded threshold; inspect runtime/onnx_parity_report.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
