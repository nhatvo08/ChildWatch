"""Fit Occlusion-Gated Dual-Stream Fusion + Temperature Scaling strictly on Val,
then evaluate ONCE on locked_test and cross_test (UniDataPro).

Outputs:
  - models/onnx/fusion_config.json
  - runtime/benchmark_results.json (Zero-Fabrication verified metrics)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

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
from train_2b_videomae_small import VideoClipDataset  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
POSE_CACHE_DIR = DATASETS_DIR / "pose_cache"
CKPT_DIR = REPO_ROOT / "models" / "checkpoints"
ONNX_DIR = REPO_ROOT / "models" / "onnx"
RUNTIME_DIR = REPO_ROOT / "runtime"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp) / float(max(1, fp + tn))
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else 0.0
    return {
        "samples": int(len(y_true)),
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc, 4),
        "fpr": round(fpr, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


@torch.no_grad()
def infer_split(
    records: list[dict[str, Any]],
    model_2a: DyadGCNLite,
    model_2b: VideoMAEv2Small,
    device: torch.device,
    batch_size: int = 4,
) -> dict[str, np.ndarray]:
    """Run Tier 2A and Tier 2B once on a split, returning aligned logit margins & occlusion."""
    model_2a.eval()
    model_2b.eval()
    n = len(records)
    logits_2a = np.zeros(n, dtype=np.float32)
    occlusion = np.ones(n, dtype=np.float32)
    labels = np.array([int(r["label"]) for r in records], dtype=np.int64)

    # 1. Tier 2A DyadGCN-Lite from pose cache
    pose_tensors: list[np.ndarray] = []
    for i, rec in enumerate(records):
        npz = POSE_CACHE_DIR / f"{rec['clip_id']}.npz"
        if npz.is_file():
            with np.load(npz) as d:
                pose_tensors.append(d["tensor"].astype(np.float32))
                occlusion[i] = float(d["occlusion"])
        else:
            pose_tensors.append(np.zeros((3, 38, 17, 2), dtype=np.float32))
            occlusion[i] = 1.0

    for start in range(0, n, 32):
        batch_np = np.stack(pose_tensors[start : start + 32], axis=0)
        x = torch.from_numpy(batch_np).to(device)
        out = model_2a(x).float().cpu().numpy()
        logits_2a[start : start + len(out)] = out[:, 1] - out[:, 0]

    # 2. Tier 2B VideoMAE-v2-Small from RGB clips
    ds_2b = VideoClipDataset(records, augment=False)
    loader_2b = DataLoader(ds_2b, batch_size=batch_size, shuffle=False, num_workers=0)
    logits_2b = np.zeros(n, dtype=np.float32)
    amp_dtype = torch.float16 if device.type == "cuda" else None

    for x, _, idxs in loader_2b:
        x = x.to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model_2b(x)
        else:
            out = model_2b(x)
        diff = (out.float()[:, 1] - out.float()[:, 0]).cpu().numpy()
        for sample_i, val in zip(idxs.tolist(), diff.tolist()):
            logits_2b[int(sample_i)] = float(val)

    return {
        "labels": labels,
        "logits_2a": logits_2a,
        "logits_2b": logits_2b,
        "occlusion": occlusion,
    }


def fuse_probs(
    logits_2a: np.ndarray,
    logits_2b: np.ndarray,
    occlusion: np.ndarray,
    beta: float,
    occlusion_slope: float,
    temperature: float,
) -> np.ndarray:
    w_b = np.clip(beta + occlusion_slope * occlusion, 0.15, 0.90)
    w_a = 1.0 - w_b
    fused_logit = (w_a * logits_2a + w_b * logits_2b) / max(0.1, temperature)
    return _sigmoid(fused_logit)


def fit_fusion_on_val(
    val_data: dict[str, np.ndarray],
    val_records: list[dict[str, Any]] | None = None,
    *,
    yellow_fpr_budget: float = 0.08,
    red_fpr_budget: float = 0.04,
) -> dict[str, Any]:
    """Optimize Occlusion-Gated Fusion parameters & operating thresholds strictly on Val."""
    y = val_data["labels"].astype(np.float64)
    l2a = val_data["logits_2a"].astype(np.float64)
    l2b = val_data["logits_2b"].astype(np.float64)
    occ = val_data["occlusion"].astype(np.float64)

    def nll(params: np.ndarray) -> float:
        beta, slope, log_temp = params
        temp = float(np.exp(np.clip(log_temp, -2.0, 2.0)))
        probs = fuse_probs(l2a, l2b, occ, float(beta), float(slope), temp)
        eps = 1e-6
        probs = np.clip(probs, eps, 1.0 - eps)
        loss = -np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs))
        return float(loss)

    res = minimize(
        nll,
        x0=np.array([0.55, 0.30, 0.0], dtype=np.float64),
        bounds=[(0.20, 0.85), (0.0, 0.60), (-1.5, 1.5)],
        method="L-BFGS-B",
    )
    beta = float(res.x[0])
    slope = float(res.x[1])
    temperature = float(np.exp(np.clip(res.x[2], -2.0, 2.0)))

    val_probs = fuse_probs(l2a, l2b, occ, beta, slope, temperature)

    # Grid search thresholds on Val ONLY
    grid = np.linspace(0.20, 0.92, 73)
    best_f1 = -1.0
    best_f1_thresh = 0.50
    low_fpr_best_rec = -1.0
    low_fpr_thresh = 0.75
    grid_metrics: list[tuple[float, dict[str, Any]]] = []

    for thr_val in grid:
        thr = float(thr_val)
        m = _compute_metrics(val_data["labels"], val_probs, thr)
        grid_metrics.append((thr, m))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_f1_thresh = thr
        if m["fpr"] <= red_fpr_budget and m["recall"] > low_fpr_best_rec:
            low_fpr_best_rec = m["recall"]
            low_fpr_thresh = thr

    red_threshold = round(max(best_f1_thresh, low_fpr_thresh), 4)

    # Calibrate yellow_threshold directly on Val using target FPR budget (smallest thr with fpr <= yellow_fpr_budget),
    # always guaranteeing yellow_threshold < red_threshold.
    yellow_candidates = [thr for thr, m in grid_metrics if m["fpr"] <= yellow_fpr_budget]
    if yellow_candidates:
        yellow_raw = yellow_candidates[0]
    else:
        # Fallback when no grid threshold reaches the FPR budget: choose lowest-FPR candidate strictly below red.
        below_red = [(thr, m) for thr, m in grid_metrics if thr < red_threshold - 1e-6]
        if below_red:
            yellow_raw = min(below_red, key=lambda item: (item[1]["fpr"], -item[1]["recall"], item[0]))[0]
        else:
            yellow_raw = max(0.05, red_threshold - 0.02)

    if yellow_raw >= red_threshold - 1e-6:
        yellow_threshold = round(max(0.05, red_threshold - 0.02), 4)
    else:
        yellow_threshold = round(float(yellow_raw), 4)
    if yellow_threshold >= red_threshold:
        yellow_threshold = round(max(0.01, red_threshold - 0.01), 4)

    val_yellow_metrics = _compute_metrics(val_data["labels"], val_probs, yellow_threshold)
    val_red_metrics = _compute_metrics(val_data["labels"], val_probs, red_threshold)

    airtlab_neg_samples = 0
    airtlab_fpr_yellow: float | None = None
    airtlab_fpr_red: float | None = None
    if val_records is not None and len(val_records) == len(val_probs):
        airtlab_neg_mask = np.array(
            [
                (r.get("dataset_id") == "airtlab" and int(r.get("label", -1)) == 0)
                for r in val_records
            ],
            dtype=bool,
        )
        airtlab_neg_samples = int(np.sum(airtlab_neg_mask))
        if airtlab_neg_samples > 0:
            airtlab_probs = val_probs[airtlab_neg_mask]
            airtlab_fpr_yellow = round(float(np.mean(airtlab_probs >= yellow_threshold)), 4)
            airtlab_fpr_red = round(float(np.mean(airtlab_probs >= red_threshold)), 4)

    return {
        "schema_version": "2.0",
        "method": "occlusion_gated_fusion_temperature_scaling",
        "alpha": round(1.0 - beta, 4),
        "beta": round(beta, 4),
        "occlusion_slope": round(slope, 4),
        "temperature": round(temperature, 4),
        "best_f1_threshold": round(best_f1_thresh, 4),
        "low_fpr_threshold": round(low_fpr_thresh, 4),
        "yellow_threshold": yellow_threshold,
        "red_threshold": red_threshold,
        "yellow_fpr_budget": round(float(yellow_fpr_budget), 4),
        "val_yellow_fpr": round(float(val_yellow_metrics["fpr"]), 4),
        "val_red_fpr": round(float(val_red_metrics["fpr"]), 4),
        "val_airtlab_hard_neg_samples": airtlab_neg_samples,
        "val_airtlab_hard_neg_fpr_yellow": airtlab_fpr_yellow,
        "val_airtlab_hard_neg_fpr_red": airtlab_fpr_red,
        "fitted_on": "val",
    }


def evaluate_all_branches(
    split_data: dict[str, np.ndarray],
    fusion_cfg: dict[str, Any],
) -> dict[str, Any]:
    y = split_data["labels"]
    p2a = _sigmoid(split_data["logits_2a"])
    p2b = _sigmoid(split_data["logits_2b"])
    pfused = fuse_probs(
        split_data["logits_2a"],
        split_data["logits_2b"],
        split_data["occlusion"],
        beta=fusion_cfg["beta"],
        occlusion_slope=fusion_cfg["occlusion_slope"],
        temperature=fusion_cfg["temperature"],
    )
    return {
        "tier2a_dyadgcn_only": _compute_metrics(y, p2a, 0.50),
        "tier2b_videomae_small_only": _compute_metrics(y, p2b, 0.50),
        "dual_stream_fusion_best_f1": _compute_metrics(y, pfused, fusion_cfg["best_f1_threshold"]),
        "dual_stream_fusion_low_fpr": _compute_metrics(y, pfused, fusion_cfg["low_fpr_threshold"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit Occlusion-Gated Fusion on Val and benchmark Locked/Cross Test.")
    parser.add_argument("--manifest", type=str, default=str(DATASETS_DIR / "dataset_manifest.json"))
    parser.add_argument("--ckpt-2a", type=str, default=str(CKPT_DIR / "dyadgcn_lite_best.pt"))
    parser.add_argument("--ckpt-2b", type=str, default=str(CKPT_DIR / "videomae_v2_small_best.pt"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"[ERROR] Missing dataset manifest: {manifest_path}", file=sys.stderr)
        return 1

    ckpt_2a = Path(args.ckpt_2a)
    ckpt_2b = Path(args.ckpt_2b)
    if not ckpt_2a.is_file() or not ckpt_2b.is_file():
        print(f"[ERROR] Missing trained checkpoints: 2A={ckpt_2a.is_file()}, 2B={ckpt_2b.is_file()}", file=sys.stderr)
        return 1

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    model_2a = DyadGCNLite(in_channels=3, num_classes=2).to(device)
    model_2a.load_state_dict(torch.load(str(ckpt_2a), map_location=device, weights_only=False)["model_state_dict"])

    model_2b = VideoMAEv2Small(num_classes=2).to(device)
    model_2b.load_state_dict(torch.load(str(ckpt_2b), map_location=device, weights_only=False)["model_state_dict"])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])
    val_recs = [c for c in clips if c.get("split") == "val"]
    locked_recs = [c for c in clips if c.get("split") == "locked_test"]
    cross_recs = [c for c in clips if c.get("split") == "cross_test"]

    t0 = time.monotonic()
    print(f"[FUSION] Inferring Val ({len(val_recs)} clips)...")
    val_data = infer_split(val_recs, model_2a, model_2b, device, batch_size=args.batch_size)
    fusion_cfg = fit_fusion_on_val(val_data, val_records=val_recs)

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fusion_path = ONNX_DIR / "fusion_config.json"
    fusion_path.write_text(json.dumps(fusion_cfg, indent=2) + "\n", encoding="utf-8")
    print(f"[FUSION] Saved {fusion_path}: {fusion_cfg}")

    results: dict[str, Any] = {
        "schema_version": "2.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "locked_test_sha256": manifest.get("locked_test_sha256"),
        "fusion_config": fusion_cfg,
        "val": evaluate_all_branches(val_data, fusion_cfg),
    }

    if locked_recs:
        print(f"[FUSION] Evaluating ONCE on locked_test ({len(locked_recs)} clips)...")
        locked_data = infer_split(locked_recs, model_2a, model_2b, device, batch_size=args.batch_size)
        results["locked_test"] = evaluate_all_branches(locked_data, fusion_cfg)

    if cross_recs:
        print(f"[FUSION] Evaluating ONCE on cross_test UniDataPro ({len(cross_recs)} clips)...")
        cross_data = infer_split(cross_recs, model_2a, model_2b, device, batch_size=args.batch_size)
        results["cross_test"] = evaluate_all_branches(cross_data, fusion_cfg)

    results["elapsed_sec"] = round(time.monotonic() - t0, 2)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    bench_path = RUNTIME_DIR / "benchmark_results.json"
    bench_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Benchmark results saved to {bench_path}")
    for split_name in ("val", "locked_test", "cross_test"):
        if split_name in results:
            print(f"--- {split_name} ---")
            for branch, m in results[split_name].items():
                print(
                    f"  {branch:30s}: Acc={m['accuracy']:.4f} F1={m['f1']:.4f} "
                    f"P={m['precision']:.4f} R={m['recall']:.4f} FPR={m['fpr']:.4f} AUC={m['roc_auc']:.4f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
