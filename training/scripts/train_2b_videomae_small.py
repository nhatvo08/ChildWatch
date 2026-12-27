"""Fine-tune Tier 2B VideoMAE-v2-Small (ViT-Small, 16x224x224) + Hard-Negative Mining.

STRICTLY ViT-Small (~21.88M params) — NEVER ViT-Base.
Supports:
  - Automatic AMP (BF16 on RTX 5090; FP16 + GradScaler + Gradient Checkpointing on 4-8GB GPUs)
  - --resume from models/checkpoints/videomae_v2_small_last.pt
  - Stage 1: Freeze backbone warmup
  - Stage 2: Full backbone unfreeze fine-tuning
  - Stage 3: Hard-Negative Mining (HNM) prioritizing AIRTLab playful non-fight clips
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ["HF_HOME"] = str(REPO_ROOT / ".cache" / "huggingface")
os.environ["TORCH_HOME"] = str(REPO_ROOT / ".cache" / "torch")

from models_arch import IMAGENET_MEAN, IMAGENET_STD, VideoMAEv2Small, count_parameters  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
POSE_CACHE_DIR = DATASETS_DIR / "pose_cache"
CKPT_DIR = REPO_ROOT / "models" / "checkpoints"
RUNTIME_DIR = REPO_ROOT / "runtime"

MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1, 1)
STD_ARR = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1, 1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_hardware(
    device_arg: str,
    batch_size: int,
    grad_accum: int,
) -> tuple[torch.device, torch.dtype | None, bool, bool, int, int]:
    """Return (device, amp_dtype, use_scaler, use_grad_ckpt, eff_batch, eff_accum)."""
    if device_arg == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu"), None, False, False, max(1, min(batch_size, 2)), grad_accum

    dev = torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if major >= 8 and vram_gb >= 20.0:
        return dev, torch.bfloat16, False, False, batch_size, grad_accum
    if vram_gb < 5.0:
        # GTX 1650 4GB VRAM with SDPA + FP16 + grad checkpoint fits batch=4 (< 1.2 GB VRAM)
        safe_bs = min(batch_size, 4)
        safe_accum = max(grad_accum, max(1, 16 // safe_bs))
        return dev, torch.float16, True, True, safe_bs, safe_accum
    # 8GB GPU (e.g. RTX 4060): batch=4, grad_accum=4, FP16 + grad checkpoint
    safe_bs = min(batch_size, 4)
    safe_accum = max(grad_accum, max(1, 16 // safe_bs))
    return dev, torch.float16, True, True, safe_bs, safe_accum


def load_video_clip_16x224(
    video_path: Path,
    roi_norm: np.ndarray | None = None,
    augment: bool = False,
) -> np.ndarray:
    """Stream 16 RGB frames (224x224), applying cached dyad ROI crop when valid."""
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total >= 16:
                idxs = np.linspace(0, total - 1, num=16, dtype=int)
                if augment and total > 20:
                    shift = random.randint(-2, 2)
                    idxs = np.clip(idxs + shift, 0, total - 1)
                idx_set = set(idxs.tolist())
                # Sequential read avoids expensive slow seeks on AVI/H264
                cur = 0
                sampled: dict[int, np.ndarray] = {}
                max_idx = int(idxs[-1])
                while cur <= max_idx:
                    ok, fr = cap.read()
                    if not ok or fr is None:
                        break
                    if cur in idx_set:
                        sampled[cur] = fr
                    cur += 1
                for i in idxs:
                    fr = sampled.get(int(i))
                    if fr is not None:
                        frames.append(fr)
            else:
                while len(frames) < 64:
                    ok, fr = cap.read()
                    if not ok or fr is None:
                        break
                    frames.append(fr)
    finally:
        cap.release()

    if not frames:
        return np.zeros((3, 16, 224, 224), dtype=np.float32)

    if len(frames) != 16:
        sel = np.linspace(0, len(frames) - 1, num=16, dtype=int)
        frames = [frames[int(i)] for i in sel]

    do_flip = augment and (random.random() < 0.5)
    brightness = random.uniform(0.85, 1.15) if augment else 1.0

    processed: list[np.ndarray] = []
    for fr in frames:
        h, w = fr.shape[:2]
        if roi_norm is not None and len(roi_norm) == 4:
            x1 = max(0, min(w - 16, int(roi_norm[0] * w)))
            y1 = max(0, min(h - 16, int(roi_norm[1] * h)))
            x2 = max(x1 + 16, min(w, int(roi_norm[2] * w)))
            y2 = max(y1 + 16, min(h, int(roi_norm[3] * h)))
            if (x2 - x1) >= 48 and (y2 - y1) >= 48:
                fr = fr[y1:y2, x1:x2]
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if do_flip:
            rgb = cv2.flip(rgb, 1)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        processed.append(resized)

    clip = np.stack(processed, axis=0).astype(np.float32) / 255.0  # (16, 224, 224, 3)
    if brightness != 1.0:
        clip = np.clip(clip * brightness, 0.0, 1.0)
    clip = np.transpose(clip, (3, 0, 1, 2))  # (3, 16, 224, 224)
    clip = (clip - MEAN_ARR) / STD_ARR
    return clip.astype(np.float32)


class VideoClipDataset(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(self, records: list[dict[str, Any]], augment: bool = False) -> None:
        self.records = records
        self.augment = augment
        self._roi_map: dict[str, np.ndarray] = {}
        for rec in records:
            npz = POSE_CACHE_DIR / f"{rec['clip_id']}.npz"
            if npz.is_file():
                try:
                    with np.load(npz) as d:
                        if "roi_norm" in d:
                            self._roi_map[rec["clip_id"]] = d["roi_norm"].astype(np.float32)
                except Exception:
                    pass

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        rec = self.records[idx]
        vpath = REPO_ROOT / rec["relative_path"]
        roi = self._roi_map.get(rec["clip_id"])
        clip = load_video_clip_16x224(vpath, roi_norm=roi, augment=self.augment)
        return torch.from_numpy(clip), int(rec["label"]), idx


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int, int]],
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, Any], dict[int, float]]:
    model.eval()
    total_loss = 0.0
    n_samples = 0
    probs_all: list[float] = []
    labels_all: list[int] = []
    idx_to_prob: dict[int, float] = {}

    for x, y, idxs in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
        else:
            logits = model(x)
            loss = criterion(logits, y)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        for sample_i, p in zip(idxs.tolist(), probs.tolist()):
            idx_to_prob[int(sample_i)] = float(p)
        probs_all.extend(probs.tolist())
        labels_all.extend(y.cpu().numpy().tolist())
        total_loss += float(loss.item()) * len(y)
        n_samples += len(y)

    y_true = np.asarray(labels_all, dtype=np.int64)
    y_prob = np.asarray(probs_all, dtype=np.float32)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp) / float(max(1, fp + tn))
    roc = float(roc_auc_score(y_true, y_prob)) if len(set(labels_all)) == 2 else 0.0
    metrics = {
        "loss": round(total_loss / max(1, n_samples), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "roc_auc": round(roc, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
    return metrics, idx_to_prob


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int, int]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_scaler: bool,
    grad_accum: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    n_seen = 0

    for step, (x, y, _) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                raw_loss = criterion(logits, y)
                loss = raw_loss / float(grad_accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        else:
            logits = model(x)
            raw_loss = criterion(logits, y)
            loss = raw_loss / float(grad_accum)
            loss.backward()

        running_loss += float(raw_loss.item()) * len(y)
        n_seen += len(y)

        if step % grad_accum == 0 or step == len(loader):
            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return round(running_loss / max(1, n_seen), 5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Tier 2B VideoMAE-v2-Small + HNM.")
    parser.add_argument("--manifest", type=str, default=str(DATASETS_DIR / "dataset_manifest.json"))
    parser.add_argument("--pretrained", type=str, default=str(CKPT_DIR / "vit_s_k710_dl_from_giant.pth"))
    parser.add_argument("--epochs", type=int, default=15, help="Total Stage 1 + Stage 2 epochs.")
    parser.add_argument("--freeze-epochs", type=int, default=3)
    parser.add_argument("--hnm-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    seed_everything(args.seed)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"[ERROR] Missing dataset manifest: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips", [])
    train_recs = [c for c in clips if c.get("split") == "train"]
    val_recs = [c for c in clips if c.get("split") == "val"]
    if not train_recs or not val_recs:
        print(f"[ERROR] Empty train/val split (train={len(train_recs)}, val={len(val_recs)}).", file=sys.stderr)
        return 1

    device, amp_dtype, use_scaler, use_grad_ckpt, eff_bs, eff_accum = _configure_hardware(
        args.device, args.batch_size, args.grad_accum
    )
    workers = 0 if device.type == "cpu" else max(0, int(args.num_workers))

    model = VideoMAEv2Small(num_classes=2, dropout=0.25).to(device)
    model.grad_checkpoint = use_grad_ckpt
    param_count = count_parameters(model)

    pretrained_path = Path(args.pretrained)
    load_info: dict[str, Any] = {"pretrained_loaded": False}
    if pretrained_path.is_file():
        load_info = model.load_pretrained_videomae2_small(pretrained_path)
        load_info["pretrained_loaded"] = True
        print(
            f"[PRETRAINED] Loaded VideoMAE-v2-Small ({param_count:,} params): "
            f"tensors={load_info['loaded_tensors']} missing={load_info['backbone_missing']} unexpected={load_info['unexpected']}"
        )
    else:
        print(f"[WARN] Pretrained checkpoint not found at {pretrained_path}; training from scratch.")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CKPT_DIR / "videomae_v2_small_best.pt"
    last_path = CKPT_DIR / "videomae_v2_small_last.pt"

    train_ds = VideoClipDataset(train_recs, augment=True)
    train_eval_ds = VideoClipDataset(train_recs, augment=False)
    val_ds = VideoClipDataset(val_recs, augment=False)

    val_loader = DataLoader(
        val_ds,
        batch_size=eff_bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
    )

    pos_cnt = sum(int(r["label"]) for r in train_recs)
    neg_cnt = len(train_recs) - pos_cnt
    cls_weights = torch.tensor(
        [len(train_recs) / max(1, 2 * neg_cnt), len(train_recs) / max(1, 2 * pos_cnt)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_f1 = -1.0
    best_val: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    if args.resume and last_path.is_file():
        ckpt = torch.load(str(last_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_f1 = float(ckpt.get("best_f1", -1.0))
        best_val = ckpt.get("best_val", {})
        history = ckpt.get("history", [])
        print(f"[RESUME] Resuming VideoMAE-v2-Small from epoch {start_epoch} (best_f1={best_f1:.4f})")

    total_base_epochs = max(1, int(args.epochs))
    freeze_epochs = min(total_base_epochs, max(0, int(args.freeze_epochs)))
    total_all_epochs = total_base_epochs + max(0, int(args.hnm_epochs))
    t0 = time.monotonic()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(
        f"[TRAIN 2B] VideoMAE-v2-Small | params={param_count:,} | train={len(train_ds)} val={len(val_ds)} | "
        f"device={device} amp={amp_dtype} grad_ckpt={use_grad_ckpt} batch={eff_bs}x{eff_accum}"
    )

    # ---------------- Stage 1 & Stage 2: Base Fine-tuning ----------------
    train_loader = DataLoader(
        train_ds,
        batch_size=eff_bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
    )

    optimizer: torch.optim.Optimizer | None = None
    current_stage = ""

    for epoch in range(start_epoch, total_base_epochs + 1):
        stage = "freeze_head" if epoch <= freeze_epochs else "unfreeze_all"
        if stage != current_stage or optimizer is None:
            current_stage = stage
            if stage == "freeze_head":
                model.set_backbone_trainable(False)
                optimizer = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=args.lr * 3.0,
                    weight_decay=1e-2,
                )
            else:
                model.set_backbone_trainable(True)
                head_params = [p for n, p in model.named_parameters() if n.startswith(("head.", "fc_norm."))]
                bb_params = [p for n, p in model.named_parameters() if not n.startswith(("head.", "fc_norm."))]
                optimizer = torch.optim.AdamW(
                    [
                        {"params": bb_params, "lr": args.lr * 0.25},
                        {"params": head_params, "lr": args.lr},
                    ],
                    weight_decay=2e-2,
                )

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp_dtype, use_scaler, eff_accum
        )
        val_metrics, _ = evaluate(model, val_loader, criterion, device, amp_dtype)
        row = {
            "epoch": epoch,
            "stage": stage,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_f1": val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_fpr": val_metrics["fpr"],
        }
        history.append(row)
        print(f"EPOCH_METRIC {json.dumps(row)}")

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_val = {**val_metrics, "epoch": epoch, "stage": stage, "train_loss": train_loss}
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "params": param_count,
                    "arch": "VideoMAEv2Small",
                },
                best_path,
            )
            print(f"CHECKPOINT_SAVED: models/checkpoints/{best_path.name}")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "best_val": best_val,
                "history": history,
            },
            last_path,
        )

    # ---------------- Stage 3: Hard-Negative Mining (HNM) ----------------
    hnm_hard_count = 0
    if args.hnm_epochs > 0 and start_epoch <= total_all_epochs:
        print("[HNM] Mining hard negative NON_FIGHT clips (prioritizing AIRTLab playful)...")
        if best_path.is_file():
            best_ckpt = torch.load(str(best_path), map_location=device, weights_only=False)
            model.load_state_dict(best_ckpt["model_state_dict"])

        train_eval_loader = DataLoader(
            train_eval_ds,
            batch_size=eff_bs,
            shuffle=False,
            num_workers=workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )
        _, train_probs = evaluate(model, train_eval_loader, criterion, device, amp_dtype)

        neg_scored: list[tuple[int, float, bool]] = []
        for idx, rec in enumerate(train_recs):
            if int(rec["label"]) == 0:
                prob_fight = train_probs.get(idx, 0.0)
                is_airtlab = bool(rec.get("is_hard_negative_source", False))
                neg_scored.append((idx, prob_fight, is_airtlab))

        neg_scored.sort(key=lambda item: item[1] + (0.10 if item[2] else 0.0), reverse=True)
        top_k_hard = max(1, int(len(neg_scored) * 0.25))
        hard_indices = {idx for idx, prob, _ in neg_scored[:top_k_hard] if prob >= 0.20}
        if not hard_indices and neg_scored:
            hard_indices = {idx for idx, _, _ in neg_scored[: min(30, len(neg_scored))]}
        hnm_hard_count = len(hard_indices)
        print(f"[HNM] Selected {hnm_hard_count} hard-negative clips for 3.0x oversampling.")

        sample_weights = [
            3.0 if idx in hard_indices else (1.5 if rec.get("is_hard_negative_source") else 1.0)
            for idx, rec in enumerate(train_recs)
        ]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_recs),
            replacement=True,
        )
        hnm_loader = DataLoader(
            train_ds,
            batch_size=eff_bs,
            sampler=sampler,
            num_workers=workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )

        model.set_backbone_trainable(True)
        hnm_optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.15, weight_decay=2e-2)
        hnm_start = max(total_base_epochs + 1, start_epoch)
        for epoch in range(hnm_start, total_all_epochs + 1):
            train_loss = train_one_epoch(
                model, hnm_loader, criterion, hnm_optimizer, scaler, device, amp_dtype, use_scaler, eff_accum
            )
            val_metrics, _ = evaluate(model, val_loader, criterion, device, amp_dtype)
            row = {
                "epoch": epoch,
                "stage": "hnm_round2",
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_f1": val_metrics["f1"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_fpr": val_metrics["fpr"],
            }
            history.append(row)
            print(f"EPOCH_METRIC {json.dumps(row)}")

            if val_metrics["f1"] >= best_f1:
                best_f1 = val_metrics["f1"]
                best_val = {**val_metrics, "epoch": epoch, "stage": "hnm_round2", "train_loss": train_loss}
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                        "params": param_count,
                        "arch": "VideoMAEv2Small",
                    },
                    best_path,
                )
                print(f"CHECKPOINT_SAVED: models/checkpoints/{best_path.name}")

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "best_val": best_val,
                    "history": history,
                },
                last_path,
            )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    )
    report = {
        "model": "VideoMAE-v2-Small (ViT-Small)",
        "params": param_count,
        "pretrained_load": load_info,
        "peak_vram_mb": peak_vram_mb,
        "batch_size": eff_bs,
        "grad_accum": eff_accum,
        "hnm_hard_negatives": hnm_hard_count,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "best_val": best_val,
        "history": history,
    }
    metrics_path = RUNTIME_DIR / "train_2b_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Tier 2B metrics to {metrics_path} | peak_vram_mb={peak_vram_mb} | best_val={best_val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
