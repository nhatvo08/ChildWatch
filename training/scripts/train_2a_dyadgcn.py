"""Train Tier 2A DyadGCN-Lite (~1.64M params) on cached 3.2s skeleton dyads.

Strictly evaluates ONLY on `val` (NEVER touches `locked_test`).
Supports RTX 5090 (BF16) and 4GB-8GB GPUs (FP16 + GradScaler) automatically.
Saves best Val F1 checkpoint to models/checkpoints/dyadgcn_lite_best.pt and
writes runtime/train_2a_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.app.ai.pipeline import _supports_fast_torch_fp16  # noqa: E402
from models_arch import COCO17_FLIP_PAIRS, DyadGCNLite, count_parameters  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
POSE_CACHE_DIR = DATASETS_DIR / "pose_cache"
CKPT_DIR = REPO_ROOT / "models" / "checkpoints"
RUNTIME_DIR = REPO_ROOT / "runtime"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device_and_amp(device_arg: str) -> tuple[torch.device, torch.dtype | None, bool]:
    if device_arg == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu"), None, False
    dev = torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if major >= 8 and vram_gb >= 20.0:
        return dev, torch.bfloat16, False
    if not _supports_fast_torch_fp16():
        return dev, None, False
    return dev, torch.float16, True


def _checkpoint_selection_key(
    val_metrics: dict[str, Any],
    *,
    max_fpr: float = 0.35,
) -> tuple[float, int, float, float]:
    """Rank checkpoints primarily by val_roc_auc, breaking ties by FPR <= max_fpr, lower FPR, and F1."""
    roc_auc = float(val_metrics.get("roc_auc", 0.0))
    fpr = float(val_metrics.get("fpr", 1.0))
    f1 = float(val_metrics.get("f1", 0.0))
    return (roc_auc, 1 if fpr <= max_fpr else 0, -fpr, f1)


def is_better_val_checkpoint(
    val_metrics: dict[str, Any],
    best_val: dict[str, Any] | None,
    *,
    max_fpr: float = 0.35,
) -> bool:
    """Return True if val_metrics strictly improves on best_val under val_roc_auc selection."""
    if not best_val:
        return True
    return _checkpoint_selection_key(val_metrics, max_fpr=max_fpr) > _checkpoint_selection_key(
        best_val, max_fpr=max_fpr
    )


class PoseCacheDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        augment: bool = False,
        *,
        cache_dir: Path | None = None,
        require_pair: bool = True,
    ) -> None:
        base_dir = cache_dir if cache_dir is not None else POSE_CACHE_DIR
        self.items: list[tuple[Path, int]] = []
        self.filter_stats: dict[str, int] = {
            "total_records": len(records),
            "kept": 0,
            "dropped_missing_npz": 0,
            "dropped_no_pair": 0,
            "dropped_all_zero": 0,
            "dropped_corrupt": 0,
        }
        for rec in records:
            npz_path = base_dir / f"{rec['clip_id']}.npz"
            if not npz_path.is_file():
                self.filter_stats["dropped_missing_npz"] += 1
                continue
            try:
                with np.load(npz_path) as data:
                    has_pair = bool(data["has_pair"]) if "has_pair" in data.files else False
                    if require_pair and not has_pair:
                        self.filter_stats["dropped_no_pair"] += 1
                        continue
                    tensor = data["tensor"]
                    if (
                        tensor.size == 0
                        or not np.isfinite(tensor).all()
                        or float(np.max(np.abs(tensor))) <= 1e-6
                    ):
                        self.filter_stats["dropped_all_zero"] += 1
                        continue
            except Exception:
                self.filter_stats["dropped_corrupt"] += 1
                continue
            self.items.append((npz_path, int(rec["label"])))
            self.filter_stats["kept"] += 1
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def _apply_augment(self, x: np.ndarray) -> np.ndarray:
        # x: [3, T, 17, 2]
        out = x.copy()
        # 1. Random horizontal flip (negate x, swap L/R COCO-17 joints)
        if random.random() < 0.5:
            out[0] = -out[0]
            for l_idx, r_idx in COCO17_FLIP_PAIRS:
                tmp = out[:, :, l_idx, :].copy()
                out[:, :, l_idx, :] = out[:, :, r_idx, :]
                out[:, :, r_idx, :] = tmp

        # 2. Random person slot swap (symmetric dyad invariance)
        if random.random() < 0.5:
            out = out[:, :, :, ::-1].copy()

        # 3. Random joint occlusion masking (10-30% joints dropped)
        if random.random() < 0.7:
            drop_rate = random.uniform(0.10, 0.30)
            mask = np.random.rand(1, out.shape[1], out.shape[2], out.shape[3]) < drop_rate
            out[:, mask[0]] = 0.0

        # 4. Mild coordinate jitter
        if random.random() < 0.5:
            noise = np.random.normal(0.0, 0.02, size=out[:2].shape).astype(np.float32)
            out[:2] += noise
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        npz_path, label = self.items[idx]
        with np.load(npz_path) as data:
            tensor = data["tensor"].astype(np.float32)
        if self.augment:
            tensor = self._apply_augment(tensor)
        return torch.from_numpy(tensor), label


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n_samples = 0
    probs_all: list[float] = []
    labels_all: list[int] = []

    for x, y in loader:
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
    return {
        "loss": round(total_loss / max(1, n_samples), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "roc_auc": round(roc, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Tier 2A DyadGCN-Lite.")
    parser.add_argument("--manifest", type=str, default=str(DATASETS_DIR / "dataset_manifest.json"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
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

    train_ds = PoseCacheDataset(train_recs, augment=True)
    val_ds = PoseCacheDataset(val_recs, augment=False)
    if len(train_ds) == 0 or len(val_ds) == 0:
        print(f"[ERROR] Pose cache empty (train={len(train_ds)}, val={len(val_ds)}). Run extract_pose_cache.py first.", file=sys.stderr)
        return 1

    device, amp_dtype, use_scaler = _select_device_and_amp(args.device)
    workers = 0 if device.type == "cpu" else max(0, int(args.num_workers))
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    model = DyadGCNLite(in_channels=3, num_classes=2, dropout=0.25).to(device)
    param_count = count_parameters(model)
    print(
        f"[TRAIN 2A] DyadGCN-Lite | params={param_count:,} | train={len(train_ds)} val={len(val_ds)} "
        f"| device={device} amp={amp_dtype}"
    )
    print(f"[TRAIN 2A] Filter stats | train={train_ds.filter_stats} | val={val_ds.filter_stats}")

    pos_cnt = sum(lbl for _, lbl in train_ds.items)
    neg_cnt = len(train_ds) - pos_cnt
    weights = torch.tensor(
        [len(train_ds) / max(1, 2 * neg_cnt), len(train_ds) / max(1, 2 * pos_cnt)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CKPT_DIR / "dyadgcn_lite_best.pt"

    best_val: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(x)
                    loss = criterion(logits, y)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        scheduler.step()
        train_loss = round(running_loss / max(1, n_seen), 5)
        val_metrics = evaluate(model, val_loader, criterion, device, amp_dtype)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_f1": val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_fpr": val_metrics["fpr"],
            "val_roc_auc": val_metrics["roc_auc"],
        }
        history.append(row)
        print(f"EPOCH_METRIC {json.dumps(row)}")

        if is_better_val_checkpoint(val_metrics, best_val):
            best_val = {**val_metrics, "epoch": epoch, "train_loss": train_loss}
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "params": param_count,
                    "arch": "DyadGCNLite",
                },
                best_path,
            )
            print(f"CHECKPOINT_SAVED: models/checkpoints/{best_path.name}")

    report = {
        "model": "DyadGCN-Lite",
        "params": param_count,
        "selection_metric": "val_roc_auc",
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "filter_stats": {
            "train": train_ds.filter_stats,
            "val": val_ds.filter_stats,
        },
        "best_val": best_val,
        "history": history,
    }
    metrics_path = RUNTIME_DIR / "train_2a_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Tier 2A metrics to {metrics_path} | best_val={best_val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
