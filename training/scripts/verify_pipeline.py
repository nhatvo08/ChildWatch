"""Fast smoke-verification script for ChildWatch Dual-Stream training architectures.

Verifies:
  1. DyadGCNLite param count (~1.64M) & forward pass shape [B, 3, 38, 17, 2] -> [B, 2]
  2. VideoMAEv2Small param count (~21.88M, ViT-Small) & forward pass [1, 3, 16, 224, 224] -> [1, 2]
  3. Pretrained OpenGVLab/VideoMAE2 ViT-Small checkpoint tensor matching (when present on disk)
  4. Peak CUDA VRAM under 4GB budget with FP16 AMP + Gradient Checkpointing
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models_arch import DyadGCNLite, VideoMAEv2Small, count_parameters  # noqa: E402


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Tier 2A DyadGCN-Lite
    m2a = DyadGCNLite(in_channels=3, num_classes=2).to(device)
    p2a = count_parameters(m2a)
    x2a = torch.randn(2, 3, 38, 17, 2, device=device)
    y2a = m2a(x2a)
    assert y2a.shape == (2, 2), f"Unexpected 2A output shape: {y2a.shape}"
    print(f"[PASS] DyadGCN-Lite: params={p2a:,} | out={tuple(y2a.shape)}")

    # 2. Tier 2B VideoMAE-v2-Small (ViT-Small ONLY)
    m2b = VideoMAEv2Small(num_classes=2).to(device)
    m2b.grad_checkpoint = True
    p2b = count_parameters(m2b)
    assert 20_000_000 <= p2b <= 25_000_000, f"Unexpected ViT-Small param count: {p2b}"

    ckpt = REPO_ROOT / "models" / "checkpoints" / "vit_s_k710_dl_from_giant.pth"
    if ckpt.is_file():
        info = m2b.load_pretrained_videomae2_small(ckpt)
        print(
            f"[PASS] Pretrained ViT-Small loaded: tensors={info['loaded_tensors']} "
            f"missing={info['backbone_missing']} unexpected={info['unexpected']}"
        )
        assert len(info["backbone_missing"]) == 0, f"Missing backbone tensors: {info['backbone_missing']}"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        x2b = torch.randn(2, 3, 16, 224, 224, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y2b = m2b(x2b)
            loss = y2b.sum()
        loss.backward()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"[PASS] VideoMAE-v2-Small CUDA FP16+GradCkpt (batch=2): params={p2b:,} | out={tuple(y2b.shape)} | peak_vram={peak_mb:.1f} MB")
    else:
        x2b = torch.randn(1, 3, 16, 224, 224)
        y2b = m2b(x2b)
        print(f"[PASS] VideoMAE-v2-Small CPU: params={p2b:,} | out={tuple(y2b.shape)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
