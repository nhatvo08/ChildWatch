"""Self-contained Tier 2B RGB backbones: VideoMAE-v2-Small (3D) and 4-Segment ViT-Small (2D+T).

Initialized deterministically from a fixed seed with zero external weight downloads.
Disabled by default in SafeCam-Orin Lite until Ablation and hardware gates pass.
"""
import math
from pathlib import Path
from threading import Semaphore

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.ops.lab import MODELS

T2B_DIR = MODELS / "checkpoints"
VIDEOMAE_CKPT = T2B_DIR / "tier2b-videomae-small.pt"
VIT_SEG4_CKPT = T2B_DIR / "tier2b-vit-small-seg4.pt"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sinusoidal_pos(length, dim):
    pos = torch.arange(length, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(1, length, dim, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div)
    return pe


class TransformerBlock(nn.Module):
    def __init__(self, dim=384, heads=6, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + self.drop(self.proj(attn))
        x = x + self.mlp(self.norm2(x))
        return x


class AttentivePoolHead(nn.Module):
    def __init__(self, dim=384, num_classes=2, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        h = self.norm(x)
        w = self.score(h).softmax(dim=1)
        pooled = (h * w).sum(dim=1)
        return self.fc(self.drop(pooled))


class VideoMAEv2Small(nn.Module):
    """3D tubelet Vision Transformer (Small: dim=384, depth=12, heads=6, ~22M params).

    Input: [B, 3, 16, 224, 224] in [0, 1] -> Output: [B, 2] logits.
    """

    kind = "videomae_v2_small"
    classes = ("normal_play", "fight_bullying")

    def __init__(self, dim=384, depth=12, heads=6, frames=16, img_size=224, dropout=0.3):
        super().__init__()
        self.frames = frames
        self.img_size = img_size
        self.grad_checkpoint = False
        self.patch = nn.Conv3d(3, dim, kernel_size=(2, 16, 16), stride=(2, 16, 16))
        num_tokens = (frames // 2) * (img_size // 16) * (img_size // 16)
        self.register_buffer("pos_embed", sinusoidal_pos(num_tokens, dim))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1))
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.head = AttentivePoolHead(dim, 2, dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(x)


class ViTSmallSeg4(nn.Module):
    """2D ViT-Small backbone (~22M) + 4-Segment Temporal Transformer over [-1.5s .. +2.5s].

    Input: [B, 4, K, 3, 224, 224] in [0, 1] -> Output: [B, 2] logits.
    """

    kind = "vit_small_seg4"
    classes = ("normal_play", "fight_bullying")

    def __init__(self, dim=384, depth=12, heads=6, segments=4, per_segment=3,
                 img_size=224, dropout=0.3):
        super().__init__()
        self.segments = segments
        self.per_segment = per_segment
        self.img_size = img_size
        self.grad_checkpoint = False
        self.patch = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        num_patches = (img_size // 16) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.spatial_norm = nn.LayerNorm(dim)
        self.intra_attn = nn.Linear(dim, 1)
        self.seg_embed = nn.Parameter(torch.zeros(1, segments, dim))
        self.temporal = TransformerBlock(dim, heads, drop=dropout)
        self.head = AttentivePoolHead(dim, 2, dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.seg_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def encode_frames(self, frames):
        b = frames.shape[0]
        x = (frames - self.mean) / self.std
        x = self.patch(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls, x), dim=1) + self.pos_embed
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.spatial_norm(x)[:, 0]

    def forward(self, x):
        b, s, k, c, h, w = x.shape
        flat = x.reshape(b * s * k, c, h, w)
        feats = self.encode_frames(flat).reshape(b, s, k, -1)
        weights = self.intra_attn(feats).softmax(dim=2)
        seg_repr = (feats * weights).sum(dim=2) + self.seg_embed[:, :s]
        temporal = self.temporal(seg_repr)
        return self.head(temporal)


def build_tier2b(kind: str, seed: int = 731, *, per_segment: int = 3,
                 dropout: float = 0.3, device=None):
    """Build a deterministic-seed Tier 2B model with zero external downloads."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if kind == "videomae_v2_small":
        model = VideoMAEv2Small(dropout=dropout)
    elif kind == "vit_small_seg4":
        model = ViTSmallSeg4(per_segment=per_segment, dropout=dropout)
    else:
        raise ValueError(f"Không hỗ trợ kiến trúc Tầng 2B: {kind}")
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(target)


def load_tier2b(path: Path, device=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    kind = payload["kind"]
    per_segment = int(payload.get("per_segment", 3))
    seed = int(payload.get("seed", 731))
    model = build_tier2b(kind, seed=seed, per_segment=per_segment, device="cpu")
    model.load_state_dict(payload["state_dict"])
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(target).eval(), payload


class Tier2BScorer:
    """Serialized (Semaphore=1) Tier 2B scorer reading causal ROIs from PairROIBuffer."""

    def __init__(self, model, kind: str, *, per_segment: int = 3):
        self.model = model.eval()
        self.kind = kind
        self.per_segment = per_segment
        self._sem = Semaphore(1)

    @torch.inference_mode()
    def score_pair(self, roi_buffer, key, t: float):
        if roi_buffer is None:
            return None
        if self.kind == "videomae_v2_small":
            arr = roi_buffer.sample_uniform(key, t, frames=16, window=3.2)
        elif self.kind == "vit_small_seg4":
            arr = roi_buffer.sample_segments(key, t, segments=4,
                                             per_segment=self.per_segment, window=4.0)
        else:
            return None
        if arr is None:
            return None
        device = next(self.model.parameters()).device
        with self._sem:
            tensor_in = torch.from_numpy(arr[None]).to(device)
            prob = float(self.model(tensor_in).softmax(1)[0, 1])
        if not np.isfinite(prob):
            raise ValueError("Điểm Tầng 2B không hữu hạn")
        return prob
