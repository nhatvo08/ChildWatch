"""Shared Full Config A Dual-Stream PyTorch architectures.

1. DyadGCNLite (~1.64M params): Tier 2A skeleton interaction graph network
   Input:  [B, 3, 38, 17, 2] -> Output: [B, 2] logits
2. VideoMAEv2Small (~21.88M params, ViT-Small): Tier 2B RGB tubelet transformer
   Input:  [B, 3, 16, 224, 224] -> Output: [B, 2] logits

Both modules are strictly TensorRT FP16 / ONNX opset 17 compatible.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

# COCO-17 skeleton edges
COCO17_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 5), (0, 6),
)

# COCO-17 symmetric left/right pairs for horizontal flip augmentation
COCO17_FLIP_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_coco17_adjacency() -> torch.Tensor:
    """Build 3-partition normalized adjacency tensor A of shape (3, 17, 17)."""
    v = 17
    eye = np.eye(v, dtype=np.float32)
    adj = np.zeros((v, v), dtype=np.float32)
    for i, j in COCO17_EDGES:
        adj[i, j] = 1.0
        adj[j, i] = 1.0

    # Normalize symmetric adjacency
    deg = adj.sum(axis=1, keepdims=True)
    deg_inv = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    norm_adj = deg_inv * adj * deg_inv.T

    # 2-hop neighborhood
    adj2 = np.clip(adj @ adj, 0.0, 1.0)
    np.fill_diagonal(adj2, 0.0)
    deg2 = adj2.sum(axis=1, keepdims=True)
    deg2_inv = np.where(deg2 > 0, 1.0 / np.sqrt(deg2), 0.0)
    norm_adj2 = deg2_inv * adj2 * deg2_inv.T

    stacked = np.stack([eye, norm_adj, norm_adj2], axis=0)
    return torch.from_numpy(stacked)


class STGCNBlock(nn.Module):
    """Spatial-Temporal Graph Convolution block (ONNX opset 17 friendly)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_subsets: int = 3,
        temporal_kernel: int = 5,
        stride: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_subsets = num_subsets
        self.gcn_conv = nn.Conv2d(in_channels, out_channels * num_subsets, kernel_size=1)
        self.gcn_bn = nn.BatchNorm2d(out_channels)
        pad = (temporal_kernel - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(temporal_kernel, 1),
                stride=(stride, 1),
                padding=(pad, 0),
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        if in_channels == out_channels and stride == 1:
            self.residual: nn.Module = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [N, C, T, V], adj: [K, V, V]
        res = self.residual(x)
        n, _, t, v = x.shape
        g = self.gcn_conv(x)  # [N, K*Cout, T, V]
        c_out = g.shape[1] // self.num_subsets
        g = g.view(n, self.num_subsets, c_out, t, v)
        # Contract across K and V -> [N, Cout, T, V]
        out = torch.einsum("nkctv,kvw->nctw", g, adj)
        out = self.act(self.gcn_bn(out))
        out = self.tcn(out)
        return self.act(out + res)


class DyadGCNLite(nn.Module):
    """Tier 2A Skeleton Dyad Graph Convolutional Network (~1.64M params).

    Input:  skeleton [B, 3, T=38, V=17, M=2]
    Output: logits   [B, 2] (index 0: non_fight, index 1: fight)
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        self.register_buffer("adj", build_coco17_adjacency())
        # Input enrichment per person: [x, y, conf, vx, vy, rel_x, rel_y, rel_dist] = 8 channels
        self.in_bn = nn.BatchNorm2d(8)
        self.blocks = nn.ModuleList(
            [
                STGCNBlock(8, 64, stride=1, dropout=0.10),
                STGCNBlock(64, 64, stride=1, dropout=0.10),
                STGCNBlock(64, 128, stride=2, dropout=0.15),
                STGCNBlock(128, 128, stride=1, dropout=0.15),
                STGCNBlock(128, 256, stride=2, dropout=0.20),
                STGCNBlock(256, 256, stride=1, dropout=0.20),
            ]
        )
        # Dyad interaction head merges person A, person B, and |A - B| features
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, skeleton: torch.Tensor) -> torch.Tensor:
        # skeleton: [B, 3, T, V=17, M=2]
        b, _, t, v, m = skeleton.shape
        pos = skeleton[:, :2]  # [B, 2, T, V, 2]
        conf = skeleton[:, 2:3]  # [B, 1, T, V, 2]

        # Frame-to-frame velocity
        vel = torch.zeros_like(pos)
        vel[:, :, 1:] = pos[:, :, 1:] - pos[:, :, :-1]

        # Cross-person relative offset (person_other - person_self)
        other_pos = torch.flip(pos, dims=[4])
        rel = other_pos - pos  # [B, 2, T, V, 2]
        rel_dist = torch.sqrt((rel * rel).sum(dim=1, keepdim=True) + 1e-6)  # [B, 1, T, V, 2]

        feat = torch.cat([pos, conf, vel, rel, rel_dist], dim=1)  # [B, 8, T, V, 2]
        # Fold M into batch for shared per-person ST-GCN backbone
        x = feat.permute(0, 4, 1, 2, 3).reshape(b * m, 8, t, v)
        x = self.in_bn(x)
        for blk in self.blocks:
            x = blk(x, self.adj)

        # Global average pooling over (T', V) -> [B, M, C]
        pooled = x.mean(dim=(2, 3)).view(b, m, -1)
        p0 = pooled[:, 0, :]
        p1 = pooled[:, 1, :]
        sym_mean = 0.5 * (p0 + p1)
        sym_max = torch.maximum(p0, p1)
        sym_diff = torch.abs(p0 - p1)
        dyad_vec = torch.cat([sym_mean, sym_max, sym_diff], dim=1)
        return self.head(dyad_vec)


# ---------------------------------------------------------------------------
# Tier 2B: VideoMAE-v2-Small (ViT-Small, 21.88M backbone params)
# ---------------------------------------------------------------------------
def _sinusoidal_pos_embed(n_position: int, d_hid: int) -> torch.Tensor:
    position = torch.arange(n_position, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_hid, 2, dtype=torch.float32) * (-math.log(10000.0) / d_hid)
    )
    pe = torch.zeros(1, n_position, d_hid, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return pe


class VideoMAEAttention(nn.Module):
    """Multi-head self-attention matching OpenGVLab VideoMAE2 checkpoint tensor names."""

    def __init__(self, dim: int = 384, num_heads: int = 6, qkv_bias: bool = True, drop: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("q_bias", None)
            self.register_parameter("v_bias", None)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv_bias = None
        if self.q_bias is not None and self.v_bias is not None:
            zeros = torch.zeros_like(self.q_bias)
            qkv_bias = torch.cat((self.q_bias, zeros, self.v_bias), dim=0)
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if torch.onnx.is_in_onnx_export():
            # Explicit matmul attention for clean ONNX opset 17 + TensorRT FP16 export
            attn = torch.matmul(q * self.scale, k.transpose(-2, -1))
            attn = attn.softmax(dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        else:
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class VideoMAEMlp(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class VideoMAEBlock(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = VideoMAEAttention(dim=dim, num_heads=num_heads, qkv_bias=True, drop=drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = VideoMAEMlp(dim=dim, hidden_dim=int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed3D(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 16,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 384,
    ) -> None:
        super().__init__()
        self.num_patches = (num_frames // tubelet_size) * (img_size // patch_size) * (img_size // patch_size)
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class VideoMAEv2Small(nn.Module):
    """VideoMAE-v2-Small (ViT-Small: dim=384, depth=12, heads=6, ~21.88M params).

    STRICTLY ViT-Small (NEVER ViT-Base).
    Input:  video [B, 3, 16, 224, 224] (ImageNet-normalized float32)
    Output: logits [B, 2]
    """

    def __init__(
        self,
        num_classes: int = 2,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.grad_checkpoint = False
        self.patch_embed = PatchEmbed3D(embed_dim=embed_dim)
        self.register_buffer(
            "pos_embed",
            _sinusoidal_pos_embed(self.patch_embed.num_patches, embed_dim),
        )
        self.blocks = nn.ModuleList(
            [VideoMAEBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.0, drop=0.0) for _ in range(depth)]
        )
        self.fc_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, num_classes)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for name, param in self.named_parameters():
            if name.startswith(("head.", "fc_norm.")):
                param.requires_grad = True
            else:
                param.requires_grad = trainable

    def load_pretrained_videomae2_small(self, ckpt_path: Path) -> dict[str, Any]:
        """Load OpenGVLab/VideoMAE2 vit_s_k710_dl_from_giant.pth into backbone."""
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = raw.get("module", raw.get("model", raw.get("state_dict", raw)))
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in state.items():
            nk = k
            for prefix in ("module.", "encoder."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix) :]
            if nk.startswith("head.") or nk == "pos_embed":
                continue
            if nk == "norm.weight":
                nk = "fc_norm.weight"
            elif nk == "norm.bias":
                nk = "fc_norm.bias"
            cleaned[nk] = v

        incompatible = self.load_state_dict(cleaned, strict=False)
        # Filter expected classifier head and sinusoidal pos_embed buffer from missing
        backbone_missing = [
            k for k in incompatible.missing_keys if not k.startswith("head.") and k != "pos_embed"
        ]
        return {
            "loaded_tensors": len(cleaned) - len(incompatible.unexpected_keys),
            "backbone_missing": backbone_missing,
            "unexpected": list(incompatible.unexpected_keys),
            "total_params": sum(p.numel() for p in self.parameters()),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        pooled = self.fc_norm(x.mean(dim=1))
        return self.head(self.head_drop(pooled))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
