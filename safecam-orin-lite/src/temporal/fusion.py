"""Causal score fusion between Tier 2A (DyadGCN-Lite) and optional Tier 2B (RGB ROI)."""
import numpy as np


def joint_visibility(features) -> float:
    """Estimate fraction of reliable skeleton joints (conf >= 0.25) in a (7, T, 17, 2) window."""
    if features is None or not isinstance(features, np.ndarray) or features.ndim != 4:
        return 1.0
    return float((features[2] >= 0.25).mean())


def fuse_scores(score_2a: float, score_2b, alpha: float = 0.5, *,
                visibility: float = 1.0, occlusion_adapt: bool = True) -> float:
    """Combine Tier 2A and Tier 2B probabilities with occlusion-aware weighting.

    Falls back cleanly to score_2a whenever Tier 2B is disabled or unavailable.
    """
    if not np.isfinite(score_2a):
        raise ValueError("Điểm Tầng 2A không hữu hạn")
    if score_2b is None:
        return float(score_2a)
    if not np.isfinite(score_2b):
        raise ValueError("Điểm Tầng 2B không hữu hạn")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Trọng số hợp nhất alpha phải nằm trong [0, 1]")
    eff_alpha = float(alpha)
    if occlusion_adapt and visibility < 0.50:
        # Under heavy skeleton occlusion, trust the RGB ROI branch proportionally more.
        scale = max(0.35, float(visibility) / 0.50)
        eff_alpha = float(alpha * scale)
    fused = eff_alpha * float(score_2a) + (1.0 - eff_alpha) * float(score_2b)
    return float(min(1.0, max(0.0, fused)))
