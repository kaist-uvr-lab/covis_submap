"""Wide-margin Split-or-Keep gate combining L31 K_cosine contrast with L31 attn_patch cross/intra ratio."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from src.interventions.auto_partition import partition_from_similarity_matrix


@dataclass(frozen=True)
class WideMarginGateConfig:
    """Combines K_cosine spectral clustering with L31 attention cross/intra ratio (3x wider margin
    than ncut alone across Apart-1/2, Office-0, and TUM real scenes)."""

    min_k_contrast: float = 0.25
    max_attn_cross_ratio: float = 0.515


def evaluate_wide_margin_gate(
    k_sim_mat: np.ndarray,
    attn_mat: np.ndarray,
    cfg: WideMarginGateConfig = WideMarginGateConfig(),
) -> Dict[str, Any]:
    """Decide SPLIT vs KEEP using strictly internal K_cosine + attention mass matrices (ZERO GT)."""
    k_arr = np.asarray(k_sim_mat, dtype=np.float64)
    a_arr = np.asarray(attn_mat, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[0] != k_arr.shape[1] or k_arr.shape[0] < 2:
        raise ValueError(f"Expected square k_sim_mat with N>=2, got {k_arr.shape}")
    if a_arr.shape != k_arr.shape:
        raise ValueError(f"Shape mismatch: k_sim_mat={k_arr.shape} vs attn_mat={a_arr.shape}")
    if not np.isfinite(k_arr).all() or not np.isfinite(a_arr).all():
        raise ValueError("Input matrices contain NaN or Inf values.")

    part = partition_from_similarity_matrix(k_arr, num_bridge=0)
    c0 = np.array(part["cluster_0"], dtype=np.int64)
    c1 = np.array(part["cluster_1"], dtype=np.int64)

    n = k_arr.shape[0]
    in0 = np.zeros(n, dtype=bool)
    in0[c0] = True
    in1 = ~in0
    od = ~np.eye(n, dtype=bool)
    intra_mask = ((in0[:, None] & in0[None, :]) | (in1[:, None] & in1[None, :])) & od
    cross_mask = (in0[:, None] & in1[None, :]) | (in1[:, None] & in0[None, :])

    k_sym = np.clip(0.5 * (k_arr + k_arr.T), 0.0, None)
    a_sym = np.clip(0.5 * (a_arr + a_arr.T), 0.0, None)

    k_intra = float(k_sym[intra_mask].mean()) if np.any(intra_mask) else 0.0
    k_cross = float(k_sym[cross_mask].mean()) if np.any(cross_mask) else 0.0
    k_contrast = k_intra - k_cross

    a_intra = float(a_sym[intra_mask].mean()) if np.any(intra_mask) else 0.0
    a_cross = float(a_sym[cross_mask].mean()) if np.any(cross_mask) else 0.0
    attn_cross_ratio = a_cross / max(a_intra, 1e-12)

    should_split = bool(
        (k_contrast >= cfg.min_k_contrast) and (attn_cross_ratio <= cfg.max_attn_cross_ratio)
    )
    return {
        "should_split": should_split,
        "k_intra_mean": round(k_intra, 4),
        "k_cross_mean": round(k_cross, 4),
        "k_contrast": round(k_contrast, 4),
        "attn_intra_mean": round(a_intra, 6),
        "attn_cross_mean": round(a_cross, 6),
        "attn_cross_ratio": round(attn_cross_ratio, 4),
        "cluster_sizes": [int(c0.size), int(c1.size)],
        "thresholds": {
            "min_k_contrast": cfg.min_k_contrast,
            "max_attn_cross_ratio": cfg.max_attn_cross_ratio,
        },
    }
