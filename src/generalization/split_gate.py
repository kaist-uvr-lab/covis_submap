"""Zero-GT automatic split-or-keep gate based on L31 K_cosine graph modularity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from src.interventions.auto_partition import partition_from_similarity_matrix


@dataclass(frozen=True)
class SplitGateConfig:
    """Pre-registered thresholds fixed before running Apart-2 or Office-0 (no per-scene tuning)."""

    min_contrast: float = 0.25  # intra_mean - cross_mean
    max_cross_ratio: float = 0.60  # cross_mean / intra_mean
    max_ncut: float = 0.75  # normalized cut in [0, 2]; uniform open space ~ 1.0


def evaluate_split_gate(
    sim_mat: np.ndarray,
    cfg: SplitGateConfig = SplitGateConfig(),
) -> Dict[str, Any]:
    """Decide whether a scene has a weak-covisibility multi-room boundary (SPLIT) or is
    a well-connected open space (KEEP), using strictly the internal similarity matrix (ZERO GT).
    """
    arr = np.asarray(sim_mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError(f"Expected square similarity matrix with N>=2, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("sim_mat contains NaN or Inf values.")

    part = partition_from_similarity_matrix(arr, num_bridge=0)
    c0 = np.array(part["cluster_0"], dtype=np.int64)
    c1 = np.array(part["cluster_1"], dtype=np.int64)

    w = 0.5 * (arr + arr.T)
    w = np.clip(w, 0.0, None)
    np.fill_diagonal(w, 0.0)

    n = arr.shape[0]
    in_c0 = np.zeros(n, dtype=bool)
    in_c0[c0] = True
    in_c1 = ~in_c0
    off_diag = ~np.eye(n, dtype=bool)

    intra_mask = ((in_c0[:, None] & in_c0[None, :]) | (in_c1[:, None] & in_c1[None, :])) & off_diag
    cross_mask = (in_c0[:, None] & in_c1[None, :]) | (in_c1[:, None] & in_c0[None, :])

    intra_mean = float(w[intra_mask].mean()) if np.any(intra_mask) else 0.0
    cross_mean = float(w[cross_mask].mean()) if np.any(cross_mask) else 0.0
    contrast = intra_mean - cross_mean
    cross_ratio = cross_mean / max(intra_mean, 1e-6)

    cut_val = float(w[np.ix_(c0, c1)].sum())
    vol_0 = float(w[c0].sum())
    vol_1 = float(w[c1].sum())
    ncut = (cut_val / max(vol_0, 1e-12)) + (cut_val / max(vol_1, 1e-12))

    should_split = bool(
        (contrast >= cfg.min_contrast)
        and (cross_ratio <= cfg.max_cross_ratio)
        and (ncut <= cfg.max_ncut)
    )
    return {
        "should_split": should_split,
        "intra_mean": round(intra_mean, 4),
        "cross_mean": round(cross_mean, 4),
        "contrast": round(contrast, 4),
        "cross_ratio": round(cross_ratio, 4),
        "ncut": round(ncut, 4),
        "cluster_sizes": [int(c0.size), int(c1.size)],
        "thresholds": {
            "min_contrast": cfg.min_contrast,
            "max_cross_ratio": cfg.max_cross_ratio,
            "max_ncut": cfg.max_ncut,
        },
    }
