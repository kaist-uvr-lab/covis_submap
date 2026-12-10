"""Online map/room recognition and out-of-map detection using frozen L31 K_cosine key banks (ZERO VPR, ZERO GT)."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def score_query_against_key_banks(
    query_k: np.ndarray,
    submap_key_banks: Dict[str, np.ndarray],
    topk: int = 4,
) -> Dict[str, Any]:
    """Score a query L31 key vector (H, D) against each submap's key bank (H, K_m, D).

    Computes head-averaged cosine similarity to every KF in each submap bank and takes
    the top-k mean similarity per submap (deterministic tie-break by submap name).
    """
    q = np.asarray(query_k, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] < 1 or q.shape[1] < 1 or not np.isfinite(q).all():
        raise ValueError(f"Expected non-empty finite query_k shape (H>=1, D>=1), got {q.shape}")
    if not submap_key_banks:
        raise ValueError("submap_key_banks must be non-empty.")
    if int(topk) < 1:
        raise ValueError(f"topk must be >= 1, got {topk}")

    q_norm = _normalize_rows(q)  # (H, D)
    scores: Dict[str, float] = {}
    max_scores: Dict[str, float] = {}

    for name, bank in submap_key_banks.items():
        b = np.asarray(bank, dtype=np.float64)
        if b.ndim != 3 or b.shape[0] != q.shape[0] or b.shape[2] != q.shape[1] or b.shape[1] < 1:
            raise ValueError(f"Submap '{name}' bank shape {b.shape} incompatible with query {q.shape}")
        if not np.isfinite(b).all():
            raise ValueError(f"Submap '{name}' bank contains NaN or Inf.")
        b_norm = _normalize_rows(b)  # (H, K_m, D)
        # Head-averaged cosine similarity to each KF in bank: (K_m,)
        per_kf = np.einsum("hd,hkd->hk", q_norm, b_norm).mean(axis=0)
        k_eff = min(int(topk), per_kf.shape[0])
        top_vals = np.sort(per_kf)[-k_eff:]
        scores[name] = float(top_vals.mean())
        max_scores[name] = float(per_kf.max())

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    return {
        "best_submap": best_name,
        "best_score": round(best_score, 6),
        "best_max_score": round(max_scores[best_name], 6),
        "margin": round(best_score - second_score, 6),
        "submap_scores": {k: round(v, 6) for k, v in scores.items()},
    }


def compute_binary_roc_auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Compute exact Mann-Whitney U ROC-AUC for binary labels (handling ties accurately)."""
    s = np.asarray(list(scores), dtype=np.float64)
    y = np.asarray(list(labels), dtype=bool)
    if s.ndim != 1 or y.ndim != 1 or s.shape[0] != y.shape[0] or s.shape[0] < 2:
        raise ValueError("scores and labels must be 1D arrays of equal length >= 2.")
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN or Inf.")
    pos = s[y]
    neg = s[~y]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Both positive and negative classes are required for ROC-AUC.")
    diff = pos[:, None] - neg[None, :]
    auc = (np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / float(pos.size * neg.size)
    return float(auc)
