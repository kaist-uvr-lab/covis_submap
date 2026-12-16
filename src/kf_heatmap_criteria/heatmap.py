"""L31 K-K patch heatmap computation and 3x3 spatial grid-coverage summary."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import numpy as np
from scipy.ndimage import label as cc_label


def _is_real_scalar(value: object) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
    )


def _validate_numeric_array(arr: object, ndim: int, name: str) -> np.ndarray:
    if isinstance(arr, (str, bytes, bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric array")
    raw = np.asarray(arr)
    if raw.dtype.kind not in ("f", "i", "u") or raw.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D real numeric array, got shape={raw.shape}, dtype={raw.dtype}")
    out = raw.astype(np.float64, copy=False)
    if out.size == 0 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return out


def _l2_normalize_last(x: np.ndarray, name: str) -> np.ndarray:
    m = np.max(np.abs(x), axis=-1, keepdims=True)
    if np.any(m <= 1e-12):
        raise ValueError(f"{name} contains near-zero key vector")
    scaled = x / m
    norms = np.linalg.norm(scaled, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError(f"{name} normalization failed")
    return scaled / norms


def compute_patch_heatmap(
    k_map: np.ndarray,
    k_query: np.ndarray,
    grid_hw: tuple[int, int] | None = None,
    topk: int = 1,
) -> np.ndarray:
    """Compute per-patch top-k mean L31 K-K cosine similarity against the full map KV bank.

    Args:
        k_map: Map key tensor of shape (K, H, P_map, D) (all existing KFs).
        k_query: Query key tensor of shape (H, P_q, D).
        grid_hw: Optional (grid_h, grid_w) to reshape output into 2D heatmap.
        topk: Number of best-matching KFs to average per patch (1 = max over KFs; >=2 = multi-view support).

    Returns:
        1D array of shape (P_q,) or 2D array of shape (grid_h, grid_w) in [-1, 1].
    """
    if not isinstance(topk, numbers.Integral) or isinstance(topk, (bool, np.bool_)) or int(topk) < 1:
        raise ValueError("topk must be a positive integer")
    km = _validate_numeric_array(k_map, 4, "k_map")
    kq = _validate_numeric_array(k_query, 3, "k_query")
    if km.shape[1] != kq.shape[0] or km.shape[3] != kq.shape[2]:
        raise ValueError(f"Head/dim mismatch: k_map={km.shape}, k_query={kq.shape}")

    u_map = _l2_normalize_last(km, "k_map")
    u_q = _l2_normalize_last(kq, "k_query")
    n_heads = float(u_q.shape[0])

    # sims[f, q, p] = (1/H) * sum_h <u_q[h, q], u_map[f, h, p]>
    per_kf_max = np.empty((u_map.shape[0], u_q.shape[1]), dtype=np.float64)
    for fi in range(u_map.shape[0]):
        sim_f = np.einsum("hqd,hpd->qp", u_q, u_map[fi], optimize=True) / n_heads
        sim_f = np.clip(sim_f, -1.0, 1.0)
        per_kf_max[fi] = sim_f.max(axis=1)

    k_eff = min(int(topk), u_map.shape[0])
    if k_eff == 1:
        hm = per_kf_max.max(axis=0)
    else:
        hm = np.sort(per_kf_max, axis=0)[-k_eff:].mean(axis=0)
    if grid_hw is not None:
        if (
            not isinstance(grid_hw, tuple)
            or len(grid_hw) != 2
            or any(
                not isinstance(v, numbers.Integral) or isinstance(v, (bool, np.bool_)) or int(v) < 1
                for v in grid_hw
            )
        ):
            raise ValueError("grid_hw must be a 2-tuple of positive ints")
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        if gh * gw != hm.shape[0]:
            raise ValueError(f"grid_hw={grid_hw} does not match P_q={hm.shape[0]}")
        return hm.reshape(gh, gw)
    return hm


@dataclass(frozen=True)
class HeatmapStats:
    hm_mean: float
    supported_ratio: float
    novel_ratio: float
    grid3x3_cov: float
    max_novel_cc_ratio: float


def summarize_heatmap(
    hm_2d: np.ndarray,
    tau_support: float = 0.80,
    cell_min_frac: float = 0.20,
) -> HeatmapStats:
    """Summarize a 2D patch heatmap into global mean, support/novel ratios, and 3x3 coverage."""
    if not _is_real_scalar(tau_support) or not (-1.0 <= float(tau_support) <= 1.0):
        raise ValueError("tau_support must be finite in [-1, 1]")
    if not _is_real_scalar(cell_min_frac) or not (0.0 < float(cell_min_frac) <= 1.0):
        raise ValueError("cell_min_frac must be finite in (0, 1]")

    hm = _validate_numeric_array(hm_2d, 2, "hm_2d")
    gh, gw = hm.shape
    if gh < 3 or gw < 3:
        raise ValueError(f"hm_2d must be at least 3x3 for 3x3 grid coverage, got {hm.shape}")
    if np.any(hm < -1.0 - 1e-6) or np.any(hm > 1.0 + 1e-6):
        raise ValueError("hm_2d values must lie in [-1, 1]")
    hm = np.clip(hm, -1.0, 1.0)

    tau = float(tau_support)
    c_min = float(cell_min_frac)
    sup = hm >= tau
    nov = ~sup
    total = float(gh * gw)

    sup_ratio = float(sup.sum()) / total
    nov_ratio = 1.0 - sup_ratio

    r_edges = np.linspace(0, gh, 4, dtype=int)
    c_edges = np.linspace(0, gw, 4, dtype=int)
    covered = 0
    for ri in range(3):
        for ci in range(3):
            cell = sup[r_edges[ri]:r_edges[ri + 1], c_edges[ci]:c_edges[ci + 1]]
            if float(cell.mean()) >= c_min:
                covered += 1
    grid3x3_cov = covered / 9.0

    if nov.any():
        labeled, _ = cc_label(nov)
        sizes = np.bincount(labeled.ravel())[1:]
        max_nov_cc = float(sizes.max()) / total if len(sizes) else 0.0
    else:
        max_nov_cc = 0.0

    return HeatmapStats(
        hm_mean=float(np.mean(hm)),
        supported_ratio=sup_ratio,
        novel_ratio=nov_ratio,
        grid3x3_cov=grid3x3_cov,
        max_novel_cc_ratio=max_nov_cc,
    )

