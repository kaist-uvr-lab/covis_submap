"""GT-depth 3D surface point cloud reconstruction metrics (Accuracy, Completeness, Chamfer, F-score)
and multi-seed summary statistics.

Always applies the EXACT global camera Sim(3) transformation (zero separate point-cloud ICP fitting).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from scipy.spatial import cKDTree


def backproject_gt_depth_pointcloud(
    depths_m: np.ndarray,
    c2w_poses: np.ndarray,
    fx: float = 600.0,
    fy: float = 600.0,
    cx: float = 599.5,
    cy: float = 339.5,
    stride: int = 8,
    min_depth_m: float = 0.1,
    max_depth_m: float = 10.0,
) -> np.ndarray:
    """Backproject (N, H, W) metric GT depth maps using OpenCV c2w poses into world 3D points (M, 3)."""
    d_arr = np.asarray(depths_m, dtype=np.float64)
    p_arr = np.asarray(c2w_poses, dtype=np.float64)
    if d_arr.ndim != 3:
        raise ValueError(f"Expected depths_m shape (N, H, W), got {d_arr.shape}")
    n, h, w = d_arr.shape
    if p_arr.shape != (n, 4, 4):
        raise ValueError(f"Expected c2w_poses shape ({n}, 4, 4), got {p_arr.shape}")
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")

    ys = np.arange(0, h, stride, dtype=np.float64)
    xs = np.arange(0, w, stride, dtype=np.float64)
    uu, vv = np.meshgrid(xs, ys)
    x_ray = (uu - cx) / fx
    y_ray = (vv - cy) / fy

    pts_world_list = []
    for i in range(n):
        z = d_arr[i, ::stride, ::stride]
        valid = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
        if not np.any(valid):
            continue
        zv = z[valid]
        xc = x_ray[valid] * zv
        yc = y_ray[valid] * zv
        pts_cam = np.stack([xc, yc, zv], axis=1)  # (K, 3)
        r = p_arr[i, :3, :3]
        t = p_arr[i, :3, 3]
        pts_w = pts_cam @ r.T + t[None, :]
        pts_world_list.append(pts_w)

    if not pts_world_list:
        raise ValueError("No valid GT depth points found after filtering.")
    return np.concatenate(pts_world_list, axis=0).astype(np.float64)


def _filter_finite_points(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty (M, 3) point cloud, got {arr.shape}")
    arr = arr[np.isfinite(arr).all(axis=1)]
    if arr.shape[0] == 0:
        raise ValueError("Point cloud has zero finite points.")
    return arr


def _deterministic_subsample(pts: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    arr = _filter_finite_points(pts)
    if max_points > 0 and arr.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(arr.shape[0], size=max_points, replace=False)
        arr = arr[idx]
    return arr


def compute_chamfer_acc_comp(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    sim3_scale: float,
    sim3_rot: np.ndarray,
    sim3_trans: np.ndarray,
    max_points: int = 30000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Transform pred_xyz by the exact global camera Sim(3) and compute bidirectional 3D surface metrics.

    Builds nearest-neighbor trees on the FULL valid reference clouds so subsampling never introduces
    artificial sampling-gap error; `max_points` limits only the query points averaged.
    """
    r = np.asarray(sim3_rot, dtype=np.float64)
    t = np.asarray(sim3_trans, dtype=np.float64)
    if r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(sim3_scale) or sim3_scale <= 0.0:
        raise ValueError("Invalid Sim(3) parameters for 3D surface evaluation.")

    pred_full = _filter_finite_points(pred_xyz)
    gt_full = _filter_finite_points(gt_xyz)
    pred_aligned_full = float(sim3_scale) * (pred_full @ r.T) + t[None, :]

    pred_query = _deterministic_subsample(pred_aligned_full, max_points=max_points, seed=seed)
    gt_query = _deterministic_subsample(gt_full, max_points=max_points, seed=seed + 1)

    tree_gt = cKDTree(gt_full)
    acc_dists_m, _ = tree_gt.query(pred_query, k=1)

    tree_pred = cKDTree(pred_aligned_full)
    comp_dists_m, _ = tree_pred.query(gt_query, k=1)

    acc_mean_cm = float(np.mean(acc_dists_m)) * 100.0
    acc_med_cm = float(np.median(acc_dists_m)) * 100.0
    comp_mean_cm = float(np.mean(comp_dists_m)) * 100.0
    comp_med_cm = float(np.median(comp_dists_m)) * 100.0
    chamfer_mean_cm = 0.5 * (acc_mean_cm + comp_mean_cm)
    chamfer_med_cm = 0.5 * (acc_med_cm + comp_med_cm)

    def _fscore(thr_m: float) -> float:
        p = float(np.mean(acc_dists_m <= thr_m))
        rc = float(np.mean(comp_dists_m <= thr_m))
        return (2.0 * p * rc / (p + rc)) if (p + rc) > 0.0 else 0.0

    return {
        "n_pred_eval": int(pred_query.shape[0]),
        "n_gt_eval": int(gt_query.shape[0]),
        "n_pred_full": int(pred_aligned_full.shape[0]),
        "n_gt_full": int(gt_full.shape[0]),
        "accuracy_mean_cm": round(acc_mean_cm, 3),
        "accuracy_med_cm": round(acc_med_cm, 3),
        "completeness_mean_cm": round(comp_mean_cm, 3),
        "completeness_med_cm": round(comp_med_cm, 3),
        "chamfer_mean_cm": round(chamfer_mean_cm, 3),
        "chamfer_med_cm": round(chamfer_med_cm, 3),
        "acc_under_5cm": round(float(np.mean(acc_dists_m <= 0.05)), 4),
        "comp_under_5cm": round(float(np.mean(comp_dists_m <= 0.05)), 4),
        "fscore_5cm": round(_fscore(0.05), 4),
        "fscore_10cm": round(_fscore(0.10), 4),
    }


def summarize_seed_runs(values: Sequence[float]) -> Dict[str, Any]:
    """Compute population mean, std, min, max over multi-seed scalar observations."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("values must be a non-empty 1D sequence of finite numbers.")
    return {
        "n_seeds": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }
