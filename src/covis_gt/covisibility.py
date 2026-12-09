"""GT depth + pose z-buffer reprojection covisibility matrix computation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from .replica_io import CameraIntrinsics


@dataclass(frozen=True)
class CovisibilityConfig:
    sample_stride: int = 8
    min_depth_m: float = 0.05
    max_depth_m: float = 20.0
    z_abs_tol_m: float = 0.05
    z_rel_tol: float = 0.03


def unproject_sampled_points(
    depth_m: np.ndarray,
    c2w: np.ndarray,
    intrinsics: CameraIntrinsics,
    cfg: CovisibilityConfig,
) -> np.ndarray:
    """Unproject valid sampled depth pixels from camera frame to world 3D points (M, 3)."""
    h, w = depth_m.shape
    ys, xs = np.mgrid[0:h : cfg.sample_stride, 0:w : cfg.sample_stride]
    z = depth_m[ys, xs].astype(np.float64)
    valid = np.isfinite(z) & (z >= cfg.min_depth_m) & (z <= cfg.max_depth_m)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)
    xs_v = xs[valid].astype(np.float64)
    ys_v = ys[valid].astype(np.float64)
    z_v = z[valid]

    x_c = (xs_v - intrinsics.cx) * z_v / intrinsics.fx
    y_c = (ys_v - intrinsics.cy) * z_v / intrinsics.fy
    pts_cam = np.stack([x_c, y_c, z_v], axis=1)  # (M, 3)

    rot = c2w[:3, :3]
    trans = c2w[:3, 3]
    return pts_cam @ rot.T + trans


def directed_covisibility(
    world_pts_i: np.ndarray,
    w2c_j: np.ndarray,
    depth_j: np.ndarray,
    intrinsics: CameraIntrinsics,
    cfg: CovisibilityConfig,
) -> float:
    """Fraction of valid sampled points in frame i visible in frame j with z-buffer consistency."""
    n_pts = world_pts_i.shape[0]
    if n_pts == 0:
        return 0.0

    rot = w2c_j[:3, :3]
    trans = w2c_j[:3, 3]
    pts_j = world_pts_i @ rot.T + trans
    z_proj = pts_j[:, 2]

    in_front = (z_proj >= cfg.min_depth_m) & (z_proj <= cfg.max_depth_m)
    if not np.any(in_front):
        return 0.0

    pts_f = pts_j[in_front]
    z_f = pts_f[:, 2]
    u = intrinsics.fx * (pts_f[:, 0] / z_f) + intrinsics.cx
    v = intrinsics.fy * (pts_f[:, 1] / z_f) + intrinsics.cy

    h, w = depth_j.shape
    u_idx = np.rint(u).astype(np.int64)
    v_idx = np.rint(v).astype(np.int64)
    in_bounds = (u_idx >= 0) & (u_idx < w) & (v_idx >= 0) & (v_idx < h)
    if not np.any(in_bounds):
        return 0.0

    z_b = z_f[in_bounds]
    d_tgt = depth_j[v_idx[in_bounds], u_idx[in_bounds]].astype(np.float64)
    tgt_valid = np.isfinite(d_tgt) & (d_tgt >= cfg.min_depth_m) & (d_tgt <= cfg.max_depth_m)
    if not np.any(tgt_valid):
        return 0.0

    z_ok = z_b[tgt_valid]
    d_ok = d_tgt[tgt_valid]
    tol = np.maximum(cfg.z_abs_tol_m, cfg.z_rel_tol * z_ok)
    consistent = np.abs(z_ok - d_ok) <= tol
    return float(np.sum(consistent)) / float(n_pts)


def compute_covisibility_matrix(
    depths_m: Sequence[np.ndarray],
    c2w_poses: np.ndarray,
    intrinsics: CameraIntrinsics = CameraIntrinsics(),
    cfg: CovisibilityConfig = CovisibilityConfig(),
) -> Dict[str, np.ndarray]:
    """Compute N x N directed and symmetric z-buffer GT covisibility matrices."""
    n = len(depths_m)
    if c2w_poses.shape != (n, 4, 4):
        raise ValueError(f"Expected poses shape ({n}, 4, 4), got {c2w_poses.shape}")

    world_pts = [
        unproject_sampled_points(depths_m[i], c2w_poses[i], intrinsics, cfg)
        for i in range(n)
    ]
    w2c_poses = np.linalg.inv(c2w_poses)

    directed = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        directed[i, i] = 1.0 if world_pts[i].shape[0] > 0 else 0.0
        for j in range(n):
            if i == j:
                continue
            directed[i, j] = directed_covisibility(
                world_pts[i], w2c_poses[j], depths_m[j], intrinsics, cfg
            )

    sym_min = np.minimum(directed, directed.T)
    sym_mean = 0.5 * (directed + directed.T)
    sym_max = np.maximum(directed, directed.T)
    return {
        "directed": directed,
        "sym_min": sym_min,
        "sym_mean": sym_mean,
        "sym_max": sym_max,
    }
