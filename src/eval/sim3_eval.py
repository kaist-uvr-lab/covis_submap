"""Unified geometric evaluation: global Sim(3) ATE & inter-room relative placement error.

Protocol (SPEC.md §3):
- Global ATE is ALWAYS computed with a single Sim(3) fit across all evaluated frames.
- Per-room ATE under that same global Sim(3) is reported alongside global ATE.
- Inter-room relative placement error compares independent per-room Sim(3) fits
  (rotation discrepancy, scale ratio discrepancy, and relative centroid shift in meters).
- Independent per-room ATE is reported strictly as an auxiliary metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence

import numpy as np


@dataclass(frozen=True)
class Sim3Alignment:
    scale: float
    rotation: np.ndarray  # (3, 3)
    translation: np.ndarray  # (3,)
    aligned_points: np.ndarray  # (N, 3)
    errors_m: np.ndarray  # (N,)
    rmse_m: float
    median_m: float
    max_m: float


def align_sim3_umeyama(src: np.ndarray, dst: np.ndarray) -> Sim3Alignment:
    """Fit Sim(3) mapping src -> dst: dst ~= s * (R @ src) + t (Umeyama 1991)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) arrays of equal shape, got {src.shape} vs {dst.shape}")
    if src.shape[0] < 3:
        raise ValueError(f"Need at least 3 points for Sim(3) alignment, got {src.shape[0]}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    x = src - mu_src
    y = dst - mu_dst

    var_src = float(np.mean(np.sum(x * x, axis=1)))
    if var_src <= 1e-12:
        raise ValueError("Degenerate source point set with near-zero variance.")

    cov = (y.T @ x) / float(src.shape[0])
    u, d, vt = np.linalg.svd(cov)
    s_diag = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        s_diag[2] = -1.0

    rot = u @ np.diag(s_diag) @ vt
    scale = float(np.sum(d * s_diag) / var_src)
    trans = mu_dst - scale * (rot @ mu_src)

    aligned = scale * (src @ rot.T) + trans
    errors = np.linalg.norm(aligned - dst, axis=1)
    return Sim3Alignment(
        scale=scale,
        rotation=rot,
        translation=trans,
        aligned_points=aligned,
        errors_m=errors,
        rmse_m=float(np.sqrt(np.mean(errors * errors))),
        median_m=float(np.median(errors)),
        max_m=float(np.max(errors)),
    )


def _rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    r_rel = r_a.T @ r_b
    cos_theta = 0.5 * (float(np.trace(r_rel)) - 1.0)
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def compute_inter_room_error(
    pred_centers: np.ndarray,
    gt_centers: np.ndarray,
    room_labels: Sequence[str],
    room_a: str = "living",
    room_b: str = "dining",
) -> Dict[str, Any]:
    """Measure relative placement error between two rooms via independent Sim(3) fits."""
    labels = np.asarray(room_labels)
    mask_a = labels == room_a
    mask_b = labels == room_b
    if int(np.sum(mask_a)) < 3 or int(np.sum(mask_b)) < 3:
        raise ValueError(
            f"Need >=3 frames per room for inter-room error; got "
            f"{room_a}={int(np.sum(mask_a))}, {room_b}={int(np.sum(mask_b))}"
        )

    fit_a = align_sim3_umeyama(pred_centers[mask_a], gt_centers[mask_a])
    fit_b = align_sim3_umeyama(pred_centers[mask_b], gt_centers[mask_b])

    rot_err_deg = _rotation_angle_deg(fit_a.rotation, fit_b.rotation)
    ratio = fit_a.scale / max(fit_b.scale, 1e-12)
    scale_ratio_err = float(max(ratio, 1.0 / max(ratio, 1e-12)))
    log_scale_err = float(abs(np.log(max(ratio, 1e-12))))

    # Apply Room A's Sim(3) to Room B's predicted centers and measure displacement vs GT.
    pred_b_in_a = fit_a.scale * (pred_centers[mask_b] @ fit_a.rotation.T) + fit_a.translation
    gt_b = gt_centers[mask_b]
    centroid_shift_m = float(np.linalg.norm(pred_b_in_a.mean(axis=0) - gt_b.mean(axis=0)))
    cross_room_rmse_m = float(np.sqrt(np.mean(np.sum((pred_b_in_a - gt_b) ** 2, axis=1))))

    # Symmetric: also apply Room B's Sim(3) to Room A.
    pred_a_in_b = fit_b.scale * (pred_centers[mask_a] @ fit_b.rotation.T) + fit_b.translation
    gt_a = gt_centers[mask_a]
    centroid_shift_a_in_b_m = float(np.linalg.norm(pred_a_in_b.mean(axis=0) - gt_a.mean(axis=0)))
    centroid_shift_sym_m = 0.5 * (centroid_shift_m + centroid_shift_a_in_b_m)

    return {
        "room_a": room_a,
        "room_b": room_b,
        "rel_rot_deg": rot_err_deg,
        "rel_scale_ratio": scale_ratio_err,
        "rel_log_scale_err": log_scale_err,
        "rel_centroid_shift_m": centroid_shift_sym_m,
        "rel_centroid_shift_b_in_a_m": centroid_shift_m,
        "rel_centroid_shift_a_in_b_m": centroid_shift_a_in_b_m,
        "cross_room_b_in_a_rmse_m": cross_room_rmse_m,
        "intra_room_independent_sim3": {
            room_a: {
                "n": int(np.sum(mask_a)),
                "rmse_m": fit_a.rmse_m,
                "median_m": fit_a.median_m,
                "max_m": fit_a.max_m,
                "scale": fit_a.scale,
            },
            room_b: {
                "n": int(np.sum(mask_b)),
                "rmse_m": fit_b.rmse_m,
                "median_m": fit_b.median_m,
                "max_m": fit_b.max_m,
                "scale": fit_b.scale,
            },
        },
    }


def evaluate_reconstruction(
    pred_centers: np.ndarray,
    gt_centers: np.ndarray,
    room_labels: Sequence[str],
    room_a: str = "living",
    room_b: str = "dining",
) -> Dict[str, Any]:
    """Full unified evaluation: single global Sim(3) ATE + inter-room relative placement error."""
    pred_centers = np.asarray(pred_centers, dtype=np.float64)
    gt_centers = np.asarray(gt_centers, dtype=np.float64)
    labels = np.asarray(room_labels)

    global_fit = align_sim3_umeyama(pred_centers, gt_centers)

    per_room_under_global: Dict[str, Dict[str, float | int]] = {}
    for room in (room_a, room_b):
        m = labels == room
        if np.any(m):
            errs = global_fit.errors_m[m]
            per_room_under_global[room] = {
                "n": int(np.sum(m)),
                "rmse_m": float(np.sqrt(np.mean(errs * errs))),
                "median_m": float(np.median(errs)),
                "max_m": float(np.max(errs)),
            }

    inter_room = compute_inter_room_error(
        pred_centers, gt_centers, room_labels, room_a=room_a, room_b=room_b
    )

    return {
        "global_sim3": {
            "n": int(pred_centers.shape[0]),
            "rmse_m": global_fit.rmse_m,
            "median_m": global_fit.median_m,
            "max_m": global_fit.max_m,
            "scale": global_fit.scale,
        },
        "per_room_under_global_sim3": per_room_under_global,
        "inter_room_relative_error": inter_room,
    }
