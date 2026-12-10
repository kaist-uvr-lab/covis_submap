"""Pure-NumPy DINO-style joint 3-axis PCA to RGB for patch-level Key tokens."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def compute_joint_patch_pca_rgb(
    patch_feats: np.ndarray,
    clip_percentile: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute deterministic joint 3-component PCA RGB maps across (N, H_p, W_p, D) patch features.

    Parameters
    ----------
    patch_feats : np.ndarray
        Array of shape (N, H_p, W_p, D) containing patch-level Key (or hidden) embeddings.
    clip_percentile : float
        Lower/upper percentile for robust RGB contrast stretching (0.0 disables clipping).

    Returns
    -------
    rgb : np.ndarray
        Float32 array of shape (N, H_p, W_p, 3) in [0.0, 1.0].
    explained_variance_ratio : np.ndarray
        Float32 array of shape (3,) with variance fraction explained by PC1..PC3.
    """
    arr = np.asarray(patch_feats, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D patch_feats (N, H_p, W_p, D), got shape {arr.shape}")
    n_frames, hp, wp, dim = arr.shape
    if n_frames < 1 or hp < 1 or wp < 1 or dim < 3:
        raise ValueError(f"Invalid patch_feats shape {arr.shape}; need N,H_p,W_p>=1 and D>=3.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("patch_feats contains NaN or Inf.")
    if not (0.0 <= clip_percentile < 50.0):
        raise ValueError(f"clip_percentile must be in [0, 50), got {clip_percentile}")

    x = arr.reshape(-1, dim)
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean

    # Economy SVD on centered features (deterministic via sign canonicalization)
    # For M >> D, covariance eigendecomposition / SVD on xc is fast and exact.
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    total_var = float(np.sum(s * s))
    if total_var <= 1e-18:
        rgb_zero = np.full((n_frames, hp, wp, 3), 0.5, dtype=np.float32)
        return rgb_zero, np.zeros((3,), dtype=np.float32)

    n_comp = min(3, vt.shape[0])
    comps = vt[:n_comp].copy()  # (n_comp, D)
    # Canonicalize sign of each principal axis so output colors are 100% deterministic
    for c in range(n_comp):
        pivot = int(np.argmax(np.abs(comps[c])))
        if comps[c, pivot] < 0.0:
            comps[c] = -comps[c]

    proj = xc @ comps.T  # (M, n_comp)
    evr = np.zeros((3,), dtype=np.float32)
    evr[:n_comp] = ((s[:n_comp] ** 2) / total_var).astype(np.float32)

    rgb = np.full((x.shape[0], 3), 0.5, dtype=np.float64)
    for c in range(n_comp):
        col = proj[:, c]
        if clip_percentile > 0.0:
            lo = float(np.percentile(col, clip_percentile))
            hi = float(np.percentile(col, 100.0 - clip_percentile))
        else:
            lo = float(col.min())
            hi = float(col.max())
        if hi - lo <= 1e-12:
            rgb[:, c] = 0.5
        else:
            rgb[:, c] = np.clip((col - lo) / (hi - lo), 0.0, 1.0)

    return rgb.reshape(n_frames, hp, wp, 3).astype(np.float32), evr


def compute_room_pca_separation(
    pca_rgb: np.ndarray,
    room_labels: Sequence[str],
    is_bridge: Sequence[bool] | None = None,
) -> Dict[str, float]:
    """Quantify intra-room vs inter-room L2 distance in 3D PCA RGB space across non-bridge frames."""
    rgb = np.asarray(pca_rgb, dtype=np.float64)
    if rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError(f"Expected pca_rgb shape (N, H_p, W_p, 3), got {rgb.shape}")
    n = rgb.shape[0]
    if len(room_labels) != n:
        raise ValueError(f"room_labels length {len(room_labels)} != N ({n})")

    frame_rgb = rgb.mean(axis=(1, 2))  # (N, 3)
    br_mask = np.zeros(n, dtype=bool) if is_bridge is None else np.asarray(is_bridge, dtype=bool)
    if br_mask.shape != (n,):
        raise ValueError(f"is_bridge shape {br_mask.shape} != ({n},)")

    intra_dists: List[float] = []
    inter_dists: List[float] = []
    for i in range(n):
        if br_mask[i]:
            continue
        for j in range(i + 1, n):
            if br_mask[j]:
                continue
            d = float(np.linalg.norm(frame_rgb[i] - frame_rgb[j]))
            if room_labels[i] == room_labels[j]:
                intra_dists.append(d)
            else:
                inter_dists.append(d)

    if not intra_dists or not inter_dists:
        raise ValueError("Need at least one intra-room and one inter-room non-bridge pair.")

    intra_mean = float(np.mean(intra_dists))
    inter_mean = float(np.mean(inter_dists))
    return {
        "intra_room_l2": round(intra_mean, 5),
        "inter_room_l2": round(inter_mean, 5),
        "separation_ratio": round(inter_mean / max(intra_mean, 1e-8), 4),
    }


def select_representative_apart1_frames(
    room_labels: Sequence[str],
    is_bridge: Sequence[bool],
    n_per_group: int = 2,
) -> Dict[str, List[int]]:
    """Select evenly spaced representative Living, Bridge (doorway), and Dining frame indices."""
    if n_per_group < 1:
        raise ValueError(f"n_per_group must be >= 1, got {n_per_group}")
    n = len(room_labels)
    br = np.asarray(is_bridge, dtype=bool)
    if br.shape != (n,):
        raise ValueError(f"is_bridge length {len(br)} != room_labels length {n}")

    living = [i for i in range(n) if room_labels[i] == "living" and not br[i]]
    dining = [i for i in range(n) if room_labels[i] == "dining" and not br[i]]
    bridge = [i for i in range(n) if br[i]]

    def _pick(pool: List[int], k: int, name: str) -> List[int]:
        if len(pool) < k:
            raise ValueError(f"Group '{name}' has only {len(pool)} frames, need {k}.")
        if k == 1:
            return [pool[len(pool) // 2]]
        # Pick evenly spaced interior indices to avoid extreme boundary artifacts
        positions = np.linspace(0.2 * (len(pool) - 1), 0.8 * (len(pool) - 1), k)
        chosen: List[int] = []
        for pos in positions:
            idx = pool[int(round(float(pos)))]
            if idx not in chosen:
                chosen.append(idx)
        # Fallback if rounding collided on tiny pools
        for idx in pool:
            if len(chosen) >= k:
                break
            if idx not in chosen:
                chosen.append(idx)
        return sorted(chosen[:k])

    return {
        "living": _pick(living, n_per_group, "living"),
        "bridge": _pick(bridge, n_per_group, "bridge"),
        "dining": _pick(dining, n_per_group, "dining"),
    }
