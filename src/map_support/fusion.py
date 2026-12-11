"""Dual-backbone (Pi3 L31 + VGGT L22) patch-level map-support fusion utilities.

Pure NumPy/evaluation-agnostic helpers. Never reads GT masks for inference;
thresholds are fitted strictly on disjoint calibration scenes.
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

from core import fit_thresholds, classify


def extract_patch_keys_from_k_tensor(
    k_tensor: np.ndarray,
    num_frames: int,
    tokens_per_frame: int,
    patch_start_idx: int,
) -> np.ndarray:
    """Reshape attention key tensor (1, H, N*T, D) into L2-normalized patch keys (N, H, P, D).

    Fails closed on shape mismatch, non-finite values, or near-zero key norms.
    """
    arr = np.asarray(k_tensor, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] != 1:
        raise ValueError(f"Expected k_tensor shape (1, H, N*T, D), got {arr.shape}")
    _, num_heads, seq_len, head_dim = arr.shape
    if num_frames < 1 or tokens_per_frame <= patch_start_idx or patch_start_idx < 0:
        raise ValueError("Invalid frame/token/patch_start_idx dimensions")
    if seq_len != num_frames * tokens_per_frame:
        raise ValueError(f"seq_len {seq_len} != num_frames({num_frames}) * tokens_per_frame({tokens_per_frame})")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values in key tensor")

    reshaped = arr[0].reshape(num_heads, num_frames, tokens_per_frame, head_dim)
    patch_keys = reshaped[:, :, patch_start_idx:, :].transpose(1, 0, 2, 3)  # (N, H, P, D)
    norms = np.linalg.norm(patch_keys, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Zero-norm patch key encountered")
    return (patch_keys / norms).astype(np.float32)


def fuse_support_scores(
    l31_scores: np.ndarray,
    l22_scores: np.ndarray,
    mode: str = "mean",
) -> np.ndarray:
    """Combine Pi3 L31 and VGGT L22 patch support scores of identical shape.

    Supported modes:
    - ``mean``: equal-weight average ``0.5 * (l31 + l22)``
    - ``min``: conservative lower envelope ``min(l31, l22)`` (requires both backbones to support)
    """
    a = np.asarray(l31_scores, dtype=np.float32)
    b = np.asarray(l22_scores, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Score shape mismatch or empty: {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite values in support scores")
    if mode == "mean":
        return np.clip(0.5 * (a + b), -1.0, 1.0)
    if mode == "min":
        return np.clip(np.minimum(a, b), -1.0, 1.0)
    raise ValueError(f"Unsupported fusion mode: {mode}")


def calibrate_and_classify_fusion(
    cal_l31: np.ndarray,
    cal_l22: np.ndarray,
    cal_labels: np.ndarray,
    eval_l31: np.ndarray,
    eval_l22: np.ndarray,
    mode: str = "mean",
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """Fit tri-state fusion thresholds on calibration scenes and apply frozen to eval scores."""
    cal_fused = fuse_support_scores(cal_l31, cal_l22, mode=mode)
    thr = fit_thresholds(cal_fused.ravel(), np.asarray(cal_labels).ravel())
    eval_fused = fuse_support_scores(eval_l31, eval_l22, mode=mode)
    eval_pred = classify(eval_fused, thr)
    return thr, eval_fused, eval_pred
