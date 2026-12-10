"""Helper functions for F-14: 2x2 (Signal x Aggregation) bridge ablation and same-pipeline signal swap."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def compute_pooled_token_cosine(patch_tokens: np.ndarray) -> np.ndarray:
    """Co-VGGT-style zero-shot pooled hidden feature cosine: mean-pool patches per frame -> L2-normalize -> cosine."""
    arr = np.asarray(patch_tokens, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[1] < 1 or arr.shape[2] < 1:
        raise ValueError(f"Expected patch_tokens shape (N>=2, P>=1, D>=1), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("patch_tokens contains NaN or Inf.")
    pooled = arr.mean(axis=1)  # (N, D)
    norms = np.linalg.norm(pooled, axis=-1, keepdims=True)
    normed = pooled / np.maximum(norms, 1e-8)
    sim = normed @ normed.T
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def select_bridges_with_aggregation(
    cluster_0: Sequence[int],
    cluster_1: Sequence[int],
    score_mat: np.ndarray,
    num_bridge: int = 8,
    agg: str = "topk",
    topk: int = 4,
) -> List[int]:
    """Select balanced cross-cluster bridge frames using either 'mean' or 'topk' cross-cluster aggregation."""
    if agg not in {"mean", "topk"}:
        raise ValueError(f"Unsupported agg='{agg}'; expected 'mean' or 'topk'.")
    c0 = sorted(set(int(i) for i in cluster_0))
    c1 = sorted(set(int(i) for i in cluster_1))
    if not c0 or not c1 or not set(c0).isdisjoint(set(c1)):
        raise ValueError("cluster_0 and cluster_1 must be non-empty and disjoint.")
    mat = np.asarray(score_mat, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or not np.isfinite(mat).all():
        raise ValueError(f"Expected finite square score_mat, got {mat.shape}")
    s_sym = 0.5 * (mat + mat.T)

    c0_arr = np.array(c0, dtype=np.int64)
    c1_arr = np.array(c1, dtype=np.int64)
    k0 = min(max(int(topk), 1), c1_arr.size)
    k1 = min(max(int(topk), 1), c0_arr.size)

    scores: Dict[int, float] = {}
    for i in c0:
        row = s_sym[i, c1_arr]
        scores[i] = float(row.mean()) if agg == "mean" else float(np.sort(row)[-k0:].mean())
    for j in c1:
        row = s_sym[j, c0_arr]
        scores[j] = float(row.mean()) if agg == "mean" else float(np.sort(row)[-k1:].mean())

    max_b0 = max(0, len(c0) - 1)
    max_b1 = max(0, len(c1) - 1)
    eff = min(max(int(num_bridge), 0), max_b0 + max_b1)
    if eff <= 0:
        return []
    want0 = min(eff // 2, max_b0)
    want1 = min(eff - want0, max_b1)
    rem = eff - want0 - want1
    if rem > 0 and want0 < max_b0:
        add0 = min(rem, max_b0 - want0)
        want0 += add0
        rem -= add0
    if rem > 0 and want1 < max_b1:
        want1 += min(rem, max_b1 - want1)

    b0 = sorted(c0, key=lambda idx: (-scores[idx], idx))[:want0]
    b1 = sorted(c1, key=lambda idx: (-scores[idx], idx))[:want1]
    return sorted(b0 + b1)


def make_temporal_half_partition(n_frames: int, num_bridge: int = 8) -> Dict[str, List[int]]:
    """Naive temporal split: first half vs second half, centered boundary frames as bridges."""
    if n_frames < 4 or num_bridge < 2 or num_bridge > n_frames - 2:
        raise ValueError(f"Invalid temporal split params: n_frames={n_frames}, num_bridge={num_bridge}")
    mid = n_frames // 2
    half_b = num_bridge // 2
    b_start = max(1, mid - half_b)
    b_end = min(n_frames - 1, b_start + num_bridge)
    b_start = max(1, b_end - num_bridge)
    bridge = list(range(b_start, b_end))
    group_a_only = list(range(0, b_start))
    group_b_only = list(range(b_end, n_frames))
    return {
        "group_a_only": group_a_only,
        "group_b_only": group_b_only,
        "bridge": bridge,
        "cluster_0": list(range(0, mid)),
        "cluster_1": list(range(mid, n_frames)),
    }


def make_uniform_interleaved_partition(n_frames: int, num_bridge: int = 8) -> Dict[str, List[int]]:
    """Size-reduction control: even vs odd interleaved frames with evenly spaced shared bridges."""
    if n_frames < 4 or num_bridge < 2 or num_bridge > n_frames - 2:
        raise ValueError(f"Invalid uniform split params: n_frames={n_frames}, num_bridge={num_bridge}")
    bridge = sorted(set(np.linspace(0, n_frames - 1, num=num_bridge, dtype=int).tolist()))
    while len(bridge) < num_bridge:
        for cand in range(n_frames):
            if cand not in bridge:
                bridge.append(cand)
                if len(bridge) == num_bridge:
                    break
    bridge = sorted(bridge)
    br_set = set(bridge)
    rem = [i for i in range(n_frames) if i not in br_set]
    group_a_only = [i for pos, i in enumerate(rem) if pos % 2 == 0]
    group_b_only = [i for pos, i in enumerate(rem) if pos % 2 == 1]
    return {
        "group_a_only": group_a_only,
        "group_b_only": group_b_only,
        "bridge": bridge,
        "cluster_0": sorted(group_a_only + bridge[: len(bridge) // 2]),
        "cluster_1": sorted(group_b_only + bridge[len(bridge) // 2 :]),
    }
