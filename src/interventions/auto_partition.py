"""Automatic 2-way weak-bridge partitioning from Pi3 L31 K_cosine similarity (ZERO GT)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def partition_from_similarity_matrix(
    sim_mat: np.ndarray,
    num_bridge: int = 8,
    bridge_score_mat: np.ndarray | None = None,
    bridge_topk: int = 4,
) -> Dict[str, List[int]]:
    """Split N frames into (group_a, group_b, bridge) via normalized spectral cut (Fiedler vector).

    1. Symmetrize & clip `sim_mat` (e.g., L31 K_cosine) to non-negative affinity W (zero diagonal).
    2. Compute Fiedler eigenvector (2nd smallest eigenvector of normalized Laplacian) -> C0, C1.
    3. Score bridge candidates using top-k cross-cluster affinity on `bridge_score_mat`
       (e.g., L31 attn_mass_patch, or `sim_mat` if None) so doorway frames with strong local
       cross-room overlap are selected rather than frames with weak global similarity.
    """
    sim_arr = np.asarray(sim_mat, dtype=np.float64)
    if sim_arr.ndim != 2 or sim_arr.shape[0] != sim_arr.shape[1] or sim_arr.shape[0] < 2:
        raise ValueError(f"Expected square matrix with N>=2, got {sim_arr.shape}")
    if not np.isfinite(sim_arr).all():
        raise ValueError("sim_mat contains NaN or Inf values.")
    n = sim_arr.shape[0]

    if bridge_score_mat is not None:
        b_arr = np.asarray(bridge_score_mat, dtype=np.float64)
        if b_arr.shape != (n, n):
            raise ValueError(f"Expected bridge_score_mat shape ({n}, {n}), got {b_arr.shape}")
        if not np.isfinite(b_arr).all():
            raise ValueError("bridge_score_mat contains NaN or Inf values.")
    else:
        b_arr = None

    w = 0.5 * (sim_arr + sim_arr.T)
    w = np.clip(w, 0.0, None)
    np.fill_diagonal(w, 0.0)

    deg = w.sum(axis=1)
    if float(deg.max()) <= 1e-6:
        raise ValueError("Affinity matrix has zero edges (all degrees <= 1e-6); cannot partition.")

    # Check connected components BEFORE Laplacian eigendecomposition so isolated/zero-degree
    # nodes (whose normalized Laplacian diagonal would be 1.0) are handled cleanly.
    visited = [False] * n
    comps: List[List[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: List[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            u = queue.pop(0)
            comp.append(u)
            for v in np.where(w[u] > 1e-6)[0].tolist():
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        comps.append(sorted(comp))

    if len(comps) >= 2:
        comps.sort(key=len, reverse=True)
        c0 = comps[0]
        c1 = [i for comp in comps[1:] for i in comp]
    else:
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        l_sym = np.eye(n) - (inv_sqrt_d[:, None] * w * inv_sqrt_d[None, :])
        _, eigvecs = np.linalg.eigh(l_sym)
        fiedler = eigvecs[:, 1]
        c0 = [i for i in range(n) if fiedler[i] >= 0.0]
        c1 = [i for i in range(n) if fiedler[i] < 0.0]
        if len(c0) < len(c1):
            c0, c1 = c1, c0

    if not c0 or not c1:
        raise ValueError(f"Degenerate partition: len(c0)={len(c0)}, len(c1)={len(c1)}")

    c0_arr = np.array(c0, dtype=np.int64)
    c1_arr = np.array(c1, dtype=np.int64)

    b_mat = w if b_arr is None else 0.5 * (b_arr + b_arr.T)
    k0 = min(max(bridge_topk, 1), max(c1_arr.size, 1))
    k1 = min(max(bridge_topk, 1), max(c0_arr.size, 1))

    cross_score = np.zeros(n, dtype=np.float64)
    for i in c0:
        cross_score[i] = float(np.sort(b_mat[i, c1_arr])[-k0:].mean()) if c1_arr.size > 0 else 0.0
    for i in c1:
        cross_score[i] = float(np.sort(b_mat[i, c0_arr])[-k1:].mean()) if c0_arr.size > 0 else 0.0

    # Pick balanced bridge frames while guaranteeing each cluster retains >=1 non-bridge frame.
    max_b0 = max(0, len(c0) - 1)
    max_b1 = max(0, len(c1) - 1)
    eff_bridge = min(max(num_bridge, 0), max_b0 + max_b1)
    if eff_bridge <= 0:
        bridge: List[int] = []
    elif eff_bridge == 1:
        candidates = (c0 if max_b0 >= 1 else []) + (c1 if max_b1 >= 1 else [])
        bridge = [max(candidates, key=lambda idx: cross_score[idx])]
    else:
        want0 = min(eff_bridge // 2, max_b0)
        want1 = min(eff_bridge - want0, max_b1)
        rem = eff_bridge - want0 - want1
        if rem > 0 and want0 < max_b0:
            add0 = min(rem, max_b0 - want0)
            want0 += add0
            rem -= add0
        if rem > 0 and want1 < max_b1:
            want1 += min(rem, max_b1 - want1)
        b0 = sorted(c0, key=lambda idx: cross_score[idx], reverse=True)[:want0]
        b1 = sorted(c1, key=lambda idx: cross_score[idx], reverse=True)[:want1]
        bridge = sorted(b0 + b1)
    bridge_set = set(bridge)

    group_a_only = [i for i in c0 if i not in bridge_set]
    group_b_only = [i for i in c1 if i not in bridge_set]

    return {
        "group_a_only": group_a_only,
        "group_b_only": group_b_only,
        "bridge": bridge,
        "cluster_0": c0,
        "cluster_1": c1,
    }
