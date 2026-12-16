"""Multi-Way Normalized Laplacian Spectral K Partitioning with Contrast-Gain Stop Rule.

Replaces recursive 2-way Fiedler splitting (which suffers false-KEEP on K>=3 spaces when
multiple rooms are merged on one side of a 2-way cut) and naive max-delta_K selection
(which suffers monotonic-K over-splitting on 2-room scenes).

Outputs (core_clusters, mst_edges, submap_frame_lists) directly compatible with F-09A's
read-only `src.kway_submap.recursive_kway.stitch_kway_mst_sim3`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class MultiWaySpectralConfig:
    """Fixed zero-tuning configuration for Multi-Way Spectral K partitioning."""

    delta_thr: float = 0.25        # Fixed Apart-1 Wide-Margin contrast threshold (F-07)
    marginal_eps: float = 0.05     # Contrast-gain heuristic floor per extra submap
    n_min: int = 16                # Minimum core frames per submap (for N=96)
    k_max: int = 4                 # Maximum candidate submaps
    num_bridge_per_edge: int = 8   # Balanced bridge frames per MST edge
    bridge_topk: int = 4           # Top-k cross-cluster attention aggregation
    kmeans_n_init: int = 20        # Deterministic k-means++ restarts
    seed: int = 42                 # Deterministic RNG seed
    mode: str = "marginal_gain"    # "marginal_gain" (default) or "naive_max" (ablation)


def _validate_matrices(k_cos_mat: np.ndarray, attn_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k_arr = np.asarray(k_cos_mat, dtype=np.float64)
    a_arr = np.asarray(attn_mat, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[0] != k_arr.shape[1] or k_arr.shape[0] < 2:
        raise ValueError(f"Expected square k_cos_mat with N>=2, got {k_arr.shape}")
    if a_arr.shape != k_arr.shape:
        raise ValueError(f"Shape mismatch: k_cos_mat={k_arr.shape} vs attn_mat={a_arr.shape}")
    if not np.isfinite(k_arr).all() or not np.isfinite(a_arr).all():
        raise ValueError("Input similarity matrices contain NaN or Inf.")
    return 0.5 * (k_arr + k_arr.T), 0.5 * (a_arr + a_arr.T)


def _kmeans_pp_deterministic(x: np.ndarray, k: int, n_init: int = 20, seed: int = 42) -> np.ndarray:
    """Deterministic k-means++ on row-normalized spectral embeddings."""
    n = x.shape[0]
    best_inertia = float("inf")
    best_labels = np.zeros(n, dtype=np.int64)

    for restart in range(n_init):
        rng = np.random.default_rng(seed + restart)
        centers = [x[int(rng.integers(0, n))]]
        for _ in range(1, k):
            d2 = np.min([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
            total = float(d2.sum())
            if total <= 1e-12:
                idx = int(rng.integers(0, n))
            else:
                idx = int(rng.choice(n, p=d2 / total))
            centers.append(x[idx])
        c_arr = np.stack(centers, axis=0)

        labels = np.zeros(n, dtype=np.int64)
        for _ in range(60):
            dists = np.sum((x[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1)
            labels = np.argmin(dists, axis=1)
            new_c = np.array(
                [x[labels == j].mean(axis=0) if np.any(labels == j) else c_arr[j] for j in range(k)],
                dtype=np.float64,
            )
            if np.allclose(new_c, c_arr, atol=1e-7):
                c_arr = new_c
                break
            c_arr = new_c

        inertia = float(np.sum((x - c_arr[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    return best_labels


def compute_multiway_contrast(
    w_nonneg: np.ndarray,
    clusters: Sequence[Sequence[int]],
) -> Tuple[float, float, float]:
    """Compute (delta_K, mu_intra, mu_cross) on non-negative symmetrized graph weights W."""
    k_num = len(clusters)
    if k_num < 2:
        return 0.0, 0.0, 0.0
    intra_vals: List[np.ndarray] = []
    cross_vals: List[np.ndarray] = []
    for u in range(k_num):
        cu = np.asarray(clusters[u], dtype=np.int64)
        if len(cu) > 1:
            sub = w_nonneg[np.ix_(cu, cu)]
            intra_vals.append(sub[np.triu_indices(len(cu), k=1)])
        for v in range(u + 1, k_num):
            cv = np.asarray(clusters[v], dtype=np.int64)
            if len(cu) > 0 and len(cv) > 0:
                cross_vals.append(w_nonneg[np.ix_(cu, cv)].ravel())

    if not intra_vals or not cross_vals:
        return 0.0, 0.0, 0.0
    mu_intra = float(np.mean(np.concatenate(intra_vals)))
    mu_cross = float(np.mean(np.concatenate(cross_vals)))
    return mu_intra - mu_cross, mu_intra, mu_cross


def spectral_kway_clusters(
    k_cos_sym: np.ndarray,
    k: int,
    n_init: int = 20,
    seed: int = 42,
) -> Tuple[List[List[int]], np.ndarray]:
    """Ng-Jordan-Weiss multi-way normalized Laplacian spectral clustering."""
    w = np.clip(k_cos_sym, 0.0, None).astype(np.float64)
    np.fill_diagonal(w, 0.0)
    n = w.shape[0]
    deg = w.sum(axis=1)
    d_inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(n, dtype=np.float64) - d_inv_sqrt[:, None] * w * d_inv_sqrt[None, :]
    lap = 0.5 * (lap + lap.T)
    evals, evecs = np.linalg.eigh(lap)

    # Canonicalize eigenvector signs deterministically (sum-sign with max-abs tie-breaker)
    u_mat = evecs[:, :k].copy()
    for col in range(k):
        col_sum = float(np.sum(u_mat[:, col]))
        if abs(col_sum) > 1e-9:
            if col_sum < 0.0:
                u_mat[:, col] = -u_mat[:, col]
        else:
            pivot = int(np.argmax(np.abs(u_mat[:, col])))
            if u_mat[pivot, col] < 0.0:
                u_mat[:, col] = -u_mat[:, col]
    norms = np.linalg.norm(u_mat, axis=1, keepdims=True)
    u_norm = np.where(norms > 1e-12, u_mat / np.maximum(norms, 1e-12), 0.0)

    labels = _kmeans_pp_deterministic(u_norm, k=k, n_init=n_init, seed=seed)
    clusters = [sorted(int(i) for i in np.where(labels == c)[0]) for c in range(k)]
    clusters = [c for c in clusters if len(c) > 0]
    clusters.sort(key=lambda c: (float(np.median(c)), c[0]))
    return clusters, evals[: min(k + 2, n)]


def select_balanced_bridges(
    c_u: Sequence[int],
    c_v: Sequence[int],
    attn_sym: np.ndarray,
    num_bridge: int = 8,
    bridge_topk: int = 4,
) -> Tuple[List[int], float]:
    """Select balanced doorway bridge frames between clusters c_u and c_v via top-k S^(A)."""
    u_arr = np.asarray(c_u, dtype=np.int64)
    v_arr = np.asarray(c_v, dtype=np.int64)
    ku = min(max(bridge_topk, 1), len(v_arr))
    kv = min(max(bridge_topk, 1), len(u_arr))

    scores_u = np.sort(attn_sym[np.ix_(u_arr, v_arr)], axis=1)[:, -ku:].mean(axis=1)
    scores_v = np.sort(attn_sym[np.ix_(v_arr, u_arr)], axis=1)[:, -kv:].mean(axis=1)

    m_half = max(1, num_bridge // 2)
    ord_u = np.argsort(scores_u)[::-1][: min(m_half, len(u_arr))]
    ord_v = np.argsort(scores_v)[::-1][: min(m_half, len(v_arr))]

    bu = [int(u_arr[i]) for i in ord_u]
    bv = [int(v_arr[i]) for i in ord_v]
    bridges = sorted(set(bu + bv))
    w_u = float(np.mean(scores_u[ord_u])) if len(ord_u) else 0.0
    w_v = float(np.mean(scores_v[ord_v])) if len(ord_v) else 0.0
    return bridges, 0.5 * (w_u + w_v)


def _build_kruskal_mst(
    core_clusters: Sequence[Sequence[int]],
    attn_sym: np.ndarray,
    num_bridge_per_edge: int,
    bridge_topk: int,
) -> Tuple[List[Dict[str, Any]], List[List[int]]]:
    """Construct bridge-weighted Kruskal Maximum Spanning Tree over K clusters."""
    k_num = len(core_clusters)
    if k_num <= 1:
        return [], [sorted(int(i) for i in core_clusters[0])] if k_num == 1 else []

    cand_edges: List[Tuple[float, int, int, List[int]]] = []
    for u in range(k_num):
        for v in range(u + 1, k_num):
            br, weight = select_balanced_bridges(
                core_clusters[u],
                core_clusters[v],
                attn_sym,
                num_bridge=num_bridge_per_edge,
                bridge_topk=bridge_topk,
            )
            cand_edges.append((weight, u, v, br))

    cand_edges.sort(key=lambda e: (-e[0], e[1], e[2]))
    parent = list(range(k_num))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mst_edges: List[Dict[str, Any]] = []
    extra_per_cluster: Dict[int, List[int]] = {u: [] for u in range(k_num)}
    for weight, u, v, br in cand_edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
            mst_edges.append({"u": u, "v": v, "bridges": br, "weight": round(weight, 6)})
            extra_per_cluster[u].extend(br)
            extra_per_cluster[v].extend(br)

    submap_frame_lists = [
        sorted(set(int(i) for i in core_clusters[u]).union(extra_per_cluster[u]))
        for u in range(k_num)
    ]
    return mst_edges, submap_frame_lists


def multiway_spectral_partition(
    k_cos_mat: np.ndarray,
    attn_mat: np.ndarray,
    cfg: MultiWaySpectralConfig | None = None,
) -> Dict[str, Any]:
    """Partition N frames into K cohesive submap units with Contrast-Gain Stop Rule."""
    cfg = cfg or MultiWaySpectralConfig()
    k_sym, a_sym = _validate_matrices(k_cos_mat, attn_mat)
    n = k_sym.shape[0]
    w_nonneg = np.clip(k_sym, 0.0, None)
    np.fill_diagonal(w_nonneg, 0.0)

    k_sweep: Dict[int, Dict[str, Any]] = {}
    valid_candidates: Dict[int, Tuple[float, List[List[int]]]] = {}

    for k in range(2, cfg.k_max + 1):
        if n < k * cfg.n_min:
            break
        clusters, evals = spectral_kway_clusters(k_sym, k=k, n_init=cfg.kmeans_n_init, seed=cfg.seed)
        if len(clusters) != k:
            continue
        min_sz = min(len(c) for c in clusters)
        dk, mu_in, mu_cr = compute_multiway_contrast(w_nonneg, clusters)
        k_sweep[k] = {
            "delta_k": round(dk, 5),
            "mu_intra": round(mu_in, 5),
            "mu_cross": round(mu_cr, 5),
            "min_size": int(min_sz),
            "sizes": [len(c) for c in clusters],
            "evals": [round(float(v), 5) for v in evals],
        }
        if min_sz >= cfg.n_min:
            valid_candidates[k] = (dk, clusters)

    # Select K*
    chosen_k = 1
    chosen_dk = 0.0
    chosen_clusters: List[List[int]] = [list(range(n))]

    if cfg.mode == "naive_max":
        for k, (dk, cl) in sorted(valid_candidates.items()):
            if dk >= cfg.delta_thr and dk > chosen_dk:
                chosen_k, chosen_dk, chosen_clusters = k, dk, cl
    elif cfg.mode == "marginal_gain":
        # 1. Find first valid K >= 2 passing delta_thr
        start_k = None
        for k in sorted(valid_candidates.keys()):
            if valid_candidates[k][0] >= cfg.delta_thr:
                start_k = k
                break
        if start_k is not None:
            chosen_k = start_k
            chosen_dk, chosen_clusters = valid_candidates[start_k]
            # 2. Advance K -> K+1 ONLY while contrast gain >= marginal_eps (stops on plateau/dip)
            cur_k = start_k
            while (cur_k + 1) in valid_candidates:
                next_dk, next_cl = valid_candidates[cur_k + 1]
                if (next_dk - chosen_dk) >= cfg.marginal_eps:
                    cur_k += 1
                    chosen_k, chosen_dk, chosen_clusters = cur_k, next_dk, next_cl
                else:
                    break
    else:
        raise ValueError(f"Unknown mode '{cfg.mode}'; expected 'marginal_gain' or 'naive_max'.")

    mst_edges, submap_frame_lists = _build_kruskal_mst(
        chosen_clusters,
        a_sym,
        num_bridge_per_edge=cfg.num_bridge_per_edge,
        bridge_topk=cfg.bridge_topk,
    )
    return {
        "decision": "KEEP" if chosen_k == 1 else "SPLIT",
        "num_clusters": chosen_k,
        "delta_k": round(chosen_dk, 5),
        "core_clusters": chosen_clusters,
        "mst_edges": mst_edges,
        "submap_frame_lists": submap_frame_lists,
        "k_sweep": k_sweep,
    }
