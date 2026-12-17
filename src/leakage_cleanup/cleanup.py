"""Training-free cross-room leakage suppression for Multi-Way Spectral K submaps.

Two complementary, zero-GT cleanup stages:
  1. `reassign_by_local_affinity` (unordered-safe): Reassigns any frame whose top-m
     local affinity (combined S^(K) + row-normalized S^(A)) is strictly higher in another
     cluster, removing isolated textureless blank-wall/door frames that leaked across rooms.
  2. `temporal_median_cleanup` (for ordered video streams): 1D odd-window mode/median
     smoothing + tiny-island absorption on sequential frame cluster labels, eliminating
     1-5 frame cross-room flips in continuous handheld videos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.multiway_spectral.partitioner import select_balanced_bridges


@dataclass(frozen=True)
class LeakageCleanupConfig:
    """Fixed zero-tuning configuration for cross-room leakage suppression."""

    use_affinity_cleanup: bool = True
    use_temporal_cleanup: bool = True
    top_m: int = 5
    affinity_iters: int = 2
    affinity_margin: float = 0.02
    temporal_window: int = 9
    min_island_len: int = 5
    min_cluster_size: int = 12
    num_bridge_per_edge: int = 10
    bridge_topk: int = 4


def _clusters_to_labels(core_clusters: Sequence[Sequence[int]], n_frames: int) -> np.ndarray:
    labels = np.full(n_frames, -1, dtype=np.int64)
    for cid, cl in enumerate(core_clusters):
        for idx in cl:
            labels[int(idx)] = cid
    if np.any(labels < 0):
        raise ValueError("core_clusters do not cover all frames 0..n_frames-1.")
    return labels


def _labels_to_clusters(labels: np.ndarray) -> List[List[int]]:
    uniq = sorted(int(c) for c in np.unique(labels))
    clusters = [sorted(int(i) for i in np.where(labels == c)[0]) for c in uniq]
    clusters = [c for c in clusters if len(c) > 0]
    clusters.sort(key=lambda c: (float(np.median(c)), c[0]))
    return clusters


def reassign_by_local_affinity(
    core_clusters: Sequence[Sequence[int]],
    s_k: np.ndarray,
    s_a: np.ndarray,
    top_m: int = 5,
    n_iters: int = 2,
    margin: float = 0.02,
    min_cluster_size: int = 12,
) -> Tuple[List[List[int]], int]:
    """Unordered-safe local k-NN affinity reassignment to purge cross-room leakage."""
    k_arr = 0.5 * (np.asarray(s_k, dtype=np.float64) + np.asarray(s_k, dtype=np.float64).T)
    a_arr = 0.5 * (np.asarray(s_a, dtype=np.float64) + np.asarray(s_a, dtype=np.float64).T)
    n = k_arr.shape[0]
    if len(core_clusters) <= 1:
        return [list(range(n))], 0

    # Combine non-negative S_K and max-normalized S_A on [0, 1]
    k_norm = np.clip(k_arr, 0.0, 1.0)
    a_off = a_arr.copy()
    np.fill_diagonal(a_off, 0.0)
    a_scale = float(np.percentile(a_off, 99.0))
    a_norm = np.clip(a_off / max(a_scale, 1e-8), 0.0, 1.0)
    aff = 0.5 * k_norm + 0.5 * a_norm
    np.fill_diagonal(aff, -1.0)

    labels = _clusters_to_labels(core_clusters, n)
    num_c = len(core_clusters)
    moved_total = 0

    for _ in range(max(1, n_iters)):
        new_labels = labels.copy()
        counts = np.bincount(labels, minlength=num_c)
        moved_iter = 0
        for i in range(n):
            cur_c = int(labels[i])
            if counts[cur_c] <= min_cluster_size:
                continue
            scores = np.full(num_c, -1.0, dtype=np.float64)
            for c in range(num_c):
                members = np.where(labels == c)[0]
                members = members[members != i]
                if len(members) == 0:
                    continue
                m_eff = min(max(top_m, 1), len(members))
                scores[c] = float(np.sort(aff[i, members])[-m_eff:].mean())
            best_c = int(np.argmax(scores))
            if best_c != cur_c and scores[best_c] > scores[cur_c] + margin:
                new_labels[i] = best_c
                counts[cur_c] -= 1
                counts[best_c] += 1
                moved_iter += 1
        labels = new_labels
        moved_total += moved_iter
        if moved_iter == 0:
            break

    return _labels_to_clusters(labels), moved_total


def temporal_median_cleanup(
    core_clusters: Sequence[Sequence[int]],
    n_frames: int,
    window: int = 9,
    min_island_len: int = 5,
    min_cluster_size: int = 12,
) -> Tuple[List[List[int]], int]:
    """Ordered-stream 1D majority-window smoothing + tiny-island absorption."""
    if len(core_clusters) <= 1:
        return [list(range(n_frames))], 0

    orig = _clusters_to_labels(core_clusters, n_frames)
    labels = orig.copy()
    half = max(1, window // 2)

    # Pass 1: sliding majority vote
    smoothed = labels.copy()
    for i in range(n_frames):
        lo = max(0, i - half)
        hi = min(n_frames, i + half + 1)
        vals, cnts = np.unique(labels[lo:hi], return_counts=True)
        # Deterministic tie-break: prefer current label if tied for max
        max_c = int(cnts.max())
        cands = vals[cnts == max_c]
        smoothed[i] = labels[i] if labels[i] in cands else int(cands[0])
    labels = smoothed

    # Pass 2: absorb short temporal islands (< min_island_len) into longer neighbor
    runs: List[Tuple[int, int, int]] = []
    start = 0
    for i in range(1, n_frames + 1):
        if i == n_frames or labels[i] != labels[start]:
            runs.append((start, i, int(labels[start])))
            start = i

    if len(runs) > 1:
        for r_idx, (s, e, cid) in enumerate(runs):
            if (e - s) < min_island_len:
                left_len = (runs[r_idx - 1][1] - runs[r_idx - 1][0]) if r_idx > 0 else -1
                right_len = (runs[r_idx + 1][1] - runs[r_idx + 1][0]) if r_idx + 1 < len(runs) else -1
                target = runs[r_idx - 1][2] if left_len >= right_len else runs[r_idx + 1][2]
                labels[s:e] = target

    # Guard: ensure no cluster drops below min_cluster_size (if so, revert that cluster)
    clusters = _labels_to_clusters(labels)
    if any(len(c) < min_cluster_size for c in clusters):
        return [list(c) for c in core_clusters], 0

    moved = int(np.sum(labels != orig))
    return clusters, moved


def _rebuild_kruskal_mst(
    core_clusters: Sequence[Sequence[int]],
    attn_sym: np.ndarray,
    num_bridge_per_edge: int,
    bridge_topk: int,
) -> Tuple[List[Dict[str, Any]], List[List[int]]]:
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
    extra: Dict[int, List[int]] = {u: [] for u in range(k_num)}
    for weight, u, v, br in cand_edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
            mst_edges.append({"u": u, "v": v, "bridges": br, "weight": round(weight, 6)})
            extra[u].extend(br)
            extra[v].extend(br)

    submap_frame_lists = [
        sorted(set(int(i) for i in core_clusters[u]).union(extra[u]))
        for u in range(k_num)
    ]
    return mst_edges, submap_frame_lists


def cleanup_and_rebuild_mst(
    plan: Dict[str, Any],
    s_k: np.ndarray,
    s_a: np.ndarray,
    cfg: LeakageCleanupConfig | None = None,
) -> Dict[str, Any]:
    """Apply configured leakage cleanup to a partition plan and rebuild MST bridges."""
    cfg = cfg or LeakageCleanupConfig()
    n_frames = int(s_k.shape[0])
    clusters: List[List[int]] = [list(c) for c in plan["core_clusters"]]
    moved_aff = 0
    moved_tmp = 0

    if len(clusters) > 1:
        if cfg.use_affinity_cleanup:
            clusters, moved_aff = reassign_by_local_affinity(
                clusters,
                s_k,
                s_a,
                top_m=cfg.top_m,
                n_iters=cfg.affinity_iters,
                margin=cfg.affinity_margin,
                min_cluster_size=cfg.min_cluster_size,
            )
        if cfg.use_temporal_cleanup and len(clusters) > 1:
            clusters, moved_tmp = temporal_median_cleanup(
                clusters,
                n_frames=n_frames,
                window=cfg.temporal_window,
                min_island_len=cfg.min_island_len,
                min_cluster_size=cfg.min_cluster_size,
            )

    a_sym = 0.5 * (np.asarray(s_a, dtype=np.float64) + np.asarray(s_a, dtype=np.float64).T)
    mst_edges, submap_frame_lists = _rebuild_kruskal_mst(
        clusters,
        a_sym,
        num_bridge_per_edge=cfg.num_bridge_per_edge,
        bridge_topk=cfg.bridge_topk,
    )
    return {
        "decision": "KEEP" if len(clusters) <= 1 else "SPLIT",
        "num_clusters": len(clusters),
        "delta_k": plan.get("delta_k", 0.0),
        "core_clusters": clusters,
        "mst_edges": mst_edges,
        "submap_frame_lists": submap_frame_lists,
        "moved_affinity": moved_aff,
        "moved_temporal": moved_tmp,
    }
