"""Unified zero-tuning Auto-K* selector combining contrast, size bound, and per-cluster cohesion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from src.leakage_cleanup.cleanup import (
    LeakageCleanupConfig,
    cleanup_and_rebuild_mst,
    temporal_median_cleanup,
)
from src.multiway_spectral.partitioner import (
    compute_multiway_contrast,
    spectral_kway_clusters,
)


@dataclass(frozen=True)
class AutoKConfig:
    """Fixed zero-tuning parameters for unified Auto-K* partitioning."""

    delta_thr: float = 0.25             # Wide-Margin contrast floor (Apart-1 dev calibrated)
    marginal_eps: float = 0.05          # Significant contrast-gain threshold
    max_submap_size: int = 72           # Upper bound on single submap frame count
    min_cluster_cohesion: float = 0.55  # Minimum internal mean W_ij inside each submap
    n_min: int = 16                     # Minimum frames per submap
    k_max: int = 5                      # Maximum candidate K
    num_bridge_per_edge: int = 10       # Balanced bridge frames per MST edge
    bridge_topk: int = 4                # Top-k cross-cluster attention aggregation
    use_affinity_cleanup: bool = True   # Apply F-23 unordered local k-NN leakage cleanup
    use_temporal_cleanup: bool = False  # Optional temporal median cleanup (unordered mode)
    ordered: bool = False               # Ordered SLAM trajectory mode: temporal contiguity + loop guard
    min_seg_len: int = 12               # Minimum contiguous segment length (ordered mode)
    loop_merge_thr: float = 0.82        # Bidirectional top-4 S_K threshold for true loop-closure merge
    seed: int = 42


def _per_cluster_cohesion(w_nonneg: np.ndarray, clusters: Sequence[Sequence[int]]) -> List[float]:
    cohesions: List[float] = []
    for cl in clusters:
        arr = np.asarray(cl, dtype=np.int64)
        if len(arr) <= 1:
            cohesions.append(1.0)
            continue
        sub = w_nonneg[np.ix_(arr, arr)]
        iu = np.triu_indices(len(arr), k=1)
        cohesions.append(float(np.mean(sub[iu])))
    return cohesions


def apply_temporal_contiguity_loop_guard(
    core_clusters: Sequence[Sequence[int]],
    k_sym: np.ndarray,
    n_frames: int,
    min_seg_len: int = 12,
    max_submap_size: int = 72,
    loop_merge_thr: float = 0.82,
) -> List[List[int]]:
    """For ordered SLAM trajectories: split non-contiguous perceptual-aliasing runs and merge only strong loops."""
    smoothed, _ = temporal_median_cleanup(
        core_clusters, n_frames=n_frames, window=7, min_island_len=4, min_cluster_size=8
    )
    labels = np.full(n_frames, -1, dtype=np.int64)
    for cid, cl in enumerate(smoothed):
        for idx in cl:
            labels[int(idx)] = cid

    runs: List[List[int]] = []
    cur = [0]
    for i in range(1, n_frames):
        if labels[i] == labels[i - 1]:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)

    # Absorb tiny fragments (< min_seg_len) into adjacent neighbor with higher mean S_K
    changed = True
    while changed and len(runs) > 1:
        changed = False
        lengths = [len(r) for r in runs]
        min_idx = int(np.argmin(lengths))
        if lengths[min_idx] < min_seg_len:
            r_small = runs[min_idx]
            cands = []
            if min_idx > 0:
                cands.append((float(k_sym[np.ix_(r_small, runs[min_idx - 1])].mean()), min_idx - 1))
            if min_idx + 1 < len(runs):
                cands.append((float(k_sym[np.ix_(r_small, runs[min_idx + 1])].mean()), min_idx + 1))
            _, target = max(cands, key=lambda x: x[0])
            if target < min_idx:
                runs[target] = runs[target] + r_small
            else:
                runs[target] = r_small + runs[target]
            runs.pop(min_idx)
            changed = True

    # Enforce max_submap_size by splitting oversized contiguous runs at weakest internal S_K cut
    bounded_runs: List[List[int]] = []
    for r in runs:
        if len(r) <= max_submap_size or len(r) < 2 * min_seg_len:
            bounded_runs.append(r)
        else:
            best_pos, best_val = len(r) // 2, float("inf")
            for pos in range(min_seg_len, len(r) - min_seg_len + 1):
                val = float(k_sym[np.ix_(r[:pos], r[pos:])].mean())
                if val < best_val:
                    best_val = val
                    best_pos = pos
            bounded_runs.append(r[:best_pos])
            bounded_runs.append(r[best_pos:])
    runs = bounded_runs

    # Re-merge non-adjacent runs ONLY if bidirectional top-4 S_K >= loop_merge_thr (true loop closure)
    merged = True
    while merged and len(runs) > 1:
        merged = False
        best_pair = None
        best_score = -1.0
        for u in range(len(runs)):
            for v in range(u + 2, len(runs)):
                if len(runs[u]) + len(runs[v]) > max_submap_size:
                    continue
                sub = k_sym[np.ix_(runs[u], runs[v])]
                ku = min(4, sub.shape[1])
                kv = min(4, sub.shape[0])
                score = float(0.5 * (np.sort(sub, axis=1)[:, -ku:].mean() + np.sort(sub, axis=0)[-kv:, :].mean()))
                if score >= loop_merge_thr and score > best_score:
                    best_score = score
                    best_pair = (u, v)
        if best_pair is not None:
            u, v = best_pair
            runs[u] = sorted(runs[u] + runs[v])
            runs.pop(v)
            merged = True
    return runs


def select_auto_k_partition(
    s_k: np.ndarray,
    s_a: np.ndarray,
    cfg: AutoKConfig | None = None,
) -> Dict[str, Any]:
    """Automatically select K* with zero per-scene tuning and apply F-23 leakage cleanup."""
    cfg = cfg or AutoKConfig()
    k_sym = 0.5 * (np.asarray(s_k, dtype=np.float64) + np.asarray(s_k, dtype=np.float64).T)
    a_sym = 0.5 * (np.asarray(s_a, dtype=np.float64) + np.asarray(s_a, dtype=np.float64).T)
    n = k_sym.shape[0]
    w_nonneg = np.clip(k_sym, 0.0, None)
    np.fill_diagonal(w_nonneg, 0.0)

    k_sweep: Dict[int, Dict[str, Any]] = {}
    valid: Dict[int, Dict[str, Any]] = {}

    for k in range(2, cfg.k_max + 1):
        if n < k * cfg.n_min:
            break
        clusters, _ = spectral_kway_clusters(k_sym, k=k, n_init=20, seed=cfg.seed)
        if len(clusters) != k:
            continue
        dk, mu_in, mu_cr = compute_multiway_contrast(w_nonneg, clusters)
        cohs = _per_cluster_cohesion(w_nonneg, clusters)
        sizes = [len(c) for c in clusters]
        info = {
            "delta_k": round(dk, 5),
            "mu_intra": round(mu_in, 5),
            "mu_cross": round(mu_cr, 5),
            "sizes": sizes,
            "min_size": min(sizes),
            "max_size": max(sizes),
            "cluster_cohesions": [round(c, 4) for c in cohs],
            "min_cohesion": round(min(cohs), 4),
            "clusters": clusters,
        }
        k_sweep[k] = {key: val for key, val in info.items() if key != "clusters"}
        if min(sizes) >= cfg.n_min:
            valid[k] = info

    # Step 1: KEEP vs SPLIT
    start_k = None
    for k in sorted(valid.keys()):
        if valid[k]["delta_k"] >= cfg.delta_thr:
            start_k = k
            break

    if start_k is None:
        return {
            "decision": "KEEP",
            "num_clusters": 1,
            "delta_k": 0.0,
            "stop_reason": "below_delta_thr",
            "core_clusters": [list(range(n))],
            "cluster_cohesions": [round(_per_cluster_cohesion(w_nonneg, [list(range(n))])[0], 4)],
            "mst_edges": [],
            "submap_frame_lists": [list(range(n))],
            "moved_affinity": 0,
            "moved_temporal": 0,
            "k_sweep": k_sweep,
        }

    # Step 2: Advance K -> K+1 while contrast gain OR oversized submap OR weak internal cohesion holds
    cur_k = start_k
    stop_reason = "marginal_gain_and_bounds_satisfied"
    while (cur_k + 1) in valid:
        cur = valid[cur_k]
        nxt = valid[cur_k + 1]
        if nxt["delta_k"] < cfg.delta_thr:
            stop_reason = "next_k_below_delta_thr"
            break
        gain_ok = (nxt["delta_k"] - cur["delta_k"]) >= cfg.marginal_eps
        oversized = cur["max_size"] > cfg.max_submap_size
        weak_cohesion = cur["min_cohesion"] < cfg.min_cluster_cohesion
        if gain_ok or oversized or weak_cohesion:
            cur_k += 1
        else:
            stop_reason = "converged_size_and_cohesion"
            break
    else:
        stop_reason = "reached_k_max_or_n_min"

    raw_plan = {
        "num_clusters": cur_k,
        "delta_k": valid[cur_k]["delta_k"],
        "core_clusters": valid[cur_k]["clusters"],
    }

    # Step 3: Chain with F-23 leakage cleanup (unordered) or temporal-contiguous loop guard (ordered)
    clean_cfg = LeakageCleanupConfig(
        use_affinity_cleanup=cfg.use_affinity_cleanup,
        use_temporal_cleanup=cfg.use_temporal_cleanup,
        min_cluster_size=cfg.n_min,
        num_bridge_per_edge=cfg.num_bridge_per_edge,
        bridge_topk=cfg.bridge_topk,
    )
    cleaned = cleanup_and_rebuild_mst(raw_plan, k_sym, a_sym, cfg=clean_cfg)
    if cfg.ordered and cleaned["num_clusters"] > 1:
        guarded_runs = apply_temporal_contiguity_loop_guard(
            cleaned["core_clusters"],
            k_sym,
            n_frames=n,
            min_seg_len=cfg.min_seg_len,
            max_submap_size=cfg.max_submap_size,
            loop_merge_thr=cfg.loop_merge_thr,
        )
        cleaned = cleanup_and_rebuild_mst(
            {"num_clusters": len(guarded_runs), "delta_k": valid[cur_k]["delta_k"], "core_clusters": guarded_runs},
            k_sym,
            a_sym,
            cfg=LeakageCleanupConfig(
                use_affinity_cleanup=False,
                use_temporal_cleanup=False,
                min_cluster_size=cfg.min_seg_len,
                num_bridge_per_edge=cfg.num_bridge_per_edge,
                bridge_topk=cfg.bridge_topk,
            ),
        )
        stop_reason = f"{stop_reason}+ordered_loop_guard"
    cleaned["decision"] = "KEEP" if cleaned["num_clusters"] <= 1 else "SPLIT"
    cleaned["stop_reason"] = stop_reason
    cleaned["cluster_cohesions"] = [round(c, 4) for c in _per_cluster_cohesion(w_nonneg, cleaned["core_clusters"])]
    cleaned["k_sweep"] = k_sweep
    return cleaned
