"""Unified zero-tuning Auto-K* selector combining contrast, size bound, and per-cluster cohesion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from src.leakage_cleanup.cleanup import LeakageCleanupConfig, cleanup_and_rebuild_mst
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
    use_temporal_cleanup: bool = False  # Default unordered-safe; optional for ordered streams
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

    # Step 3: Chain with F-23 leakage cleanup & MST rebuild
    clean_cfg = LeakageCleanupConfig(
        use_affinity_cleanup=cfg.use_affinity_cleanup,
        use_temporal_cleanup=cfg.use_temporal_cleanup,
        min_cluster_size=cfg.n_min,
        num_bridge_per_edge=cfg.num_bridge_per_edge,
        bridge_topk=cfg.bridge_topk,
    )
    cleaned = cleanup_and_rebuild_mst(raw_plan, k_sym, a_sym, cfg=clean_cfg)
    cleaned["decision"] = "KEEP" if cleaned["num_clusters"] <= 1 else "SPLIT"
    cleaned["stop_reason"] = stop_reason
    cleaned["cluster_cohesions"] = [round(c, 4) for c in _per_cluster_cohesion(w_nonneg, cleaned["core_clusters"])]
    cleaned["k_sweep"] = k_sweep
    return cleaned
