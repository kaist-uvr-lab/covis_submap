"""Constrained minimal keyframe selection via 1st-pass internal covisibility signals (ZERO GT).

Objective (user-specified geometric goal):
  Select the *minimum* set of keyframes that covers the *maximum* 3D space while
  maintaining a lower-bound pairwise overlap (connectivity) to prevent zero-overlap
  reconstruction failure — explicitly avoiding redundant near-identical frames.

Formulation (Bridge-Anchored Saturated Submodular Coverage + Connectivity Lower Bound):
  1. Seed K with mandatory bridge frames B (so cross-submap stitching is always preserved).
  2. Candidate eligibility: prefer frames j with max_{u in K} conn_mat[j, u] >= tau_conn_min
     (preventing disconnected/zero-overlap jumps; falls back gracefully only if no candidate
     satisfies the bound).
  3. Saturated marginal coverage gain:
       gain(j | K) = sum_{i in C} max(0, min(cov_mat[i, j], tau_cov) - cur_cov[i])
     where tau_cov caps per-frame coverage so frames already well-covered by existing KFs
     yield zero extra gain, suppressing near-duplicate frame selection.
  4. Optional adaptive stopping: if stop_min_cov is set and min_{i in C} cur_cov[i] >= stop_min_cov,
     stop early with the minimal sufficient KF set.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _selected_components(selected_loc: Sequence[int], conn_sub: np.ndarray, tau_conn_min: float) -> List[set]:
    """Return connected components of `selected_loc` under conn_sub >= tau_conn_min."""
    if not selected_loc:
        return []
    if tau_conn_min <= 0.0:
        return [set(selected_loc)]
    sel = list(selected_loc)
    remaining = set(sel)
    comps: List[set] = []
    while remaining:
        start = next(iter(remaining))
        comp = {start}
        queue = [start]
        remaining.remove(start)
        while queue:
            u = queue.pop(0)
            for v in list(remaining):
                if float(conn_sub[u, v]) >= tau_conn_min:
                    remaining.remove(v)
                    comp.add(v)
                    queue.append(v)
        comps.append(comp)
    return comps


def _is_kf_graph_connected(selected_loc: Sequence[int], conn_sub: np.ndarray, tau_conn_min: float) -> bool:
    """Return True iff `selected_loc` induces a single connected component under conn_sub >= tau_conn_min."""
    if len(selected_loc) <= 1 or tau_conn_min <= 0.0:
        return True
    return len(_selected_components(selected_loc, conn_sub, tau_conn_min)) == 1


def check_kf_set_connected(kf_indices: Sequence[int], conn_mat: np.ndarray, tau_conn_min: float) -> bool:
    """Public helper to verify whether `kf_indices` form a connected graph under conn_mat >= tau_conn_min."""
    conn_full = _validate_square_matrix(conn_mat, "conn_mat")
    kfs = sorted(set(int(i) for i in kf_indices))
    if len(kfs) <= 1 or tau_conn_min <= 0.0:
        return True
    arr = np.array(kfs, dtype=np.int64)
    sub = np.clip(conn_full[np.ix_(arr, arr)], 0.0, None)
    return _is_kf_graph_connected(list(range(len(kfs))), sub, float(tau_conn_min))


def _find_shortest_bridge_step(
    comps: List[set],
    conn_sub: np.ndarray,
    tau_conn_min: float,
    selected_set: set,
) -> Optional[int]:
    """Find the first unselected node on a shortest path (conn >= tau_conn_min) linking comps[0] to comps[1:]."""
    if len(comps) < 2:
        return None
    n = conn_sub.shape[0]
    targets = set().union(*comps[1:])
    parent: Dict[int, Optional[int]] = {}
    queue: List[int] = []
    for u in comps[0]:
        parent[u] = None
        queue.append(u)
    hit: Optional[int] = None
    while queue:
        u = queue.pop(0)
        if u in targets:
            hit = u
            break
        for v in range(n):
            if v not in parent and float(conn_sub[u, v]) >= tau_conn_min:
                parent[v] = u
                queue.append(v)
    if hit is None:
        return None
    # Reconstruct path from comps[0] to hit and pick first unselected node
    path: List[int] = []
    cur: Optional[int] = hit
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    for node in path:
        if node not in selected_set:
            return node
    return None


def _validate_square_matrix(mat: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ValueError(f"Expected square 2D {name}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf values.")
    return 0.5 * (arr + arr.T)


def select_minimal_covis_keyframes(
    submap_indices: Sequence[int],
    cov_mat: np.ndarray,
    conn_mat: Optional[np.ndarray] = None,
    mandatory_indices: Sequence[int] = (),
    max_kf: Optional[int] = None,
    tau_cov: float = 0.65,
    tau_conn_min: float = 0.0,
    stop_min_cov: Optional[float] = None,
) -> Dict[str, Any]:
    """Select minimal well-connected keyframes covering `submap_indices` (ZERO GT)."""
    cov_full = _validate_square_matrix(cov_mat, "cov_mat")
    conn_full = cov_full if conn_mat is None else _validate_square_matrix(conn_mat, "conn_mat")
    if conn_full.shape != cov_full.shape:
        raise ValueError(f"Shape mismatch: cov_mat={cov_full.shape} vs conn_mat={conn_full.shape}")
    n_total = cov_full.shape[0]

    sub = sorted(set(int(i) for i in submap_indices))
    if not sub:
        raise ValueError("submap_indices must be non-empty.")
    if min(sub) < 0 or max(sub) >= n_total:
        raise ValueError(f"submap_indices out of bounds for matrix size {n_total}.")

    sub_set = set(sub)
    mand = sorted(set(int(i) for i in mandatory_indices))
    if any(m not in sub_set for m in mand):
        raise ValueError("All mandatory_indices must belong to submap_indices.")

    if max_kf is not None and int(max_kf) < len(mand):
        raise ValueError(f"max_kf ({max_kf}) cannot be smaller than number of unique mandatory_indices ({len(mand)}).")
    eff_max_kf = len(sub) if max_kf is None else min(int(max_kf), len(sub))
    if not np.isfinite(tau_cov) or tau_cov <= 0.0:
        raise ValueError(f"tau_cov must be finite and > 0, got {tau_cov}")
    if stop_min_cov is not None:
        if not np.isfinite(stop_min_cov) or stop_min_cov <= 0.0 or stop_min_cov > tau_cov:
            raise ValueError(
                f"stop_min_cov must be finite with 0 < stop_min_cov <= tau_cov ({tau_cov}), got {stop_min_cov}"
            )

    # Local indexing inside submap
    pos = {orig: loc for loc, orig in enumerate(sub)}
    sub_arr = np.array(sub, dtype=np.int64)
    cov_sub = np.clip(cov_full[np.ix_(sub_arr, sub_arr)], 0.0, None)
    conn_sub = np.clip(conn_full[np.ix_(sub_arr, sub_arr)], 0.0, None)
    cov_sat = np.minimum(cov_sub, float(tau_cov))

    selected_loc: List[int] = [pos[m] for m in mand]
    selected_set = set(selected_loc)
    cur_cov = np.zeros(len(sub), dtype=np.float64)
    if selected_loc:
        cur_cov = np.max(cov_sat[:, selected_loc], axis=1)

    # If no mandatory seeds, pick the single medoid frame maximizing saturated coverage
    if not selected_loc and eff_max_kf >= 1:
        best_init = int(np.argmax(cov_sat.sum(axis=0)))
        selected_loc.append(best_init)
        selected_set.add(best_init)
        cur_cov = cov_sat[:, best_init].copy()

    conn_fallbacks = 0
    stopped_early = False
    stop_reason = "budget_reached"

    while len(selected_loc) < eff_max_kf:
        graph_now_connected = _is_kf_graph_connected(selected_loc, conn_sub, float(tau_conn_min))
        if stop_min_cov is not None and float(cur_cov.min()) >= float(stop_min_cov) and graph_now_connected:
            stopped_early = True
            stop_reason = "target_reached"
            break

        remaining = [loc for loc in range(len(sub)) if loc not in selected_set]
        if not remaining:
            stop_reason = "exhausted"
            break

        # Enforce connectivity lower bound to existing KFs so geometry does not break
        if tau_conn_min > 0.0 and selected_loc:
            max_conn_to_sel = conn_sub[remaining][:, selected_loc].max(axis=1)
            eligible = [rem for rem, mc in zip(remaining, max_conn_to_sel) if mc >= tau_conn_min]
            if not eligible:
                conn_fallbacks += 1
                eligible = remaining
        else:
            eligible = remaining

        # Priority 1: if selected KFs (e.g., mandatory bridges) are currently disconnected under
        # tau_conn_min, repair connectivity first before spending budget on coverage gain.
        chosen: Optional[int] = None
        if not graph_now_connected and tau_conn_min > 0.0:
            comps = _selected_components(selected_loc, conn_sub, float(tau_conn_min))
            best_bridge_idx = -1
            best_touched = 1
            for idx, cand in enumerate(eligible):
                touched = sum(
                    1 for comp in comps if any(float(conn_sub[cand, u]) >= tau_conn_min for u in comp)
                )
                if touched > best_touched:
                    best_touched = touched
                    best_bridge_idx = idx
            if best_bridge_idx < 0:
                step_node = _find_shortest_bridge_step(comps, conn_sub, float(tau_conn_min), selected_set)
                if step_node is not None and step_node in eligible:
                    best_bridge_idx = eligible.index(step_node)
            if best_bridge_idx >= 0:
                chosen = eligible[best_bridge_idx]
            elif stop_min_cov is not None and float(cur_cov.min()) >= float(tau_cov) - 1e-12:
                stopped_early = True
                stop_reason = "infeasible_disconnected"
                break

        # Priority 2: maximize saturated marginal coverage gain among connectivity-eligible candidates
        if chosen is None:
            cand_cov = cov_sat[:, eligible]
            gains = np.maximum(0.0, cand_cov - cur_cov[:, None]).sum(axis=0)
            best_idx = int(np.argmax(gains))
            best_gain = float(gains[best_idx])
            if best_gain <= 1e-12:
                all_saturated = float(cur_cov.min()) >= float(tau_cov) - 1e-12
                if stop_min_cov is not None and all_saturated:
                    stopped_early = True
                    stop_reason = "all_saturated"
                    break
                target_thr = float(stop_min_cov) if stop_min_cov is not None else float(tau_cov)
                uncovered = [loc for loc in range(len(sub)) if cur_cov[loc] < target_thr - 1e-12]
                if uncovered:
                    bridge_to_uncov = conn_sub[eligible][:, uncovered].max(axis=1)
                    max_sim_to_sel = cov_sub[eligible][:, selected_loc].max(axis=1) if selected_loc else np.zeros(len(eligible))
                    best_idx = max(
                        range(len(eligible)),
                        key=lambda idx: (float(bridge_to_uncov[idx]), -float(max_sim_to_sel[idx])),
                    )
                else:
                    max_sim_to_sel = cov_sub[eligible][:, selected_loc].max(axis=1) if selected_loc else np.zeros(len(eligible))
                    best_idx = int(np.argmin(max_sim_to_sel))
            chosen = eligible[best_idx]
        selected_loc.append(chosen)
        selected_set.add(chosen)
        cur_cov = np.maximum(cur_cov, cov_sat[:, chosen])

    graph_connected = _is_kf_graph_connected(selected_loc, conn_sub, float(tau_conn_min))
    if not stopped_early and stop_min_cov is not None and float(cur_cov.min()) >= float(stop_min_cov) and graph_connected:
        stop_reason = "target_reached"

    selection_order = [sub[loc] for loc in selected_loc]
    selected_sorted = sorted(selection_order)
    connectivity_satisfied = bool((conn_fallbacks == 0) and graph_connected)
    return {
        "selected_kfs": selected_sorted,
        "selection_order": selection_order,
        "n_selected": len(selected_sorted),
        "n_submap": len(sub),
        "compression_ratio": round(len(selected_sorted) / float(len(sub)), 4),
        "min_internal_cov": round(float(cur_cov.min()), 4),
        "mean_internal_cov": round(float(cur_cov.mean()), 4),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "conn_fallbacks": conn_fallbacks,
        "kf_graph_connected": graph_connected,
        "connectivity_satisfied": connectivity_satisfied,
    }


def select_uniform_keyframes(
    submap_indices: Sequence[int],
    mandatory_indices: Sequence[int],
    max_kf: int,
) -> List[int]:
    """Temporal uniform baseline: keeps mandatory bridges + evenly spaced remaining frames."""
    sub = sorted(set(int(i) for i in submap_indices))
    if not sub:
        raise ValueError("submap_indices must be non-empty.")
    sub_set = set(sub)
    mand = sorted(set(int(i) for i in mandatory_indices))
    if any(m not in sub_set for m in mand):
        raise ValueError("All mandatory_indices must belong to submap_indices.")
    if int(max_kf) < len(mand):
        raise ValueError(f"max_kf ({max_kf}) cannot be smaller than number of unique mandatory_indices ({len(mand)}).")
    eff_max = min(int(max_kf), len(sub))
    rem = [i for i in sub if i not in set(mand)]
    need = eff_max - len(mand)
    if need <= 0 or not rem:
        return mand
    if need >= len(rem):
        return sub
    pick_pos = np.linspace(0, len(rem) - 1, num=need, dtype=int)
    picked = [rem[p] for p in pick_pos]
    return sorted(set(mand + picked))


def select_naive_max_sim_keyframes(
    submap_indices: Sequence[int],
    sim_mat: np.ndarray,
    mandatory_indices: Sequence[int],
    max_kf: int,
) -> List[int]:
    """Anti-baseline: greedily picks frames with HIGHEST similarity to existing KFs (redundant)."""
    sim_full = _validate_square_matrix(sim_mat, "sim_mat")
    n_total = sim_full.shape[0]
    sub = sorted(set(int(i) for i in submap_indices))
    if not sub:
        raise ValueError("submap_indices must be non-empty.")
    if min(sub) < 0 or max(sub) >= n_total:
        raise ValueError(f"submap_indices out of bounds for matrix size {n_total}.")
    sub_set = set(sub)
    mand = sorted(set(int(i) for i in mandatory_indices))
    if any(m not in sub_set for m in mand):
        raise ValueError("All mandatory_indices must belong to submap_indices.")
    if int(max_kf) < len(mand):
        raise ValueError(f"max_kf ({max_kf}) cannot be smaller than number of unique mandatory_indices ({len(mand)}).")
    eff_max = min(int(max_kf), len(sub))
    selected = list(mand)
    if not selected and eff_max >= 1:
        selected = [sub[0]]
    while len(selected) < eff_max:
        sel_set = set(selected)
        rem = [i for i in sub if i not in sel_set]
        if not rem:
            break
        scores = [float(np.max(sim_full[r, selected])) for r in rem]
        selected.append(rem[int(np.argmax(scores))])
    return sorted(selected)


def evaluate_kf_gt_coverage(
    kf_indices: Sequence[int],
    submap_indices: Sequence[int],
    gt_covis_mat: np.ndarray,
) -> Dict[str, Any]:
    """Post-hoc evaluation of a selected KF set against GT z-buffer covisibility (EVAL ONLY)."""
    gt = _validate_square_matrix(gt_covis_mat, "gt_covis_mat")
    sub = sorted(set(int(i) for i in submap_indices))
    kfs = sorted(set(int(i) for i in kf_indices))
    if not kfs:
        raise ValueError("kf_indices must be non-empty.")

    # Coverage of every frame in submap by its best-overlapping selected KF
    sub_arr = np.array(sub, dtype=np.int64)
    kf_arr = np.array(kfs, dtype=np.int64)
    gt_sub_to_kf = gt[np.ix_(sub_arr, kf_arr)]
    best_cov = gt_sub_to_kf.max(axis=1)

    # Non-KF frames only (frames that would be tracked/reconstructed via KFs)
    kf_set = set(kfs)
    non_kf_mask = np.array([i not in kf_set for i in sub], dtype=bool)
    non_kf_best = best_cov[non_kf_mask] if np.any(non_kf_mask) else best_cov

    # Connectivity health among KFs themselves (each KF's best GT overlap with another KF)
    if len(kfs) >= 2:
        kf_gt = gt[np.ix_(kf_arr, kf_arr)].copy()
        np.fill_diagonal(kf_gt, -1.0)
        kf_nearest = kf_gt.max(axis=1)
        min_kf_conn = float(kf_nearest.min())
        mean_kf_conn = float(kf_nearest.mean())
    else:
        min_kf_conn = 1.0
        mean_kf_conn = 1.0

    return {
        "n_kf": len(kfs),
        "n_submap": len(sub),
        "mean_best_gt_covis": round(float(best_cov.mean()), 4),
        "min_best_gt_covis": round(float(best_cov.min()), 4),
        "p10_best_gt_covis": round(float(np.percentile(best_cov, 10.0)), 4),
        "non_kf_mean_gt_covis": round(float(non_kf_best.mean()), 4),
        "non_kf_min_gt_covis": round(float(non_kf_best.min()), 4),
        "frac_covered_gt_010": round(float(np.mean(best_cov >= 0.10)), 4),
        "frac_covered_gt_020": round(float(np.mean(best_cov >= 0.20)), 4),
        "min_kf_nearest_gt_covis": round(min_kf_conn, 4),
        "mean_kf_nearest_gt_covis": round(mean_kf_conn, 4),
    }
