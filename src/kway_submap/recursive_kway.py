"""Recursive K-way weak-bridge partitioning + Kruskal bridge-weighted MST Sim(3) stitching (ZERO GT).

Generalizes 2-way Auto C4 to arbitrary K >= 1 rooms/areas:
  1. Recursively apply WideMarginGate on each submap using 1st-pass (K_cosine, attn_patch).
     Stop splitting a leaf when gate returns KEEP, size < 2 * min_submap_size, or depth == max_depth.
  2. For every cluster pair (u, v), score candidate doorway bridges by top-k cross-cluster attn_patch
     and build Kruskal's Maximum Spanning Tree (MST) over the K clusters.
  3. Reconstruct each submap u independently on (C_u U union_{e=(u,v) in MST} B(u,v)).
  4. Root at largest cluster, BFS-traverse the MST, estimate 2-stage trimmed Umeyama Sim(3) on each
     tree edge's shared bridge pointmaps, and compose Sim(3) transforms into the global root frame.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.backbone_vggt.wide_margin_gate import WideMarginGateConfig, evaluate_wide_margin_gate
from src.interventions.auto_partition import partition_from_similarity_matrix


def _validate_sim_pair(k_cos_mat: np.ndarray, attn_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k_arr = np.asarray(k_cos_mat, dtype=np.float64)
    a_arr = np.asarray(attn_mat, dtype=np.float64)
    if k_arr.ndim != 2 or k_arr.shape[0] != k_arr.shape[1] or k_arr.shape[0] < 2:
        raise ValueError(f"Expected square k_cos_mat with N>=2, got {k_arr.shape}")
    if a_arr.shape != k_arr.shape:
        raise ValueError(f"Shape mismatch: k_cos_mat={k_arr.shape} vs attn_mat={a_arr.shape}")
    if not np.isfinite(k_arr).all() or not np.isfinite(a_arr).all():
        raise ValueError("Input similarity matrices contain NaN or Inf values.")
    return 0.5 * (k_arr + k_arr.T), 0.5 * (a_arr + a_arr.T)


def _select_edge_bridges(
    c_u: List[int],
    c_v: List[int],
    attn_sym: np.ndarray,
    num_bridge: int,
    bridge_topk: int,
) -> Tuple[List[int], float]:
    """Select balanced bridge frames between clusters c_u and c_v using top-k cross-cluster attention."""
    u_arr = np.array(c_u, dtype=np.int64)
    v_arr = np.array(c_v, dtype=np.int64)
    ku = min(max(bridge_topk, 1), len(c_v))
    kv = min(max(bridge_topk, 1), len(c_u))

    scores_u = {i: float(np.sort(attn_sym[i, v_arr])[-ku:].mean()) for i in c_u}
    scores_v = {j: float(np.sort(attn_sym[j, u_arr])[-kv:].mean()) for j in c_v}

    max_bu = max(0, len(c_u) - 1)
    max_bv = max(0, len(c_v) - 1)
    eff = min(max(int(num_bridge), 0), max_bu + max_bv)
    if eff <= 0:
        return [], 0.0

    if eff == 1:
        cands: List[Tuple[float, int]] = []
        if max_bu >= 1:
            cands.extend((scores_u[i], i) for i in c_u)
        if max_bv >= 1:
            cands.extend((scores_v[j], j) for j in c_v)
        best_score, best_id = max(cands, key=lambda item: (item[0], -item[1]))
        return [best_id], float(best_score)

    want_u = min(eff // 2, max_bu)
    want_v = min(eff - want_u, max_bv)
    rem = eff - want_u - want_v
    if rem > 0 and want_u < max_bu:
        add_u = min(rem, max_bu - want_u)
        want_u += add_u
        rem -= add_u
    if rem > 0 and want_v < max_bv:
        want_v += min(rem, max_bv - want_v)

    bu = sorted(c_u, key=lambda idx: scores_u[idx], reverse=True)[:want_u]
    bv = sorted(c_v, key=lambda idx: scores_v[idx], reverse=True)[:want_v]
    bridges = sorted(bu + bv)
    if not bridges:
        return [], 0.0
    weight = float(np.mean([scores_u[i] for i in bu] + [scores_v[j] for j in bv]))
    return bridges, weight


def recursive_kway_partition(
    k_cos_mat: np.ndarray,
    attn_mat: np.ndarray,
    gate_cfg: WideMarginGateConfig = WideMarginGateConfig(),
    min_submap_size: int = 12,
    max_depth: int = 4,
    num_bridge_per_edge: int = 8,
    bridge_topk: int = 4,
) -> Dict[str, Any]:
    """Recursively partition N frames into K >= 1 submaps via WideMarginGate + bridge-weighted MST."""
    k_sym, a_sym = _validate_sim_pair(k_cos_mat, attn_mat)
    n = k_sym.shape[0]
    if min_submap_size < 2:
        raise ValueError(f"min_submap_size must be >= 2, got {min_submap_size}")
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")
    if int(num_bridge_per_edge) < 1:
        raise ValueError(f"num_bridge_per_edge must be >= 1 for stitchable MST edges, got {num_bridge_per_edge}")

    core_clusters: List[List[int]] = []
    gate_trace: List[Dict[str, Any]] = []

    def _recurse(node_frames: List[int], depth: int) -> None:
        if depth >= max_depth or len(node_frames) < 2 * min_submap_size:
            core_clusters.append(sorted(node_frames))
            return
        idx = np.array(node_frames, dtype=np.int64)
        k_sub = k_sym[np.ix_(idx, idx)]
        a_sub = a_sym[np.ix_(idx, idx)]
        try:
            gate = evaluate_wide_margin_gate(k_sub, a_sub, cfg=gate_cfg)
        except ValueError:
            core_clusters.append(sorted(node_frames))
            return
        gate_trace.append({"depth": depth, "n_frames": len(node_frames), **gate})
        if not gate["should_split"]:
            core_clusters.append(sorted(node_frames))
            return
        part = partition_from_similarity_matrix(k_sub, num_bridge=0)
        c0 = [node_frames[i] for i in part["cluster_0"]]
        c1 = [node_frames[i] for i in part["cluster_1"]]
        if len(c0) < min_submap_size or len(c1) < min_submap_size:
            core_clusters.append(sorted(node_frames))
            return
        _recurse(c0, depth + 1)
        _recurse(c1, depth + 1)

    _recurse(list(range(n)), depth=0)
    # Deterministic cluster ordering by smallest member frame id
    core_clusters.sort(key=lambda cl: cl[0])
    k_num = len(core_clusters)

    if k_num == 1:
        return {
            "num_submaps": 1,
            "core_clusters": core_clusters,
            "mst_edges": [],
            "submap_frames": [list(core_clusters[0])],
            "gate_trace": gate_trace,
        }

    # Build all candidate pairwise edges and run Kruskal's Maximum Spanning Tree
    cand_edges: List[Dict[str, Any]] = []
    for u in range(k_num):
        for v in range(u + 1, k_num):
            br, w = _select_edge_bridges(core_clusters[u], core_clusters[v], a_sym, num_bridge_per_edge, bridge_topk)
            cand_edges.append({"u": u, "v": v, "weight": float(w), "bridges": br})
    cand_edges.sort(key=lambda e: (-e["weight"], e["u"], e["v"]))

    parent_uf = list(range(k_num))

    def _find(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    mst_edges: List[Dict[str, Any]] = []
    for edge in cand_edges:
        ru, rv = _find(edge["u"]), _find(edge["v"])
        if ru != rv:
            parent_uf[ru] = rv
            mst_edges.append(edge)
            if len(mst_edges) == k_num - 1:
                break

    submap_frame_sets = [set(c) for c in core_clusters]
    for edge in mst_edges:
        for b in edge["bridges"]:
            submap_frame_sets[edge["u"]].add(b)
            submap_frame_sets[edge["v"]].add(b)
    submap_frames = [sorted(s) for s in submap_frame_sets]

    return {
        "num_submaps": k_num,
        "core_clusters": core_clusters,
        "mst_edges": mst_edges,
        "submap_frames": submap_frames,
        "gate_trace": gate_trace,
    }


def _estimate_edge_sim3(
    out_parent: Dict[str, Any],
    out_child: Dict[str, Any],
    bridge_ids: Sequence[int],
    align_sim3_fn: Any,
    stride: int = 8,
    conf_percentile: float = 50.0,
) -> Tuple[float, np.ndarray, np.ndarray, float, int]:
    """Estimate 2-stage trimmed Umeyama Sim(3) mapping child submap -> parent submap on shared bridges."""
    pos_p = {orig: loc for loc, orig in enumerate(out_parent["frame_ids"])}
    pos_c = {orig: loc for loc, orig in enumerate(out_child["frame_ids"])}
    src_list, dst_list = [], []
    for bid in bridge_ids:
        lp, lc = pos_p[int(bid)], pos_c[int(bid)]
        pp = out_parent["pts"][lp, ::stride, ::stride, :].reshape(-1, 3)
        pc = out_child["pts"][lc, ::stride, ::stride, :].reshape(-1, 3)
        cp = out_parent["conf"][lp, ::stride, ::stride, 0].reshape(-1)
        cc = out_child["conf"][lc, ::stride, ::stride, 0].reshape(-1)
        cj = np.minimum(cp, cc)
        finite_m = np.isfinite(pp).all(axis=1) & np.isfinite(pc).all(axis=1) & np.isfinite(cj)
        if not np.any(finite_m):
            continue
        thr = float(np.percentile(cj[finite_m], conf_percentile))
        m = finite_m & (cj >= thr)
        src_list.append(pc[m])
        dst_list.append(pp[m])
    src = np.concatenate(src_list, axis=0) if src_list else np.zeros((0, 3), dtype=np.float64)
    dst = np.concatenate(dst_list, axis=0) if dst_list else np.zeros((0, 3), dtype=np.float64)
    if src.shape[0] < 3:
        raise ValueError(f"Insufficient valid bridge correspondences on MST edge: {src.shape[0]}")

    def _check_non_degenerate(a_pts: np.ndarray, b_pts: np.ndarray) -> None:
        a_c = a_pts - a_pts.mean(axis=0, keepdims=True)
        b_c = b_pts - b_pts.mean(axis=0, keepdims=True)
        if float(np.sum(a_c ** 2)) <= 1e-10 or float(np.sum(b_c ** 2)) <= 1e-10:
            raise ValueError("Degenerate (constant) bridge pointmap on MST edge.")
        if np.linalg.matrix_rank(a_c, tol=1e-6) < 2 or np.linalg.matrix_rank(b_c, tol=1e-6) < 2:
            raise ValueError("Degenerate (collinear/rank<2) bridge pointmap on MST edge.")

    _check_non_degenerate(src, dst)
    fit1 = align_sim3_fn(src, dst)
    thr_err = float(np.percentile(fit1.errors_m, 75.0))
    inl = fit1.errors_m <= max(thr_err, 1e-4)
    if int(inl.sum()) >= 10:
        try:
            _check_non_degenerate(src[inl], dst[inl])
            fit = align_sim3_fn(src[inl], dst[inl])
        except ValueError:
            fit = fit1
    else:
        fit = fit1
    if not np.isfinite(fit.scale) or float(fit.scale) <= 1e-8 or not np.isfinite(fit.rotation).all() or not np.isfinite(fit.translation).all():
        raise ValueError(f"Degenerate Sim(3) fit on MST edge (scale={fit.scale}).")
    return float(fit.scale), fit.rotation, fit.translation, float(fit.rmse_m), int(src.shape[0])


def stitch_kway_mst_sim3(
    n_frames: int,
    core_clusters: Sequence[Sequence[int]],
    mst_edges: Sequence[Dict[str, Any]],
    submap_outputs: Dict[int, Dict[str, Any]],
    align_sim3_fn: Any,
    stride: int = 8,
    conf_percentile: float = 50.0,
) -> Dict[str, Any]:
    """Compose pairwise bridge Sim(3) transforms along the MST to assemble all N global poses."""
    k_num = len(core_clusters)
    if k_num == 0:
        raise ValueError("core_clusters must be non-empty.")
    if k_num == 1:
        out0 = submap_outputs[0]
        pos0 = {orig: loc for loc, orig in enumerate(out0["frame_ids"])}
        poses = np.stack([out0["poses"][pos0[i]] for i in range(n_frames)], axis=0).astype(np.float64)
        return {"root_cluster": 0, "global_poses": poses, "edge_fits": []}
    if len(mst_edges) != k_num - 1:
        raise ValueError(f"Expected {k_num - 1} MST edges for {k_num} clusters, got {len(mst_edges)}.")

    # Root at largest core cluster (deterministic tie-break by smallest index)
    root = max(range(k_num), key=lambda u: (len(core_clusters[u]), -u))

    adj: Dict[int, List[Tuple[int, List[int]]]] = {u: [] for u in range(k_num)}
    for e in mst_edges:
        u, v, br = int(e["u"]), int(e["v"]), list(e["bridges"])
        adj[u].append((v, br))
        adj[v].append((u, br))

    # Sim(3) transform mapping cluster u -> root: (s, R, t)
    transforms: Dict[int, Tuple[float, np.ndarray, np.ndarray]] = {
        root: (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    }
    queue = deque([root])
    edge_fits: List[Dict[str, Any]] = []

    while queue:
        parent = queue.popleft()
        s_pr, r_pr, t_pr = transforms[parent]
        for child, bridges in adj[parent]:
            if child in transforms:
                continue
            s_cp, r_cp, t_cp, rmse, n_corr = _estimate_edge_sim3(
                submap_outputs[parent],
                submap_outputs[child],
                bridges,
                align_sim3_fn=align_sim3_fn,
                stride=stride,
                conf_percentile=conf_percentile,
            )
            # Compose T_{child->root} = T_{parent->root} o T_{child->parent}
            s_cr = s_pr * s_cp
            r_cr = r_pr @ r_cp
            t_cr = s_pr * (r_pr @ t_cp) + t_pr
            transforms[child] = (s_cr, r_cr, t_cr)
            edge_fits.append(
                {
                    "parent": parent,
                    "child": child,
                    "n_bridges": len(bridges),
                    "n_corresp": n_corr,
                    "edge_scale": round(s_cp, 5),
                    "edge_inlier_rmse": round(rmse, 5),
                }
            )
            queue.append(child)

    if len(transforms) != k_num:
        raise ValueError(f"MST is disconnected: visited {len(transforms)}/{k_num} clusters.")

    global_poses = np.zeros((n_frames, 4, 4), dtype=np.float64)
    assigned = np.zeros(n_frames, dtype=bool)
    for cid in range(k_num):
        s_cr, r_cr, t_cr = transforms[cid]
        out_c = submap_outputs[cid]
        pos_c = {orig: loc for loc, orig in enumerate(out_c["frame_ids"])}
        for orig in core_clusters[cid]:
            loc = pos_c[int(orig)]
            p = np.asarray(out_c["poses"][loc], dtype=np.float64).copy()
            p[:3, :3] = r_cr @ p[:3, :3]
            p[:3, 3] = s_cr * (r_cr @ p[:3, 3]) + t_cr
            global_poses[int(orig)] = p
            assigned[int(orig)] = True

    if not bool(assigned.all()) or not np.isfinite(global_poses).all():
        raise ValueError("Some frames were unassigned or non-finite after K-way MST stitching.")

    return {
        "root_cluster": root,
        "global_poses": global_poses,
        "edge_fits": edge_fits,
    }
