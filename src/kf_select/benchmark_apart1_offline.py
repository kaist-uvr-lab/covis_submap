"""Offline Apart-1 96-frame benchmark comparing KF selection methods against GT z-buffer covisibility.

Compares (inside Auto C4's zero-GT spectral submaps, bridges always preserved):
  1. Uniform Temporal Stride
  2. SALAD (DINOv2-B) Saturated Coverage (external VPR baseline)
  3. Naive Max-Similarity (anti-baseline: picking high-similarity frames -> redundant!)
  4. Ours: L31 K_cosine Saturated Coverage + L31 attn_patch Connectivity Lower Bound
  5. GT Covisibility Oracle (upper bound)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.interventions.auto_partition import partition_from_similarity_matrix
from src.kf_select.minimal_kf import (
    check_kf_set_connected,
    evaluate_kf_gt_coverage,
    select_minimal_covis_keyframes,
    select_naive_max_sim_keyframes,
    select_uniform_keyframes,
)


def validate_aligned_keys_and_matrices(
    key_arrays: Dict[str, np.ndarray],
    matrices: Dict[str, np.ndarray],
) -> np.ndarray:
    """Assert all key arrays are unique and identically ordered, and all matrices match (N, N)."""
    if not key_arrays:
        raise ValueError("key_arrays must be non-empty.")
    ref_name, ref_keys = next(iter(key_arrays.items()))
    ref_arr = np.asarray(ref_keys)
    n = int(ref_arr.shape[0])
    if ref_arr.ndim != 1 or n == 0:
        raise ValueError(f"Reference keys '{ref_name}' must be a non-empty 1D array.")
    if len(set(ref_arr.tolist())) != n:
        raise ValueError(f"Duplicate frame keys detected in '{ref_name}'.")
    for name, k_arr in key_arrays.items():
        arr = np.asarray(k_arr)
        if arr.shape != ref_arr.shape or not np.array_equal(arr, ref_arr):
            raise ValueError(f"Key mismatch between '{ref_name}' and '{name}'.")
    for m_name, mat in matrices.items():
        m_arr = np.asarray(mat)
        if m_arr.shape != (n, n):
            raise ValueError(f"Matrix '{m_name}' shape {m_arr.shape} does not match expected ({n}, {n}).")
    return ref_arr


def summarize_adaptive_kf_pair(
    ada_a: Dict[str, Any],
    ada_b: Dict[str, Any],
    all_frames: List[int],
    gt_sym: np.ndarray,
) -> Dict[str, Any]:
    """Combine two submaps' adaptive minimal-KF outputs while preserving all constraint diagnostics."""
    ada_kfs = sorted(set(ada_a["selected_kfs"] + ada_b["selected_kfs"]))
    fb_total = int(ada_a["conn_fallbacks"]) + int(ada_b["conn_fallbacks"])
    conn_sat = bool(ada_a["connectivity_satisfied"] and ada_b["connectivity_satisfied"])
    if conn_sat:
        status = "feasible"
    elif fb_total > 0:
        status = "fallback_relaxed"
    else:
        status = "infeasible_disconnected"
    target_reached = bool(
        ada_a["stop_reason"] in {"target_reached", "all_saturated"}
        and ada_b["stop_reason"] in {"target_reached", "all_saturated"}
    )
    return {
        "kfs": ada_kfs,
        "submap_a_kfs": ada_a["selected_kfs"],
        "submap_b_kfs": ada_b["selected_kfs"],
        "selection_status": status,
        "connectivity_satisfied": conn_sat,
        "conn_fallbacks": fb_total,
        "stop_reason_a": ada_a["stop_reason"],
        "stop_reason_b": ada_b["stop_reason"],
        "target_reached": target_reached,
        **evaluate_kf_gt_coverage(ada_kfs, all_frames, gt_sym),
    }


def run_apart1_offline_kf_benchmark(
    artifacts_root: Path = Path(r"D:\AI_Workspace\inference_orchestrator\artifacts\paper2_covis_submap_20261209"),
    out_dir: Path = Path(r"D:\AI_Workspace\inference_orchestrator\artifacts\paper2_covis_submap_20261209\f11_kf_select"),
    total_budgets: List[int] = [16, 24, 32, 48],
) -> Dict[str, Any]:
    with np.load(artifacts_root / "f01_apart1_gt_covis" / "apart1_96_gt_covisibility.npz", allow_pickle=True) as gt:
        gt_sym = gt["sym_mean"].copy()
        gt_keys = gt["keys"].copy()
    with np.load(artifacts_root / "f02_pi3_e1_probe" / "pi3_apart1_96_e1_probe.npz", allow_pickle=True) as pr:
        pr_keys = pr["keys"].copy()
        l31_idx = int(np.where(pr["layer_indices"] == 31)[0][0])
        l31_k = pr["k_cosine_patch"][l31_idx].copy()
        l31_attn = pr["attn_mass_patch"][l31_idx].copy()
    with np.load(artifacts_root / "f03_baselines" / "apart1_96_salad_baseline.npz", allow_pickle=True) as sal:
        sal_keys = sal["keys"].copy()
        salad_sim = sal["salad_cosine"].copy()

    keys = validate_aligned_keys_and_matrices(
        {"gt": gt_keys, "probe": pr_keys, "salad": sal_keys},
        {"gt_sym": gt_sym, "l31_k": l31_k, "l31_attn": l31_attn, "salad_sim": salad_sim},
    )

    n = len(keys)
    part = partition_from_similarity_matrix(l31_k, num_bridge=8, bridge_score_mat=l31_attn, bridge_topk=4)
    bridge = part["bridge"]
    sub_a = sorted(part["group_a_only"] + bridge)
    sub_b = sorted(part["group_b_only"] + bridge)
    all_frames = list(range(n))

    # Calibrate connectivity threshold cleanly from submap median attention mass (zero GT)
    attn_pos = l31_attn[l31_attn > 0]
    tau_attn_conn = float(np.percentile(attn_pos, 40.0))

    results: Dict[str, Any] = {
        "scene": "Apart-1",
        "n_frames": n,
        "submap_a_len": len(sub_a),
        "submap_b_len": len(sub_b),
        "bridge_len": len(bridge),
        "tau_attn_conn": round(tau_attn_conn, 6),
        "budgets": {},
    }

    for k_total in total_budgets:
        # Allocate non-bridge budget proportionally to submap sizes (bridges shared by both)
        non_bridge_total = max(0, k_total - len(bridge))
        n_a_only = len(part["group_a_only"])
        n_b_only = len(part["group_b_only"])
        k_a = len(bridge) + int(round(non_bridge_total * (n_a_only / float(n_a_only + n_b_only))))
        k_b = len(bridge) + (non_bridge_total - (k_a - len(bridge)))

        sel_salad_a = select_minimal_covis_keyframes(
            sub_a, salad_sim, salad_sim, mandatory_indices=bridge, max_kf=k_a, tau_cov=0.55, tau_conn_min=0.15
        )
        sel_salad_b = select_minimal_covis_keyframes(
            sub_b, salad_sim, salad_sim, mandatory_indices=bridge, max_kf=k_b, tau_cov=0.55, tau_conn_min=0.15
        )
        sel_ours_a = select_minimal_covis_keyframes(
            sub_a, l31_k, l31_attn, mandatory_indices=bridge, max_kf=k_a, tau_cov=0.70, tau_conn_min=tau_attn_conn
        )
        sel_ours_b = select_minimal_covis_keyframes(
            sub_b, l31_k, l31_attn, mandatory_indices=bridge, max_kf=k_b, tau_cov=0.70, tau_conn_min=tau_attn_conn
        )
        sel_gt_a = select_minimal_covis_keyframes(
            sub_a, gt_sym, gt_sym, mandatory_indices=bridge, max_kf=k_a, tau_cov=0.25, tau_conn_min=0.05
        )
        sel_gt_b = select_minimal_covis_keyframes(
            sub_b, gt_sym, gt_sym, mandatory_indices=bridge, max_kf=k_b, tau_cov=0.25, tau_conn_min=0.05
        )

        uni_a = select_uniform_keyframes(sub_a, bridge, k_a)
        uni_b = select_uniform_keyframes(sub_b, bridge, k_b)
        naive_a = select_naive_max_sim_keyframes(sub_a, l31_k, bridge, k_a)
        naive_b = select_naive_max_sim_keyframes(sub_b, l31_k, bridge, k_b)
        methods: Dict[str, Dict[str, Any]] = {
            "uniform": {
                "kfs": sorted(set(uni_a + uni_b)),
                "conn_fallbacks": 0,
                "connectivity_satisfied": bool(
                    check_kf_set_connected(uni_a, l31_attn, tau_attn_conn)
                    and check_kf_set_connected(uni_b, l31_attn, tau_attn_conn)
                ),
            },
            "naive_max_sim_anti": {
                "kfs": sorted(set(naive_a + naive_b)),
                "conn_fallbacks": 0,
                "connectivity_satisfied": bool(
                    check_kf_set_connected(naive_a, l31_attn, tau_attn_conn)
                    and check_kf_set_connected(naive_b, l31_attn, tau_attn_conn)
                ),
            },
            "salad_saturated": {
                "kfs": sorted(set(sel_salad_a["selected_kfs"] + sel_salad_b["selected_kfs"])),
                "conn_fallbacks": sel_salad_a["conn_fallbacks"] + sel_salad_b["conn_fallbacks"],
                "connectivity_satisfied": bool(sel_salad_a["connectivity_satisfied"] and sel_salad_b["connectivity_satisfied"]),
            },
            "ours_l31_minimal_kf": {
                "kfs": sorted(set(sel_ours_a["selected_kfs"] + sel_ours_b["selected_kfs"])),
                "conn_fallbacks": sel_ours_a["conn_fallbacks"] + sel_ours_b["conn_fallbacks"],
                "connectivity_satisfied": bool(sel_ours_a["connectivity_satisfied"] and sel_ours_b["connectivity_satisfied"]),
            },
            "gt_oracle_saturated": {
                "kfs": sorted(set(sel_gt_a["selected_kfs"] + sel_gt_b["selected_kfs"])),
                "conn_fallbacks": sel_gt_a["conn_fallbacks"] + sel_gt_b["conn_fallbacks"],
                "connectivity_satisfied": bool(sel_gt_a["connectivity_satisfied"] and sel_gt_b["connectivity_satisfied"]),
            },
        }

        budget_rows: Dict[str, Any] = {}
        for name, meta in methods.items():
            kfs = meta["kfs"]
            ev_all = evaluate_kf_gt_coverage(kfs, all_frames, gt_sym)
            budget_rows[name] = {
                "kfs": kfs,
                "conn_fallbacks": meta["conn_fallbacks"],
                "connectivity_satisfied": meta["connectivity_satisfied"],
                **ev_all,
            }
        results["budgets"][str(k_total)] = budget_rows

    # Adaptive early-stopping run (minimal KFs until every frame reaches tau_cov=0.65)
    ada_a = select_minimal_covis_keyframes(
        sub_a, l31_k, l31_attn, mandatory_indices=bridge, max_kf=None, tau_cov=0.65, tau_conn_min=tau_attn_conn, stop_min_cov=0.65
    )
    ada_b = select_minimal_covis_keyframes(
        sub_b, l31_k, l31_attn, mandatory_indices=bridge, max_kf=None, tau_cov=0.65, tau_conn_min=tau_attn_conn, stop_min_cov=0.65
    )
    results["adaptive_minimal_kf"] = summarize_adaptive_kf_pair(ada_a, ada_b, all_frames, gt_sym)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "apart1_offline_kf_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_apart1_offline_kf_benchmark()
    for b, rows in res["budgets"].items():
        print(f"\n=== Budget K={b}/96 ({int(b)/96*100:.1f}%) ===")
        for name, r in rows.items():
            print(
                f"  {name:22s} | n={r['n_kf']:2d} | nonKF_mean={r['non_kf_mean_gt_covis']:.3f} "
                f"| nonKF_min={r['non_kf_min_gt_covis']:.3f} | cov>=0.10={r['frac_covered_gt_010']*100:5.1f}% "
                f"| cov>=0.20={r['frac_covered_gt_020']*100:5.1f}% | minKF_conn={r['min_kf_nearest_gt_covis']:.3f}"
            )
    ada = res["adaptive_minimal_kf"]
    print(
        f"\n=== Adaptive Minimal-KF (auto-stopped) ===\n"
        f"  n={ada['n_kf']}/96 ({ada['n_kf']/96*100:.1f}%) | nonKF_mean={ada['non_kf_mean_gt_covis']:.3f} "
        f"| nonKF_min={ada['non_kf_min_gt_covis']:.3f} | cov>=0.10={ada['frac_covered_gt_010']*100:5.1f}% "
        f"| cov>=0.20={ada['frac_covered_gt_020']*100:5.1f}% | minKF_conn={ada['min_kf_nearest_gt_covis']:.3f}"
    )
