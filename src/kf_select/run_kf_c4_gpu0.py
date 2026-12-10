"""GPU0 runner for F-11A: KF-only Pi3 Auto C4 reconstruction speed/VRAM/ATE benchmark on Apart-1.

Runs Pi3 Auto C4 on selected keyframe subsets (K=16, 24, 32, 48 out of 96 frames) comparing:
  - Uniform Temporal Stride
  - Naive Max-Sim (anti-baseline)
  - Ours: L31 K_cosine Saturated Minimal-KF + L31 attn_patch Connectivity Lower Bound
against Full-96 Auto C4 (ZERO GT used in partitioning or KF selection).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image


def validate_submap_kf_selection(
    sel_a: Dict[str, Any],
    sel_b: Dict[str, Any],
    strict_connectivity: bool = True,
) -> Dict[str, Any]:
    """Validate connectivity constraint satisfaction across both submaps before reconstruction."""
    fb_a = int(sel_a.get("conn_fallbacks", 0))
    fb_b = int(sel_b.get("conn_fallbacks", 0))
    total_fb = fb_a + fb_b
    sat_a = bool(sel_a.get("connectivity_satisfied", fb_a == 0))
    sat_b = bool(sel_b.get("connectivity_satisfied", fb_b == 0))
    feasible = bool(sat_a and sat_b and (total_fb == 0))
    if strict_connectivity and not feasible:
        raise ValueError(
            f"Constrained KF selection violated connectivity constraint "
            f"(submap_a_sat={sat_a}, submap_b_sat={sat_b}, fallbacks={total_fb})."
        )
    return {
        "selection_status": "feasible" if feasible else ("infeasible_disconnected" if total_fb == 0 else "fallback_relaxed"),
        "connectivity_satisfied": feasible,
        "conn_fallbacks_a": fb_a,
        "conn_fallbacks_b": fb_b,
        "conn_fallbacks_total": total_fb,
    }


def evaluate_kf_subset_poses(
    pose_map: Dict[int, np.ndarray],
    union_kfs: List[int],
    gt_centers: np.ndarray,
    gt_rooms: List[str],
    evaluate_fn: Any,
    n_total_frames: int,
    align_sim3_fn: Any = None,
) -> Dict[str, Any]:
    """Evaluate predicted poses on `union_kfs` with explicit scope labeling (never conflated with full-96).

    Separates global Sim(3) subset evaluation from inter-room evaluation so small KF subsets
    with <3 frames in one room still report global Sim(3) ATE without crashing.
    """
    ordered_kfs = sorted(set(int(i) for i in union_kfs))
    if not ordered_kfs or any(i not in pose_map for i in ordered_kfs):
        raise ValueError("pose_map must contain every frame in union_kfs.")
    pred_centers = np.stack([pose_map[i][:3, 3] for i in ordered_kfs], axis=0)
    gt_sub = gt_centers[ordered_kfs]
    rooms_sub = [gt_rooms[i] for i in ordered_kfs]
    scope = "full_sequence" if len(ordered_kfs) == int(n_total_frames) else "kf_subset_only"

    room_counts: Dict[str, int] = {}
    for r in rooms_sub:
        room_counts[r] = room_counts.get(r, 0) + 1
    can_inter_room = len(room_counts) >= 2 and all(cnt >= 3 for cnt in room_counts.values())

    if can_inter_room:
        ev = evaluate_fn(pred_centers, gt_sub, rooms_sub)
        return {
            "eval_scope": scope,
            "n_evaluated_frames": len(ordered_kfs),
            "n_total_frames": int(n_total_frames),
            "evaluated_frame_ids": ordered_kfs,
            "inter_room_eval_status": "ok",
            "kf_subset_ate_cm": round(float(ev["global_sim3"]["rmse_m"]) * 100.0, 2),
            "kf_subset_med_cm": round(float(ev["global_sim3"]["median_m"]) * 100.0, 2),
            "kf_subset_shift_cm": round(float(ev["inter_room_relative_error"]["rel_centroid_shift_m"]) * 100.0, 2),
            "kf_subset_rot_deg": round(float(ev["inter_room_relative_error"]["rel_rot_deg"]), 2),
            "eval": ev,
        }

    # Global Sim(3) only when per-room count < 3
    if len(ordered_kfs) < 3:
        return {
            "eval_scope": scope,
            "n_evaluated_frames": len(ordered_kfs),
            "n_total_frames": int(n_total_frames),
            "evaluated_frame_ids": ordered_kfs,
            "inter_room_eval_status": f"insufficient_frames_global ({len(ordered_kfs)}<3)",
            "kf_subset_ate_cm": None,
            "kf_subset_med_cm": None,
            "kf_subset_shift_cm": None,
            "kf_subset_rot_deg": None,
            "eval": None,
        }

    if align_sim3_fn is None:
        from src.eval.sim3_eval import align_sim3_umeyama

        align_sim3_fn = align_sim3_umeyama
    fit = align_sim3_fn(pred_centers, gt_sub)
    return {
        "eval_scope": scope,
        "n_evaluated_frames": len(ordered_kfs),
        "n_total_frames": int(n_total_frames),
        "evaluated_frame_ids": ordered_kfs,
        "inter_room_eval_status": f"insufficient_room_samples ({room_counts})",
        "kf_subset_ate_cm": round(float(fit.rmse_m) * 100.0, 2),
        "kf_subset_med_cm": round(float(np.median(fit.errors_m)) * 100.0, 2),
        "kf_subset_shift_cm": None,
        "kf_subset_rot_deg": None,
        "eval": {
            "global_sim3": {
                "n": len(ordered_kfs),
                "rmse_m": float(fit.rmse_m),
                "median_m": float(np.median(fit.errors_m)),
                "max_m": float(np.max(fit.errors_m)),
                "scale": float(fit.scale),
            },
            "inter_room_relative_error": None,
        },
    }


def _run_pi3_kf_submap_c4(
    model: Any,
    imgs_gpu: torch.Tensor,
    sub_a_kfs: List[int],
    sub_b_kfs: List[int],
    bridge: List[int],
    align_sim3_fn: Any,
    align_bridge_fn: Any,
    evaluate_fn: Any,
    gt_centers: np.ndarray,
    gt_rooms: List[str],
    device: torch.device,
    selection_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run independent Pi3 on submap KF sets, stitch via bridges, and evaluate KF-subset Sim(3) ATE."""
    idx_a = sorted(set(sub_a_kfs) | set(bridge))
    idx_b = sorted(set(sub_b_kfs) | set(bridge))
    union_kfs = sorted(set(idx_a) | set(idx_b))
    br_set = set(bridge)

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_a = model(imgs_gpu[:, idx_a], cam_only=False)
    poses_a = res_a["camera_poses"][0].float().cpu().numpy()
    pts_a = res_a["points"][0].float().cpu().numpy()
    conf_a = torch.sigmoid(res_a["conf"][0]).float().cpu().numpy()
    del res_a
    gc.collect()
    torch.cuda.empty_cache()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_b = model(imgs_gpu[:, idx_b], cam_only=False)
    poses_b = res_b["camera_poses"][0].float().cpu().numpy()
    pts_b = res_b["points"][0].float().cpu().numpy()
    conf_b = torch.sigmoid(res_b["conf"][0]).float().cpu().numpy()
    del res_b
    gc.collect()
    torch.cuda.empty_cache()

    stitched = align_bridge_fn(
        pts_a, conf_a, poses_a, idx_a,
        pts_b, conf_b, poses_b, idx_b,
        bridge, align_sim3_fn,
    )

    pose_map: Dict[int, np.ndarray] = {}
    for loc, orig in enumerate(idx_a):
        pose_map[orig] = poses_a[loc]
    for loc, orig in enumerate(idx_b):
        if orig not in br_set:
            pose_map[orig] = stitched["poses_b_in_a"][loc]

    torch.cuda.synchronize(device)
    elapsed_sec = time.perf_counter() - t0
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

    ev_pack = evaluate_kf_subset_poses(
        pose_map=pose_map,
        union_kfs=union_kfs,
        gt_centers=gt_centers,
        gt_rooms=gt_rooms,
        evaluate_fn=evaluate_fn,
        n_total_frames=int(gt_centers.shape[0]),
        align_sim3_fn=align_sim3_fn,
    )

    return {
        "n_kf_unique": len(union_kfs),
        "submap_a_kf": len(idx_a),
        "submap_b_kf": len(idx_b),
        "pass2_elapsed_sec": round(elapsed_sec, 3),
        "pass2_peak_vram_mib": round(peak_vram_mib, 2),
        "bridge_inlier_rmse": round(float(stitched["fit_bridge_inlier_rmse"]), 5),
        "selection_meta": selection_meta or {"selection_status": "unconstrained_baseline", "connectivity_satisfied": True},
        **ev_pack,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1/combined/images")
    parser.add_argument("--weights-dir", default="/weights/pi3")
    parser.add_argument("--probe-npz", default="/probe-out/pi3_apart1_96_e1_probe.npz")
    parser.add_argument("--gt-npz", default="/gt-out/apart1_96_gt_covisibility.npz")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction
    from src.interventions.auto_partition import partition_from_similarity_matrix
    from src.interventions.run_c4_auto_stitch_gpu0 import _align_submap_b_to_a_via_bridges
    from src.kf_select.minimal_kf import (
        check_kf_set_connected,
        evaluate_kf_gt_coverage,
        select_minimal_covis_keyframes,
        select_naive_max_sim_keyframes,
        select_uniform_keyframes,
    )

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    with np.load(args.gt_npz, allow_pickle=True) as gt:
        if not np.array_equal(np.array(keys), gt["keys"]):
            raise ValueError("Key mismatch between images and GT NPZ.")
        gt_centers = gt["c2w_poses"][:, :3, 3].copy()
        gt_rooms = gt["owned_rooms"].tolist()
        gt_sym = gt["sym_mean"].copy()

    with np.load(args.probe_npz, allow_pickle=True) as pr:
        if not np.array_equal(np.array(keys), pr["keys"]):
            raise ValueError("Key mismatch between images and Probe NPZ.")
        l31_idx = int(np.where(pr["layer_indices"] == 31)[0][0])
        l31_k = pr["k_cosine_patch"][l31_idx].copy()
        l31_attn = pr["attn_mass_patch"][l31_idx].copy()

    part = partition_from_similarity_matrix(l31_k, num_bridge=8, bridge_score_mat=l31_attn, bridge_topk=4)
    bridge = part["bridge"]
    sub_a = sorted(part["group_a_only"] + bridge)
    sub_b = sorted(part["group_b_only"] + bridge)
    all_frames = list(range(len(keys)))
    tau_attn_conn = float(np.percentile(l31_attn[l31_attn > 0], 40.0))

    summary: Dict[str, Any] = {"scene": "Apart-1", "backbone": "Pi3", "budgets": {}}

    # Full 96f Auto C4 reference in same container
    summary["full_96_auto_c4"] = _run_pi3_kf_submap_c4(
        model, imgs_gpu, sub_a, sub_b, bridge, align_sim3_umeyama, _align_submap_b_to_a_via_bridges,
        evaluate_reconstruction, gt_centers, gt_rooms, device,
    )

    for k_total in [16, 24, 32, 48]:
        non_br = max(0, k_total - len(bridge))
        na = len(part["group_a_only"])
        nb = len(part["group_b_only"])
        k_a = len(bridge) + int(round(non_br * (na / float(na + nb))))
        k_b = len(bridge) + (non_br - (k_a - len(bridge)))

        sel_ours_a = select_minimal_covis_keyframes(
            sub_a, l31_k, l31_attn, mandatory_indices=bridge, max_kf=k_a, tau_cov=0.70, tau_conn_min=tau_attn_conn
        )
        sel_ours_b = select_minimal_covis_keyframes(
            sub_b, l31_k, l31_attn, mandatory_indices=bridge, max_kf=k_b, tau_cov=0.70, tau_conn_min=tau_attn_conn
        )
        ours_meta = validate_submap_kf_selection(sel_ours_a, sel_ours_b, strict_connectivity=True)

        uni_a = select_uniform_keyframes(sub_a, bridge, k_a)
        uni_b = select_uniform_keyframes(sub_b, bridge, k_b)
        naive_a = select_naive_max_sim_keyframes(sub_a, l31_k, bridge, k_a)
        naive_b = select_naive_max_sim_keyframes(sub_b, l31_k, bridge, k_b)
        cfg_map = {
            "uniform": (
                uni_a,
                uni_b,
                {
                    "selection_status": "unconstrained_baseline",
                    "connectivity_satisfied": bool(
                        check_kf_set_connected(uni_a, l31_attn, tau_attn_conn)
                        and check_kf_set_connected(uni_b, l31_attn, tau_attn_conn)
                    ),
                },
            ),
            "naive_max_sim_anti": (
                naive_a,
                naive_b,
                {
                    "selection_status": "unconstrained_baseline",
                    "connectivity_satisfied": bool(
                        check_kf_set_connected(naive_a, l31_attn, tau_attn_conn)
                        and check_kf_set_connected(naive_b, l31_attn, tau_attn_conn)
                    ),
                },
            ),
            "ours_l31_minimal_kf": (
                sel_ours_a["selected_kfs"],
                sel_ours_b["selected_kfs"],
                ours_meta,
            ),
        }
        rows: Dict[str, Any] = {}
        for mname, (kfs_a, kfs_b, smeta) in cfg_map.items():
            rec = _run_pi3_kf_submap_c4(
                model, imgs_gpu, kfs_a, kfs_b, bridge, align_sim3_umeyama, _align_submap_b_to_a_via_bridges,
                evaluate_reconstruction, gt_centers, gt_rooms, device, selection_meta=smeta,
            )
            union_kfs = sorted(set(kfs_a) | set(kfs_b))
            rec["gt_coverage"] = evaluate_kf_gt_coverage(union_kfs, all_frames, gt_sym)
            rows[mname] = rec
            ate_s = f"{rec['kf_subset_ate_cm']:5.2f}cm" if rec["kf_subset_ate_cm"] is not None else "  N/A "
            sh_s = f"{rec['kf_subset_shift_cm']:5.2f}cm" if rec["kf_subset_shift_cm"] is not None else "  N/A "
            rot_s = f"{rec['kf_subset_rot_deg']:4.2f}deg" if rec["kf_subset_rot_deg"] is not None else " N/A  "
            print(
                f"K={k_total:2d} | {mname:20s} | scope={rec['eval_scope']:14s} "
                f"| subATE={ate_s} | shift={sh_s} | rot={rot_s} "
                f"| {rec['pass2_elapsed_sec']:.2f}s | {rec['pass2_peak_vram_mib']:.0f}MiB "
                f"| status={smeta['selection_status']} "
                f"| nonKF_cov={rec['gt_coverage']['non_kf_mean_gt_covis']:.3f}",
                flush=True,
            )
        summary["budgets"][str(k_total)] = rows

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "apart1_kf_c4_gpu0_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    f96 = summary["full_96_auto_c4"]
    print(
        f"FULL96 | Auto C4              | scope={f96['eval_scope']:14s} "
        f"| ATE={f96['kf_subset_ate_cm']:5.2f}cm "
        f"| shift={f96['kf_subset_shift_cm']:5.2f}cm | rot={f96['kf_subset_rot_deg']:4.2f}deg "
        f"| {f96['pass2_elapsed_sec']:.2f}s | {f96['pass2_peak_vram_mib']:.0f}MiB"
    )


if __name__ == "__main__":
    main()
