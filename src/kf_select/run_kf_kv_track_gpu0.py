"""GPU0 runner for F-11B: Non-KF KV-Cache Tracking -> Full-96 Global Sim(3) Evaluation.

For each KF selection method (Uniform, Naive Max-Sim, Ours L31 Minimal-KF) and budget K in {16, 24, 32, 48}:
  1. Reconstruct Submap A KFs with Pi3 (`store_cache=True`), then track all Submap A non-KF frames
     one-by-one against Submap A's KF KV cache (`cam_only=True, use_cache=True`).
  2. Reconstruct Submap B KFs with Pi3 (`store_cache=True`), then track all Submap B non-KF frames
     one-by-one against Submap B's KF KV cache (`cam_only=True, use_cache=True`).
  3. Stitch Submap B (both KFs and tracked non-KFs) into Submap A's coordinate frame via the shared
     bridge frames' dense 3D pointmaps (2-stage trimmed Umeyama Sim(3), ZERO GT).
  4. Assemble all N=96 poses and evaluate with ONE single global Sim(3) fit (`eval_scope='full_sequence'`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


def apply_sim3_to_poses(
    poses_c2w: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Transform (N, 4, 4) c2w poses by Sim(3) (scale, rotation, translation)."""
    arr = np.asarray(poses_c2w, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses_c2w shape (N, 4, 4), got {arr.shape}")
    r = np.asarray(rotation, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64)
    if r.shape != (3, 3) or t.shape != (3,):
        raise ValueError(f"Invalid rotation {r.shape} or translation {t.shape}")
    out = arr.copy()
    for i in range(arr.shape[0]):
        out[i, :3, :3] = r @ arr[i, :3, :3]
        out[i, :3, 3] = float(scale) * (r @ arr[i, :3, 3]) + t
    return out


def assemble_full_sequence_poses(
    n_frames: int,
    submap_a_poses: Dict[int, np.ndarray],
    submap_b_poses_in_a: Dict[int, np.ndarray],
    bridge_ids: Sequence[int],
) -> np.ndarray:
    """Assemble full (n_frames, 4, 4) poses from Submap A and Sim(3)-aligned Submap B maps.

    Bridge frames are taken from Submap A; raises ValueError if any frame 0..n_frames-1 is missing
    or contains non-finite values.
    """
    if n_frames <= 0:
        raise ValueError(f"n_frames must be > 0, got {n_frames}")
    br_set = set(int(i) for i in bridge_ids)
    merged: Dict[int, np.ndarray] = {}

    for idx, pose in submap_a_poses.items():
        if not (0 <= int(idx) < n_frames):
            raise ValueError(f"Submap A frame index {idx} out of bounds for n_frames={n_frames}")
        merged[int(idx)] = np.asarray(pose, dtype=np.float64)

    for idx, pose in submap_b_poses_in_a.items():
        i = int(idx)
        if not (0 <= i < n_frames):
            raise ValueError(f"Submap B frame index {idx} out of bounds for n_frames={n_frames}")
        if i in br_set:
            continue
        if i in merged:
            raise ValueError(f"Non-bridge frame {i} present in both submap A and submap B.")
        merged[i] = np.asarray(pose, dtype=np.float64)

    missing = [i for i in range(n_frames) if i not in merged]
    if missing:
        raise ValueError(f"Missing {len(missing)} frame(s) in assembled sequence (first 5: {missing[:5]}).")

    out = np.stack([merged[i] for i in range(n_frames)], axis=0)
    if out.shape != (n_frames, 4, 4) or not np.isfinite(out).all():
        raise ValueError("Assembled poses have invalid shape or non-finite values.")
    return out


def compute_kf_vs_nonkf_errors(
    pred_centers_full: np.ndarray,
    gt_centers_full: np.ndarray,
    kf_indices: Sequence[int],
    align_sim3_fn: Any,
) -> Dict[str, Any]:
    """Under a single global Sim(3) fit on all N frames, split RMSE into KF vs tracked non-KF subsets."""
    fit = align_sim3_fn(pred_centers_full, gt_centers_full)
    errs = np.asarray(fit.errors_m, dtype=np.float64)
    n = errs.shape[0]
    kf_mask = np.zeros(n, dtype=bool)
    for idx in kf_indices:
        kf_mask[int(idx)] = True
    nonkf_mask = ~kf_mask
    kf_rmse = float(np.sqrt(np.mean(errs[kf_mask] ** 2))) if np.any(kf_mask) else 0.0
    nonkf_rmse = float(np.sqrt(np.mean(errs[nonkf_mask] ** 2))) if np.any(nonkf_mask) else 0.0
    nonkf_med = float(np.median(errs[nonkf_mask])) if np.any(nonkf_mask) else 0.0
    return {
        "global_all_rmse_cm": round(float(fit.rmse_m) * 100.0, 2),
        "kf_under_global_rmse_cm": round(kf_rmse * 100.0, 2),
        "nonkf_tracked_under_global_rmse_cm": round(nonkf_rmse * 100.0, 2),
        "nonkf_tracked_under_global_med_cm": round(nonkf_med * 100.0, 2),
        "n_kf": int(kf_mask.sum()),
        "n_nonkf_tracked": int(nonkf_mask.sum()),
    }


def validate_full_sequence_inputs(
    image_keys: Sequence[str],
    gt_keys: np.ndarray,
    probe_keys: np.ndarray,
    gt_centers: np.ndarray,
    l31_k: np.ndarray,
    l31_attn: np.ndarray,
    expected_n_frames: int = 96,
) -> int:
    """Validate unique aligned keys, exact expected frame count, and matching GT/probe shapes."""
    img_arr = np.asarray(list(image_keys))
    n = int(img_arr.shape[0])
    if n != int(expected_n_frames):
        raise ValueError(f"Expected exactly {expected_n_frames} frames for Full-96 evaluation, got {n}.")
    if len(set(img_arr.tolist())) != n:
        raise ValueError("Duplicate image keys detected.")
    if not np.array_equal(img_arr, np.asarray(gt_keys)):
        raise ValueError("Key mismatch between images and GT NPZ.")
    if not np.array_equal(img_arr, np.asarray(probe_keys)):
        raise ValueError("Key mismatch between images and Probe NPZ.")
    if np.asarray(gt_centers).shape != (n, 3):
        raise ValueError(f"Expected gt_centers shape ({n}, 3), got {np.asarray(gt_centers).shape}")
    if np.asarray(l31_k).shape != (n, n) or np.asarray(l31_attn).shape != (n, n):
        raise ValueError(f"Probe matrices must have shape ({n}, {n}).")
    return n


def _reconstruct_kfs_and_track_nonkfs(
    model: Any,
    imgs_gpu: torch.Tensor,
    kf_indices: List[int],
    nonkf_indices: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Reconstruct KFs with store_cache=True, then track each non-KF with use_cache=True."""
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
    t_kf0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
        res_kf = model(imgs_gpu[:, kf_indices], cam_only=False, store_cache=True)
    if use_cuda:
        torch.cuda.synchronize(device)
    kf_sec = time.perf_counter() - t_kf0

    kf_poses = res_kf["camera_poses"][0].float().cpu().numpy()
    kf_pts = res_kf["points"][0].float().cpu().numpy()
    kf_conf = torch.sigmoid(res_kf["conf"][0]).float().cpu().numpy()
    del res_kf

    pose_map: Dict[int, np.ndarray] = {orig: kf_poses[loc] for loc, orig in enumerate(kf_indices)}

    t_tr0 = time.perf_counter()
    for q_idx in nonkf_indices:
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
            res_q = model(imgs_gpu[:, [q_idx]], cam_only=True, use_cache=True)
        pose_map[q_idx] = res_q["camera_poses"][0, 0].float().cpu().numpy()
        del res_q
    if use_cuda:
        torch.cuda.synchronize(device)
    track_sec = time.perf_counter() - t_tr0

    # Release KV cache explicitly before next submap
    if hasattr(model, "cache"):
        model.cache = {}
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "kf_indices": kf_indices,
        "kf_poses": kf_poses,
        "kf_pts": kf_pts,
        "kf_conf": kf_conf,
        "all_poses_map": pose_map,
        "kf_sec": kf_sec,
        "track_sec": track_sec,
    }


def _estimate_bridge_sim3(
    pts_a: np.ndarray,
    conf_a: np.ndarray,
    idx_a: List[int],
    pts_b: np.ndarray,
    conf_b: np.ndarray,
    idx_b: List[int],
    bridge_ids: List[int],
    align_sim3_fn: Any,
    stride: int = 8,
    conf_percentile: float = 50.0,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Estimate 2-stage trimmed Umeyama Sim(3) mapping Submap B -> Submap A from shared bridge pointmaps."""
    pos_a = {orig: loc for loc, orig in enumerate(idx_a)}
    pos_b = {orig: loc for loc, orig in enumerate(idx_b)}
    src_list, dst_list = [], []
    for bid in bridge_ids:
        la, lb = pos_a[bid], pos_b[bid]
        pa = pts_a[la, ::stride, ::stride, :].reshape(-1, 3)
        pb = pts_b[lb, ::stride, ::stride, :].reshape(-1, 3)
        ca = conf_a[la, ::stride, ::stride, 0].reshape(-1)
        cb = conf_b[lb, ::stride, ::stride, 0].reshape(-1)
        cj = np.minimum(ca, cb)
        thr = float(np.percentile(cj, conf_percentile))
        m = np.isfinite(pa).all(axis=1) & np.isfinite(pb).all(axis=1) & (cj >= thr)
        src_list.append(pb[m])
        dst_list.append(pa[m])
    src = np.concatenate(src_list, axis=0)
    dst = np.concatenate(dst_list, axis=0)
    if src.shape[0] < 3:
        raise ValueError(f"Insufficient bridge correspondences: {src.shape[0]}")
    fit1 = align_sim3_fn(src, dst)
    thr_err = float(np.percentile(fit1.errors_m, 75.0))
    inl = fit1.errors_m <= max(thr_err, 1e-4)
    fit = align_sim3_fn(src[inl], dst[inl]) if int(inl.sum()) >= 10 else fit1
    return float(fit.scale), fit.rotation, fit.translation, float(fit.rmse_m)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1/combined/images")
    parser.add_argument("--weights-dir", default="/weights/kv_tracker/pi3")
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
    from src.kf_select.minimal_kf import (
        check_kf_set_connected,
        select_minimal_covis_keyframes,
        select_naive_max_sim_keyframes,
        select_uniform_keyframes,
    )
    from src.kf_select.run_kf_c4_gpu0 import validate_submap_kf_selection

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]

    with np.load(args.gt_npz, allow_pickle=True) as gt:
        gt_keys = gt["keys"].copy()
        gt_centers = gt["c2w_poses"][:, :3, 3].copy()
        gt_rooms = gt["owned_rooms"].tolist()

    with np.load(args.probe_npz, allow_pickle=True) as pr:
        pr_keys = pr["keys"].copy()
        l31_idx = int(np.where(pr["layer_indices"] == 31)[0][0])
        l31_k = pr["k_cosine_patch"][l31_idx].copy()
        l31_attn = pr["attn_mass_patch"][l31_idx].copy()

    n_frames = validate_full_sequence_inputs(keys, gt_keys, pr_keys, gt_centers, l31_k, l31_attn, expected_n_frames=96)

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()
    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    part = partition_from_similarity_matrix(l31_k, num_bridge=8, bridge_score_mat=l31_attn, bridge_topk=4)
    bridge = part["bridge"]
    sub_a = sorted(part["group_a_only"] + bridge)
    sub_b = sorted(part["group_b_only"] + bridge)
    tau_attn_conn = float(np.percentile(l31_attn[l31_attn > 0], 40.0))

    summary: Dict[str, Any] = {"scene": "Apart-1", "backbone": "Pi3", "n_frames": n_frames, "budgets": {}}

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
                {"selection_status": "unconstrained_baseline", "connectivity_satisfied": bool(check_kf_set_connected(uni_a, l31_attn, tau_attn_conn) and check_kf_set_connected(uni_b, l31_attn, tau_attn_conn))},
            ),
            "naive_max_sim_anti": (
                naive_a,
                naive_b,
                {"selection_status": "unconstrained_baseline", "connectivity_satisfied": bool(check_kf_set_connected(naive_a, l31_attn, tau_attn_conn) and check_kf_set_connected(naive_b, l31_attn, tau_attn_conn))},
            ),
            "ours_l31_minimal_kf": (sel_ours_a["selected_kfs"], sel_ours_b["selected_kfs"], ours_meta),
        }

        rows: Dict[str, Any] = {}
        for mname, (kfs_a, kfs_b, smeta) in cfg_map.items():
            nonkf_a = [i for i in part["group_a_only"] if i not in set(kfs_a)]
            nonkf_b = [i for i in part["group_b_only"] if i not in set(kfs_b)]

            torch.cuda.reset_peak_memory_stats(device)
            t_all0 = time.perf_counter()
            out_a = _reconstruct_kfs_and_track_nonkfs(model, imgs_gpu, kfs_a, nonkf_a, device)
            out_b = _reconstruct_kfs_and_track_nonkfs(model, imgs_gpu, kfs_b, nonkf_b, device)

            s, rot, trans, br_rmse = _estimate_bridge_sim3(
                out_a["kf_pts"], out_a["kf_conf"], kfs_a,
                out_b["kf_pts"], out_b["kf_conf"], kfs_b,
                bridge, align_sim3_umeyama,
            )

            # Transform ALL Submap B poses (both KFs and KV-tracked non-KFs) into Submap A frame
            b_keys = sorted(out_b["all_poses_map"].keys())
            b_arr = np.stack([out_b["all_poses_map"][i] for i in b_keys], axis=0)
            b_in_a_arr = apply_sim3_to_poses(b_arr, s, rot, trans)
            b_in_a_map = {orig: b_in_a_arr[loc] for loc, orig in enumerate(b_keys)}

            full_96_poses = assemble_full_sequence_poses(n_frames, out_a["all_poses_map"], b_in_a_map, bridge)
            torch.cuda.synchronize(device)
            total_pass2_and_track_sec = time.perf_counter() - t_all0
            peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

            ev = evaluate_reconstruction(full_96_poses[:, :3, 3], gt_centers, gt_rooms)
            union_kfs = sorted(set(kfs_a) | set(kfs_b))
            split_err = compute_kf_vs_nonkf_errors(full_96_poses[:, :3, 3], gt_centers, union_kfs, align_sim3_umeyama)

            rows[mname] = {
                "eval_scope": "full_sequence",
                "n_evaluated_frames": n_frames,
                "n_kf_unique": len(union_kfs),
                "n_nonkf_tracked": n_frames - len(union_kfs),
                "selection_meta": smeta,
                "kf_recon_sec": round(out_a["kf_sec"] + out_b["kf_sec"], 3),
                "nonkf_track_sec": round(out_a["track_sec"] + out_b["track_sec"], 3),
                "total_pass2_and_track_sec": round(total_pass2_and_track_sec, 3),
                "peak_vram_mib": round(peak_vram, 2),
                "bridge_inlier_rmse": round(br_rmse, 5),
                "full96_global_ate_cm": round(float(ev["global_sim3"]["rmse_m"]) * 100.0, 2),
                "full96_global_med_cm": round(float(ev["global_sim3"]["median_m"]) * 100.0, 2),
                "full96_shift_cm": round(float(ev["inter_room_relative_error"]["rel_centroid_shift_m"]) * 100.0, 2),
                "full96_rot_deg": round(float(ev["inter_room_relative_error"]["rel_rot_deg"]), 2),
                "kf_vs_nonkf": split_err,
                "eval": ev,
            }
            print(
                f"K={k_total:2d} | {mname:20s} | FULL96_ATE={rows[mname]['full96_global_ate_cm']:5.2f}cm "
                f"(KF={split_err['kf_under_global_rmse_cm']:4.2f}, nonKF={split_err['nonkf_tracked_under_global_rmse_cm']:4.2f}) "
                f"| shift={rows[mname]['full96_shift_cm']:5.2f}cm | rot={rows[mname]['full96_rot_deg']:4.2f}deg "
                f"| kf={rows[mname]['kf_recon_sec']:.2f}s + tr={rows[mname]['nonkf_track_sec']:.2f}s "
                f"| {peak_vram:.0f}MiB",
                flush=True,
            )
        summary["budgets"][str(k_total)] = rows

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "apart1_kf_kv_track_full96_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
