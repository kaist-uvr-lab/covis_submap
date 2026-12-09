"""GPU0 runner for Candidate 4: Auto L31 K_cosine weak-bridge split + independent Pi3 + Bridge Sim(3) stitch.

ZERO GT used for partitioning, bridge selection, or stitching.
Also exports full 3D colored point clouds (cam_only=False) for Baseline E1 vs Auto C4 visualization.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image


def _subsample_colored_pointcloud(
    points: np.ndarray,
    conf: np.ndarray,
    imgs_rgb: np.ndarray,
    stride: int = 4,
    conf_percentile: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray]:
    pts_s = points[:, ::stride, ::stride, :].reshape(-1, 3)
    conf_s = conf[:, ::stride, ::stride, 0].reshape(-1)
    rgb_s = (imgs_rgb[:, ::stride, ::stride, :] * 255.0).clip(0, 255).astype(np.uint8).reshape(-1, 3)
    thresh = float(np.percentile(conf_s, conf_percentile))
    mask = np.isfinite(pts_s).all(axis=1) & (conf_s >= thresh)
    return pts_s[mask].astype(np.float32), rgb_s[mask]


def _align_submap_b_to_a_via_bridges(
    pts_a: np.ndarray,
    conf_a: np.ndarray,
    poses_a: np.ndarray,
    idx_a: List[int],
    pts_b: np.ndarray,
    conf_b: np.ndarray,
    poses_b: np.ndarray,
    idx_b: List[int],
    bridge_orig_ids: List[int],
    align_sim3_fn: Any,
    stride: int = 8,
    conf_percentile: float = 50.0,
) -> Dict[str, Any]:
    """Estimate Sim(3) mapping submap B -> submap A using shared bridge frames' dense 3D points
    (pixel-to-pixel correspondences on the same bridge RGB frames, zero external matcher, zero GT).
    """
    pos_a = {orig: loc for loc, orig in enumerate(idx_a)}
    pos_b = {orig: loc for loc, orig in enumerate(idx_b)}

    src_pts_list = []
    dst_pts_list = []
    for bid in bridge_orig_ids:
        la = pos_a[bid]
        lb = pos_b[bid]
        pa = pts_a[la, ::stride, ::stride, :].reshape(-1, 3)
        pb = pts_b[lb, ::stride, ::stride, :].reshape(-1, 3)
        ca = conf_a[la, ::stride, ::stride, 0].reshape(-1)
        cb = conf_b[lb, ::stride, ::stride, 0].reshape(-1)
        c_joint = np.minimum(ca, cb)
        thr = float(np.percentile(c_joint, conf_percentile))
        m = np.isfinite(pa).all(axis=1) & np.isfinite(pb).all(axis=1) & (c_joint >= thr)
        src_pts_list.append(pb[m])
        dst_pts_list.append(pa[m])

    src_pts = np.concatenate(src_pts_list, axis=0) if src_pts_list else np.zeros((0, 3), dtype=np.float64)
    dst_pts = np.concatenate(dst_pts_list, axis=0) if dst_pts_list else np.zeros((0, 3), dtype=np.float64)
    if src_pts.shape[0] < 3 or dst_pts.shape[0] < 3:
        raise ValueError(f"Insufficient valid bridge 3D correspondences for Sim(3): {src_pts.shape[0]}")

    # 2-stage robust Umeyama Sim(3) via src.eval.sim3_eval.align_sim3_umeyama -> Sim3Alignment
    # (returns Sim3Alignment with .scale, .rotation, .translation, .errors_m, .rmse_m)
    fit1 = align_sim3_fn(src_pts, dst_pts)
    inlier_thr = float(np.percentile(fit1.errors_m, 75.0))
    inliers = fit1.errors_m <= max(inlier_thr, 1e-4)
    fit = align_sim3_fn(src_pts[inliers], dst_pts[inliers]) if int(inliers.sum()) >= 10 else fit1

    # Transform submap B poses & points into submap A frame
    s, r, t = fit.scale, fit.rotation, fit.translation
    poses_b_in_a = poses_b.copy()
    for k in range(poses_b.shape[0]):
        poses_b_in_a[k, :3, :3] = r @ poses_b[k, :3, :3]
        poses_b_in_a[k, :3, 3] = s * (r @ poses_b[k, :3, 3]) + t

    pts_b_in_a = s * np.einsum("ij,nhwj->nhwi", r, pts_b) + t[None, None, None, :]
    return {
        "fit_scale": float(s),
        "fit_bridge_inlier_rmse": float(fit.rmse_m),
        "n_bridge_corresp": int(src_pts.shape[0]),
        "poses_b_in_a": poses_b_in_a,
        "pts_b_in_a": pts_b_in_a.astype(np.float32),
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
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)
    from pi3.models.pi3 import Pi3  # type: ignore
    from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction
    from src.interventions.auto_partition import partition_from_similarity_matrix

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")

    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()
    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)
    n_frames = len(keys)

    gt = np.load(args.gt_npz, allow_pickle=True)
    pr = np.load(args.probe_npz, allow_pickle=True)
    img_arr = np.array(keys)
    if len(set(keys)) != len(keys) or not np.array_equal(img_arr, gt["keys"]) or not np.array_equal(img_arr, pr["keys"]):
        raise ValueError("Image, GT NPZ, and Probe NPZ keys must be unique and identically ordered.")
    gt_centers = gt["c2w_poses"][:, :3, 3]
    rooms = gt["owned_rooms"].tolist()
    is_bridge = gt["is_bridge"].astype(bool)

    t_part0 = time.perf_counter()
    l31_idx = int(np.where(pr["layer_indices"] == 31)[0][0])
    auto_part = partition_from_similarity_matrix(
        pr["k_cosine_patch"][l31_idx],
        num_bridge=8,
        bridge_score_mat=pr["attn_mass_patch"][l31_idx],
        bridge_topk=4,
    )
    partition_elapsed_sec = round(time.perf_counter() - t_part0, 4)

    probe_meta_path = Path(args.probe_npz).with_name("pi3_apart1_96_e1_meta.json")
    probe_meta = json.loads(probe_meta_path.read_text(encoding="utf-8")) if probe_meta_path.exists() else {}
    probe_sec = float(probe_meta.get("inference_with_probe_sec", 0.0))
    probe_vram = float(probe_meta.get("peak_vram_mib", 0.0))

    oracle_br = [i for i in range(n_frames) if is_bridge[i]]
    oracle_a = [i for i in range(n_frames) if rooms[i] == "living" and not is_bridge[i]]
    oracle_b = [i for i in range(n_frames) if rooms[i] == "dining" and not is_bridge[i]]

    out_summary: Dict[str, Any] = {}
    exports: Dict[str, Any] = {"keys": np.array(keys)}

    for tag, (ga, gb, br) in [
        ("C4_oracle_split_bridge_stitch", (oracle_a, oracle_b, oracle_br)),
        ("C4_auto_L31_split_bridge_stitch", (auto_part["group_a_only"], auto_part["group_b_only"], auto_part["bridge"])),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        idx_a = sorted(ga + br)
        idx_b = sorted(gb + br)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res_a = model(imgs_gpu[:, idx_a], cam_only=False)
        poses_a = res_a["camera_poses"][0].float().cpu().numpy()
        pts_a = res_a["points"][0].float().cpu().numpy()
        conf_a = torch.sigmoid(res_a["conf"][0]).float().cpu().numpy()
        del res_a
        torch.cuda.synchronize(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res_b = model(imgs_gpu[:, idx_b], cam_only=False)
        poses_b = res_b["camera_poses"][0].float().cpu().numpy()
        pts_b = res_b["points"][0].float().cpu().numpy()
        conf_b = torch.sigmoid(res_b["conf"][0]).float().cpu().numpy()
        del res_b
        torch.cuda.synchronize(device)

        stitched = _align_submap_b_to_a_via_bridges(
            pts_a, conf_a, poses_a, idx_a,
            pts_b, conf_b, poses_b, idx_b,
            br, align_sim3_umeyama,
        )

        # Assemble 96 frames: bridge frames belong to both idx_a and idx_b and are written once from idx_a.
        poses_96 = np.zeros((n_frames, 4, 4), dtype=np.float32)
        pts_96 = np.zeros((n_frames, args.height, args.width, 3), dtype=np.float32)
        conf_96 = np.zeros((n_frames, args.height, args.width, 1), dtype=np.float32)

        for loc, orig in enumerate(idx_a):
            poses_96[orig] = poses_a[loc]
            pts_96[orig] = pts_a[loc]
            conf_96[orig] = conf_a[loc]
        br_set = set(br)
        for loc, orig in enumerate(idx_b):
            if orig not in br_set:
                poses_96[orig] = stitched["poses_b_in_a"][loc]
                pts_96[orig] = stitched["pts_b_in_a"][loc]
                conf_96[orig] = conf_b[loc]

        dt = time.perf_counter() - t0
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        ev = evaluate_reconstruction(poses_96[:, :3, 3], gt_centers, rooms)
        ev["intervention_elapsed_sec"] = round(dt, 3)
        ev["intervention_peak_vram_mib"] = round(peak_vram_mib, 2)
        if "auto_L31" in tag and probe_meta:
            ev["probe_elapsed_sec"] = round(probe_sec, 3)
            ev["partition_elapsed_sec"] = partition_elapsed_sec
            ev["end_to_end_elapsed_sec"] = round(probe_sec + partition_elapsed_sec + dt, 3)
            ev["end_to_end_peak_vram_mib"] = round(max(probe_vram, peak_vram_mib), 2)
        ev["bridge_stitch_scale"] = stitched["fit_scale"]
        ev["bridge_inlier_rmse"] = stitched["fit_bridge_inlier_rmse"]
        ev["n_bridge_frames"] = len(br)
        ev["submap_a_frames"] = len(idx_a)
        ev["submap_b_frames"] = len(idx_b)
        out_summary[tag] = ev

        pc_xyz, pc_rgb = _subsample_colored_pointcloud(pts_96, conf_96, imgs_np, stride=4, conf_percentile=40.0)
        exports[f"{tag}_poses"] = poses_96
        exports[f"{tag}_xyz"] = pc_xyz
        exports[f"{tag}_rgb"] = pc_rgb

        print(
            f"{tag:34s} | global={ev['global_sim3']['rmse_m']*100:6.2f}cm "
            f"| living={ev['inter_room_relative_error']['intra_room_independent_sim3']['living']['rmse_m']*100:5.2f}cm "
            f"| dining={ev['inter_room_relative_error']['intra_room_independent_sim3']['dining']['rmse_m']*100:5.2f}cm "
            f"| shift={ev['inter_room_relative_error']['rel_centroid_shift_m']*100:6.2f}cm "
            f"| rot={ev['inter_room_relative_error']['rel_rot_deg']:5.2f}deg | {dt:.1f}s",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "f04_c4_stitch_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "f04_c4_3d_maps.npz", **exports)


if __name__ == "__main__":
    main()
