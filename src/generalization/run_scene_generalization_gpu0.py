"""GPU0 end-to-end generalization runner for any 96-frame scene (Apart-2, Office-0, etc.).

Fixed hyperparameters from Apart-1 (ZERO per-scene tuning, ZERO GT used in pipeline):
1. Single fast pass: Pi3 96-frame joint baseline (E1) + L31-only probe (K_cosine & attn_patch).
2. Automatic Split-or-Keep Gate on L31 K_cosine (SplitGateConfig defaults).
3. Auto C4 (L31 K_cosine split + L31 attn_patch top-4 bridges + Bridge Sim(3) stitch)
   always evaluated alongside E1 so we verify both gate accuracy and reconstruction effect.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr


def compute_signal_metrics_for_scene(
    score_mat: np.ndarray,
    gt_sym: np.ndarray,
    rooms: np.ndarray,
    is_bridge: np.ndarray,
    has_two_rooms: bool,
    covis_thresh: float = 0.05,
) -> Dict[str, Any]:
    """Compute Spearman rho and covisibility ROC-AUC for both multi-room and single-room scenes."""
    from src.analysis.compare_baselines import _roc_auc_binary, compare_score_matrix_against_gt

    if has_two_rooms:
        return compare_score_matrix_against_gt(
            score_mat, gt_sym, rooms, is_bridge, covis_thresh=covis_thresh
        )
    n = gt_sym.shape[0]
    sym_s = 0.5 * (score_mat + score_mat.T)
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    s_vec = sym_s[triu]
    gt_vec = gt_sym[triu]
    rho = float(spearmanr(s_vec, gt_vec).statistic)
    if np.isnan(rho):
        rho = 0.0
    return {
        "spearman_gt": rho,
        "covis_gt005_auc": _roc_auc_binary(s_vec, gt_vec > covis_thresh),
        "same_room_all_auc": None,
        "same_room_non_bridge_auc": None,
    }


def resolve_gate_with_optional_c4(
    gate_res: Dict[str, Any],
    e1_eval: Dict[str, Any],
    run_c4_fn: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    """Run C4 stitch safely: if gate chose KEEP, a C4 ablation failure must NOT discard KEEP E1."""
    should_split = bool(gate_res["should_split"])
    try:
        c4_eval = run_c4_fn()
    except ValueError as exc:
        if should_split:
            raise
        c4_eval = {"status": "FAILED_ABLATION_UNDER_KEEP", "error": str(exc)}

    final_method = "Auto_C4" if should_split else "Keep_E1"
    final_ate = (
        c4_eval["global_sim3"]["rmse_m"] if should_split else e1_eval["global_sim3"]["rmse_m"]
    )
    return {
        "auto_c4_stitch": c4_eval,
        "gate_selected_method": final_method,
        "gate_selected_global_ate_m": final_ate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--gt-npz", required=True)
    parser.add_argument("--weights-dir", default="/weights/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--q-chunk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.analysis.compare_baselines import compare_score_matrix_against_gt
    from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction
    from src.generalization.split_gate import SplitGateConfig, evaluate_split_gate
    from src.interventions.auto_partition import partition_from_similarity_matrix
    from src.interventions.run_c4_auto_stitch_gpu0 import (
        _align_submap_b_to_a_via_bridges,
        _subsample_colored_pointcloud,
    )
    from src.pi3_probe.probe_core import Pi3ProbeCollector, attach_pi3_global_probes

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")

    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()
    patch_size = int(getattr(model, "patch_size", 14))
    tokens_per_frame = int(model.patch_start_idx) + (args.height // patch_size) * (args.width // patch_size)

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    n_frames = len(keys)

    gt = np.load(args.gt_npz, allow_pickle=True)
    if len(set(keys)) != n_frames or not np.array_equal(np.array(keys), gt["keys"]):
        raise ValueError(f"Key mismatch between images in {args.images_dir} and GT NPZ {args.gt_npz}.")

    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    gt_centers = gt["c2w_poses"][:, :3, 3]
    rooms = gt["owned_rooms"]
    is_bridge = gt["is_bridge"].astype(bool)
    gt_sym = gt["sym_mean"]
    has_two_rooms = len(set(rooms.tolist())) >= 2

    # 1. Baseline E1 + L31-only probe in ONE fast pass!
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_e1_0 = time.perf_counter()

    collector = Pi3ProbeCollector(
        num_frames=n_frames,
        tokens_per_frame=tokens_per_frame,
        patch_start_idx=int(model.patch_start_idx),
        q_chunk_size=args.q_chunk,
    )
    handles = attach_pi3_global_probes(model, collector, global_layer_indices=[31])
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res_e1 = model(imgs_gpu, cam_only=False)
    finally:
        for h in handles:
            h.remove()

    poses_e1 = res_e1["camera_poses"][0].float().cpu().numpy()
    pts_e1 = res_e1["points"][0].float().cpu().numpy()
    conf_e1 = torch.sigmoid(res_e1["conf"][0]).float().cpu().numpy()
    del res_e1
    torch.cuda.synchronize(device)
    e1_sec = time.perf_counter() - t_e1_0
    e1_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

    l31_k = collector.k_cosine_patch[31]
    l31_attn = collector.attn_mass_patch[31]

    # Evaluate L31 signal against GT covisibility (including ROC-AUC even for single-room scenes)
    l31_k_metrics = compute_signal_metrics_for_scene(l31_k, gt_sym, rooms, is_bridge, has_two_rooms)
    l31_attn_metrics = compute_signal_metrics_for_scene(l31_attn, gt_sym, rooms, is_bridge, has_two_rooms)

    if has_two_rooms:
        e1_eval: Dict[str, Any] = evaluate_reconstruction(poses_e1[:, :3, 3], gt_centers, rooms.tolist())
    else:
        fit_e1 = align_sim3_umeyama(poses_e1[:, :3, 3], gt_centers)
        e1_eval = {
            "global_sim3": {
                "n": n_frames,
                "rmse_m": fit_e1.rmse_m,
                "median_m": fit_e1.median_m,
                "max_m": fit_e1.max_m,
                "scale": fit_e1.scale,
            }
        }

    e1_eval["elapsed_sec"] = round(e1_sec, 3)
    e1_eval["peak_vram_mib"] = round(e1_vram, 2)

    # 2. Automatic Split-or-Keep Gate (ZERO GT)
    t_part0 = time.perf_counter()
    gate_res = evaluate_split_gate(l31_k, SplitGateConfig())
    auto_part = partition_from_similarity_matrix(
        l31_k, num_bridge=8, bridge_score_mat=l31_attn, bridge_topk=4
    )
    part_sec = time.perf_counter() - t_part0

    purity = None
    if has_two_rooms:
        r_list = rooms.tolist()
        c0_r = [r_list[i] for i in auto_part["cluster_0"]]
        c1_r = [r_list[i] for i in auto_part["cluster_1"]]
        purity = round(
            max(
                (c0_r.count("living") + c1_r.count("dining")) / n_frames,
                (c0_r.count("dining") + c1_r.count("living")) / n_frames,
            ),
            4,
        )

    # 3. Auto C4 reconstruction (safe under KEEP so ablation failure never discards KEEP E1)
    c4_artifacts: Dict[str, Any] = {}

    def _run_c4_and_capture() -> Dict[str, Any]:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t_c4_0 = time.perf_counter()

        idx_a = sorted(auto_part["group_a_only"] + auto_part["bridge"])
        idx_b = sorted(auto_part["group_b_only"] + auto_part["bridge"])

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
            auto_part["bridge"], align_sim3_umeyama,
        )

        poses_c4 = np.zeros((n_frames, 4, 4), dtype=np.float32)
        pts_c4 = np.zeros((n_frames, args.height, args.width, 3), dtype=np.float32)
        conf_c4 = np.zeros((n_frames, args.height, args.width, 1), dtype=np.float32)
        for loc, orig in enumerate(idx_a):
            poses_c4[orig] = poses_a[loc]
            pts_c4[orig] = pts_a[loc]
            conf_c4[orig] = conf_a[loc]
        br_set = set(auto_part["bridge"])
        for loc, orig in enumerate(idx_b):
            if orig not in br_set:
                poses_c4[orig] = stitched["poses_b_in_a"][loc]
                pts_c4[orig] = stitched["pts_b_in_a"][loc]
                conf_c4[orig] = conf_b[loc]

        c4_sec = time.perf_counter() - t_c4_0
        c4_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

        if has_two_rooms:
            c4_eval_inner: Dict[str, Any] = evaluate_reconstruction(poses_c4[:, :3, 3], gt_centers, rooms.tolist())
        else:
            fit_c4 = align_sim3_umeyama(poses_c4[:, :3, 3], gt_centers)
            c4_eval_inner = {
                "global_sim3": {
                    "n": n_frames,
                    "rmse_m": fit_c4.rmse_m,
                    "median_m": fit_c4.median_m,
                    "max_m": fit_c4.max_m,
                    "scale": fit_c4.scale,
                }
            }
        c4_eval_inner["intervention_elapsed_sec"] = round(c4_sec, 3)
        c4_eval_inner["intervention_peak_vram_mib"] = round(c4_vram, 2)
        c4_eval_inner["end_to_end_elapsed_sec"] = round(e1_sec + part_sec + c4_sec, 3)
        c4_eval_inner["end_to_end_peak_vram_mib"] = round(max(e1_vram, c4_vram), 2)
        c4_xyz, c4_rgb = _subsample_colored_pointcloud(pts_c4, conf_c4, imgs_np, stride=4, conf_percentile=40.0)
        c4_artifacts["c4_poses"] = poses_c4
        c4_artifacts["c4_xyz"] = c4_xyz
        c4_artifacts["c4_rgb"] = c4_rgb
        return c4_eval_inner

    resolved = resolve_gate_with_optional_c4(gate_res, e1_eval, _run_c4_and_capture)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "scene": args.scene,
        "n_frames": n_frames,
        "has_two_rooms": has_two_rooms,
        "l31_k_cosine_vs_gt": l31_k_metrics,
        "l31_attn_patch_vs_gt": l31_attn_metrics,
        "split_gate": gate_res,
        "auto_partition_purity_vs_gt": purity,
        "e1_joint_baseline": e1_eval,
        **resolved,
    }
    (out_dir / f"{args.scene}_generalization_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    e1_xyz, e1_rgb = _subsample_colored_pointcloud(pts_e1, conf_e1, imgs_np, stride=4, conf_percentile=40.0)
    map_payload: Dict[str, Any] = {
        "keys": np.array(keys),
        "l31_k_cosine": l31_k,
        "l31_attn_patch": l31_attn,
        "e1_poses": poses_e1,
        "e1_xyz": e1_xyz,
        "e1_rgb": e1_rgb,
        **c4_artifacts,
    }
    np.savez_compressed(out_dir / f"{args.scene}_generalization_maps.npz", **map_payload)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
