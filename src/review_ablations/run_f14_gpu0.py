"""GPU0 runner for F-14:
1. 2x2 Bridge Selection Ablation: (L31 K_cosine, L31 attn_patch) x (mean, top-4).
2. Same-Pipeline Signal Swap inside Auto C4:
   - temporal_half (naive sequential split)
   - uniform_interleaved (pure size-reduction control)
   - salad_dinov2 (external VPR, Apart-1)
   - covggt_pooled_hidden (Co-VGGT-style zero-shot pooled hidden token cosine at L31)
   - ours_l31_k_cosine (head-wise normalized L31 K_cosine + L31 attn_patch top-4 bridges)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image


def _probe_l31_with_pooled_hidden(
    model: Any,
    imgs_low_gpu: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Capture L31 K_cosine, L31 attn_patch, AND Co-VGGT-style pooled hidden token cosine in one low-res pass."""
    from src.pi3_probe.probe_core import Pi3ProbeCollector, attach_pi3_global_probes
    from src.review_ablations.signal_swap import compute_pooled_token_cosine

    _, n_frames, _, low_h, low_w = imgs_low_gpu.shape
    patch_size = int(getattr(model, "patch_size", 14))
    patch_start_idx = int(model.patch_start_idx)
    low_tpf = patch_start_idx + (low_h // patch_size) * (low_w // patch_size)

    collector = Pi3ProbeCollector(
        num_frames=n_frames,
        tokens_per_frame=low_tpf,
        patch_start_idx=patch_start_idx,
        q_chunk_size=128,
    )
    handles = attach_pi3_global_probes(model, collector, global_layer_indices=[31])
    captured_hidden: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _hidden_pre_hook(_module: Any, args: Tuple[Any, ...], _kwargs: Dict[str, Any]) -> None:
        x = args[0]
        if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == n_frames * low_tpf:
            x_f = x[0].float().reshape(n_frames, low_tpf, x.shape[-1])[:, patch_start_idx:, :]
            captured_hidden["pooled_cos"] = compute_pooled_token_cosine(x_f.cpu().numpy())

    h_hid = model.decoder[31].register_forward_pre_hook(_hidden_pre_hook, with_kwargs=True)
    out = None
    try:
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(imgs_low_gpu, cam_only=True)
    finally:
        for h in handles:
            h.remove()
        h_hid.remove()
        del out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if "pooled_cos" not in captured_hidden:
        raise RuntimeError("Failed to capture L31 hidden tokens for Co-VGGT pooled cosine.")
    return {
        "k_cos": collector.k_cosine_patch[31].copy(),
        "attn_patch": collector.attn_mass_patch[31].copy(),
        "pooled_hidden_cos": captured_hidden["pooled_cos"],
    }


def _load_salad_matrix(
    scene: str,
    salad_npz: str,
    keys: List[str],
    allow_omit_salad: bool = False,
) -> Tuple[np.ndarray | None, Dict[str, Any]]:
    """Validate and load SALAD similarity matrix before model loading."""
    if salad_npz:
        p = Path(salad_npz)
        if not p.is_file():
            raise FileNotFoundError(f"SALAD similarity file not found: {salad_npz}")
        with np.load(p, allow_pickle=True) as sal:
            if not np.array_equal(np.array(keys), sal["keys"]):
                raise ValueError("SALAD key mismatch.")
            mat = sal["salad_cosine"].copy()
        return mat, {"included": True, "path": str(p), "omission_reason": None}

    if scene == "apart1" and not allow_omit_salad:
        raise FileNotFoundError(
            "SALAD comparison is required for apart1 (--salad-npz). "
            "Pass --allow-omit-salad only for intentional omission."
        )
    reason = "omitted_by_flag" if allow_omit_salad else "not_provided_for_scene"
    return None, {"included": False, "path": None, "omission_reason": reason}


def _eval_partition_in_auto_c4(
    model: Any,
    imgs_high_gpu: torch.Tensor,
    part: Dict[str, List[int]],
    gt_centers: np.ndarray,
    gt_rooms: List[str],
    gt_is_bridge: np.ndarray,
    device: torch.device,
    align_sim3_fn: Any,
    align_bridge_fn: Any,
    evaluate_fn: Any,
) -> Dict[str, Any]:
    """Run identical Auto C4 2-submap reconstruction + bridge Sim(3) stitching for any given partition."""
    n_frames = int(imgs_high_gpu.shape[1])
    bridge = part["bridge"]
    idx_a = sorted(part["group_a_only"] + bridge)
    idx_b = sorted(part["group_b_only"] + bridge)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        res_a = model(imgs_high_gpu[:, idx_a], cam_only=False)
    poses_a = res_a["camera_poses"][0].float().cpu().numpy()
    pts_a = res_a["points"][0].float().cpu().numpy()
    conf_a = torch.sigmoid(res_a["conf"][0]).float().cpu().numpy()
    del res_a
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        res_b = model(imgs_high_gpu[:, idx_b], cam_only=False)
    poses_b = res_b["camera_poses"][0].float().cpu().numpy()
    pts_b = res_b["points"][0].float().cpu().numpy()
    conf_b = torch.sigmoid(res_b["conf"][0]).float().cpu().numpy()
    del res_b
    gc.collect()
    peak_vram_mib = 0.0
    if device.type == "cuda":
        peak_vram_mib = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        torch.cuda.empty_cache()

    stitched = align_bridge_fn(pts_a, conf_a, poses_a, idx_a, pts_b, conf_b, poses_b, idx_b, bridge, align_sim3_fn)
    poses_full = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for loc, orig in enumerate(idx_a):
        poses_full[orig] = poses_a[loc]
    br_set = set(bridge)
    for loc, orig in enumerate(idx_b):
        if orig not in br_set:
            poses_full[orig] = stitched["poses_b_in_a"][loc]
    elapsed = time.perf_counter() - t0

    ev = evaluate_fn(poses_full[:, :3, 3], gt_centers, gt_rooms)
    c0_set = set(part["cluster_0"])
    pred_bin = np.array([0 if i in c0_set else 1 for i in range(n_frames)])
    gt_bin = np.array([0 if r == gt_rooms[0] else 1 for r in gt_rooms])
    purity = float(max(np.mean(pred_bin == gt_bin), np.mean(pred_bin != gt_bin)))
    br_hits = int(sum(1 for i in bridge if gt_is_bridge[i]))
    inter = ev["inter_room_relative_error"]

    return {
        "global_ate_cm": round(float(ev["global_sim3"]["rmse_m"]) * 100.0, 2),
        "global_med_cm": round(float(ev["global_sim3"]["median_m"]) * 100.0, 2),
        "inter_room_shift_cm": round(float(inter["rel_centroid_shift_m"]) * 100.0, 2),
        "inter_room_rot_deg": round(float(inter["rel_rot_deg"]), 2),
        "rel_scale_ratio": round(float(inter["rel_scale_ratio"]), 5),
        "rel_log_scale_err": round(float(inter["rel_log_scale_err"]), 5),
        "per_room_under_global_sim3": ev["per_room_under_global_sim3"],
        "intra_room_independent_sim3": inter["intra_room_independent_sim3"],
        "bridge_inlier_rmse": round(float(stitched["fit_bridge_inlier_rmse"]), 5),
        "partition_purity_eval_only": round(purity, 4),
        "gt_bridge_hits_eval_only": br_hits,
        "n_bridge": len(bridge),
        "pass2_sec": round(elapsed, 3),
        "peak_vram_mib": peak_vram_mib,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=["apart1", "apart2"])
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--gt-npz", required=True)
    parser.add_argument("--salad-npz", default="")
    parser.add_argument("--allow-omit-salad", action="store_true")
    parser.add_argument("--weights-dir", default="/weights/kv_tracker/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.analysis.compare_baselines import compare_score_matrix_against_gt
    from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction
    from src.interventions.auto_partition import partition_from_similarity_matrix
    from src.interventions.run_c4_auto_stitch_gpu0 import _align_submap_b_to_a_via_bridges
    from src.review_ablations.signal_swap import (
        make_temporal_half_partition,
        make_uniform_interleaved_partition,
        select_bridges_with_aggregation,
    )

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    with np.load(args.gt_npz, allow_pickle=True) as gt:
        if not np.array_equal(np.array(keys), gt["keys"]):
            raise ValueError(f"Key mismatch for {args.scene}.")
        gt_centers = gt["c2w_poses"][:, :3, 3].copy()
        gt_rooms = gt["owned_rooms"].tolist()
        gt_is_bridge = gt["is_bridge"].astype(bool).copy()
        gt_sym = gt["sym_mean"].copy()

    salad_mat, salad_status = _load_salad_matrix(
        scene=args.scene,
        salad_npz=args.salad_npz,
        keys=keys,
        allow_omit_salad=args.allow_omit_salad,
    )

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()

    def _load(w: int, h: int) -> torch.Tensor:
        arr = np.stack(
            [np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
            axis=0,
        )
        return torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    imgs_low = _load(252, 140)
    imgs_high = _load(518, 294)

    probe = _probe_l31_with_pooled_hidden(model, imgs_low, device)
    k_cos = probe["k_cos"]
    attn = probe["attn_patch"]
    pooled_cos = probe["pooled_hidden_cos"]

    # Signal quality vs GT z-buffer covisibility
    signal_metrics = {
        "ours_l31_k_cosine": compare_score_matrix_against_gt(k_cos, gt_sym, np.array(gt_rooms), gt_is_bridge),
        "ours_l31_attn_patch": compare_score_matrix_against_gt(attn, gt_sym, np.array(gt_rooms), gt_is_bridge),
        "covggt_pooled_hidden": compare_score_matrix_against_gt(pooled_cos, gt_sym, np.array(gt_rooms), gt_is_bridge),
    }
    if salad_mat is not None:
        signal_metrics["salad_dinov2"] = compare_score_matrix_against_gt(salad_mat, gt_sym, np.array(gt_rooms), gt_is_bridge)

    # 1. 2x2 Bridge Selection Ablation (fixing spectral split from L31 K_cosine)
    base_split = partition_from_similarity_matrix(k_cos, num_bridge=0)
    c0, c1 = base_split["cluster_0"], base_split["cluster_1"]
    ablation_2x2: Dict[str, Any] = {}
    for sig_name, sig_mat in [("K_cosine", k_cos), ("attn_patch", attn)]:
        for agg in ["mean", "topk"]:
            br = select_bridges_with_aggregation(c0, c1, sig_mat, num_bridge=8, agg=agg, topk=4)
            br_set = set(br)
            part_2x2 = {
                "group_a_only": [i for i in c0 if i not in br_set],
                "group_b_only": [i for i in c1 if i not in br_set],
                "bridge": br,
                "cluster_0": c0,
                "cluster_1": c1,
            }
            tag = f"{sig_name}_{agg}"
            res = _eval_partition_in_auto_c4(
                model, imgs_high, part_2x2, gt_centers, gt_rooms, gt_is_bridge,
                device, align_sim3_umeyama, _align_submap_b_to_a_via_bridges, evaluate_reconstruction,
            )
            ablation_2x2[tag] = res
            print(
                f"[{args.scene}][2x2 {tag:16s}] ATE={res['global_ate_cm']:6.2f}cm "
                f"| shift={res['inter_room_shift_cm']:6.2f}cm | rot={res['inter_room_rot_deg']:5.2f}deg "
                f"| br_hits={res['gt_bridge_hits_eval_only']}/8",
                flush=True,
            )

    # 2. Same-Pipeline Signal Swap inside identical Auto C4
    swap_partitions: Dict[str, Dict[str, List[int]]] = {
        "temporal_half": make_temporal_half_partition(len(keys), num_bridge=8),
        "uniform_interleaved": make_uniform_interleaved_partition(len(keys), num_bridge=8),
        "covggt_pooled_hidden": partition_from_similarity_matrix(pooled_cos, num_bridge=8, bridge_score_mat=pooled_cos, bridge_topk=4),
        "ours_l31_k_plus_attn": partition_from_similarity_matrix(k_cos, num_bridge=8, bridge_score_mat=attn, bridge_topk=4),
    }
    if salad_mat is not None:
        swap_partitions["salad_dinov2"] = partition_from_similarity_matrix(
            salad_mat, num_bridge=8, bridge_score_mat=salad_mat, bridge_topk=4
        )

    signal_swap: Dict[str, Any] = {}
    for name, part_s in swap_partitions.items():
        res = _eval_partition_in_auto_c4(
            model, imgs_high, part_s, gt_centers, gt_rooms, gt_is_bridge,
            device, align_sim3_umeyama, _align_submap_b_to_a_via_bridges, evaluate_reconstruction,
        )
        signal_swap[name] = res
        print(
            f"[{args.scene}][SWAP {name:20s}] purity={res['partition_purity_eval_only']*100:5.1f}% "
            f"| br_hits={res['gt_bridge_hits_eval_only']}/8 | ATE={res['global_ate_cm']:6.2f}cm "
            f"| shift={res['inter_room_shift_cm']:6.2f}cm | rot={res['inter_room_rot_deg']:5.2f}deg",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "scene": args.scene,
        "salad_status": salad_status,
        "signal_metrics_vs_gt": signal_metrics,
        "ablation_2x2_bridge": ablation_2x2,
        "same_pipeline_signal_swap": signal_swap,
    }
    (out_dir / f"f14_{args.scene}_ablations.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
