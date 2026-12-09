"""GPU0 benchmark for fast low-resolution 1st-pass Pi3 L31 probing + full-res Auto C4 reconstruction.

Tests whether running the 1st-pass L31 probe at 252x140 (4x fewer tokens than 518x294)
preserves 99-100% room purity and ~3-4 cm Auto C4 ATE while slashing 1st-pass latency from ~12s to ~2s.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch
from PIL import Image


def execute_gated_pass2(
    model: Any,
    imgs_high_gpu: torch.Tensor,
    gate_res: Dict[str, Any],
    auto_part: Dict[str, Any] | None,
    align_sim3_fn: Callable[..., Any],
    stitch_fn: Callable[..., Dict[str, Any]],
) -> Tuple[str, np.ndarray]:
    """Execute full-res Pass 2 according to the wide-margin gate decision (KEEP -> joint, SPLIT -> Auto C4)."""
    n_frames = int(imgs_high_gpu.shape[1])
    device = imgs_high_gpu.device
    use_cuda = device.type == "cuda"

    if not gate_res["should_split"]:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            res = model(imgs_high_gpu, cam_only=False)
        poses_96 = res["camera_poses"][0].float().cpu().numpy()
        del res
        if use_cuda:
            torch.cuda.synchronize(device)
        return "Keep_E1", poses_96

    if auto_part is None:
        raise ValueError("auto_part is required when gate_res['should_split'] is True.")
    idx_a = sorted(auto_part["group_a_only"] + auto_part["bridge"])
    idx_b = sorted(auto_part["group_b_only"] + auto_part["bridge"])

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        res_a = model(imgs_high_gpu[:, idx_a], cam_only=False)
    poses_a = res_a["camera_poses"][0].float().cpu().numpy()
    pts_a = res_a["points"][0].float().cpu().numpy()
    conf_a = torch.sigmoid(res_a["conf"][0]).float().cpu().numpy()
    del res_a
    if use_cuda:
        torch.cuda.synchronize(device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        res_b = model(imgs_high_gpu[:, idx_b], cam_only=False)
    poses_b = res_b["camera_poses"][0].float().cpu().numpy()
    pts_b = res_b["points"][0].float().cpu().numpy()
    conf_b = torch.sigmoid(res_b["conf"][0]).float().cpu().numpy()
    del res_b
    if use_cuda:
        torch.cuda.synchronize(device)

    stitched = stitch_fn(
        pts_a, conf_a, poses_a, idx_a,
        pts_b, conf_b, poses_b, idx_b,
        auto_part["bridge"], align_sim3_fn,
    )
    poses_96 = np.zeros((n_frames, 4, 4), dtype=np.float32)
    for loc, orig in enumerate(idx_a):
        poses_96[orig] = poses_a[loc]
    br_set = set(auto_part["bridge"])
    for loc, orig in enumerate(idx_b):
        if orig not in br_set:
            poses_96[orig] = stitched["poses_b_in_a"][loc]
    return "Auto_C4", poses_96


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--gt-npz", required=True)
    parser.add_argument("--weights-dir", default="/weights/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--low-width", type=int, default=252)
    parser.add_argument("--low-height", type=int, default=140)
    parser.add_argument("--high-width", type=int, default=518)
    parser.add_argument("--high-height", type=int, default=294)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.analysis.compare_baselines import compare_score_matrix_against_gt
    from src.backbone_vggt.wide_margin_gate import evaluate_wide_margin_gate
    from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction
    from src.interventions.auto_partition import partition_from_similarity_matrix
    from src.interventions.run_c4_auto_stitch_gpu0 import _align_submap_b_to_a_via_bridges
    from src.pi3_probe.probe_core import Pi3ProbeCollector, attach_pi3_global_probes

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")

    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()
    patch_size = int(getattr(model, "patch_size", 14))
    low_tpf = int(model.patch_start_idx) + (args.low_height // patch_size) * (args.low_width // patch_size)

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    n_frames = len(keys)
    gt = np.load(args.gt_npz, allow_pickle=True)
    if len(set(keys)) != n_frames or not np.array_equal(np.array(keys), gt["keys"]):
        raise ValueError("Key mismatch between images and GT NPZ.")

    imgs_low_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.low_width, args.low_height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_high_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.high_width, args.high_height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_low_gpu = torch.from_numpy(imgs_low_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)
    imgs_high_gpu = torch.from_numpy(imgs_high_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    # 1. Fast low-res 1st pass (cam_only=True + L31-only probe)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_p1_0 = time.perf_counter()

    collector = Pi3ProbeCollector(
        num_frames=n_frames,
        tokens_per_frame=low_tpf,
        patch_start_idx=int(model.patch_start_idx),
        q_chunk_size=128,
    )
    handles = attach_pi3_global_probes(model, collector, global_layer_indices=[31])
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(imgs_low_gpu, cam_only=True)
    finally:
        for h in handles:
            h.remove()
    torch.cuda.synchronize(device)
    p1_sec = time.perf_counter() - t_p1_0
    p1_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    del imgs_low_gpu

    l31_k = collector.k_cosine_patch[31]
    l31_attn = collector.attn_mass_patch[31]

    gt_centers = gt["c2w_poses"][:, :3, 3]
    rooms = gt["owned_rooms"]
    is_bridge = gt["is_bridge"].astype(bool)
    gt_sym = gt["sym_mean"]
    has_two_rooms = len(set(rooms.tolist())) >= 2

    t_gate0 = time.perf_counter()
    gate = evaluate_wide_margin_gate(l31_k, l31_attn)
    auto_part = (
        partition_from_similarity_matrix(l31_k, num_bridge=8, bridge_score_mat=l31_attn, bridge_topk=4)
        if gate["should_split"]
        else None
    )
    gate_and_part_sec = time.perf_counter() - t_gate0

    purity = None
    k_metrics: Dict[str, Any] = {}
    if has_two_rooms:
        k_metrics = compare_score_matrix_against_gt(l31_k, gt_sym, rooms, is_bridge)
        if auto_part is not None:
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

    # 2. Full-res Pass 2 selected by wide-margin gate (KEEP -> joint E1, SPLIT -> Auto C4)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_p2_0 = time.perf_counter()

    selected_method, poses_96 = execute_gated_pass2(
        model,
        imgs_high_gpu,
        gate,
        auto_part,
        align_sim3_umeyama,
        _align_submap_b_to_a_via_bridges,
    )

    p2_sec = time.perf_counter() - t_p2_0
    p2_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

    ev = evaluate_reconstruction(poses_96[:, :3, 3], gt_centers, rooms.tolist()) if has_two_rooms else {
        "global_sim3": {"rmse_m": align_sim3_umeyama(poses_96[:, :3, 3], gt_centers).rmse_m}
    }
    summary = {
        "scene": args.scene,
        "low_res": [args.low_width, args.low_height],
        "high_res": [args.high_width, args.high_height],
        "pass1_lowres_probe_sec": round(p1_sec, 3),
        "pass1_lowres_vram_mib": round(p1_vram, 2),
        "gate_and_partition_sec": round(gate_and_part_sec, 4),
        "pass2_fullres_sec": round(p2_sec, 3),
        "pass2_fullres_vram_mib": round(p2_vram, 2),
        "end_to_end_fast_sec": round(p1_sec + gate_and_part_sec + p2_sec, 3),
        "end_to_end_timing_scope": "pass1_lowres_probe + gate_and_partition + pass2_fullres (excludes GT eval)",
        "end_to_end_peak_vram_mib": round(max(p1_vram, p2_vram), 2),
        "gate_selected_method": selected_method,
        "lowres_l31_k_metrics": k_metrics,
        "lowres_partition_purity": purity,
        "wide_margin_gate": gate,
        "selected_eval": ev,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"fast_pass_{args.scene}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
