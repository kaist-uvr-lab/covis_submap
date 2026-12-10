"""GPU0 runner for F-10A: 3-Seed Stability & Bridge Budget M in {2, 4, 8, 12} Sensitivity on Apart-1 & Apart-2."""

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


def _run_pi3_lowres_l31_probe(
    model: Any,
    imgs_low_gpu: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Run low-res (252x140) Pi3 cam_only=True forward with read-only L31 K_cosine + attn_patch hook."""
    from src.pi3_probe.probe_core import Pi3ProbeCollector, attach_pi3_global_probes

    _, n_frames, _, low_h, low_w = imgs_low_gpu.shape
    patch_size = int(getattr(model, "patch_size", 14))
    low_tpf = int(model.patch_start_idx) + (low_h // patch_size) * (low_w // patch_size)

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    collector = Pi3ProbeCollector(
        num_frames=n_frames,
        tokens_per_frame=low_tpf,
        patch_start_idx=int(model.patch_start_idx),
        q_chunk_size=128,
    )
    handles = attach_pi3_global_probes(model, collector, global_layer_indices=[31])
    out_probe = None
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_probe = model(imgs_low_gpu, cam_only=True)
    finally:
        for h in handles:
            h.remove()
        del out_probe
    torch.cuda.synchronize(device)
    elapsed_sec = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "k_cos": collector.k_cosine_patch[31].copy(),
        "attn_patch": collector.attn_mass_patch[31].copy(),
        "elapsed_sec": elapsed_sec,
        "peak_vram_mib": peak_vram,
    }


def format_rigor_run_record(
    ev: Dict[str, Any],
    seed: int,
    num_bridge: int,
    bridge_inlier_rmse: float,
    total_sec: float,
    peak_vram_mib: float,
) -> Dict[str, Any]:
    """Extract global Sim(3) ATE, inter-room (shift, rotation, scale), and per-room (global & independent) ATE."""
    inter = ev["inter_room_relative_error"]
    per_room_global = {
        r: round(float(m["rmse_m"]) * 100.0, 3)
        for r, m in ev.get("per_room_under_global_sim3", {}).items()
    }
    per_room_indep = {
        r: round(float(m["rmse_m"]) * 100.0, 3)
        for r, m in inter.get("intra_room_independent_sim3", {}).items()
    }
    return {
        "seed": int(seed),
        "num_bridge": int(num_bridge),
        "global_ate_cm": round(float(ev["global_sim3"]["rmse_m"]) * 100.0, 3),
        "global_med_cm": round(float(ev["global_sim3"]["median_m"]) * 100.0, 3),
        "inter_room_shift_cm": round(float(inter["rel_centroid_shift_m"]) * 100.0, 3),
        "inter_room_rot_deg": round(float(inter["rel_rot_deg"]), 3),
        "inter_room_scale_ratio": round(float(inter["rel_scale_ratio"]), 5),
        "inter_room_log_scale_err": round(float(inter["rel_log_scale_err"]), 5),
        "per_room_global_ate_cm": per_room_global,
        "per_room_independent_ate_cm": per_room_indep,
        "bridge_inlier_rmse": round(float(bridge_inlier_rmse), 5),
        "total_sec": round(float(total_sec), 3),
        "peak_vram_mib": round(float(peak_vram_mib), 2),
    }


def aggregate_rigor_seed_summary(seed_runs: List[Dict[str, Any]], summarize_fn: Any) -> Dict[str, Any]:
    """Aggregate multi-seed scalar metrics including inter-room shift/rot/scale and per-room ATEs."""
    rooms_global = sorted(seed_runs[0].get("per_room_global_ate_cm", {}).keys()) if seed_runs else []
    rooms_indep = sorted(seed_runs[0].get("per_room_independent_ate_cm", {}).keys()) if seed_runs else []
    return {
        "global_ate_cm": summarize_fn([r["global_ate_cm"] for r in seed_runs]),
        "inter_room_shift_cm": summarize_fn([r["inter_room_shift_cm"] for r in seed_runs]),
        "inter_room_rot_deg": summarize_fn([r["inter_room_rot_deg"] for r in seed_runs]),
        "inter_room_scale_ratio": summarize_fn([r["inter_room_scale_ratio"] for r in seed_runs]),
        "inter_room_log_scale_err": summarize_fn([r["inter_room_log_scale_err"] for r in seed_runs]),
        "per_room_global_ate_cm": {
            rm: summarize_fn([r["per_room_global_ate_cm"][rm] for r in seed_runs]) for rm in rooms_global
        },
        "per_room_independent_ate_cm": {
            rm: summarize_fn([r["per_room_independent_ate_cm"][rm] for r in seed_runs]) for rm in rooms_indep
        },
        "total_sec": summarize_fn([r["total_sec"] for r in seed_runs]),
    }


def _run_auto_c4_once(
    model: Any,
    imgs_low_gpu: torch.Tensor,
    imgs_high_gpu: torch.Tensor,
    gt_centers: np.ndarray,
    gt_rooms: List[str],
    num_bridge: int,
    seed: int,
    device: torch.device,
    partition_fn: Any,
    align_sim3_fn: Any,
    align_bridge_fn: Any,
    evaluate_fn: Any,
    precomputed_probe: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run Auto C4 (Fast Low-Res 1st pass + High-Res independent submaps + Bridge Sim(3)) once."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_frames = imgs_high_gpu.shape[1]

    if precomputed_probe is None:
        probe = _run_pi3_lowres_l31_probe(model, imgs_low_gpu, device)
    else:
        probe = precomputed_probe

    t_p2 = time.perf_counter()
    part = partition_fn(
        probe["k_cos"],
        num_bridge=num_bridge,
        bridge_score_mat=probe["attn_patch"],
        bridge_topk=4,
    )
    bridge = part["bridge"]
    idx_a = sorted(part["group_a_only"] + bridge)
    idx_b = sorted(part["group_b_only"] + bridge)

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_a = model(imgs_high_gpu[:, idx_a], cam_only=False)
    poses_a = res_a["camera_poses"][0].float().cpu().numpy()
    pts_a = res_a["points"][0].float().cpu().numpy()
    conf_a = torch.sigmoid(res_a["conf"][0]).float().cpu().numpy()
    del res_a
    gc.collect()
    torch.cuda.empty_cache()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_b = model(imgs_high_gpu[:, idx_b], cam_only=False)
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

    poses_full = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for loc, orig in enumerate(idx_a):
        poses_full[orig] = poses_a[loc]
    br_set = set(bridge)
    for loc, orig in enumerate(idx_b):
        if orig not in br_set:
            poses_full[orig] = stitched["poses_b_in_a"][loc]

    torch.cuda.synchronize(device)
    pass2_sec = time.perf_counter() - t_p2
    pass2_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    total_sec = float(probe["elapsed_sec"]) + pass2_sec
    peak_vram = max(float(probe["peak_vram_mib"]), pass2_vram)

    ev = evaluate_fn(poses_full[:, :3, 3], gt_centers, gt_rooms)
    rec = format_rigor_run_record(
        ev=ev,
        seed=seed,
        num_bridge=num_bridge,
        bridge_inlier_rmse=stitched["fit_bridge_inlier_rmse"],
        total_sec=total_sec,
        peak_vram_mib=peak_vram,
    )
    rec["probe"] = probe
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=["apart1", "apart2"])
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--gt-npz", required=True)
    parser.add_argument("--weights-dir", default="/weights/kv_tracker/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.benchmark_rigor.surface_metrics import summarize_seed_runs
    from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction
    from src.interventions.auto_partition import partition_from_similarity_matrix
    from src.interventions.run_c4_auto_stitch_gpu0 import _align_submap_b_to_a_via_bridges

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    with np.load(args.gt_npz, allow_pickle=True) as gt:
        if not np.array_equal(np.array(keys), gt["keys"]):
            raise ValueError(f"Key mismatch for {args.scene}.")
        gt_centers = gt["c2w_poses"][:, :3, 3].copy()
        gt_rooms = gt["owned_rooms"].tolist()

    def _load_res(w: int, h: int) -> torch.Tensor:
        arr = np.stack(
            [np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
            axis=0,
        )
        return torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    imgs_low = _load_res(252, 140)
    imgs_high = _load_res(518, 294)

    # 1. 3-Seed Stability (M=8 fixed)
    seed_runs: List[Dict[str, Any]] = []
    cached_probe = None
    for sd in [33, 42, 77]:
        r = _run_auto_c4_once(
            model, imgs_low, imgs_high, gt_centers, gt_rooms,
            num_bridge=8, seed=sd, device=device,
            partition_fn=partition_from_similarity_matrix,
            align_sim3_fn=align_sim3_umeyama,
            align_bridge_fn=_align_submap_b_to_a_via_bridges,
            evaluate_fn=evaluate_reconstruction,
        )
        if cached_probe is None:
            cached_probe = r["probe"]
        r_clean = {k: v for k, v in r.items() if k != "probe"}
        seed_runs.append(r_clean)
        print(
            f"[{args.scene}] seed={sd} M=8 | ATE={r_clean['global_ate_cm']:.2f}cm "
            f"| shift={r_clean['inter_room_shift_cm']:.2f}cm | rot={r_clean['inter_room_rot_deg']:.2f}deg "
            f"| {r_clean['total_sec']:.2f}s",
            flush=True,
        )

    # 2. Bridge Budget Sensitivity M in {2, 4, 8, 12} (seed=33)
    m_runs: Dict[str, Any] = {}
    for m_val in [2, 4, 8, 12]:
        r = _run_auto_c4_once(
            model, imgs_low, imgs_high, gt_centers, gt_rooms,
            num_bridge=m_val, seed=33, device=device,
            partition_fn=partition_from_similarity_matrix,
            align_sim3_fn=align_sim3_umeyama,
            align_bridge_fn=_align_submap_b_to_a_via_bridges,
            evaluate_fn=evaluate_reconstruction,
            precomputed_probe=cached_probe,
        )
        r_clean = {k: v for k, v in r.items() if k != "probe"}
        m_runs[str(m_val)] = r_clean
        print(
            f"[{args.scene}] M={m_val:2d} | ATE={r_clean['global_ate_cm']:.2f}cm "
            f"| shift={r_clean['inter_room_shift_cm']:.2f}cm | rot={r_clean['inter_room_rot_deg']:.2f}deg "
            f"| br_rmse={r_clean['bridge_inlier_rmse']:.4f} | {r_clean['total_sec']:.2f}s",
            flush=True,
        )

    out = {
        "scene": args.scene,
        "n_frames": len(keys),
        "seed_runs": seed_runs,
        "seed_summary": aggregate_rigor_seed_summary(seed_runs, summarize_seed_runs),
        "bridge_m_sensitivity": m_runs,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"f10_{args.scene}_rigor.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
