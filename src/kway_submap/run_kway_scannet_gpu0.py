"""GPU0 runner for F-09A: Recursive K-Way Auto C4 + MST Sim(3) on real ScanNet multi-area scene."""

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


def load_scannet_valid_frames(
    scene_dir: Path,
    num_frames: int = 96,
) -> Tuple[List[Path], np.ndarray, List[str]]:
    """Evenly sample `num_frames` valid-pose RGB frames from a decoded ScanNet scene directory."""
    color_dir = scene_dir / "color"
    pose_dir = scene_dir / "pose"
    pose_files = sorted(pose_dir.glob("frame-*.pose.txt"))
    if not pose_files:
        raise ValueError(f"No ScanNet pose files found in {pose_dir}")

    valid_pairs: List[Tuple[Path, np.ndarray, str]] = []
    for pf in pose_files:
        stem = pf.name.replace(".pose.txt", "")
        cf = color_dir / f"{stem}.color.jpg"
        if not cf.exists():
            continue
        mat = np.loadtxt(pf, dtype=np.float64)
        if mat.shape != (4, 4) or not np.isfinite(mat).all():
            continue
        valid_pairs.append((cf, mat, stem))

    if len(valid_pairs) < num_frames:
        raise ValueError(f"Found only {len(valid_pairs)} valid ScanNet frames, need {num_frames}.")

    idx = np.linspace(0, len(valid_pairs) - 1, num=num_frames, dtype=int)
    chosen_paths = [valid_pairs[i][0] for i in idx]
    chosen_poses = np.stack([valid_pairs[i][1] for i in idx], axis=0)
    chosen_keys = [valid_pairs[i][2] for i in idx]
    return chosen_paths, chosen_poses, chosen_keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", default="/scannet/scene0025_00")
    parser.add_argument("--scene-name", default="scannet_scene0025_00")
    parser.add_argument("--num-frames", type=int, default=96)
    parser.add_argument("--weights-dir", default="/weights/kv_tracker/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--min-submap-size", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--num-bridge", type=int, default=8)
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()
    if args.num_bridge < 1:
        raise ValueError(f"--num-bridge must be >= 1, got {args.num_bridge}")

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.benchmark_rigor.run_f10_rigor_gpu0 import _run_pi3_lowres_l31_probe
    from src.eval.sim3_eval import align_sim3_umeyama
    from src.kway_submap.recursive_kway import recursive_kway_partition, stitch_kway_mst_sim3

    paths, gt_c2w, keys = load_scannet_valid_frames(Path(args.scene_dir), num_frames=args.num_frames)
    gt_centers = gt_c2w[:, :3, 3]
    n_frames = len(keys)

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()

    def _load_res(w: int, h: int) -> torch.Tensor:
        arr = np.stack(
            [np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
            axis=0,
        )
        return torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    imgs_low = _load_res(252, 140)
    imgs_high = _load_res(518, 294)

    # 1. Baseline Joint E1 (96f)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_e1 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_e1 = model(imgs_high, cam_only=False)
    torch.cuda.synchronize(device)
    e1_sec = time.perf_counter() - t_e1
    e1_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    e1_poses = res_e1["camera_poses"][0].float().cpu().numpy()
    del res_e1
    gc.collect()
    torch.cuda.empty_cache()
    fit_e1 = align_sim3_umeyama(e1_poses[:, :3, 3], gt_centers)

    # 2. Recursive K-Way Auto C4 (ZERO GT)
    probe = _run_pi3_lowres_l31_probe(model, imgs_low, device)
    t_p2 = time.perf_counter()
    part = recursive_kway_partition(
        probe["k_cos"],
        probe["attn_patch"],
        min_submap_size=args.min_submap_size,
        max_depth=args.max_depth,
        num_bridge_per_edge=args.num_bridge,
    )

    k_num = part["num_submaps"]
    peak_p2_vram = float(probe["peak_vram_mib"])
    if k_num == 1:
        kway_poses = e1_poses
        edge_fits: List[Dict[str, Any]] = []
        total_sec = float(probe["elapsed_sec"]) + e1_sec
        peak_p2_vram = max(peak_p2_vram, e1_vram)
    else:
        submap_outputs: Dict[int, Dict[str, Any]] = {}
        for sid, fids in enumerate(part["submap_frames"]):
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res_s = model(imgs_high[:, fids], cam_only=False)
            torch.cuda.synchronize(device)
            peak_p2_vram = max(peak_p2_vram, float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)))
            submap_outputs[sid] = {
                "frame_ids": fids,
                "poses": res_s["camera_poses"][0].float().cpu().numpy(),
                "pts": res_s["points"][0].float().cpu().numpy(),
                "conf": torch.sigmoid(res_s["conf"][0]).float().cpu().numpy(),
            }
            del res_s
            gc.collect()
            torch.cuda.empty_cache()

        stitched = stitch_kway_mst_sim3(
            n_frames=n_frames,
            core_clusters=part["core_clusters"],
            mst_edges=part["mst_edges"],
            submap_outputs=submap_outputs,
            align_sim3_fn=align_sim3_umeyama,
            stride=8,
            conf_percentile=50.0,
        )
        kway_poses = stitched["global_poses"]
        edge_fits = stitched["edge_fits"]
        total_sec = float(probe["elapsed_sec"]) + (time.perf_counter() - t_p2)

    fit_kway = align_sim3_umeyama(kway_poses[:, :3, 3], gt_centers)

    summary = {
        "scene": args.scene_name,
        "n_frames": n_frames,
        "baseline_e1": {
            "global_ate_cm": round(float(fit_e1.rmse_m) * 100.0, 2),
            "global_med_cm": round(float(np.median(fit_e1.errors_m)) * 100.0, 2),
            "elapsed_sec": round(e1_sec, 3),
            "peak_vram_mib": round(e1_vram, 2),
        },
        "recursive_kway_c4": {
            "num_submaps": k_num,
            "core_sizes": [len(c) for c in part["core_clusters"]],
            "submap_sizes": [len(f) for f in part["submap_frames"]],
            "mst_edges": [{"u": e["u"], "v": e["v"], "weight": round(float(e["weight"]), 6), "n_bridges": len(e["bridges"])} for e in part["mst_edges"]],
            "edge_fits": edge_fits,
            "global_ate_cm": round(float(fit_kway.rmse_m) * 100.0, 2),
            "global_med_cm": round(float(np.median(fit_kway.errors_m)) * 100.0, 2),
            "pass1_sec": round(float(probe["elapsed_sec"]), 3),
            "total_sec": round(total_sec, 3),
            "peak_vram_mib": round(peak_p2_vram, 2),
        },
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"f09_{args.scene_name}_kway.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{args.scene_name}] E1={summary['baseline_e1']['global_ate_cm']:.2f}cm ({e1_sec:.2f}s, {e1_vram:.0f}MiB) "
        f"--> K-way(K={k_num}, cores={summary['recursive_kway_c4']['core_sizes']}) "
        f"ATE={summary['recursive_kway_c4']['global_ate_cm']:.2f}cm "
        f"(med={summary['recursive_kway_c4']['global_med_cm']:.2f}cm, {total_sec:.2f}s, {peak_p2_vram:.0f}MiB)"
    )


if __name__ == "__main__":
    main()
