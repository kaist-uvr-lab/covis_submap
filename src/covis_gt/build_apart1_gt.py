"""CLI to compute and persist the Apart-1 96x96 GT z-buffer covisibility matrix."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .covisibility import CovisibilityConfig, compute_covisibility_matrix
from .replica_io import (
    CameraIntrinsics,
    load_apart1_96_gt_poses,
    load_apart1_96_spec,
    load_depth_meters,
)


def build_apart1_gt_covisibility(
    dataset_root: Path | str = Path("F:/SLAM_DATASET/MultiReplica/Apart-1"),
    output_dir: Path | str = Path("D:/AI_Workspace/paper2_covis_submap/artifacts/f01_apart1_gt_covis"),
    sample_stride: int = 8,
    z_abs_tol_m: float = 0.05,
    z_rel_tol: float = 0.03,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    specs = load_apart1_96_spec(dataset_root=dataset_root)
    intrinsics = CameraIntrinsics()
    cfg = CovisibilityConfig(
        sample_stride=sample_stride,
        z_abs_tol_m=z_abs_tol_m,
        z_rel_tol=z_rel_tol,
    )

    c2w_poses = load_apart1_96_gt_poses(specs, dataset_root=dataset_root)
    depths_m = [load_depth_meters(sp.depth_path, intrinsics.depth_scale) for sp in specs]
    mats = compute_covisibility_matrix(depths_m, c2w_poses, intrinsics=intrinsics, cfg=cfg)

    n = len(specs)
    rooms = np.array([sp.owned_room for sp in specs])
    is_bridge = np.array([sp.is_bridge for sp in specs], dtype=bool)
    agents = np.array([sp.agent for sp in specs], dtype=np.int32)
    frame_ids = np.array([sp.frame_id for sp in specs], dtype=np.int32)
    keys = np.array([sp.key for sp in specs])

    off_diag = ~np.eye(n, dtype=bool)
    same_room = (rooms[:, None] == rooms[None, :]) & off_diag
    diff_room = (rooms[:, None] != rooms[None, :]) & off_diag
    non_bridge_diff = diff_room & (~is_bridge[:, None]) & (~is_bridge[None, :])
    bridge_cross = diff_room & (is_bridge[:, None] | is_bridge[None, :])

    sym = mats["sym_mean"]
    summary: Dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "n_frames": n,
        "room_counts": {
            "living": int(np.sum(rooms == "living")),
            "dining": int(np.sum(rooms == "dining")),
            "bridge_frames": int(np.sum(is_bridge)),
        },
        "config": {
            "sample_stride": cfg.sample_stride,
            "z_abs_tol_m": cfg.z_abs_tol_m,
            "z_rel_tol": cfg.z_rel_tol,
            "intrinsics": intrinsics.__dict__,
        },
        "stats_sym_mean": {
            "same_room_mean": float(sym[same_room].mean()),
            "same_room_median": float(np.median(sym[same_room])),
            "same_room_gt_005_frac": float(np.mean(sym[same_room] > 0.05)),
            "diff_room_all_mean": float(sym[diff_room].mean()),
            "diff_room_all_median": float(np.median(sym[diff_room])),
            "diff_room_all_gt_005_frac": float(np.mean(sym[diff_room] > 0.05)),
            "diff_room_non_bridge_mean": float(sym[non_bridge_diff].mean()),
            "diff_room_non_bridge_gt_005_frac": float(np.mean(sym[non_bridge_diff] > 0.05)),
            "diff_room_bridge_mean": float(sym[bridge_cross].mean()),
            "diff_room_bridge_max": float(sym[bridge_cross].max()),
            "diff_room_bridge_gt_005_frac": float(np.mean(sym[bridge_cross] > 0.05)),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / "apart1_96_gt_covisibility.npz"
    json_path = out / "apart1_96_gt_covisibility_summary.json"

    np.savez_compressed(
        npz_path,
        directed=mats["directed"],
        sym_min=mats["sym_min"],
        sym_mean=mats["sym_mean"],
        sym_max=mats["sym_max"],
        c2w_poses=c2w_poses,
        keys=keys,
        agents=agents,
        frame_ids=frame_ids,
        owned_rooms=rooms,
        is_bridge=is_bridge,
    )
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["npz_path"] = str(npz_path)
    summary["json_path"] = str(json_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Apart-1 96x96 GT covisibility matrix.")
    parser.add_argument("--dataset-root", default="F:/SLAM_DATASET/MultiReplica/Apart-1")
    parser.add_argument(
        "--output-dir",
        default="D:/AI_Workspace/paper2_covis_submap/artifacts/f01_apart1_gt_covis",
    )
    parser.add_argument("--sample-stride", type=int, default=8)
    args = parser.parse_args()
    res = build_apart1_gt_covisibility(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        sample_stride=args.sample_stride,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
