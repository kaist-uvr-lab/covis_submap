"""Multi-scene 96-frame specifications and GT covisibility builder for Apart-1, Apart-2, Office-0."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.covis_gt.covisibility import CovisibilityConfig, compute_covisibility_matrix
from src.covis_gt.replica_io import (
    CameraIntrinsics,
    FrameSpec,
    load_depth_meters,
    load_replica_traj,
)

# Pre-registered manual doorway bridge frames from 2026-11-26 RGB doorway inspection (Apart-2)
APART2_BRIDGE_FRAMES: Dict[int, Tuple[int, ...]] = {
    1: (1850, 1900, 1950, 2000),
    2: (1750, 1800, 1850, 1900),
}


def _apart2_owned_room(agent: int, frame_id: int) -> str:
    # From XR_MEMORY_ROOM_SPLIT_20261126.md:
    # part1: dining 39 owned (<=1900), living 9 owned (>=1950)
    # part2: living 37 owned (<=1800), dining 11 owned (>=1850)
    if agent == 1:
        return "dining" if frame_id <= 1900 else "living"
    if agent == 2:
        return "living" if frame_id <= 1800 else "dining"
    raise ValueError(f"Unsupported Apart-2 agent id: {agent}")


def load_scene_96_spec(
    scene: str,
    dataset_base: Path | str = Path("F:/SLAM_DATASET/MultiReplica"),
) -> Tuple[List[FrameSpec], Path, str]:
    """Return (96 FrameSpecs, scene_root, seq_prefix) for 'apart2' or 'office0'."""
    base = Path(dataset_base)
    scene_key = scene.lower()
    if scene_key == "apart2":
        scene_root = base / "Apart-2"
        prefix = "apart_2_part"
        frame_ids = list(range(0, 2351, 50))  # 48 frames/agent -> 96 total
    elif scene_key == "office0":
        scene_root = base / "Office-0"
        prefix = "office_0_part"
        frame_ids = list(range(0, 1411, 30))  # 48 frames/agent -> 96 total (1500 total frames)
    else:
        raise ValueError(f"Unsupported scene '{scene}'. Expected 'apart2' or 'office0'.")

    specs: List[FrameSpec] = []
    idx = 0
    for agent in (1, 2):
        seq_dir = scene_root / f"{prefix}{agent}"
        results_dir = seq_dir / "results"
        bridge_set = set(APART2_BRIDGE_FRAMES[agent]) if scene_key == "apart2" else set()
        for fid in frame_ids:
            rgb_path = results_dir / f"frame{fid:06d}.jpg"
            if not rgb_path.exists():
                rgb_path = seq_dir / f"frame{fid:06d}.jpg"
            depth_path = results_dir / f"depth{fid:06d}.png"
            room = _apart2_owned_room(agent, fid) if scene_key == "apart2" else "office"
            specs.append(
                FrameSpec(
                    index=idx,
                    key=f"agent{agent}_frame{fid:06d}",
                    agent=agent,
                    frame_id=fid,
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    owned_room=room,
                    is_bridge=(fid in bridge_set),
                )
            )
            idx += 1
    return specs, scene_root, prefix


def build_scene_gt_covisibility(
    scene: str,
    dataset_base: Path | str = Path("F:/SLAM_DATASET/MultiReplica"),
    output_dir: Path | str = Path("D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f05_generalization"),
    sample_stride: int = 8,
) -> Dict[str, Any]:
    """Compute and save 96x96 GT z-buffer covisibility NPZ for Apart-2 or Office-0."""
    t0 = time.perf_counter()
    specs, scene_root, prefix = load_scene_96_spec(scene, dataset_base=dataset_base)
    intrinsics = CameraIntrinsics()
    cfg = CovisibilityConfig(sample_stride=sample_stride)

    trajs = {
        1: load_replica_traj(scene_root / f"{prefix}1" / "traj.txt"),
        2: load_replica_traj(scene_root / f"{prefix}2" / "traj.txt"),
    }
    c2w_poses = np.stack([trajs[sp.agent][sp.frame_id] for sp in specs], axis=0)
    depths_m = [load_depth_meters(sp.depth_path, intrinsics.depth_scale) for sp in specs]
    mats = compute_covisibility_matrix(depths_m, c2w_poses, intrinsics=intrinsics, cfg=cfg)

    n = len(specs)
    rooms = np.array([sp.owned_room for sp in specs])
    is_bridge = np.array([sp.is_bridge for sp in specs], dtype=bool)
    keys = np.array([sp.key for sp in specs])
    off_diag = ~np.eye(n, dtype=bool)
    sym = mats["sym_mean"]

    summary: Dict[str, Any] = {
        "scene": scene.lower(),
        "n_frames": n,
        "overall_offdiag_mean": float(sym[off_diag].mean()),
        "overall_offdiag_median": float(np.median(sym[off_diag])),
        "overall_gt005_frac": float(np.mean(sym[off_diag] > 0.05)),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    if scene.lower() == "apart2":
        same = (rooms[:, None] == rooms[None, :]) & off_diag
        diff = (rooms[:, None] != rooms[None, :]) & off_diag
        summary["same_room_mean"] = float(sym[same].mean())
        summary["diff_room_mean"] = float(sym[diff].mean())
        summary["room_counts"] = {
            "living": int(np.sum(rooms == "living")),
            "dining": int(np.sum(rooms == "dining")),
            "bridge_frames": int(np.sum(is_bridge)),
        }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{scene.lower()}_96_gt_covisibility.npz"
    json_path = out / f"{scene.lower()}_96_gt_covisibility_summary.json"
    np.savez_compressed(
        npz_path,
        directed=mats["directed"],
        sym_min=mats["sym_min"],
        sym_mean=mats["sym_mean"],
        sym_max=mats["sym_max"],
        c2w_poses=c2w_poses,
        keys=keys,
        owned_rooms=rooms,
        is_bridge=is_bridge,
    )
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["npz_path"] = str(npz_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=["apart2", "office0"], required=True)
    parser.add_argument("--dataset-base", default="F:/SLAM_DATASET/MultiReplica")
    parser.add_argument(
        "--output-dir",
        default="D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f05_generalization",
    )
    args = parser.parse_args()
    res = build_scene_gt_covisibility(args.scene, args.dataset_base, args.output_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
