"""Local GT-depth 3D surface evaluation (Accuracy, Completeness, Chamfer, F-score) for Apart-1 & Apart-2.

Aligns each method's reconstructed 3D point cloud using the EXACT global camera Sim(3)
alignment (never separate ICP) and evaluates against GT depth backprojection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from src.benchmark_rigor.surface_metrics import backproject_gt_depth_pointcloud, compute_chamfer_acc_comp
from src.covis_gt.replica_io import CameraIntrinsics, load_apart1_96_gt_poses, load_apart1_96_spec, load_depth_meters
from src.eval.sim3_eval import align_sim3_umeyama
from src.generalization.scene_specs import load_scene_96_spec


def validate_scene_npz_keys(
    expected_keys: Sequence[str],
    npz_keys: np.ndarray | None,
    label: str,
    require_keys: bool = True,
) -> None:
    """Validate that NPZ `keys` exist (when required), have no duplicates, and match `expected_keys` in exact order."""
    exp_arr = np.asarray(list(expected_keys))
    if exp_arr.ndim != 1 or exp_arr.size == 0 or len(set(exp_arr.tolist())) != int(exp_arr.size):
        raise ValueError(f"Expected keys for '{label}' must be non-empty and unique.")
    if npz_keys is None:
        if require_keys:
            raise ValueError(f"NPZ '{label}' is missing required 'keys' array.")
        return
    got_arr = np.asarray(npz_keys)
    if got_arr.ndim != 1 or got_arr.shape != exp_arr.shape:
        raise ValueError(f"NPZ '{label}' keys shape {got_arr.shape} != expected {exp_arr.shape}.")
    if len(set(got_arr.tolist())) != int(got_arr.size):
        raise ValueError(f"NPZ '{label}' contains duplicate keys.")
    if not np.array_equal(got_arr, exp_arr):
        raise ValueError(f"NPZ '{label}' keys order/content does not match scene specs.")


def load_checked_poses_and_xyz(
    npz_path: Path,
    expected_keys: Sequence[str],
    pose_key: str,
    xyz_key: str,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load poses and 3D point cloud from NPZ after strictly verifying required `keys` alignment."""
    with np.load(npz_path, allow_pickle=True) as data:
        validate_scene_npz_keys(
            expected_keys,
            data["keys"] if "keys" in data else None,
            label,
            require_keys=True,
        )
        poses = data[pose_key].copy()
        xyz = data[xyz_key].copy()
    if poses.shape[0] != len(expected_keys):
        raise ValueError(f"NPZ '{label}' pose count {poses.shape[0]} != expected {len(expected_keys)}.")
    return poses, xyz


def _eval_scene_chamfer(
    scene_name: str,
    gt_depths: np.ndarray,
    gt_c2w: np.ndarray,
    e1_poses: np.ndarray,
    e1_xyz: np.ndarray,
    c4_poses: np.ndarray,
    c4_xyz: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> Dict[str, Any]:
    gt_xyz = backproject_gt_depth_pointcloud(
        gt_depths,
        gt_c2w,
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.cx,
        cy=intrinsics.cy,
        stride=12,
    )
    gt_centers = gt_c2w[:, :3, 3]
    fit_e1 = align_sim3_umeyama(e1_poses[:, :3, 3], gt_centers)
    fit_c4 = align_sim3_umeyama(c4_poses[:, :3, 3], gt_centers)

    m_e1 = compute_chamfer_acc_comp(
        e1_xyz, gt_xyz, fit_e1.scale, fit_e1.rotation, fit_e1.translation, max_points=30000, seed=0
    )
    m_c4 = compute_chamfer_acc_comp(
        c4_xyz, gt_xyz, fit_c4.scale, fit_c4.rotation, fit_c4.translation, max_points=30000, seed=0
    )
    return {
        "scene": scene_name,
        "gt_points_total": int(gt_xyz.shape[0]),
        "baseline_e1": {
            "pose_ate_cm": round(float(fit_e1.rmse_m) * 100.0, 2),
            **m_e1,
        },
        "auto_c4": {
            "pose_ate_cm": round(float(fit_c4.rmse_m) * 100.0, 2),
            **m_c4,
        },
    }


def main() -> None:
    art = Path(r"D:\AI_Workspace\inference_orchestrator\artifacts\paper2_covis_submap_20261209")
    out_dir = art / "f10_benchmark_rigor"
    out_dir.mkdir(parents=True, exist_ok=True)
    intr = CameraIntrinsics()

    results: Dict[str, Any] = {}

    # 1. Apart-1 (96f)
    a1_specs = load_apart1_96_spec(dataset_root=Path(r"F:\SLAM_DATASET\MultiReplica\Apart-1"))
    a1_spec_keys = [sp.key for sp in a1_specs]
    with np.load(art / "f01_apart1_gt_covis" / "apart1_96_gt_covisibility.npz", allow_pickle=True) as a1_gt_npz:
        validate_scene_npz_keys(a1_spec_keys, a1_gt_npz["keys"] if "keys" in a1_gt_npz else None, "apart1_gt_npz", require_keys=True)
    a1_gt_c2w = load_apart1_96_gt_poses(a1_specs, dataset_root=Path(r"F:\SLAM_DATASET\MultiReplica\Apart-1"))
    a1_depths = np.stack([load_depth_meters(sp.depth_path, intr.depth_scale) for sp in a1_specs], axis=0)
    a1_e1_poses, a1_e1_xyz = load_checked_poses_and_xyz(
        art / "f04_interventions" / "f04_3d_maps_for_vis.npz",
        a1_spec_keys,
        "baseline_poses",
        "baseline_xyz",
        "f04_3d_maps_for_vis",
    )
    a1_c4_poses, a1_c4_xyz = load_checked_poses_and_xyz(
        art / "f04_interventions" / "f04_c4_3d_maps.npz",
        a1_spec_keys,
        "C4_auto_L31_split_bridge_stitch_poses",
        "C4_auto_L31_split_bridge_stitch_xyz",
        "f04_c4_3d_maps",
    )
    results["apart1"] = _eval_scene_chamfer("Apart-1", a1_depths, a1_gt_c2w, a1_e1_poses, a1_e1_xyz, a1_c4_poses, a1_c4_xyz, intr)

    # 2. Apart-2 (96f)
    a2_specs, _, _ = load_scene_96_spec("apart2", dataset_base=Path(r"F:\SLAM_DATASET\MultiReplica"))
    a2_spec_keys = [sp.key for sp in a2_specs]
    with np.load(art / "f05_generalization" / "apart2_96_gt_covisibility.npz", allow_pickle=True) as a2_gt:
        validate_scene_npz_keys(a2_spec_keys, a2_gt["keys"] if "keys" in a2_gt else None, "apart2_gt_npz", require_keys=True)
        a2_gt_c2w = a2_gt["c2w_poses"].copy()
    a2_depths = np.stack([load_depth_meters(sp.depth_path, intr.depth_scale) for sp in a2_specs], axis=0)
    a2_e1_poses, a2_e1_xyz = load_checked_poses_and_xyz(
        art / "f05_generalization" / "apart2_generalization_maps.npz",
        a2_spec_keys,
        "e1_poses",
        "e1_xyz",
        "apart2_maps_e1",
    )
    a2_c4_poses, a2_c4_xyz = load_checked_poses_and_xyz(
        art / "f05_generalization" / "apart2_generalization_maps.npz",
        a2_spec_keys,
        "c4_poses",
        "c4_xyz",
        "apart2_maps_c4",
    )
    results["apart2"] = _eval_scene_chamfer("Apart-2", a2_depths, a2_gt_c2w, a2_e1_poses, a2_e1_xyz, a2_c4_poses, a2_c4_xyz, intr)

    (out_dir / "f10_3d_chamfer_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for k, r in results.items():
        e1 = r["baseline_e1"]
        c4 = r["auto_c4"]
        print(
            f"[{r['scene']}] E1: Chamfer={e1['chamfer_mean_cm']:.2f}cm (Acc={e1['accuracy_mean_cm']:.2f}, Comp={e1['completeness_mean_cm']:.2f}, F@5cm={e1['fscore_5cm']:.3f}, F@10cm={e1['fscore_10cm']:.3f}) "
            f"--> Auto C4: Chamfer={c4['chamfer_mean_cm']:.2f}cm (Acc={c4['accuracy_mean_cm']:.2f}, Comp={c4['completeness_mean_cm']:.2f}, F@5cm={c4['fscore_5cm']:.3f}, F@10cm={c4['fscore_10cm']:.3f})"
        )


if __name__ == "__main__":
    main()
