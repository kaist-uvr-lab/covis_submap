"""TUM RGB-D real-scene loader (timestamp association, SO(3) c2w, and 96x96 GT z-buffer covisibility)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.covis_gt.covisibility import CovisibilityConfig, compute_covisibility_matrix
from src.covis_gt.replica_io import CameraIntrinsics, load_depth_meters

# Official TUM RGB-D camera calibration (640x480, depth_scale = 5000.0)
TUM_INTRINSICS: Dict[str, CameraIntrinsics] = {
    "fr1": CameraIntrinsics(width=640, height=480, fx=517.3, fy=516.5, cx=318.6, cy=255.3, depth_scale=5000.0),
    "fr2": CameraIntrinsics(width=640, height=480, fx=520.9, fy=521.0, cx=325.1, cy=249.7, depth_scale=5000.0),
    "fr3": CameraIntrinsics(width=640, height=480, fx=535.4, fy=539.2, cx=320.1, cy=247.6, depth_scale=5000.0),
}


def tum_pose_to_c2w(tx: float, ty: float, tz: float, qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert TUM groundtruth (tx, ty, tz, qx, qy, qz, qw) to 4x4 OpenCV c2w matrix."""
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    nrm = float(np.linalg.norm(q))
    if nrm <= 1e-12:
        raise ValueError("Degenerate zero-norm quaternion.")
    qx, qy, qz, qw = (q / nrm).tolist()

    rot = np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rot
    c2w[:3, 3] = [tx, ty, tz]
    return c2w


def associate_timestamps(
    src_ts: Sequence[float],
    tgt_ts: Sequence[float],
    max_diff: float = 0.02,
) -> List[Tuple[int, int]]:
    """Nearest-neighbor timestamp association preserving `src_ts` order within `max_diff` seconds."""
    if not src_ts or not tgt_ts:
        return []
    tgt_arr = np.asarray(tgt_ts, dtype=np.float64)
    order = np.argsort(tgt_arr)
    tgt_sorted = tgt_arr[order]

    pairs: List[Tuple[int, int]] = []
    for i, t in enumerate(src_ts):
        pos = int(np.searchsorted(tgt_sorted, t))
        best_idx = -1
        best_err = float("inf")
        for cand in (pos - 1, pos):
            if 0 <= cand < tgt_sorted.size:
                err = abs(float(tgt_sorted[cand]) - float(t))
                if err < best_err:
                    best_err = err
                    best_idx = int(order[cand])
        if best_idx >= 0 and best_err <= max_diff:
            pairs.append((i, best_idx))
    return pairs


def _read_tum_list(path: Path) -> Tuple[List[float], List[List[str]]]:
    ts: List[float] = []
    rows: List[List[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        ts.append(float(parts[0]))
        rows.append(parts[1:])
    return ts, rows


def build_tum_gt_covisibility(
    seq_dir: Path | str,
    scene_name: str,
    calib_key: str,
    output_dir: Path | str,
    stage_images_dir: Path | str | None = None,
    n_frames: int = 96,
    sample_stride: int = 4,
) -> Dict[str, Any]:
    """Uniformly sample `n_frames` associated RGB+Depth+GT frames from a TUM sequence and
    compute the 96x96 GT z-buffer covisibility matrix.
    """
    t0 = time.perf_counter()
    root = Path(seq_dir)
    if calib_key not in TUM_INTRINSICS:
        raise ValueError(f"Unsupported TUM calib_key '{calib_key}'; expected one of {list(TUM_INTRINSICS)}")
    intrinsics = TUM_INTRINSICS[calib_key]

    rgb_ts, rgb_rows = _read_tum_list(root / "rgb.txt")
    dep_ts, dep_rows = _read_tum_list(root / "depth.txt")
    gt_ts, gt_rows = _read_tum_list(root / "groundtruth.txt")

    rgb_to_dep = dict(associate_timestamps(rgb_ts, dep_ts, max_diff=0.02))
    rgb_to_gt = dict(associate_timestamps(rgb_ts, gt_ts, max_diff=0.02))

    valid_triples = []
    for r_idx in range(len(rgb_ts)):
        if r_idx in rgb_to_dep and r_idx in rgb_to_gt:
            d_idx = rgb_to_dep[r_idx]
            g_idx = rgb_to_gt[r_idx]
            valid_triples.append((r_idx, d_idx, g_idx))

    if len(valid_triples) < n_frames:
        raise ValueError(f"Only {len(valid_triples)} associated triples in {root}, need {n_frames}")

    pick = np.linspace(0, len(valid_triples) - 1, n_frames).round().astype(int)
    chosen = [valid_triples[int(i)] for i in pick]

    keys: List[str] = []
    c2w_list: List[np.ndarray] = []
    depths_m: List[np.ndarray] = []

    stage_dir = Path(stage_images_dir) if stage_images_dir is not None else None
    if stage_dir is not None:
        stage_dir.mkdir(parents=True, exist_ok=True)

    for k, (r_idx, d_idx, g_idx) in enumerate(chosen):
        key = f"{scene_name}_f{k:03d}"
        keys.append(key)
        rgb_path = root / rgb_rows[r_idx][0]
        dep_path = root / dep_rows[d_idx][0]
        gt_vals = [float(v) for v in gt_rows[g_idx][:7]]
        c2w_list.append(tum_pose_to_c2w(*gt_vals))
        depths_m.append(load_depth_meters(dep_path, intrinsics.depth_scale))
        if stage_dir is not None:
            shutil.copy2(rgb_path, stage_dir / f"{key}.png")

    c2w_poses = np.stack(c2w_list, axis=0)
    # Real Kinect depth has slightly higher noise than synthetic Replica -> 8 cm / 5% z-buffer tol
    cfg = CovisibilityConfig(sample_stride=sample_stride, z_abs_tol_m=0.08, z_rel_tol=0.05)
    mats = compute_covisibility_matrix(depths_m, c2w_poses, intrinsics=intrinsics, cfg=cfg)

    off_diag = ~np.eye(n_frames, dtype=bool)
    sym = mats["sym_mean"]
    summary = {
        "scene": scene_name,
        "seq_dir": str(root),
        "calib_key": calib_key,
        "n_frames": n_frames,
        "total_associated_frames": len(valid_triples),
        "overall_offdiag_mean": float(sym[off_diag].mean()),
        "overall_offdiag_median": float(np.median(sym[off_diag])),
        "overall_gt005_frac": float(np.mean(sym[off_diag] > 0.05)),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{scene_name}_96_gt_covisibility.npz"
    np.savez_compressed(
        npz_path,
        directed=mats["directed"],
        sym_min=mats["sym_min"],
        sym_mean=mats["sym_mean"],
        sym_max=mats["sym_max"],
        c2w_poses=c2w_poses,
        keys=np.array(keys),
        owned_rooms=np.array([scene_name] * n_frames),
        is_bridge=np.zeros(n_frames, dtype=bool),
    )
    (out / f"{scene_name}_96_gt_covisibility_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    summary["npz_path"] = str(npz_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-dir", required=True)
    parser.add_argument("--scene-name", required=True)
    parser.add_argument("--calib-key", choices=["fr1", "fr2", "fr3"], required=True)
    parser.add_argument(
        "--output-dir",
        default="D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f06_real_scenes",
    )
    parser.add_argument("--stage-images-dir", default=None)
    parser.add_argument("--n-frames", type=int, default=96)
    args = parser.parse_args()
    res = build_tum_gt_covisibility(
        seq_dir=args.seq_dir,
        scene_name=args.scene_name,
        calib_key=args.calib_key,
        output_dir=args.output_dir,
        stage_images_dir=args.stage_images_dir,
        n_frames=args.n_frames,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
