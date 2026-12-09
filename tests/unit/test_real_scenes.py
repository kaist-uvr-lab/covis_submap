"""Unit tests for F-06 TUM real-scene loader and key-verified SPLIT/KEEP visualizations."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.real_scenes.tum_io import associate_timestamps, build_tum_gt_covisibility, tum_pose_to_c2w
from src.real_scenes.visualize_f05_f06 import render_pair_comparison


def test_tum_pose_and_association() -> None:
    c2w = tum_pose_to_c2w(0.5, -1.0, 2.0, 0.0, 0.0, 0.0, 1.0)
    assert np.allclose(c2w[:3, :3], np.eye(3))
    assert np.allclose(c2w[:3, 3], [0.5, -1.0, 2.0])

    raised = False
    try:
        tum_pose_to_c2w(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    except ValueError:
        raised = True
    assert raised

    pairs = associate_timestamps([10.0, 11.0, 12.0], [10.005, 11.05, 11.995], max_diff=0.02)
    assert pairs == [(0, 0), (2, 2)]


def test_build_tum_gt_covisibility_synthetic_sequence() -> None:
    with tempfile.TemporaryDirectory(dir="D:/AI_Workspace/temp") as td:
        root = Path(td) / "seq"
        (root / "rgb").mkdir(parents=True)
        (root / "depth").mkdir(parents=True)

        rgb_lines = ["# ts filename"]
        dep_lines = ["# ts filename"]
        gt_lines = ["# ts tx ty tz qx qy qz qw"]
        # 6 identical cameras looking at a 2.0m wall (depth uint16 = 2.0 * 5000 = 10000)
        rgb_img = Image.fromarray(np.full((480, 640, 3), 120, dtype=np.uint8))
        dep_img = Image.fromarray(np.full((480, 640), 10000, dtype=np.uint16))
        for i in range(6):
            t = 100.0 + i * 0.1
            rname = f"rgb/{i:03d}.png"
            dname = f"depth/{i:03d}.png"
            rgb_img.save(root / rname)
            dep_img.save(root / dname)
            rgb_lines.append(f"{t:.3f} {rname}")
            dep_lines.append(f"{t + 0.002:.3f} {dname}")
            gt_lines.append(f"{t + 0.001:.3f} 0.0 0.0 0.0 0.0 0.0 0.0 1.0")

        (root / "rgb.txt").write_text("\n".join(rgb_lines), encoding="utf-8")
        (root / "depth.txt").write_text("\n".join(dep_lines), encoding="utf-8")
        (root / "groundtruth.txt").write_text("\n".join(gt_lines), encoding="utf-8")

        out_dir = Path(td) / "out"
        stage_dir = Path(td) / "stage"
        res = build_tum_gt_covisibility(
            seq_dir=root,
            scene_name="syn_tum",
            calib_key="fr3",
            output_dir=out_dir,
            stage_images_dir=stage_dir,
            n_frames=4,
            sample_stride=32,
        )
        assert res["n_frames"] == 4
        assert abs(res["overall_offdiag_mean"] - 1.0) < 1e-5
        assert len(list(stage_dir.glob("*.png"))) == 4

        with np.load(res["npz_path"], allow_pickle=True) as npz:
            assert npz["sym_mean"].shape == (4, 4)
            assert npz["c2w_poses"].shape == (4, 4, 4)
            assert npz["keys"].tolist() == ["syn_tum_f000", "syn_tum_f001", "syn_tum_f002", "syn_tum_f003"]


def test_visualize_pair_split_keep_and_mismatched_keys() -> None:
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory(dir="D:/AI_Workspace/temp") as td:
        p = Path(td)
        keys = np.array(["f0", "f1", "f2", "f3"])
        poses = np.tile(np.eye(4, dtype=np.float32), (4, 1, 1))
        poses[:, :3, 3] = rng.normal(size=(4, 3)).astype(np.float32)
        xyz = rng.normal(size=(100, 3)).astype(np.float32)
        rgb = np.full((100, 3), 180, dtype=np.uint8)

        gt_p = p / "gt.npz"
        np.savez(gt_p, keys=keys, c2w_poses=poses, owned_rooms=np.array(["a", "a", "b", "b"]))

        # 1. Valid KEEP output WITHOUT c4_* keys and with empty (0, 3) point cloud must succeed cleanly
        keep_mp = p / "keep_only.npz"
        np.savez(
            keep_mp,
            keys=keys,
            e1_poses=poses,
            e1_xyz=np.zeros((0, 3), dtype=np.float32),
            e1_rgb=np.zeros((0, 3), dtype=np.uint8),
        )
        keep_png = p / "keep.png"
        render_pair_comparison(gt_p, keep_mp, "Open", "KEEP", keep_png, gate_decision="KEEP")
        assert keep_png.exists() and keep_png.stat().st_size > 0

        # 2. Valid SPLIT output WITH c4_* keys must succeed cleanly
        split_mp = p / "split.npz"
        np.savez(
            split_mp,
            keys=keys,
            e1_poses=poses,
            e1_xyz=xyz,
            e1_rgb=rgb,
            c4_poses=poses,
            c4_xyz=xyz,
            c4_rgb=rgb,
        )
        split_png = p / "split.png"
        render_pair_comparison(gt_p, split_mp, "Rooms", "SPLIT", split_png, gate_decision="SPLIT")
        assert split_png.exists() and split_png.stat().st_size > 0

        # 3. Mismatched key order must raise ValueError
        bad_mp = p / "bad.npz"
        np.savez(bad_mp, keys=np.array(["f0", "f2", "f1", "f3"]), e1_poses=poses, e1_xyz=xyz, e1_rgb=rgb)
        raised = False
        try:
            render_pair_comparison(gt_p, bad_mp, "T", "KEEP", p / "bad.png", gate_decision="KEEP")
        except ValueError:
            raised = True
        assert raised


if __name__ == "__main__":
    test_tum_pose_and_association()
    test_build_tum_gt_covisibility_synthetic_sequence()
    test_visualize_pair_split_keep_and_mismatched_keys()
    print("test_real_scenes: 3/3 PASSED")
