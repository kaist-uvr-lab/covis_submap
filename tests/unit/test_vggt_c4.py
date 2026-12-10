"""Unit tests for F-08 VGGT Auto C4 reconstruction helpers."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from src.backbone_vggt.run_vggt_c4_gpu0 import (
    _merge_submap_poses,
    compute_k_cosine_and_attn_mass_chunked,
    load_vggt_c4_checkpoint_checked,
    run_vggt_gated_c4,
    w2c_extrinsics_to_c2w,
)
from src.eval.sim3_eval import align_sim3_umeyama


class TestVGGTC4Unit(unittest.TestCase):
    def test_w2c_invalid_shape_raises(self) -> None:
        with self.assertRaises(ValueError):
            w2c_extrinsics_to_c2w(np.zeros((3, 4, 4)))

    def test_chunk_size_invariance(self) -> None:
        torch.manual_seed(42)
        q = torch.randn(2, 4 * 6, 8)
        k = torch.randn(2, 4 * 6, 8)
        kc1, am1 = compute_k_cosine_and_attn_mass_chunked(q, k, 4, 6, 2, q_chunk_size=3)
        kc2, am2 = compute_k_cosine_and_attn_mass_chunked(q, k, 4, 6, 2, q_chunk_size=64)
        self.assertTrue(np.allclose(kc1, kc2, atol=1e-6))
        self.assertTrue(np.allclose(am1, am2, atol=1e-6))

    def test_merge_submap_poses_keeps_a_for_bridges(self) -> None:
        idx_a = [0, 1, 2]
        idx_b = [2, 3]
        poses_a = np.stack([np.eye(4) * (i + 1) for i in range(3)], axis=0)
        poses_b_in_a = np.stack([np.eye(4) * 99.0, np.eye(4) * 4.0], axis=0)
        merged = _merge_submap_poses(4, idx_a, poses_a, idx_b, poses_b_in_a, group_b_only=[3])
        self.assertTrue(np.allclose(merged[2], poses_a[2]))
        self.assertTrue(np.allclose(merged[3], poses_b_in_a[1]))

    def test_gated_c4_keep_skips_submap_and_returns_joint(self) -> None:
        calls = {"partition": 0, "submap": 0}
        joint = np.stack([np.eye(4) * (i + 1) for i in range(6)], axis=0)
        k_mat = np.ones((6, 6), dtype=np.float32)

        def _gate(_k: np.ndarray, _a: np.ndarray):
            return {"should_split": False}

        def _part(*_args, **_kwargs):
            calls["partition"] += 1
            raise AssertionError("partition_fn must not be called on KEEP")

        def _submap(_idx):
            calls["submap"] += 1
            raise AssertionError("submap_forward_fn must not be called on KEEP")

        res, poses = run_vggt_gated_c4(
            n_frames=6,
            k_cos_mat=k_mat,
            bridge_mat=k_mat,
            pass1_sec=0.5,
            pass1_vram_mib=100.0,
            probe_res=[252, 140],
            high_res=[518, 294],
            gate_fn=_gate,
            partition_fn=_part,
            submap_forward_fn=_submap,
            align_sim3_fn=align_sim3_umeyama,
            joint_c2w=joint,
            joint_sec=2.0,
            joint_vram_mib=200.0,
        )
        self.assertEqual(res["branch_taken"], "KEEP")
        self.assertEqual(calls["partition"], 0)
        self.assertEqual(calls["submap"], 0)
        self.assertTrue(np.allclose(poses, joint))

    def test_gated_c4_split_calls_submaps_and_stitches(self) -> None:
        rng = np.random.default_rng(123)
        calls = {"partition": 0, "submap": []}
        joint = np.repeat(np.eye(4)[None], 6, axis=0)
        k_mat = np.eye(6, dtype=np.float32)
        h, w = 16, 16
        pts_world = rng.normal(size=(6, h, w, 3)).astype(np.float32)
        conf_ones = np.ones((4, h, w, 1), dtype=np.float32)

        def _gate(_k: np.ndarray, _a: np.ndarray):
            return {"should_split": True}

        def _part(*_args, **_kwargs):
            calls["partition"] += 1
            return {
                "group_a_only": [0, 1],
                "group_b_only": [4, 5],
                "bridge": [2, 3],
                "cluster_0": [0, 1, 2],
                "cluster_1": [3, 4, 5],
            }

        def _submap(idx):
            calls["submap"].append(list(idx))
            poses = np.repeat(np.eye(4)[None], len(idx), axis=0)
            if idx == [0, 1, 2, 3]:
                for loc, orig in enumerate(idx):
                    poses[loc, :3, 3] = [float(orig), 0.0, 0.0]
                return {"c2w": poses, "pts": pts_world[idx], "conf": conf_ones, "elapsed_sec": 0.0, "peak_vram_mib": 150.0}
            # Submap B shifted by +5 on x and scaled by 0.5
            for loc, orig in enumerate(idx):
                poses[loc, :3, 3] = [0.5 * (float(orig) - 5.0), 0.0, 0.0]
            pts_b = 0.5 * (pts_world[idx] - np.array([5.0, 0.0, 0.0], dtype=np.float32))
            return {"c2w": poses, "pts": pts_b, "conf": conf_ones, "elapsed_sec": 0.0, "peak_vram_mib": 160.0}

        res, poses = run_vggt_gated_c4(
            n_frames=6,
            k_cos_mat=k_mat,
            bridge_mat=k_mat,
            pass1_sec=0.2,
            pass1_vram_mib=100.0,
            probe_res=[518, 294],
            high_res=[518, 294],
            gate_fn=_gate,
            partition_fn=_part,
            submap_forward_fn=_submap,
            align_sim3_fn=align_sim3_umeyama,
            joint_c2w=joint,
            joint_sec=2.0,
            joint_vram_mib=200.0,
        )
        self.assertEqual(res["branch_taken"], "SPLIT")
        self.assertEqual(calls["partition"], 1)
        self.assertEqual(calls["submap"], [[0, 1, 2, 3], [2, 3, 4, 5]])
        self.assertAlmostEqual(res["stitch"]["fit_scale"], 2.0, places=3)
        self.assertAlmostEqual(float(poses[4, 0, 3]), 4.0, places=3)
        self.assertAlmostEqual(float(poses[5, 0, 3]), 5.0, places=3)
        self.assertGreaterEqual(res["total_sec"], res["forward_only_sec"] - 1e-3)

    def test_checkpoint_loader_rejects_missing_camera_or_point_head(self) -> None:
        class _DummyVGGT(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.aggregator = torch.nn.Linear(2, 2)
                self.camera_head = torch.nn.Linear(2, 2)
                self.point_head = torch.nn.Linear(2, 2)

        m = _DummyVGGT()
        full_sd = m.state_dict()
        stats = load_vggt_c4_checkpoint_checked(m, {"model": full_sd})
        self.assertEqual(stats["missing_keys_total"], 0)

        no_cam = {k: v for k, v in full_sd.items() if not k.startswith("camera_head.")}
        with self.assertRaises(RuntimeError):
            load_vggt_c4_checkpoint_checked(m, no_cam)

        no_pts = {k: v for k, v in full_sd.items() if not k.startswith("point_head.")}
        with self.assertRaises(RuntimeError):
            load_vggt_c4_checkpoint_checked(m, no_pts)


if __name__ == "__main__":
    unittest.main()
