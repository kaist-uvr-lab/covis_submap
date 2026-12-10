"""Unit tests for F-11B non-KF KV-cache tracking full-96 pose assembly and error splitting."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from src.eval.sim3_eval import align_sim3_umeyama
from src.kf_select.run_kf_kv_track_gpu0 import (
    _estimate_bridge_sim3,
    _reconstruct_kfs_and_track_nonkfs,
    apply_sim3_to_poses,
    assemble_full_sequence_poses,
    compute_kf_vs_nonkf_errors,
    validate_full_sequence_inputs,
)


class TestKFKVTrackUnit(unittest.TestCase):
    def test_apply_sim3_invalid_shape_raises(self) -> None:
        with self.assertRaises(ValueError):
            apply_sim3_to_poses(np.zeros((2, 3, 4)), 1.0, np.eye(3), np.zeros(3))

    def test_assemble_rejects_duplicate_non_bridge_or_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            assemble_full_sequence_poses(
                n_frames=3,
                submap_a_poses={0: np.eye(4), 1: np.eye(4)},
                submap_b_poses_in_a={1: np.eye(4), 2: np.eye(4)},
                bridge_ids=[],
            )
        bad = np.eye(4)
        bad[0, 3] = float("nan")
        with self.assertRaises(ValueError):
            assemble_full_sequence_poses(
                n_frames=2,
                submap_a_poses={0: bad},
                submap_b_poses_in_a={1: np.eye(4)},
                bridge_ids=[],
            )

    def test_compute_kf_vs_nonkf_errors_splits_correctly(self) -> None:
        gt = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        pred = gt.copy()
        res = compute_kf_vs_nonkf_errors(pred, gt, kf_indices=[0, 2], align_sim3_fn=align_sim3_umeyama)
        self.assertEqual(res["n_kf"], 2)
        self.assertEqual(res["n_nonkf_tracked"], 2)
        self.assertAlmostEqual(res["global_all_rmse_cm"], 0.0, places=4)
        self.assertAlmostEqual(res["kf_under_global_rmse_cm"], 0.0, places=4)
        self.assertAlmostEqual(res["nonkf_tracked_under_global_rmse_cm"], 0.0, places=4)

    def test_stateful_kv_cache_lifecycle_and_bridge_sim3_end_to_end(self) -> None:
        rng = np.random.default_rng(29)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        s_true = 1.8
        t_true = np.array([1.5, -0.7, 0.9], dtype=np.float64)

        n_frames, h, w = 6, 16, 16
        # Encode frame index in pixel channel 0 so stateful fake Pi3 identifies exact frame IDs
        imgs = torch.zeros((1, n_frames, 3, h, w), dtype=torch.float32)
        for i in range(n_frames):
            imgs[0, i, 0, :, :] = float(i)

        true_poses = np.repeat(np.eye(4, dtype=np.float64)[None], n_frames, axis=0)
        for i in range(n_frames):
            true_poses[i, :3, 3] = [float(i), 0.3 * i, -0.2 * i]
        true_pts = rng.normal(size=(n_frames, h, w, 3)).astype(np.float32)

        class _FakePi3:
            def __init__(self) -> None:
                self.cache = {}
                self.calls = []

            def __call__(self, x, cam_only=False, store_cache=False, use_cache=False):
                ids = [int(round(float(x[0, k, 0, 0, 0]))) for k in range(x.shape[1])]
                self.calls.append((tuple(ids), cam_only, store_cache, use_cache))
                if store_cache:
                    assert not cam_only and not use_cache
                    tag = "A" if 0 in ids else "B"
                    self.cache = {"submap": tag, "kf_ids": tuple(ids)}
                elif use_cache:
                    assert cam_only and len(ids) == 1 and "submap" in self.cache
                    tag = self.cache["submap"]
                else:
                    raise AssertionError("Expected either store_cache or use_cache")

                poses_out = []
                pts_out = []
                for fid in ids:
                    p = true_poses[fid].copy()
                    pt = true_pts[fid].copy()
                    if tag == "B":
                        p[:3, :3] = q.T @ p[:3, :3]
                        p[:3, 3] = (q.T @ (p[:3, 3] - t_true)) / s_true
                        pt = np.einsum("ij,hwj->hwi", q.T, (pt - t_true)) / s_true
                    poses_out.append(p)
                    pts_out.append(pt)
                out = {"camera_poses": torch.from_numpy(np.stack(poses_out, axis=0)).unsqueeze(0).float()}
                if not cam_only:
                    out["points"] = torch.from_numpy(np.stack(pts_out, axis=0)).unsqueeze(0).float()
                    out["conf"] = torch.ones((1, len(ids), h, w, 1), dtype=torch.float32) * 5.0
                return out

        fake = _FakePi3()
        cpu = torch.device("cpu")
        out_a = _reconstruct_kfs_and_track_nonkfs(fake, imgs, kf_indices=[0, 2], nonkf_indices=[1], device=cpu)
        self.assertEqual(fake.cache, {})  # cache cleared after Submap A
        out_b = _reconstruct_kfs_and_track_nonkfs(fake, imgs, kf_indices=[2, 4], nonkf_indices=[3, 5], device=cpu)
        self.assertEqual(fake.cache, {})  # cache cleared after Submap B

        self.assertEqual(fake.calls[0], ((0, 2), False, True, False))
        self.assertEqual(fake.calls[1], ((1,), True, False, True))
        self.assertEqual(fake.calls[2], ((2, 4), False, True, False))
        self.assertEqual(fake.calls[3], ((3,), True, False, True))
        self.assertEqual(fake.calls[4], ((5,), True, False, True))

        s_est, r_est, t_est, rmse = _estimate_bridge_sim3(
            out_a["kf_pts"], out_a["kf_conf"], [0, 2],
            out_b["kf_pts"], out_b["kf_conf"], [2, 4],
            bridge_ids=[2], align_sim3_fn=align_sim3_umeyama, stride=2,
        )
        self.assertAlmostEqual(s_est, s_true, places=4)
        self.assertLess(rmse, 1e-4)

        b_keys = sorted(out_b["all_poses_map"].keys())
        b_arr = np.stack([out_b["all_poses_map"][i] for i in b_keys], axis=0)
        b_in_a = apply_sim3_to_poses(b_arr, s_est, r_est, t_est)
        b_map = {orig: b_in_a[loc] for loc, orig in enumerate(b_keys)}
        full = assemble_full_sequence_poses(n_frames, out_a["all_poses_map"], b_map, bridge_ids=[2])
        self.assertTrue(np.allclose(full, true_poses, atol=1e-4))

    def test_validate_full_sequence_inputs_rejects_truncated_95_frames(self) -> None:
        k95 = [f"f{i:03d}" for i in range(95)]
        arr95 = np.array(k95)
        with self.assertRaises(ValueError):
            validate_full_sequence_inputs(k95, arr95, arr95, np.zeros((95, 3)), np.eye(95), np.eye(95), expected_n_frames=96)


if __name__ == "__main__":
    unittest.main()
