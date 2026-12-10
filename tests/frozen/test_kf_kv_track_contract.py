"""Frozen contract tests for F-11B: Non-KF KV-Cache Tracking -> Full-Sequence Global Sim(3) Evaluation."""

from __future__ import annotations

import unittest
import numpy as np


class TestKFKVTrackContract(unittest.TestCase):
    def test_transform_and_assemble_full_sequence_exact(self) -> None:
        from src.kf_select.run_kf_kv_track_gpu0 import (
            apply_sim3_to_poses,
            assemble_full_sequence_poses,
        )

        rng = np.random.default_rng(17)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        s = 2.0
        t = np.array([1.0, -2.0, 0.5], dtype=np.float64)

        # True global poses for 6 frames: submap A={0,1,2(br)}, submap B={2(br),3,4,5}
        # KFs A=[0,2], non-KFs A=[1]; KFs B=[2,4], non-KFs B=[3,5]
        true_poses = np.repeat(np.eye(4, dtype=np.float64)[None], 6, axis=0)
        for i in range(6):
            true_poses[i, :3, 3] = [float(i), 0.2 * i, -0.1 * i]

        # Build B-frame poses such that s * R @ pose_b + t == true_pose
        b_poses = {}
        for i in [2, 3, 4, 5]:
            p = np.eye(4, dtype=np.float64)
            p[:3, :3] = q.T @ true_poses[i, :3, :3]
            p[:3, 3] = (q.T @ (true_poses[i, :3, 3] - t)) / s
            b_poses[i] = p

        b_kf_arr = np.stack([b_poses[2], b_poses[4]], axis=0)
        b_nonkf_arr = np.stack([b_poses[3], b_poses[5]], axis=0)
        b_kf_in_a = apply_sim3_to_poses(b_kf_arr, s, q, t)
        b_nonkf_in_a = apply_sim3_to_poses(b_nonkf_arr, s, q, t)

        full = assemble_full_sequence_poses(
            n_frames=6,
            submap_a_poses={0: true_poses[0], 2: true_poses[2], 1: true_poses[1]},
            submap_b_poses_in_a={2: b_kf_in_a[0], 4: b_kf_in_a[1], 3: b_nonkf_in_a[0], 5: b_nonkf_in_a[1]},
            bridge_ids=[2],
        )
        self.assertEqual(full.shape, (6, 4, 4))
        self.assertTrue(np.allclose(full, true_poses, atol=1e-6))

    def test_assemble_missing_frame_raises(self) -> None:
        from src.kf_select.run_kf_kv_track_gpu0 import assemble_full_sequence_poses

        with self.assertRaises(ValueError):
            assemble_full_sequence_poses(
                n_frames=4,
                submap_a_poses={0: np.eye(4), 1: np.eye(4)},
                submap_b_poses_in_a={3: np.eye(4)},
                bridge_ids=[1],
            )


if __name__ == "__main__":
    unittest.main()
