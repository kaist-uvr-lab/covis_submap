"""Frozen contract test for F-16: DINO-style joint 3-axis patch Key PCA and cross-room attention maps."""

from __future__ import annotations

import unittest
import numpy as np

from src.vis_pca.patch_pca import (
    compute_joint_patch_pca_rgb,
    compute_room_pca_separation,
    select_representative_apart1_frames,
)


class TestPatchPcaContract(unittest.TestCase):
    def test_joint_pca_rgb_shape_range_and_determinism(self) -> None:
        rng = np.random.default_rng(7)
        # 4 frames, 6x8 patch grid, 16-dim Key
        feats = rng.normal(size=(4, 6, 8, 16)).astype(np.float32)
        feats[:2] += 3.0
        feats[2:] -= 3.0

        rgb1, evr1 = compute_joint_patch_pca_rgb(feats)
        rgb2, evr2 = compute_joint_patch_pca_rgb(feats)

        self.assertEqual(rgb1.shape, (4, 6, 8, 3))
        self.assertEqual(evr1.shape, (3,))
        self.assertGreaterEqual(float(rgb1.min()), 0.0)
        self.assertLessEqual(float(rgb1.max()), 1.0)
        self.assertTrue(np.allclose(rgb1, rgb2, atol=1e-6))
        self.assertTrue(np.allclose(evr1, evr2, atol=1e-6))
        # Deterministic sign canonicalization & distinct rooms separated in PC1
        sep = compute_room_pca_separation(rgb1, room_labels=["living", "living", "dining", "dining"])
        self.assertGreater(sep["inter_room_l2"], sep["intra_room_l2"] * 2.0)

    def test_select_representative_frames_balanced(self) -> None:
        rooms = ["living"] * 10 + ["dining"] * 10
        is_bridge = np.zeros(20, dtype=bool)
        is_bridge[[8, 9, 10, 11]] = True
        picked = select_representative_apart1_frames(rooms, is_bridge, n_per_group=2)
        self.assertEqual(len(picked["living"]), 2)
        self.assertEqual(len(picked["bridge"]), 2)
        self.assertEqual(len(picked["dining"]), 2)
        all_idx = picked["living"] + picked["bridge"] + picked["dining"]
        self.assertEqual(len(set(all_idx)), 6)
        self.assertTrue(all(is_bridge[i] for i in picked["bridge"]))


if __name__ == "__main__":
    unittest.main()
