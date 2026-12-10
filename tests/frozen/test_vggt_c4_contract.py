"""Frozen contract tests for F-08: VGGT L22 Auto C4 Reconstruction."""

from __future__ import annotations

import unittest
import numpy as np
import torch


class TestVGGTC4Contract(unittest.TestCase):
    def test_w2c_to_c2w_exact_inversion(self) -> None:
        from src.backbone_vggt.run_vggt_c4_gpu0 import w2c_extrinsics_to_c2w

        rng = np.random.default_rng(7)
        n = 5
        w2c_3x4 = np.zeros((n, 3, 4), dtype=np.float64)
        for i in range(n):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q) < 0:
                q[:, 0] *= -1
            w2c_3x4[i, :3, :3] = q
            w2c_3x4[i, :3, 3] = rng.normal(size=3)

        c2w = w2c_extrinsics_to_c2w(w2c_3x4)
        self.assertEqual(c2w.shape, (n, 4, 4))
        for i in range(n):
            w2c_4x4 = np.eye(4, dtype=np.float64)
            w2c_4x4[:3, :4] = w2c_3x4[i]
            prod = w2c_4x4 @ c2w[i]
            self.assertTrue(np.allclose(prod, np.eye(4), atol=1e-6))

    def test_chunked_vggt_k_and_attn_matches_dense(self) -> None:
        from src.backbone_vggt.run_vggt_c4_gpu0 import compute_k_cosine_and_attn_mass_chunked

        torch.manual_seed(11)
        h, n, t, d = 4, 3, 8, 16
        patch_start = 2
        q = torch.randn(h, n * t, d)
        k = torch.randn(h, n * t, d)

        k_cos, attn_mass = compute_k_cosine_and_attn_mass_chunked(
            q, k, num_frames=n, tokens_per_frame=t, patch_start_idx=patch_start, q_chunk_size=5
        )
        self.assertEqual(k_cos.shape, (n, n))
        self.assertEqual(attn_mass.shape, (n, n))
        self.assertTrue(np.allclose(k_cos, k_cos.T, atol=1e-5))
        self.assertTrue(np.allclose(np.diag(k_cos), np.ones(n), atol=1e-5))
        self.assertTrue(np.all(attn_mass >= 0.0))

        # Verify against full dense softmax attention mass on patch tokens
        scale = d ** -0.5
        logits = torch.einsum("hid,hjd->hij", q, k) * scale
        probs = torch.softmax(logits, dim=-1)  # (H, N*T, N*T)
        probs_4d = probs.reshape(h, n, t, n, t)
        patch_probs = probs_4d[:, :, patch_start:, :, patch_start:]  # (H, N, P, N, P)
        expected_dir = patch_probs.sum(dim=-1).mean(dim=(0, 2)).numpy()  # (N, N)
        expected_sym = 0.5 * (expected_dir + expected_dir.T)
        self.assertLess(float(np.max(np.abs(attn_mass - expected_sym))), 1e-5)

    def test_bridge_sim3_stitch_exact_recovery(self) -> None:
        from src.backbone_vggt.run_vggt_c4_gpu0 import align_submap_b_to_a_via_bridges
        from src.eval.sim3_eval import align_sim3_umeyama

        rng = np.random.default_rng(19)
        h, w = 16, 16
        idx_a = [0, 1, 2, 3]
        idx_b = [2, 3, 4, 5]
        bridge = [2, 3]

        pts_a = rng.normal(size=(4, h, w, 3)).astype(np.float32)
        conf_a = np.ones((4, h, w, 1), dtype=np.float32)
        poses_a = np.repeat(np.eye(4, dtype=np.float64)[None], 4, axis=0)

        # Known Sim(3) from B -> A
        s_true = 1.75
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        t_true = np.array([0.8, -0.4, 1.2], dtype=np.float64)

        # Build B points so that s_true * R_true @ pts_b + t_true == pts_a on bridge frames
        pts_b = rng.normal(size=(4, h, w, 3)).astype(np.float32)
        for loc_b, loc_a in [(0, 2), (1, 3)]:
            pts_b[loc_b] = np.einsum("ij,hwj->hwi", q.T, (pts_a[loc_a] - t_true)) / s_true
        conf_b = np.ones((4, h, w, 1), dtype=np.float32)
        poses_b = np.repeat(np.eye(4, dtype=np.float64)[None], 4, axis=0)

        res = align_submap_b_to_a_via_bridges(
            pts_a=pts_a,
            conf_a=conf_a,
            poses_a=poses_a,
            idx_a=idx_a,
            pts_b=pts_b,
            conf_b=conf_b,
            poses_b=poses_b,
            idx_b=idx_b,
            bridge_orig_ids=bridge,
            align_sim3_fn=align_sim3_umeyama,
            stride=2,
            conf_percentile=50.0,
        )
        self.assertAlmostEqual(res["fit_scale"], s_true, places=4)
        self.assertLess(res["fit_bridge_inlier_rmse"], 1e-4)
        self.assertTrue(np.allclose(res["pts_b_in_a"][0], pts_a[2], atol=1e-4))
        self.assertTrue(np.allclose(res["pts_b_in_a"][1], pts_a[3], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
