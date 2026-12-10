"""Unit tests for F-11D TUM longoffice front-10-KF unmapped viewpoint and pose-jump detection."""

from __future__ import annotations

import json
import unittest
import numpy as np
import torch

from src.eval.sim3_eval import align_sim3_umeyama
from src.kf_select.run_tum_front10_gpu0 import (
    _extract_l31_and_poses,
    aggregate_trajectory_segments,
    compute_max_view_alignment_to_kfs,
    run_front_kf_tracking_eval,
    summarize_front_vs_unmapped_detection,
)


class TestTumUnmappedDetectUnit(unittest.TestCase):
    def test_gt_covis_unmapped_auc_and_invalid_shapes(self) -> None:
        l31 = np.array([0.90, 0.85, 0.40, 0.30], dtype=np.float64)
        err = np.array([2.0, 3.0, 30.0, 50.0], dtype=np.float64)
        ang = np.array([5.0, 15.0, 80.0, 140.0], dtype=np.float64)
        cov = np.array([0.60, 0.40, 0.01, 0.00], dtype=np.float64)
        s = summarize_front_vs_unmapped_detection(l31, err, ang, gt_covis_max=cov)
        self.assertAlmostEqual(s["auc_detect_unmapped_gt_covis"], 1.0, places=5)
        self.assertGreater(s["spearman_l31_vs_gt_covis"], 0.8)

        with self.assertRaises(ValueError):
            compute_max_view_alignment_to_kfs(np.zeros((2, 3, 4)), np.zeros((2, 4, 4)))
        with self.assertRaises(ValueError):
            summarize_front_vs_unmapped_detection(l31[:2], err, ang)

    def test_nan_inf_inputs_rejected_and_constant_arrays_strict_json(self) -> None:
        with self.assertRaises(ValueError):
            summarize_front_vs_unmapped_detection([0.9, 0.2, 0.1], [1.0, 30.0, float("nan")], [10.0, 80.0, 90.0])
        with self.assertRaises(ValueError):
            summarize_front_vs_unmapped_detection([0.9, 0.2, 0.1], [1.0, 30.0, 40.0], [10.0, 80.0, float("inf")])
        with self.assertRaises(ValueError):
            summarize_front_vs_unmapped_detection(
                [0.9, 0.2, 0.1], [1.0, 30.0, 40.0], [10.0, 80.0, 90.0], gt_covis_max=[0.5, float("nan"), 0.0]
            )

        const_out = summarize_front_vs_unmapped_detection(
            [0.5, 0.5, 0.5], [5.0, 5.0, 5.0], [20.0, 20.0, 20.0], gt_covis_max=[0.3, 0.3, 0.3]
        )
        self.assertIsNone(const_out["spearman_l31_vs_pose_err"])
        self.assertIsNone(const_out["spearman_l31_vs_view_angle"])
        self.assertIsNone(const_out["spearman_l31_vs_gt_covis"])
        # Must serialize cleanly with strict allow_nan=False
        dumped = json.dumps(const_out, allow_nan=False)
        self.assertIn("null", dumped)

    def test_empty_segment_for_large_n_init_kf_serializes_without_nan(self) -> None:
        rows = [
            {"frame_id": 35, "l31_k_cos": 0.4, "pose_err_cm": 50.0, "min_view_angle_deg": 80.0, "max_gt_covis_to_front10": 0.05},
            {"frame_id": 80, "l31_k_cos": 0.9, "pose_err_cm": 3.0, "min_view_angle_deg": 5.0, "max_gt_covis_to_front10": 0.70},
        ]
        segs = aggregate_trajectory_segments(rows)
        self.assertEqual(segs[0]["n_frames"], 0)
        self.assertIsNone(segs[0]["mean_l31_k"])
        dumped = json.dumps(segs, allow_nan=False)
        self.assertIn("null", dumped)

    def test_extract_l31_and_poses_and_full_front_kf_tracking_pipeline(self) -> None:
        torch.manual_seed(17)
        h_heads, head_dim, tpf, patch_start = 2, 4, 7, 2
        dim = h_heads * head_dim

        class _FakeAttn(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_heads = h_heads
                self.qkv = torch.nn.Linear(dim, 3 * dim, bias=False)
                self.k_norm = torch.nn.LayerNorm(head_dim)
                self.last_k = None

            def rope(self, k: torch.Tensor, xpos: torch.Tensor) -> torch.Tensor:
                return k * xpos

            def forward_w_cache(self, x: torch.Tensor, xpos: torch.Tensor) -> torch.Tensor:
                bsz, seq, d = x.shape
                qkv = self.qkv(x).reshape(bsz, seq, 3, self.num_heads, d // self.num_heads).transpose(1, 3)
                k = self.rope(self.k_norm(qkv[:, :, 1]), xpos)
                self.last_k = k.detach().clone()
                return x

        class _FakeBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm1 = torch.nn.LayerNorm(dim)
                self.attn = _FakeAttn()

            def forward(self, x: torch.Tensor, xpos: torch.Tensor = None) -> torch.Tensor:
                return self.attn.forward_w_cache(self.norm1(x), xpos=xpos)

        class _FakePi3(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_start_idx = patch_start
                self.decoder = torch.nn.ModuleList([_FakeBlock()])
                self.cache = {}
                self.calls = []
                self.should_fail = False

            def forward(self, imgs: torch.Tensor, cam_only: bool = False, store_cache: bool = False, use_cache: bool = False):
                ids = [int(round(float(imgs[0, k, 0, 0, 0]))) for k in range(imgs.shape[1])]
                self.calls.append((tuple(ids), cam_only, store_cache, use_cache))
                if self.should_fail:
                    raise RuntimeError("boom")
                n = imgs.shape[1]
                # Deterministic feature tensor varying across frame, token, and channel (non-zero after LayerNorm!)
                t_idx = torch.arange(tpf, dtype=torch.float32)[:, None]
                c_idx = torch.arange(dim, dtype=torch.float32)[None, :]
                x = torch.stack(
                    [torch.sin((fid + 1) * 0.7 + 0.3 * t_idx + 0.5 * c_idx) + 0.2 * c_idx for fid in ids], dim=0
                ).reshape(1, n * tpf, dim)
                xpos = 1.0 + 0.1 * torch.arange(head_dim, dtype=torch.float32).reshape(1, 1, 1, head_dim)
                _ = self.decoder[0](x, xpos=xpos)
                if store_cache:
                    self.cache = {"kf_ids": tuple(ids)}
                elif use_cache:
                    assert "kf_ids" in self.cache
                poses = torch.eye(4).unsqueeze(0).repeat(n, 1, 1)
                for loc, fid in enumerate(ids):
                    poses[loc, :3, 3] = torch.tensor([float(fid), 0.1 * fid, 0.0])
                return {"camera_poses": poses.unsqueeze(0)}

        n_total, n_kf = 14, 10
        imgs = torch.zeros(1, n_total, 3, 14, 14)
        for i in range(n_total):
            imgs[0, i, 0, :, :] = float(i)

        gt_c2w = np.repeat(np.eye(4, dtype=np.float64)[None], n_total, axis=0)
        for i in range(n_total):
            gt_c2w[i, :3, 3] = [float(i), 0.1 * i, 0.0]
        gt_covis = np.eye(n_total, dtype=np.float64)

        m = _FakePi3()
        cpu = torch.device("cpu")

        # 1. Verify _extract_l31_and_poses exact non-zero, frame-distinct K equivalence + hook cleanup on error
        got_k, got_p = _extract_l31_and_poses(m, imgs[:, :3], cpu, store_cache=True, use_cache=False, layer_idx=0)
        ref_k = m.decoder[0].attn.last_k[0].float().reshape(h_heads, 3, tpf, head_dim)[:, :, patch_start:, :].mean(dim=2)
        ref_k = torch.nn.functional.normalize(ref_k, dim=-1, eps=1e-8).numpy()
        self.assertGreater(float(np.linalg.norm(ref_k)), 1.0)
        self.assertFalse(np.allclose(ref_k[:, 0], ref_k[:, 1]))
        self.assertTrue(np.allclose(got_k, ref_k, atol=1e-5))
        self.assertEqual(got_p.shape, (3, 4, 4))

        # Boundary: n_kf == n_total - 1 (only 1 query) must be rejected before inference
        with self.assertRaises(ValueError):
            run_front_kf_tracking_eval(m, imgs, gt_c2w, gt_covis, n_kf=n_total - 1, device=cpu, align_sim3_fn=align_sim3_umeyama, layer_idx=0)

        m.should_fail = True
        with self.assertRaises(RuntimeError):
            _extract_l31_and_poses(m, imgs[:, :1], cpu, store_cache=False, use_cache=False, layer_idx=0)
        self.assertEqual(len(m.decoder[0]._forward_pre_hooks), 0)
        m.should_fail = False

        # 2. Verify full pipeline: 10 KFs -> store_cache, 4 queries -> individual use_cache, Sim(3) fit ONCE, GT-invariance
        m.calls.clear()
        sim3_calls = []

        def _counting_sim3(pred, gt):
            sim3_calls.append(int(pred.shape[0]))
            return align_sim3_umeyama(pred, gt)

        res1 = run_front_kf_tracking_eval(m, imgs, gt_c2w, gt_covis, n_kf=n_kf, device=cpu, align_sim3_fn=_counting_sim3, layer_idx=0)
        self.assertEqual(sim3_calls, [n_kf])
        self.assertEqual(m.calls[0], (tuple(range(n_kf)), True, True, False))
        self.assertEqual(m.calls[1:], [((fid,), True, False, True) for fid in range(n_kf, n_total)])
        self.assertEqual(m.cache, {})

        # Perturbing query GT poses must NOT change L31_K scores
        gt_perturbed = gt_c2w.copy()
        gt_perturbed[n_kf:, :3, 3] += 5.0
        res2 = run_front_kf_tracking_eval(m, imgs, gt_perturbed, gt_covis, n_kf=n_kf, device=cpu, align_sim3_fn=align_sim3_umeyama, layer_idx=0)
        scores1 = [r["l31_k_cos"] for r in res1["per_frame"]]
        scores2 = [r["l31_k_cos"] for r in res2["per_frame"]]
        self.assertEqual(scores1, scores2)
        _ = json.dumps(res1, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
