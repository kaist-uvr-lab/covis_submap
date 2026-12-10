"""Unit tests for F-16 patch-level Key 3-axis PCA and cross-room attention visualization."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from src.vis_pca.patch_pca import (
    compute_joint_patch_pca_rgb,
    compute_room_pca_separation,
    select_representative_apart1_frames,
)
from src.vis_pca.render_patch_pca_figure import _align_vggt_to_pi3_indices
from src.vis_pca.run_f16_patch_pca_gpu0 import (
    _extract_vggt_patch_keys_and_attn,
    compute_patch_cross_room_attention,
)


class _DummyVggtAttn(torch.nn.Module):
    def __init__(self, dim: int = 8, num_heads: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = torch.nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = torch.nn.Identity()
        self.k_norm = torch.nn.Identity()
        self.rope = None
        self.scale = (dim // num_heads) ** -0.5

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        return x


class _DummyVggtBlock(torch.nn.Module):
    def __init__(self, dim: int = 8, num_heads: int = 2) -> None:
        super().__init__()
        self.attn = _DummyVggtAttn(dim=dim, num_heads=num_heads)


class _DummyVggtAggregator(torch.nn.Module):
    def __init__(self, n_blocks: int = 2, patch_start_idx: int = 1, dim: int = 8) -> None:
        super().__init__()
        self.patch_start_idx = patch_start_idx
        self.dim = dim
        self.global_blocks = torch.nn.ModuleList([_DummyVggtBlock(dim=dim) for _ in range(n_blocks)])

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        _, n_frames, _, h, w = imgs.shape
        tpf = self.patch_start_idx + (h // 14) * (w // 14)
        x = torch.randn((1, n_frames * tpf, self.dim), dtype=torch.float32, device=imgs.device)
        for blk in self.global_blocks:
            x = blk.attn(x)
        return x


class _DummyVggtModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.aggregator = _DummyVggtAggregator()


class TestPatchPcaUnit(unittest.TestCase):
    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            compute_joint_patch_pca_rgb(np.zeros((4, 6, 8)))  # 3D instead of 4D
        with self.assertRaises(ValueError):
            compute_joint_patch_pca_rgb(np.zeros((4, 6, 8, 2)))  # D < 3
        bad = np.zeros((2, 2, 2, 4), dtype=np.float32)
        bad[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            compute_joint_patch_pca_rgb(bad)
        with self.assertRaises(ValueError):
            compute_joint_patch_pca_rgb(np.zeros((2, 2, 2, 4)), clip_percentile=50.0)

    def test_constant_features_safe(self) -> None:
        rgb, evr = compute_joint_patch_pca_rgb(np.ones((2, 3, 4, 8), dtype=np.float32))
        self.assertEqual(rgb.shape, (2, 3, 4, 3))
        self.assertTrue(np.allclose(rgb, 0.5))
        self.assertTrue(np.allclose(evr, 0.0))

    def test_fewer_than_three_patches_padded_safely(self) -> None:
        feats = np.arange(6, dtype=np.float64).reshape(1, 1, 2, 3)
        rgb, evr = compute_joint_patch_pca_rgb(feats)
        self.assertEqual(rgb.shape, (1, 1, 2, 3))
        self.assertEqual(evr.shape, (3,))
        self.assertTrue(np.allclose(rgb[..., 2], 0.5))
        self.assertAlmostEqual(float(evr[2]), 0.0)

    def test_cross_room_attention_highlights_matching_patch(self) -> None:
        # 4 frames (2 living, 2 dining), patch_start_idx=1, 2x2 patches (tpf=5)
        n_frames, hp, wp, pstart = 4, 2, 2, 1
        tpf = pstart + hp * wp
        h, d = 2, 8
        q = torch.zeros((h, n_frames * tpf, d), dtype=torch.float32)
        k = torch.zeros((h, n_frames * tpf, d), dtype=torch.float32)
        # Make patch (0,0) of frame 0 (living) strongly match dining frame 2 patches
        q[:, pstart + 0, 0] = 10.0
        k[:, 2 * tpf + pstart : 3 * tpf, 0] = 10.0
        # Make other patches of frame 0 match living frame 1
        q[:, pstart + 1 : tpf, 1] = 10.0
        k[:, 1 * tpf + pstart : 2 * tpf, 1] = 10.0

        maps = compute_patch_cross_room_attention(
            q=q,
            k=k,
            selected_indices=[0],
            room_labels=["living", "living", "dining", "dining"],
            is_bridge=np.array([False, False, False, False]),
            num_frames=n_frames,
            tokens_per_frame=tpf,
            patch_start_idx=pstart,
            hp=hp,
            wp=wp,
            scale=1.0,
        )
        self.assertEqual(maps.shape, (1, 2, 2))
        self.assertGreater(float(maps[0, 0, 0]), float(maps[0, 0, 1]) + 0.5)

    def test_room_separation_and_selector_errors(self) -> None:
        with self.assertRaises(ValueError):
            compute_room_pca_separation(np.zeros((2, 2, 2, 3)), ["living", "living"])
        with self.assertRaises(ValueError):
            select_representative_apart1_frames(["living", "dining"], [False, False], n_per_group=2)

    def test_vggt_extractor_captures_keys_and_cross_room_attn(self) -> None:
        model = _DummyVggtModel()
        imgs = torch.zeros((1, 4, 3, 28, 28), dtype=torch.float32)
        cap_k, cross_attn = _extract_vggt_patch_keys_and_attn(
            model=model,
            imgs_gpu=imgs,
            layers=[0, 1],
            selected_indices=[0, 2],
            room_labels=["living", "living", "dining", "dining"],
            is_bridge=np.array([False, False, False, False]),
            device=torch.device("cpu"),
        )
        self.assertEqual(set(cap_k.keys()), {0, 1})
        self.assertEqual(cap_k[0].shape, (4, 2, 2, 8))
        self.assertEqual(cap_k[1].shape, (4, 2, 2, 8))
        self.assertEqual(cross_attn.shape, (2, 2, 2))
        self.assertTrue(np.all(np.isfinite(cross_attn)))

    def test_align_vggt_to_pi3_indices_reorders_and_rejects_mismatch(self) -> None:
        pi3_idx = np.array([9, 86, 32])
        vg_idx = np.array([32, 9, 86])
        arr = np.array([320, 90, 860])
        (aligned,) = _align_vggt_to_pi3_indices(pi3_idx, vg_idx, arr)
        self.assertTrue(np.array_equal(aligned, np.array([90, 860, 320])))
        with self.assertRaises(ValueError):
            _align_vggt_to_pi3_indices(pi3_idx, np.array([9, 86, 99]), arr)


if __name__ == "__main__":
    unittest.main()
