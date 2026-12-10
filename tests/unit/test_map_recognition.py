"""Unit tests for F-11C online map/room recognition and out-of-map detection."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from src.kf_select.map_recognition import compute_binary_roc_auc, score_query_against_key_banks
from src.kf_select.run_map_recognition_gpu0 import (
    _extract_l31_frame_keys,
    allocate_submap_kf_budgets,
    split_map_pool_and_heldout_queries,
)


class TestMapRecognitionUnit(unittest.TestCase):
    def test_roc_auc_with_ties(self) -> None:
        scores = [0.5, 0.5, 0.5, 0.5]
        labels = [True, True, False, False]
        self.assertAlmostEqual(compute_binary_roc_auc(scores, labels), 0.5, places=6)

    def test_invalid_inputs_raise(self) -> None:
        bank = {"A": np.ones((2, 3, 4), dtype=np.float32)}
        with self.assertRaises(ValueError):
            score_query_against_key_banks(np.ones((2, 5), dtype=np.float32), bank)
        with self.assertRaises(ValueError):
            score_query_against_key_banks(np.ones((2, 4), dtype=np.float32), {})
        with self.assertRaises(ValueError):
            compute_binary_roc_auc([0.1, 0.2], [True, True])

    def test_map_pool_and_heldout_queries_strictly_disjoint(self) -> None:
        mp, hq = split_map_pool_and_heldout_queries(96)
        self.assertEqual(len(mp), 48)
        self.assertEqual(len(hq), 48)
        self.assertTrue(set(mp).isdisjoint(set(hq)))
        self.assertEqual(sorted(mp + hq), list(range(96)))

    def test_allocate_submap_kf_budgets_guarantees_nonempty_banks_on_imbalanced_split(self) -> None:
        # 87:1 imbalanced split with 8 bridges and k_total=24 -> both submaps must get >=1 non-bridge KF
        ka, kb = allocate_submap_kf_budgets(n_a_only=87, n_b_only=1, n_bridge=8, k_total=24)
        self.assertGreaterEqual(ka - 8, 1)
        self.assertGreaterEqual(kb - 8, 1)
        self.assertEqual((ka - 8) + (kb - 8) + 8, 24)

        with self.assertRaises(ValueError):
            allocate_submap_kf_budgets(n_a_only=10, n_b_only=10, n_bridge=8, k_total=9)
        with self.assertRaises(ValueError):
            allocate_submap_kf_budgets(n_a_only=10, n_b_only=0, n_bridge=8, k_total=16)

    def test_zero_head_or_zero_dim_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_query_against_key_banks(np.zeros((0, 4), dtype=np.float32), {"A": np.zeros((0, 2, 4), dtype=np.float32)})
        with self.assertRaises(ValueError):
            score_query_against_key_banks(np.zeros((2, 0), dtype=np.float32), {"A": np.zeros((2, 2, 0), dtype=np.float32)})

    def test_extract_l31_frame_keys_equivalence_cache_isolation_and_hook_cleanup(self) -> None:
        torch.manual_seed(5)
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
                self.calls.append((int(imgs.shape[1]), cam_only, store_cache, use_cache))
                if self.should_fail:
                    raise RuntimeError("simulated forward error")
                n = imgs.shape[1]
                x = torch.randn(1, n * tpf, dim)
                if use_cache:
                    assert "tag" in self.cache
                    x = x + self.cache["offset"]
                xpos = torch.full((1, h_heads, n * tpf, head_dim), 1.25)
                _ = self.decoder[0](x, xpos=xpos)
                if store_cache:
                    self.cache = {"tag": f"n{n}", "offset": torch.tensor(0.5)}
                return {"camera_poses": torch.zeros(1, n, 4, 4)}

        m = _FakePi3()
        cpu = torch.device("cpu")
        imgs_kf = torch.zeros(1, 3, 3, 14, 14)
        got_kf = _extract_l31_frame_keys(m, imgs_kf, cpu, store_cache=True, use_cache=False, layer_idx=0)
        # Verify exact match against attn's own K tensor
        ref_k = m.decoder[0].attn.last_k[0].float().reshape(h_heads, 3, tpf, head_dim)[:, :, patch_start:, :].mean(dim=2)
        ref_k = torch.nn.functional.normalize(ref_k, dim=-1, eps=1e-8).numpy()
        self.assertTrue(np.allclose(got_kf, ref_k, atol=1e-5))
        self.assertEqual(m.cache["tag"], "n3")

        # Query with use_cache=True must NOT mutate stored cache
        cache_before = dict(m.cache)
        _ = _extract_l31_frame_keys(m, torch.zeros(1, 1, 3, 14, 14), cpu, store_cache=False, use_cache=True, layer_idx=0)
        self.assertEqual(m.cache["tag"], cache_before["tag"])

        # Solo query (use_cache=False) works even when cache is empty
        m.cache = {}
        _ = _extract_l31_frame_keys(m, torch.zeros(1, 1, 3, 14, 14), cpu, store_cache=False, use_cache=False, layer_idx=0)
        self.assertEqual(m.calls, [(3, True, True, False), (1, True, False, True), (1, True, False, False)])

        # Exception during forward must still remove pre-hook
        m.should_fail = True
        with self.assertRaises(RuntimeError):
            _extract_l31_frame_keys(m, torch.zeros(1, 1, 3, 14, 14), cpu, store_cache=False, use_cache=False, layer_idx=0)
        self.assertEqual(len(m.decoder[0]._forward_pre_hooks), 0)


if __name__ == "__main__":
    unittest.main()
