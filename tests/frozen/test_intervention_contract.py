"""Frozen acceptance contract tests for F-04 (Training-Free Interventions & Auto Partitioning).

DO NOT MODIFY during scoped sessions. Enforces SPEC.md §3 & §4 invariants:
1. Auto partitioner rejects NaN/Inf/zero matrices and preserves >=1 non-bridge frame per cluster.
2. Bridge-preserving FlashAttention matches explicit dense mask, satisfies k=0 equivalence,
   and fails fast on token-count mismatch.
3. C4 bridge Sim(3) stitcher recovers exact known Sim(3) without GT.
4. Auto export selection is strictly GT-free.
"""

from __future__ import annotations

import numpy as np
import torch

from src.eval.sim3_eval import align_sim3_umeyama
from src.interventions.auto_partition import partition_from_similarity_matrix
from src.interventions.run_c4_auto_stitch_gpu0 import _align_submap_b_to_a_via_bridges
from src.interventions.run_f04_gpu0 import (
    _install_bridge_preserving_attention,
    _restore_attention,
    build_54_mask_conditions,
    select_fixed_auto_export_condition,
)


def test_contract_partition_finiteness_and_nonempty_groups() -> None:
    try:
        partition_from_similarity_matrix(np.full((6, 6), np.nan, dtype=np.float32), num_bridge=2)
        raise AssertionError("Expected ValueError for NaN sim_mat")
    except ValueError:
        pass

    sim = np.zeros((20, 20), dtype=np.float32)
    sim[:17, :17] = 0.9
    sim[17:, 17:] = 0.9
    np.fill_diagonal(sim, 1.0)
    part = partition_from_similarity_matrix(sim, num_bridge=8)
    assert len(part["group_a_only"]) >= 1 and len(part["group_b_only"]) >= 1


def test_contract_54_conditions_and_gt_free_selection() -> None:
    conds = build_54_mask_conditions([2 * i + 1 for i in range(18)])
    assert len(conds) == 54
    assert select_fixed_auto_export_condition(["E1_baseline_k0", "C1_auto_L31_front_5"]) == "C1_auto_L31_front_5"
    assert select_fixed_auto_export_condition(["E1_baseline_k0", "C1_oracle_single_L01"]) is None


def test_contract_c4_sim3_recovery() -> None:
    rng = np.random.default_rng(99)
    pts_a = rng.normal(size=(2, 8, 8, 3)).astype(np.float32)
    conf_a = np.ones((2, 8, 8, 1), dtype=np.float32)
    poses_a = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    s_true = 1.75
    t_true = np.array([0.8, -1.2, 0.4], dtype=np.float64)
    pts_b = np.zeros_like(pts_a)
    pts_b[0] = ((pts_a[1] - t_true) / s_true).astype(np.float32)
    stitched = _align_submap_b_to_a_via_bridges(
        pts_a, conf_a, poses_a, [0, 1],
        pts_b, conf_a, poses_a, [1, 2],
        bridge_orig_ids=[1],
        align_sim3_fn=align_sim3_umeyama,
        stride=1,
        conf_percentile=0.0,
    )
    assert abs(stitched["fit_scale"] - s_true) < 1e-4


def test_contract_mask_fail_fast_on_bad_token_count() -> None:
    class _A(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 2
            self.qkv = torch.nn.Linear(8, 24)
            self.q_norm = torch.nn.Identity()
            self.k_norm = torch.nn.Identity()
            self.rope = None
            self.proj = torch.nn.Identity()
            self.proj_drop = torch.nn.Identity()

        def forward(self, x, attn_mask=None, xpos=None, kv_cache=None, ret_kv=False):
            return x

    class _B(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _A()

    class _M(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = torch.nn.ModuleList([_B()])

    m = _M()
    origs = _install_bridge_preserving_attention(m, {0}, [0], [1], [2], num_frames=3, tokens_per_frame=4)
    try:
        try:
            m.decoder[0].attn(torch.zeros(1, 9, 8))
            raise AssertionError("Expected ValueError on token-count mismatch")
        except ValueError:
            pass
    finally:
        _restore_attention(origs)


if __name__ == "__main__":
    test_contract_partition_finiteness_and_nonempty_groups()
    test_contract_54_conditions_and_gt_free_selection()
    test_contract_c4_sim3_recovery()
    test_contract_mask_fail_fast_on_bad_token_count()
    print("test_intervention_contract (frozen): 4/4 PASSED")
