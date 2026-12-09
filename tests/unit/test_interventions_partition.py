"""Unit tests for F-04 automatic weak-bridge partitioning, dense mask equivalence, C2 KV slicing, and C4 stitching."""

from __future__ import annotations

import numpy as np
import torch

from src.eval.sim3_eval import align_sim3_umeyama
from src.interventions.auto_partition import partition_from_similarity_matrix


def test_auto_partition_separates_two_blocks_and_finds_bridges() -> None:
    n = 10
    sim = np.full((n, n), 0.1, dtype=np.float32)
    sim[:5, :5] = 0.9
    sim[5:, 5:] = 0.9
    np.fill_diagonal(sim, 1.0)
    sim[4, 5] = sim[5, 4] = 0.75

    part = partition_from_similarity_matrix(sim, num_bridge=2, bridge_topk=1)
    c0, c1 = set(part["cluster_0"]), set(part["cluster_1"])
    assert {frozenset(c0), frozenset(c1)} == {frozenset(range(5)), frozenset(range(5, 10))}
    assert set(part["bridge"]) == {4, 5}
    assert len(part["group_a_only"]) == 4
    assert len(part["group_b_only"]) == 4


def test_auto_partition_handles_disconnected_unbalanced_and_zero_matrix() -> None:
    # Disconnected unbalanced 93 / 3 with num_bridge=8 must retain >=1 non-bridge frame per side
    n = 96
    sim = np.zeros((n, n), dtype=np.float32)
    sim[:93, :93] = 0.9
    sim[93:, 93:] = 0.9
    np.fill_diagonal(sim, 1.0)
    part = partition_from_similarity_matrix(sim, num_bridge=8)
    assert len(part["group_a_only"]) >= 1
    assert len(part["group_b_only"]) >= 1
    assert len(part["group_a_only"]) + len(part["group_b_only"]) + len(part["bridge"]) == n

    # NaN / Inf / bridge shape mismatch must raise ValueError
    for bad_sim, bad_br in [
        (np.full((6, 6), np.nan, dtype=np.float32), None),
        (np.full((6, 6), np.inf, dtype=np.float32), None),
        (sim, np.full((n, n), np.nan, dtype=np.float32)),
        (sim, np.ones((4, 4), dtype=np.float32)),
    ]:
        err = False
        try:
            partition_from_similarity_matrix(bad_sim, num_bridge=2, bridge_score_mat=bad_br)
        except ValueError:
            err = True
        assert err

    # Zero matrix must raise ValueError cleanly rather than returning empty group_b
    raised = False
    try:
        partition_from_similarity_matrix(np.zeros((8, 8), dtype=np.float32), num_bridge=2)
    except ValueError:
        raised = True
    assert raised


def test_c4_bridge_stitch_recovers_exact_sim3() -> None:
    from src.interventions.run_c4_auto_stitch_gpu0 import _align_submap_b_to_a_via_bridges

    rng = np.random.default_rng(7)
    h, w = 16, 16
    pts_a = rng.normal(size=(3, h, w, 3)).astype(np.float32)
    conf_a = np.ones((3, h, w, 1), dtype=np.float32)
    poses_a = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))

    s_true = 2.0
    ang = np.radians(40.0)
    r_true = np.array(
        [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    t_true = np.array([1.5, -2.0, 0.5], dtype=np.float64)

    pts_b = np.zeros_like(pts_a)
    pts_b[0] = ((pts_a[2] - t_true) @ r_true / s_true).astype(np.float32)
    pts_b[1:] = rng.normal(size=(2, h, w, 3)).astype(np.float32)
    conf_b = np.ones((3, h, w, 1), dtype=np.float32)
    poses_b = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))

    stitched = _align_submap_b_to_a_via_bridges(
        pts_a, conf_a, poses_a, [0, 1, 2],
        pts_b, conf_b, poses_b, [2, 3, 4],
        bridge_orig_ids=[2],
        align_sim3_fn=align_sim3_umeyama,
        stride=2,
        conf_percentile=0.0,
    )
    assert abs(stitched["fit_scale"] - s_true) < 1e-4
    assert np.allclose(stitched["pts_b_in_a"][0], pts_a[2], atol=1e-4)


def test_bridge_preserving_attention_matches_dense_mask_and_k0_equivalence() -> None:
    from src.interventions.run_f04_gpu0 import (
        _install_bridge_preserving_attention,
        _restore_attention,
        build_54_mask_conditions,
    )

    layers = [2 * i + 1 for i in range(18)]
    conds = build_54_mask_conditions(layers)
    assert len(conds) == 54 and len({c[0] for c in conds}) == 54

    torch.manual_seed(11)
    dim, num_heads, n_frames, t_per = 16, 2, 3, 4
    head_dim = dim // num_heads

    class _MockAttn(torch.nn.Module):
        def __init__(self, tag: float) -> None:
            super().__init__()
            self.tag = tag
            self.num_heads = num_heads
            self.qkv = torch.nn.Linear(dim, dim * 3)
            self.q_norm = torch.nn.LayerNorm(head_dim)
            self.k_norm = torch.nn.LayerNorm(head_dim)
            self.rope = None
            self.proj = torch.nn.Linear(dim, dim)
            self.proj_drop = torch.nn.Identity()

        def forward(self, x, attn_mask=None, xpos=None, kv_cache=None, ret_kv=False):
            if kv_cache is not None:
                out = torch.full_like(x, self.tag)
                return (out, kv_cache, ret_kv) if ret_kv else out
            bsz, seq, d = x.shape
            qkv = self.qkv(x).reshape(bsz, seq, 3, self.num_heads, d // self.num_heads).transpose(1, 3)
            q, k, v = self.q_norm(qkv[:, :, 0]), self.k_norm(qkv[:, :, 1]), qkv[:, :, 2]
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            out = self.proj(out.transpose(1, 2).reshape(bsz, seq, d))
            return (out, k, v) if ret_kv else out

    class _MockBlk(torch.nn.Module):
        def __init__(self, tag: float) -> None:
            super().__init__()
            self.attn = _MockAttn(tag)

    class _MockModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = torch.nn.ModuleList([_MockBlk(1.0), _MockBlk(2.0)])

    m = _MockModel().eval()
    x = torch.randn(1, n_frames * t_per, dim)

    # 1. k=0 equivalence (empty masked_layers leaves forward completely untouched)
    with torch.no_grad():
        y_plain = m.decoder[0].attn(x)
    origs0 = _install_bridge_preserving_attention(m, set(), [0], [1], [2], n_frames, t_per)
    with torch.no_grad():
        y_k0 = m.decoder[0].attn(x)
    _restore_attention(origs0)
    assert torch.allclose(y_plain, y_k0, atol=0.0)

    # 2. Exact match against explicit dense attention mask blocking frame 0 <-> frame 1 while frame 2 bridges both
    dense_mask = torch.zeros((1, 1, n_frames * t_per, n_frames * t_per), dtype=torch.float32)
    dense_mask[:, :, 0:t_per, t_per : 2 * t_per] = float("-inf")
    dense_mask[:, :, t_per : 2 * t_per, 0:t_per] = float("-inf")
    with torch.no_grad():
        y_dense_ref = m.decoder[0].attn(x, attn_mask=dense_mask)

    applied: set[int] = set()
    origs = _install_bridge_preserving_attention(
        m, {0, 1}, [0], [1], [2], n_frames, t_per, applied_layers=applied
    )
    try:
        with torch.no_grad():
            y_wrapped = m.decoder[0].attn(x)
            _ = m.decoder[1].attn(x)
        assert torch.allclose(y_wrapped, y_dense_ref, atol=1e-5)
        assert applied == {0, 1}

        # 3. Fail-fast: mismatched token count or kv_cache on an active masked layer MUST raise ValueError
        bad_seq_raised = False
        try:
            m.decoder[0].attn(torch.zeros(1, n_frames * t_per - 3, dim))
        except ValueError:
            bad_seq_raised = True
        assert bad_seq_raised

        bad_cache_raised = False
        try:
            m.decoder[0].attn(x, kv_cache="unexpected")
        except ValueError:
            bad_cache_raised = True
        assert bad_cache_raised
    finally:
        _restore_attention(origs)


def test_candidate2_bridge_kv_slicing_and_frame_reassembly() -> None:
    from src.interventions.run_f04_gpu0 import _run_candidate2_bridge_kv

    class _MockCachePi3(torch.nn.Module):
        def __init__(self, tokens_per_frame: int = 4) -> None:
            super().__init__()
            self.cache = {}
            self.t_per = tokens_per_frame
            self.seen_cache_lens: list[int] = []

        def forward(self, imgs, cam_only=True, store_cache=False, use_cache=False):
            n = imgs.shape[1]
            if store_cache:
                self.cache[1] = {
                    "k": torch.ones(1, 2, n * self.t_per, 8),
                    "v": torch.ones(1, 2, n * self.t_per, 8),
                }
            if use_cache:
                self.seen_cache_lens.append(int(self.cache[1]["k"].shape[2]))
            poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, n, 1, 1)
            # Encode input frame marker from imgs[:, :, 0, 0, 0] into pose translation x
            poses[0, :, 0, 3] = imgs[0, :, 0, 0, 0]
            return {"camera_poses": poses}

    imgs = torch.zeros(1, 5, 3, 2, 2)
    for i in range(5):
        imgs[0, i, 0, 0, 0] = float(i + 10)

    # bridge_only mode: cache sliced strictly to 1 bridge frame (4 tokens)
    m1 = _MockCachePi3(tokens_per_frame=4)
    out1 = _run_candidate2_bridge_kv(m1, imgs, [0, 1], [3, 4], [2], tokens_per_frame=4, kv_mode="bridge_only")
    assert m1.seen_cache_lens == [4]
    assert np.allclose(out1["camera_poses"][:, 0, 3], [10, 11, 12, 13, 14])

    # roomA_plus_bridge mode: full 3-frame cache (12 tokens)
    m2 = _MockCachePi3(tokens_per_frame=4)
    out2 = _run_candidate2_bridge_kv(m2, imgs, [0, 1], [3, 4], [2], tokens_per_frame=4, kv_mode="roomA_plus_bridge")
    assert m2.seen_cache_lens == [12]
    assert np.allclose(out2["camera_poses"][:, 0, 3], [10, 11, 12, 13, 14])

    # Empty group_b_idx must raise ValueError
    raised = False
    try:
        _run_candidate2_bridge_kv(m2, imgs, [0, 1], [], [2], tokens_per_frame=4, kv_mode="bridge_only")
    except ValueError:
        raised = True
    assert raised


def test_fixed_auto_export_selection_is_gt_free() -> None:
    from src.interventions.run_f04_gpu0 import select_fixed_auto_export_condition

    names_quick = ["E1_baseline_k0", "C1_auto_L31_all_18", "C1_auto_L31_front_5", "C1_auto_L31_back_5"]
    assert select_fixed_auto_export_condition(names_quick) == "C1_auto_L31_front_5"
    names_full54 = ["E1_baseline_k0", "C1_oracle_single_L01"]
    assert select_fixed_auto_export_condition(names_full54) is None


def test_visualize_3d_map_rejects_mismatched_keys() -> None:
    import tempfile
    from pathlib import Path
    from src.interventions.visualize_f04 import render_3d_map_comparison

    with tempfile.TemporaryDirectory(dir="D:/AI_Workspace/temp") as td:
        p = Path(td)
        gt_p, b_p, c_p = p / "gt.npz", p / "base.npz", p / "c4.npz"
        np.savez(gt_p, keys=np.array(["f0", "f1", "f2"]), c2w_poses=np.tile(np.eye(4), (3, 1, 1)), owned_rooms=np.array(["living", "living", "dining"]))
        np.savez(b_p, keys=np.array(["f0", "f2", "f1"]))  # same length, wrong order!
        np.savez(c_p, keys=np.array(["f0", "f1", "f2"]))
        raised = False
        try:
            render_3d_map_comparison(gt_p, b_p, c_p, p / "out.png")
        except ValueError:
            raised = True
        assert raised


if __name__ == "__main__":
    test_auto_partition_separates_two_blocks_and_finds_bridges()
    test_auto_partition_handles_disconnected_unbalanced_and_zero_matrix()
    test_c4_bridge_stitch_recovers_exact_sim3()
    test_bridge_preserving_attention_matches_dense_mask_and_k0_equivalence()
    test_candidate2_bridge_kv_slicing_and_frame_reassembly()
    test_fixed_auto_export_selection_is_gt_free()
    test_visualize_3d_map_rejects_mismatched_keys()
    print("test_interventions_partition: 7/7 PASSED")
