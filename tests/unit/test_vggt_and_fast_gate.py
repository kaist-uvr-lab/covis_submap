"""Unit tests for F-07 wide-margin gate and VGGT K-probe pre-hook."""

from __future__ import annotations

import numpy as np
import torch

from src.backbone_vggt.run_vggt_probe_gpu0 import _build_vggt_k_pre_hook
from src.backbone_vggt.wide_margin_gate import evaluate_wide_margin_gate


def test_wide_margin_gate_separates_modular_vs_open() -> None:
    n = 16
    k_mod = np.full((n, n), 0.35, dtype=np.float32)
    k_mod[:8, :8] = 0.85
    k_mod[8:, 8:] = 0.85
    np.fill_diagonal(k_mod, 1.0)
    a_mod = np.full((n, n), 0.006, dtype=np.float32)
    a_mod[:8, :8] = 0.014
    a_mod[8:, 8:] = 0.014

    r_split = evaluate_wide_margin_gate(k_mod, a_mod)
    assert r_split["should_split"] is True
    assert r_split["attn_cross_ratio"] < 0.5

    # Open space: moderate K contrast but high attention cross-ratio (>0.515) -> KEEP
    a_open = np.full((n, n), 0.008, dtype=np.float32)
    a_open[:8, :8] = 0.013
    a_open[8:, 8:] = 0.013
    r_keep = evaluate_wide_margin_gate(k_mod, a_open)
    assert r_keep["should_split"] is False


def test_vggt_k_pre_hook_extracts_symmetric_cosine_without_mutating_output() -> None:
    class _MockVGGTAttn(torch.nn.Module):
        def __init__(self, dim: int = 16, num_heads: int = 2) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.qkv = torch.nn.Linear(dim, dim * 3)
            self.k_norm = torch.nn.LayerNorm(dim // num_heads)
            self.rope = None

        def forward(self, x: torch.Tensor, pos=None) -> torch.Tensor:
            return x * 2.0

    torch.manual_seed(3)
    attn = _MockVGGTAttn().eval()
    x = torch.randn(1, 3 * 8, 16)
    with torch.no_grad():
        y_ref = attn(x, pos=None)

    out_k: dict[int, np.ndarray] = {}
    h = attn.register_forward_pre_hook(
        _build_vggt_k_pre_hook(7, attn, num_frames=3, tokens_per_frame=8, patch_start_idx=5, out_k_cos=out_k),
        with_kwargs=True,
    )
    with torch.no_grad():
        y_probed = attn(x, pos=None)
    h.remove()

    assert torch.allclose(y_ref, y_probed, atol=0.0)
    assert 7 in out_k and out_k[7].shape == (3, 3)
    assert np.allclose(out_k[7], out_k[7].T, atol=1e-6)
    assert np.allclose(np.diag(out_k[7]), np.ones(3), atol=1e-5)


def test_execute_gated_pass2_keep_vs_split_branching() -> None:
    from src.backbone_vggt.run_pi3_fast_pass_gpu0 import execute_gated_pass2

    class _MockPi3(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.call_lengths: list[int] = []

        def forward(self, imgs, cam_only=False):
            n = int(imgs.shape[1])
            self.call_lengths.append(n)
            poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, n, 1, 1)
            poses[0, :, 0, 3] = imgs[0, :, 0, 0, 0]
            return {
                "camera_poses": poses,
                "points": torch.zeros(1, n, 2, 2, 3),
                "conf": torch.ones(1, n, 2, 2, 1),
            }

    stitch_calls = 0

    def _mock_stitch(pts_a, conf_a, poses_a, idx_a, pts_b, conf_b, poses_b, idx_b, br, align_fn):
        nonlocal stitch_calls
        stitch_calls += 1
        return {"poses_b_in_a": poses_b, "pts_b_in_a": pts_b}

    imgs = torch.zeros(1, 5, 3, 2, 2)
    for i in range(5):
        imgs[0, i, 0, 0, 0] = float(i + 1)

    # 1. KEEP -> single call with all 5 frames, zero stitching
    m_keep = _MockPi3()
    method_k, poses_k = execute_gated_pass2(m_keep, imgs, {"should_split": False}, None, None, _mock_stitch)
    assert method_k == "Keep_E1"
    assert m_keep.call_lengths == [5]
    assert stitch_calls == 0
    assert np.allclose(poses_k[:, 0, 3], [1, 2, 3, 4, 5])

    # 2. SPLIT -> two submap calls (3 + 3 frames with 1 shared bridge), 1 stitch call
    m_split = _MockPi3()
    part = {"group_a_only": [0, 1], "group_b_only": [3, 4], "bridge": [2]}
    method_s, poses_s = execute_gated_pass2(m_split, imgs, {"should_split": True}, part, None, _mock_stitch)
    assert method_s == "Auto_C4"
    assert m_split.call_lengths == [3, 3]
    assert stitch_calls == 1
    assert np.allclose(poses_s[:, 0, 3], [1, 2, 3, 4, 5])


def test_load_vggt_checkpoint_checked_enforces_aggregator_keys() -> None:
    from src.backbone_vggt.run_vggt_probe_gpu0 import load_vggt_checkpoint_checked

    class _MockVGGT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.aggregator = torch.nn.Linear(4, 4)
            self.unused_head = torch.nn.Linear(4, 2)

    m = _MockVGGT()
    good_state = {f"module.{k}": v.clone() for k, v in m.state_dict().items()}
    stats = load_vggt_checkpoint_checked(m, {"model": good_state})
    assert stats["missing_keys_total"] == 0

    # Wrong prefix / missing aggregator weights MUST raise RuntimeError
    bad_state = {"wrong.aggregator.weight": torch.zeros(4, 4), "unused_head.weight": torch.zeros(2, 4)}
    raised = False
    try:
        load_vggt_checkpoint_checked(m, bad_state)
    except RuntimeError:
        raised = True
    assert raised


if __name__ == "__main__":
    test_wide_margin_gate_separates_modular_vs_open()
    test_vggt_k_pre_hook_extracts_symmetric_cosine_without_mutating_output()
    test_execute_gated_pass2_keep_vs_split_branching()
    test_load_vggt_checkpoint_checked_enforces_aggregator_keys()
    print("test_vggt_and_fast_gate: 4/4 PASSED")
