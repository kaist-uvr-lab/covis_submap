"""Unit tests for chunked exact attention mass and K-summary probe."""

from __future__ import annotations

import numpy as np
import torch

from src.pi3_probe.probe_core import (
    Pi3ProbeCollector,
    attach_pi3_global_probes,
    compute_frame_attention_mass_chunked,
    compute_frame_k_cosine,
)


def test_chunked_attention_mass_matches_dense_softmax() -> None:
    torch.manual_seed(0)
    num_frames = 4
    tokens_per_frame = 12
    patch_start = 5
    num_heads = 3
    head_dim = 8
    scale = head_dim**-0.5

    q = torch.randn(1, num_heads, num_frames * tokens_per_frame, head_dim)
    k = torch.randn(1, num_heads, num_frames * tokens_per_frame, head_dim)

    m_all, m_patch = compute_frame_attention_mass_chunked(
        q, k, num_frames, tokens_per_frame, scale=scale, patch_start_idx=patch_start, q_chunk_size=5
    )

    # Naive dense reference
    logits = torch.matmul(q[0] * scale, k[0].transpose(-2, -1))
    probs = torch.softmax(logits, dim=-1)  # (H, N*T, N*T)
    p4 = probs.reshape(num_heads, num_frames, tokens_per_frame, num_frames, tokens_per_frame)

    ref_all = p4.sum(dim=-1).mean(dim=(0, 2)).numpy()
    ref_patch = p4[:, :, patch_start:, :, patch_start:].sum(dim=-1).mean(dim=(0, 2)).numpy()

    assert m_all.shape == (num_frames, num_frames)
    assert np.allclose(m_all, ref_all, atol=1e-5)
    assert np.allclose(m_patch, ref_patch, atol=1e-5)
    assert np.allclose(m_all.sum(axis=1), np.ones(num_frames), atol=1e-5)


def test_frame_k_cosine_properties() -> None:
    torch.manual_seed(1)
    num_frames = 5
    tokens_per_frame = 10
    k = torch.randn(1, 4, num_frames * tokens_per_frame, 16)
    sim = compute_frame_k_cosine(k, num_frames, tokens_per_frame, patch_start_idx=5)
    assert sim.shape == (num_frames, num_frames)
    assert np.allclose(sim, sim.T, atol=1e-6)
    assert np.allclose(np.diag(sim), np.ones(num_frames), atol=1e-5)
    assert float(sim.min()) >= -1.0001 and float(sim.max()) <= 1.0001


class _MockFlashAttentionRope(torch.nn.Module):
    def __init__(self, dim: int = 16, num_heads: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = torch.nn.Linear(dim, dim * 3)
        self.q_norm = torch.nn.LayerNorm(head_dim)
        self.k_norm = torch.nn.LayerNorm(head_dim)
        self.rope = None

    def forward(self, x: torch.Tensor, xpos=None, attn_mask=None) -> torch.Tensor:
        return x * 1.0


class _MockBlock(torch.nn.Module):
    def __init__(self, dim: int = 16, num_heads: int = 2) -> None:
        super().__init__()
        self.attn = _MockFlashAttentionRope(dim=dim, num_heads=num_heads)

    def forward(self, x: torch.Tensor, xpos=None) -> torch.Tensor:
        return self.attn(x, xpos=xpos)


class _MockPi3(torch.nn.Module):
    def __init__(self, depth: int = 6, dim: int = 16) -> None:
        super().__init__()
        self.decoder = torch.nn.ModuleList([_MockBlock(dim=dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.decoder:
            x = blk(x, xpos=None)
        return x


def test_attach_pi3_global_probes_mock_model_equivalence_and_distinct_layers() -> None:
    torch.manual_seed(42)
    model = _MockPi3(depth=6, dim=16).eval()
    num_frames, tokens_per_frame = 3, 8
    x = torch.randn(1, num_frames * tokens_per_frame, 16)

    with torch.no_grad():
        y_plain = model(x)

    collector = Pi3ProbeCollector(
        num_frames=num_frames,
        tokens_per_frame=tokens_per_frame,
        patch_start_idx=5,
        q_chunk_size=4,
    )
    handles = attach_pi3_global_probes(model, collector)
    with torch.no_grad():
        y_probed = model(x)
    for h in handles:
        h.remove()

    assert torch.allclose(y_plain, y_probed, atol=0.0)
    stacked = collector.stacked_arrays()
    assert stacked["layer_indices"].tolist() == [1, 3, 5]
    assert stacked["attn_mass_all"].shape == (3, num_frames, num_frames)
    assert not np.allclose(stacked["k_cosine_patch"][0], stacked["k_cosine_patch"][2])


def test_roc_auc_binary_edge_cases() -> None:
    from src.pi3_probe.eval_e1_probe import _roc_auc_binary

    assert abs(_roc_auc_binary(np.array([0.9, 0.8, 0.2, 0.1]), np.array([True, True, False, False])) - 1.0) < 1e-9
    assert abs(_roc_auc_binary(np.array([0.1, 0.2, 0.8, 0.9]), np.array([True, True, False, False])) - 0.0) < 1e-9
    assert abs(_roc_auc_binary(np.array([0.5, 0.5, 0.5, 0.5]), np.array([True, True, False, False])) - 0.5) < 1e-9
    assert abs(_roc_auc_binary(np.array([0.5, 0.8]), np.array([True, True])) - 0.5) < 1e-9


if __name__ == "__main__":
    test_chunked_attention_mass_matches_dense_softmax()
    test_frame_k_cosine_properties()
    test_attach_pi3_global_probes_mock_model_equivalence_and_distinct_layers()
    test_roc_auc_binary_edge_cases()
    print("test_pi3_probe: 4/4 PASSED")

