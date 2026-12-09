"""Chunked exact frame-to-frame attention mass and K-summary probe for Pi3 global layers.

Design guarantees:
- Read-only forward pre-hook on odd decoder blocks (1, 3, ..., 35): does NOT mutate
  hidden states, qkv weights, or SDPA outputs, guaranteeing k=0 numerical equivalence.
- Exact softmax over all N * T keys, chunked along query tokens to stay < 1 GB VRAM
  even at N=96 frames (~75k tokens).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


@torch.no_grad()
def compute_frame_k_cosine(
    k: torch.Tensor,
    num_frames: int,
    tokens_per_frame: int,
    patch_start_idx: int = 5,
) -> np.ndarray:
    """Compute (N, N) frame-averaged patch-token Key cosine similarity (head-averaged)."""
    # k: (1, H, N*T, D)
    _, num_heads, total_tokens, head_dim = k.shape
    if total_tokens != num_frames * tokens_per_frame:
        raise ValueError(
            f"Expected {num_frames * tokens_per_frame} tokens, got {total_tokens}"
        )
    k_frames = k[0].float().reshape(num_heads, num_frames, tokens_per_frame, head_dim)
    k_patch = k_frames[:, :, patch_start_idx:, :]  # (H, N, T_p, D)
    k_mean = k_patch.mean(dim=2)  # (H, N, D)
    k_norm = torch.nn.functional.normalize(k_mean, dim=-1, eps=1e-8)
    sim = torch.einsum("hnd,hmd->hnm", k_norm, k_norm).mean(dim=0)  # (N, N)
    return sim.float().cpu().numpy().astype(np.float32)


@torch.no_grad()
def compute_frame_attention_mass_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    num_frames: int,
    tokens_per_frame: int,
    scale: float,
    patch_start_idx: int = 5,
    q_chunk_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact (N, N) head-averaged frame-to-frame attention mass matrices.

    Returns:
        attn_mass_all: (N, N) float32, mean over all tokens in frame i of total
            attention mass assigned to all tokens in frame j (rows sum to 1.0).
        attn_mass_patch: (N, N) float32, mean over patch tokens (patch_start_idx:)
            in frame i of total attention mass assigned to patch tokens in frame j
            (computed under the full exact softmax over all N*T keys).
    """
    # q, k: (1, H, N*T, D)
    _, num_heads, total_tokens, _ = q.shape
    if total_tokens != num_frames * tokens_per_frame:
        raise ValueError(
            f"Expected {num_frames * tokens_per_frame} tokens, got {total_tokens}"
        )

    device = q.device
    q_s = (q[0] * scale).to(torch.bfloat16 if device.type == "cuda" else torch.float32)
    k_t = k[0].transpose(-2, -1).to(q_s.dtype)  # (H, D, N*T)

    mass_all = torch.zeros((num_frames, num_frames), dtype=torch.float32, device=device)
    mass_patch = torch.zeros((num_frames, num_frames), dtype=torch.float32, device=device)

    n_patch = max(tokens_per_frame - patch_start_idx, 1)

    for fi in range(num_frames):
        base = fi * tokens_per_frame
        acc_all = torch.zeros((num_frames,), dtype=torch.float32, device=device)
        acc_patch = torch.zeros((num_frames,), dtype=torch.float32, device=device)

        for offset in range(0, tokens_per_frame, q_chunk_size):
            end = min(offset + q_chunk_size, tokens_per_frame)
            q_chunk = q_s[:, base + offset : base + end, :]  # (H, C, D)
            logits = torch.matmul(q_chunk, k_t).float()  # (H, C, N*T)
            probs = torch.softmax(logits, dim=-1)  # exact softmax over all N*T keys
            probs_frames = probs.reshape(num_heads, end - offset, num_frames, tokens_per_frame)

            # All-token mass from this chunk to every frame j
            chunk_all = probs_frames.sum(dim=-1).mean(dim=0)  # (C, N)
            acc_all += chunk_all.sum(dim=0)

            # Patch-token query -> patch-token key mass
            p_start = max(patch_start_idx - offset, 0)
            if p_start < (end - offset):
                chunk_patch = probs_frames[:, p_start:, :, patch_start_idx:].sum(dim=-1).mean(dim=0)
                acc_patch += chunk_patch.sum(dim=0)

        mass_all[fi] = acc_all / float(tokens_per_frame)
        mass_patch[fi] = acc_patch / float(n_patch)

    return mass_all.cpu().numpy(), mass_patch.cpu().numpy()


@dataclass
class Pi3ProbeCollector:
    num_frames: int
    tokens_per_frame: int
    patch_start_idx: int = 5
    q_chunk_size: int = 128
    enabled: bool = True
    layer_indices: List[int] = field(default_factory=list)
    attn_mass_all: Dict[int, np.ndarray] = field(default_factory=dict)
    attn_mass_patch: Dict[int, np.ndarray] = field(default_factory=dict)
    k_cosine_patch: Dict[int, np.ndarray] = field(default_factory=dict)

    def clear(self) -> None:
        self.layer_indices.clear()
        self.attn_mass_all.clear()
        self.attn_mass_patch.clear()
        self.k_cosine_patch.clear()

    def stacked_arrays(self) -> Dict[str, np.ndarray]:
        ordered = sorted(self.layer_indices)
        return {
            "layer_indices": np.array(ordered, dtype=np.int32),
            "attn_mass_all": np.stack([self.attn_mass_all[i] for i in ordered], axis=0),
            "attn_mass_patch": np.stack([self.attn_mass_patch[i] for i in ordered], axis=0),
            "k_cosine_patch": np.stack([self.k_cosine_patch[i] for i in ordered], axis=0),
        }


def _build_layer_pre_hook(
    layer_idx: int,
    attn_mod: Any,
    collector: Pi3ProbeCollector,
):
    """Top-level hook factory binding (layer_idx, attn_mod) cleanly outside any loop."""

    @torch.no_grad()
    def _pre_hook(_module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        if not collector.enabled:
            return
        x = args[0]
        xpos = kwargs.get("xpos", args[2] if len(args) > 2 else None)
        bsz, seq_len, dim = x.shape
        if bsz != 1 or seq_len != collector.num_frames * collector.tokens_per_frame:
            return

        qkv = (
            attn_mod.qkv(x)
            .reshape(bsz, seq_len, 3, attn_mod.num_heads, dim // attn_mod.num_heads)
            .transpose(1, 3)
        )
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = attn_mod.q_norm(q).to(v.dtype)
        k = attn_mod.k_norm(k).to(v.dtype)
        if attn_mod.rope is not None and xpos is not None:
            q = attn_mod.rope(q, xpos)
            k = attn_mod.rope(k, xpos)

        head_dim = dim // attn_mod.num_heads
        scale = float(getattr(attn_mod, "scale", head_dim**-0.5))

        m_all, m_patch = compute_frame_attention_mass_chunked(
            q=q,
            k=k,
            num_frames=collector.num_frames,
            tokens_per_frame=collector.tokens_per_frame,
            scale=scale,
            patch_start_idx=collector.patch_start_idx,
            q_chunk_size=collector.q_chunk_size,
        )
        k_cos = compute_frame_k_cosine(
            k=k,
            num_frames=collector.num_frames,
            tokens_per_frame=collector.tokens_per_frame,
            patch_start_idx=collector.patch_start_idx,
        )
        collector.layer_indices.append(layer_idx)
        collector.attn_mass_all[layer_idx] = m_all
        collector.attn_mass_patch[layer_idx] = m_patch
        collector.k_cosine_patch[layer_idx] = k_cos

    return _pre_hook


def attach_pi3_global_probes(
    model: Any,
    collector: Pi3ProbeCollector,
    global_layer_indices: Sequence[int] | None = None,
) -> List[Any]:
    """Attach read-only forward pre-hooks on global cross-frame decoder blocks of Pi3.

    Architecture reference (Pi3 commit fdebcb8, pi3/models/pi3.py::Pi3.decode):
    even decoder indices (0, 2, ..., 34) run frame-local self-attention (shape B*N, hw, C),
    while odd decoder indices (1, 3, ..., 35) run global cross-frame attention (shape B, N*hw, C).
    Pass `global_layer_indices` explicitly to override for other architectures.
    """
    target_indices = (
        set(global_layer_indices)
        if global_layer_indices is not None
        else {i for i in range(len(model.decoder)) if i % 2 == 1}
    )
    handles = []
    for layer_idx, blk in enumerate(model.decoder):
        if layer_idx not in target_indices:
            continue
        hook_fn = _build_layer_pre_hook(layer_idx, blk.attn, collector)
        handles.append(blk.attn.register_forward_pre_hook(hook_fn, with_kwargs=True))
    return handles
