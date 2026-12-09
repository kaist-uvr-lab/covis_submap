"""GPU0 probe for official VGGT (24 global_blocks) on Apart-1 96 frames.

Verifies whether our core finding #2 (training-free deep-layer K_cosine covisibility
beating XFeat/SALAD) generalizes from Pi3 to VGGT.
Runs inside docker image `inference-hub/submap-baselines:0.1.0` on physical GPU 0 (:ro mounts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image


def load_vggt_checkpoint_checked(model: Any, raw_ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Load VGGT state_dict and assert zero missing `aggregator.` backbone keys."""
    state = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint state_dict is empty or invalid.")
    if all(isinstance(k, str) and k.startswith("module.") for k in state.keys()):
        state = {k[len("module.") :]: v for k, v in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    missing_agg = [k for k in incompatible.missing_keys if k.startswith("aggregator.")]
    if missing_agg:
        raise RuntimeError(
            f"VGGT checkpoint failed to load {len(missing_agg)} aggregator backbone keys "
            f"(first 5: {missing_agg[:5]})."
        )
    return {
        "missing_keys_total": len(incompatible.missing_keys),
        "unexpected_keys_total": len(incompatible.unexpected_keys),
    }


def _build_vggt_k_pre_hook(
    layer_idx: int,
    attn_mod: Any,
    num_frames: int,
    tokens_per_frame: int,
    patch_start_idx: int,
    out_k_cos: Dict[int, np.ndarray],
):
    """Read-only pre-hook on VGGT aggregator.global_blocks[i].attn extracting frame-averaged K_cosine."""

    @torch.no_grad()
    def _pre_hook(_module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        x = args[0]
        pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
        bsz, seq_len, dim = x.shape
        if bsz != 1 or seq_len != num_frames * tokens_per_frame:
            return
        num_heads = attn_mod.num_heads
        head_dim = dim // num_heads
        qkv = attn_mod.qkv(x).reshape(bsz, seq_len, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        _, k, _ = qkv.unbind(0)
        k = attn_mod.k_norm(k)
        if attn_mod.rope is not None and pos is not None:
            k = attn_mod.rope(k, pos)
        k_frames = k[0].float().reshape(num_heads, num_frames, tokens_per_frame, head_dim)
        k_patch = k_frames[:, :, patch_start_idx:, :]
        k_mean = k_patch.mean(dim=2)  # (H, N, D)
        k_norm = torch.nn.functional.normalize(k_mean, dim=-1, eps=1e-8)
        sim = torch.einsum("hnd,hmd->hnm", k_norm, k_norm).mean(dim=0)
        out_k_cos[layer_idx] = sim.float().cpu().numpy().astype(np.float32)

    return _pre_hook


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1/combined/images")
    parser.add_argument("--gt-npz", default="/gt-out/apart1_96_gt_covisibility.npz")
    parser.add_argument("--weights", default="/weights/vggt_slam2/model.pt")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--vggt-path", default=os.environ.get("VGGT_SRC_PATH", "/vggt-src"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.vggt_path)
    sys.path.insert(0, args.probe_path)

    from vggt.models.vggt import VGGT  # type: ignore
    from src.analysis.compare_baselines import compare_score_matrix_against_gt

    t0 = time.perf_counter()
    device = torch.device("cuda:0")

    model = VGGT()
    ckpt = torch.load(args.weights, map_location="cpu")
    load_stats = load_vggt_checkpoint_checked(model, ckpt)
    model = model.to(device).eval()

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    n_frames = len(keys)

    gt = np.load(args.gt_npz, allow_pickle=True)
    if len(set(keys)) != n_frames or not np.array_equal(np.array(keys), gt["keys"]):
        raise ValueError("Key mismatch between images and GT NPZ in VGGT probe.")

    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)  # (1, N, 3, H, W)

    patch_start_idx = int(model.aggregator.patch_start_idx)
    tokens_per_frame = patch_start_idx + (args.height // 14) * (args.width // 14)
    n_global = len(model.aggregator.global_blocks)

    out_k_cos: Dict[int, np.ndarray] = {}
    handles = []
    for idx, blk in enumerate(model.aggregator.global_blocks):
        hook = _build_vggt_k_pre_hook(idx, blk.attn, n_frames, tokens_per_frame, patch_start_idx, out_k_cos)
        handles.append(blk.attn.register_forward_pre_hook(hook, with_kwargs=True))

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_inf0 = time.perf_counter()
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model.aggregator(imgs_gpu)
    finally:
        for h in handles:
            h.remove()
    torch.cuda.synchronize(device)
    inf_sec = time.perf_counter() - t_inf0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

    gt_sym = gt["sym_mean"]
    rooms = gt["owned_rooms"]
    is_bridge = gt["is_bridge"].astype(bool)

    layer_rows: List[Dict[str, Any]] = []
    ordered_layers = sorted(out_k_cos.keys())
    for l_idx in ordered_layers:
        m = compare_score_matrix_against_gt(out_k_cos[l_idx], gt_sym, rooms, is_bridge)
        layer_rows.append({"global_layer": int(l_idx), **m})

    best_rho = max(layer_rows, key=lambda r: r["spearman_gt"])
    best_room = max(layer_rows, key=lambda r: r["same_room_non_bridge_auc"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "backbone": "VGGT",
        "checkpoint_load_stats": load_stats,
        "n_frames": n_frames,
        "resolution": [args.width, args.height],
        "num_global_layers": n_global,
        "probed_layers": len(ordered_layers),
        "inference_with_k_probe_sec": round(inf_sec, 3),
        "peak_vram_mib": round(peak_vram, 2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
        "best_spearman_layer": best_rho,
        "best_room_auc_layer": best_room,
        "layers": layer_rows,
    }
    (out_dir / "vggt_apart1_96_k_probe_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / "vggt_apart1_96_k_probe.npz",
        keys=np.array(keys),
        layer_indices=np.array(ordered_layers, dtype=np.int32),
        k_cosine_patch=np.stack([out_k_cos[i] for i in ordered_layers], axis=0),
    )
    print(f"VGGT 24-layer probe done in {inf_sec:.2f}s (peak VRAM {peak_vram:.1f} MiB)")
    print("Best Spearman layer:", json.dumps(best_rho, indent=2))
    print("Best Room AUC layer:", json.dumps(best_room, indent=2))


if __name__ == "__main__":
    main()
