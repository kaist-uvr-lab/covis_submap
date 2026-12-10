"""GPU0 runner for F-16: Patch-level Key 3-axis PCA RGB & cross-room attention overlay (Pi3 & VGGT)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from src.vis_pca.patch_pca import (
    compute_joint_patch_pca_rgb,
    compute_room_pca_separation,
    select_representative_apart1_frames,
)


@torch.no_grad()
def compute_patch_cross_room_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    selected_indices: Sequence[int],
    room_labels: Sequence[str],
    is_bridge: np.ndarray,
    num_frames: int,
    tokens_per_frame: int,
    patch_start_idx: int,
    hp: int,
    wp: int,
    scale: float,
) -> np.ndarray:
    """For each selected frame, compute per-patch softmax attention mass directed to the opposite room.

    Returns float32 array of shape (len(selected_indices), hp, wp).
    """
    num_heads, seq_len, head_dim = q.shape
    if seq_len != num_frames * tokens_per_frame:
        raise ValueError(f"seq_len {seq_len} != num_frames({num_frames}) * tokens_per_frame({tokens_per_frame})")

    k_t = k.transpose(1, 2)  # (H, D, N*T)
    q_s = q * float(scale)

    living_nb = [i for i in range(num_frames) if room_labels[i] == "living" and not is_bridge[i]]
    dining_nb = [i for i in range(num_frames) if room_labels[i] == "dining" and not is_bridge[i]]

    maps: List[np.ndarray] = []
    for fi in selected_indices:
        # Target opposite non-bridge room frames
        opp_frames = dining_nb if room_labels[fi] == "living" else living_nb
        opp_idx = torch.tensor(opp_frames, dtype=torch.long, device=q.device)

        p_start = fi * tokens_per_frame + patch_start_idx
        p_end = (fi + 1) * tokens_per_frame
        q_frame = q_s[:, p_start:p_end, :]  # (H, hp*wp, D)
        logits = torch.matmul(q_frame, k_t).float()  # (H, hp*wp, N*T)
        probs = torch.softmax(logits, dim=-1)
        probs_frames = probs.reshape(num_heads, hp * wp, num_frames, tokens_per_frame)
        # Sum over opposite-room patch tokens, average over heads
        opp_mass = probs_frames[:, :, opp_idx, patch_start_idx:].sum(dim=(2, 3)).mean(dim=0)  # (hp*wp,)
        maps.append(opp_mass.reshape(hp, wp).cpu().numpy().astype(np.float32))

    return np.stack(maps, axis=0)


def _extract_pi3_patch_keys_and_attn(
    model: Any,
    imgs_gpu: torch.Tensor,
    layers: Sequence[int],
    selected_indices: Sequence[int],
    room_labels: Sequence[str],
    is_bridge: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    _, n_frames, _, h_img, w_img = imgs_gpu.shape
    patch_size = int(getattr(model, "patch_size", 14))
    patch_start_idx = int(model.patch_start_idx)
    hp, wp = h_img // patch_size, w_img // patch_size
    tpf = patch_start_idx + hp * wp

    captured_k: Dict[int, np.ndarray] = {}
    captured_attn: Dict[str, np.ndarray] = {}
    handles: List[Any] = []
    deep_layer = max(layers)

    for li in layers:
        attn_mod = model.decoder[li].attn

        def _make_hook(layer_idx: int, mod: Any):
            @torch.no_grad()
            def _hook(_m: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                x = args[0]
                xpos = kwargs.get("xpos", args[2] if len(args) > 2 else None)
                bsz, seq_len, dim = x.shape
                if bsz != 1 or seq_len != n_frames * tpf:
                    return
                qkv = mod.qkv(x).reshape(bsz, seq_len, 3, mod.num_heads, dim // mod.num_heads).transpose(1, 3)
                q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                q = mod.q_norm(q).to(v.dtype)
                k = mod.k_norm(k).to(v.dtype)
                if mod.rope is not None and xpos is not None:
                    q = mod.rope(q, xpos)
                    k = mod.rope(k, xpos)

                # Reshape patch-level Key: (1, H, N*T, d) -> (N, hp, wp, H*d)
                k_f = k[0].float().reshape(mod.num_heads, n_frames, tpf, -1)[:, :, patch_start_idx:, :]
                k_f = k_f.permute(1, 2, 0, 3).reshape(n_frames, hp, wp, dim)
                captured_k[layer_idx] = k_f.cpu().numpy().astype(np.float16)

                if layer_idx == deep_layer:
                    scale = float(getattr(mod, "scale", (dim // mod.num_heads) ** -0.5))
                    captured_attn["cross_room"] = compute_patch_cross_room_attention(
                        q=q[0],
                        k=k[0],
                        selected_indices=selected_indices,
                        room_labels=room_labels,
                        is_bridge=is_bridge,
                        num_frames=n_frames,
                        tokens_per_frame=tpf,
                        patch_start_idx=patch_start_idx,
                        hp=hp,
                        wp=wp,
                        scale=scale,
                    )

            return _hook

        handles.append(attn_mod.register_forward_pre_hook(_make_hook(li, attn_mod), with_kwargs=True))

    out = None
    try:
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(imgs_gpu, cam_only=True)
    finally:
        for h in handles:
            h.remove()
        del out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if len(captured_k) != len(layers) or "cross_room" not in captured_attn:
        raise RuntimeError(f"Failed to capture Pi3 layers {layers}: got {list(captured_k.keys())}")
    return captured_k, captured_attn["cross_room"]


def _extract_vggt_patch_keys_and_attn(
    model: Any,
    imgs_gpu: torch.Tensor,
    layers: Sequence[int],
    selected_indices: Sequence[int],
    room_labels: Sequence[str],
    is_bridge: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    _, n_frames, _, h_img, w_img = imgs_gpu.shape
    patch_size = 14
    hp, wp = h_img // patch_size, w_img // patch_size
    patch_start_idx = int(getattr(model.aggregator, "patch_start_idx", 5))
    tpf = patch_start_idx + hp * wp

    captured_k: Dict[int, np.ndarray] = {}
    captured_attn: Dict[str, np.ndarray] = {}
    handles: List[Any] = []
    deep_layer = max(layers)

    for li in layers:
        attn_mod = model.aggregator.global_blocks[li].attn

        def _make_hook(layer_idx: int, mod: Any):
            @torch.no_grad()
            def _hook(_m: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                x = args[0]
                pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
                bsz, seq_len, dim = x.shape
                if bsz != 1 or seq_len != n_frames * tpf:
                    return
                qkv = mod.qkv(x).reshape(bsz, seq_len, 3, mod.num_heads, dim // mod.num_heads).permute(2, 0, 3, 1, 4)
                q, k = qkv[0], qkv[1]  # (1, H, N*T, d)
                if getattr(mod, "q_norm", None) is not None:
                    q = mod.q_norm(q)
                if getattr(mod, "k_norm", None) is not None:
                    k = mod.k_norm(k)
                if getattr(mod, "rope", None) is not None and pos is not None:
                    q = mod.rope(q, pos)
                    k = mod.rope(k, pos)
                k_f = k[0].float().reshape(mod.num_heads, n_frames, tpf, -1)[:, :, patch_start_idx:, :]
                k_f = k_f.permute(1, 2, 0, 3).reshape(n_frames, hp, wp, dim)
                captured_k[layer_idx] = k_f.cpu().numpy().astype(np.float16)

                if layer_idx == deep_layer:
                    scale = float(getattr(mod, "scale", (dim // mod.num_heads) ** -0.5))
                    captured_attn["cross_room"] = compute_patch_cross_room_attention(
                        q=q[0],
                        k=k[0],
                        selected_indices=selected_indices,
                        room_labels=room_labels,
                        is_bridge=is_bridge,
                        num_frames=n_frames,
                        tokens_per_frame=tpf,
                        patch_start_idx=patch_start_idx,
                        hp=hp,
                        wp=wp,
                        scale=scale,
                    )

            return _hook

        handles.append(attn_mod.register_forward_pre_hook(_make_hook(li, attn_mod), with_kwargs=True))

    out = None
    try:
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.aggregator(imgs_gpu)
    finally:
        for h in handles:
            h.remove()
        del out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if len(captured_k) != len(layers) or "cross_room" not in captured_attn:
        raise RuntimeError(f"Failed to capture VGGT layers {layers}: got {list(captured_k.keys())}")
    return captured_k, captured_attn["cross_room"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=["pi3", "vggt"])
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--gt-npz", required=True)
    parser.add_argument("--weights-dir", default="/weights/kv_tracker/pi3")
    parser.add_argument("--vggt-ckpt", default="/weights/vggt/model.pt")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--vggt-path", default=os.environ.get("VGGT_SRC_PATH", "/vggt-src"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.probe_path)
    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    with np.load(args.gt_npz, allow_pickle=True) as gt:
        if not np.array_equal(np.array(keys), gt["keys"]):
            raise ValueError("GT key mismatch.")
        gt_rooms = gt["owned_rooms"].tolist()
        gt_is_bridge = gt["is_bridge"].astype(bool).copy()

    picked = select_representative_apart1_frames(gt_rooms, gt_is_bridge, n_per_group=2)
    sel_indices = picked["living"] + picked["bridge"] + picked["dining"]

    w_img, h_img = 518, 294
    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((w_img, h_img), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    device = torch.device("cuda:0")
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backbone == "pi3":
        sys.path.insert(0, args.pi3_path)
        from pi3.models.pi3 import Pi3  # type: ignore

        model = Pi3.from_pretrained(args.weights_dir).to(device).eval()
        shallow_l, deep_l = 1, 31
        cap_k, cross_attn = _extract_pi3_patch_keys_and_attn(
            model, imgs_gpu, [shallow_l, deep_l], sel_indices, gt_rooms, gt_is_bridge, device
        )
    else:
        sys.path.insert(0, args.vggt_path)
        from vggt.models.vggt import VGGT  # type: ignore

        model = VGGT().to(device).eval()
        raw_ckpt = torch.load(args.vggt_ckpt, map_location="cpu", weights_only=False)
        state = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
        if all(isinstance(k, str) and k.startswith("module.") for k in state.keys()):
            state = {k[len("module."):]: v for k, v in state.items()}
        incomp = model.load_state_dict(state, strict=False)
        missing_agg = [k for k in incomp.missing_keys if k.startswith("aggregator.")]
        if missing_agg:
            raise RuntimeError(f"VGGT checkpoint missing aggregator keys: {missing_agg[:5]}")
        del raw_ckpt, state
        shallow_l, deep_l = 0, 22
        cap_k, cross_attn = _extract_vggt_patch_keys_and_attn(
            model, imgs_gpu, [shallow_l, deep_l], sel_indices, gt_rooms, gt_is_bridge, device
        )

    # Joint 3-axis PCA over ALL 96 frames' patches for faithful global subspace visualization
    rgb_shallow_all, evr_shallow = compute_joint_patch_pca_rgb(cap_k[shallow_l].astype(np.float32), clip_percentile=2.0)
    rgb_deep_all, evr_deep = compute_joint_patch_pca_rgb(cap_k[deep_l].astype(np.float32), clip_percentile=2.0)

    sep_shallow = compute_room_pca_separation(rgb_shallow_all, gt_rooms, gt_is_bridge)
    sep_deep = compute_room_pca_separation(rgb_deep_all, gt_rooms, gt_is_bridge)

    npz_payload: Dict[str, Any] = {
        "selected_indices": np.array(sel_indices, dtype=np.int32),
        "selected_rooms": np.array([gt_rooms[i] for i in sel_indices]),
        "selected_is_bridge": np.array([gt_is_bridge[i] for i in sel_indices], dtype=bool),
        "selected_rgb": (imgs_np[sel_indices] * 255.0).clip(0, 255).astype(np.uint8),
        "pca_rgb_shallow_selected": rgb_shallow_all[sel_indices],
        "pca_rgb_deep_selected": rgb_deep_all[sel_indices],
        "evr_shallow": evr_shallow,
        "evr_deep": evr_deep,
    }
    if cross_attn is not None:
        npz_payload["cross_room_attn_deep_selected"] = cross_attn
    np.savez_compressed(out_dir / f"f16_{args.backbone}_apart1_patch_pca.npz", **npz_payload)

    summary = {
        "backbone": args.backbone,
        "resolution": [w_img, h_img],
        "shallow_layer": shallow_l,
        "deep_layer": deep_l,
        "selected_groups": picked,
        "selected_indices": sel_indices,
        "shallow_pca_evr": [round(float(x), 4) for x in evr_shallow],
        "deep_pca_evr": [round(float(x), 4) for x in evr_deep],
        "shallow_room_pca_separation": sep_shallow,
        "deep_room_pca_separation": sep_deep,
    }
    (out_dir / f"f16_{args.backbone}_apart1_patch_pca.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
