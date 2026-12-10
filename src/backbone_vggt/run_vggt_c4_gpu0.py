"""GPU0 runner for F-08: VGGT L22 Auto C4 Reconstruction on Apart-1 96 frames.

Verifies whether our training-free Auto C4 pipeline (low-res 1st pass L22 K_cosine +
attn_patch -> WideMarginGate -> spectral weak-bridge split -> independent VGGT submap
reconstruction -> 2-stage trimmed Umeyama Sim(3) bridge stitching) generalizes from Pi3
to official VGGT on Apart-1 96 frames (ZERO GT used in partitioning, gating, or stitching).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image


def load_vggt_c4_checkpoint_checked(model: Any, raw_ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Load VGGT checkpoint and assert zero missing aggregator/camera_head/point_head keys."""
    state = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint state_dict is empty or invalid.")
    if all(isinstance(k, str) and k.startswith("module.") for k in state.keys()):
        state = {k[len("module.") :]: v for k, v in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    required_prefixes = ("aggregator.", "camera_head.", "point_head.")
    missing_req = [k for k in incompatible.missing_keys if k.startswith(required_prefixes)]
    if missing_req:
        raise RuntimeError(
            f"VGGT C4 checkpoint missing {len(missing_req)} required keys "
            f"across {required_prefixes} (first 5: {missing_req[:5]})."
        )
    return {
        "missing_keys_total": len(incompatible.missing_keys),
        "unexpected_keys_total": len(incompatible.unexpected_keys),
    }


def w2c_extrinsics_to_c2w(w2c_3x4: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 4) OpenCV world-to-camera extrinsics to (N, 4, 4) camera-to-world matrices."""
    arr = np.asarray(w2c_3x4, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (3, 4):
        raise ValueError(f"Expected w2c_3x4 shape (N, 3, 4), got {arr.shape}")
    n = arr.shape[0]
    c2w = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
    r_w2c = arr[:, :3, :3]
    t_w2c = arr[:, :3, 3]
    r_c2w = np.transpose(r_w2c, (0, 2, 1))
    t_c2w = -np.einsum("nij,nj->ni", r_c2w, t_w2c)
    c2w[:, :3, :3] = r_c2w
    c2w[:, :3, 3] = t_c2w
    return c2w


def compute_k_cosine_and_attn_mass_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    num_frames: int,
    tokens_per_frame: int,
    patch_start_idx: int,
    q_chunk_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (K_cosine, symmetrized patch attention mass) from (H, N*T, D) Q/K tensors.

    Computes exact dense softmax attention mass in query chunks to keep memory O(H * chunk * N * T).
    """
    if q.ndim != 3 or k.ndim != 3 or q.shape != k.shape:
        raise ValueError(f"Expected q and k with identical shape (H, N*T, D), got {q.shape} vs {k.shape}")
    h, seq_len, d = q.shape
    if seq_len != num_frames * tokens_per_frame:
        raise ValueError(f"seq_len {seq_len} != num_frames({num_frames}) * tokens_per_frame({tokens_per_frame})")
    if not (0 <= patch_start_idx < tokens_per_frame):
        raise ValueError(f"Invalid patch_start_idx={patch_start_idx} for tokens_per_frame={tokens_per_frame}")

    q_f = q.float()
    k_f = k.float()
    device = q_f.device

    with torch.amp.autocast(device.type, enabled=False):
        # 1. Frame-averaged patch K_cosine
        k_frames = k_f.reshape(h, num_frames, tokens_per_frame, d)
        k_patch = k_frames[:, :, patch_start_idx:, :]
        k_mean = k_patch.mean(dim=2)  # (H, N, D)
        k_norm = torch.nn.functional.normalize(k_mean, dim=-1, eps=1e-8)
        k_cos = torch.einsum("hnd,hmd->hnm", k_norm, k_norm).mean(dim=0).float().cpu().numpy().astype(np.float32)

        # 2. Chunked exact patch-to-patch attention mass
        scale = float(d) ** -0.5
        n_patch = tokens_per_frame - patch_start_idx

        frame_ids = torch.arange(num_frames, device=device)
        patch_offsets = torch.arange(patch_start_idx, tokens_per_frame, device=device)
        patch_flat_idx = (frame_ids[:, None] * tokens_per_frame + patch_offsets[None, :]).reshape(-1)  # (N*P,)

        k_t = k_f.transpose(-2, -1)  # (H, D, N*T)
        attn_dir = torch.zeros((num_frames, num_frames), dtype=torch.float64, device=device)

        total_q_patch = patch_flat_idx.numel()
        for start in range(0, total_q_patch, q_chunk_size):
            end = min(start + q_chunk_size, total_q_patch)
            q_idx = patch_flat_idx[start:end]  # (C,)
            q_chunk = q_f[:, q_idx, :]  # (H, C, D)
            logits = torch.matmul(q_chunk, k_t) * scale  # (H, C, N*T)
            probs = torch.softmax(logits, dim=-1)  # (H, C, N*T)
            probs_k_frames = probs.reshape(h, end - start, num_frames, tokens_per_frame)
            mass_per_j = probs_k_frames[:, :, :, patch_start_idx:].sum(dim=-1).mean(dim=0)  # (C, N)
            src_frames = torch.div(q_idx, tokens_per_frame, rounding_mode="floor")
            attn_dir.index_add_(0, src_frames, mass_per_j.to(torch.float64))

        attn_dir = (attn_dir / float(n_patch)).cpu().numpy()
        attn_sym = (0.5 * (attn_dir + attn_dir.T)).astype(np.float32)
    return k_cos, attn_sym


def align_submap_b_to_a_via_bridges(
    pts_a: np.ndarray,
    conf_a: np.ndarray,
    poses_a: np.ndarray,
    idx_a: List[int],
    pts_b: np.ndarray,
    conf_b: np.ndarray,
    poses_b: np.ndarray,
    idx_b: List[int],
    bridge_orig_ids: List[int],
    align_sim3_fn: Any,
    stride: int = 8,
    conf_percentile: float = 50.0,
) -> Dict[str, Any]:
    """Estimate Sim(3) mapping submap B -> submap A using shared bridge frames' dense 3D points."""
    pos_a = {orig: loc for loc, orig in enumerate(idx_a)}
    pos_b = {orig: loc for loc, orig in enumerate(idx_b)}

    src_pts_list = []
    dst_pts_list = []
    for bid in bridge_orig_ids:
        la = pos_a[bid]
        lb = pos_b[bid]
        pa = pts_a[la, ::stride, ::stride, :].reshape(-1, 3)
        pb = pts_b[lb, ::stride, ::stride, :].reshape(-1, 3)
        ca = conf_a[la, ::stride, ::stride, 0].reshape(-1)
        cb = conf_b[lb, ::stride, ::stride, 0].reshape(-1)
        c_joint = np.minimum(ca, cb)
        thr = float(np.percentile(c_joint, conf_percentile))
        m = np.isfinite(pa).all(axis=1) & np.isfinite(pb).all(axis=1) & (c_joint >= thr)
        src_pts_list.append(pb[m])
        dst_pts_list.append(pa[m])

    src_pts = np.concatenate(src_pts_list, axis=0) if src_pts_list else np.zeros((0, 3), dtype=np.float64)
    dst_pts = np.concatenate(dst_pts_list, axis=0) if dst_pts_list else np.zeros((0, 3), dtype=np.float64)
    if src_pts.shape[0] < 3 or dst_pts.shape[0] < 3:
        raise ValueError(f"Insufficient valid bridge 3D correspondences for Sim(3): {src_pts.shape[0]}")

    fit1 = align_sim3_fn(src_pts, dst_pts)
    inlier_thr = float(np.percentile(fit1.errors_m, 75.0))
    inliers = fit1.errors_m <= max(inlier_thr, 1e-4)
    fit = align_sim3_fn(src_pts[inliers], dst_pts[inliers]) if int(inliers.sum()) >= 10 else fit1

    s, r, t = fit.scale, fit.rotation, fit.translation
    poses_b_in_a = poses_b.copy()
    for k in range(poses_b.shape[0]):
        poses_b_in_a[k, :3, :3] = r @ poses_b[k, :3, :3]
        poses_b_in_a[k, :3, 3] = s * (r @ poses_b[k, :3, 3]) + t

    pts_b_in_a = s * np.einsum("ij,nhwj->nhwi", r, pts_b) + t[None, None, None, :]
    return {
        "fit_scale": float(s),
        "fit_bridge_inlier_rmse": float(fit.rmse_m),
        "n_bridge_corresp": int(src_pts.shape[0]),
        "poses_b_in_a": poses_b_in_a,
        "pts_b_in_a": pts_b_in_a.astype(np.float32),
    }


def _load_images_tensor(paths: List[Path], width: int, height: int, device: torch.device) -> torch.Tensor:
    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((width, height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    return torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)


def _run_vggt_forward(
    model: Any,
    imgs_gpu: torch.Tensor,
    pose_encoding_to_extri_intri_fn: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Run full VGGT forward and decode OpenCV c2w poses + world points + confidence."""
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg_out = model.aggregator(imgs_gpu)
            aggregated_tokens_list = agg_out[0]
            patch_start_idx = agg_out[1]
        with torch.amp.autocast("cuda", enabled=False):
            pose_enc = model.camera_head(aggregated_tokens_list)[-1]
            pts3d, pts3d_conf = model.point_head(
                aggregated_tokens_list, images=imgs_gpu, patch_start_idx=patch_start_idx
            )
            extrinsic, _ = pose_encoding_to_extri_intri_fn(pose_enc, imgs_gpu.shape[-2:])
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

    w2c = extrinsic[0].float().cpu().numpy()  # (N, 3, 4)
    c2w = w2c_extrinsics_to_c2w(w2c)
    pts = pts3d[0].float().cpu().numpy()  # (N, H, W, 3)
    conf_raw = pts3d_conf[0].float().cpu().numpy()  # (N, H, W)
    conf = conf_raw[..., None] if conf_raw.ndim == 3 else conf_raw
    del agg_out, aggregated_tokens_list, pose_enc, pts3d, pts3d_conf, extrinsic
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "c2w": c2w,
        "pts": pts,
        "conf": conf,
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak_vram,
    }


def _probe_vggt_layer_fast(
    model: Any,
    imgs_low_gpu: torch.Tensor,
    layer_idx: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Run low-res VGGT aggregator only with a single read-only pre-hook on global_blocks[layer_idx].attn."""
    _, n_frames, _, height, width = imgs_low_gpu.shape
    patch_start_idx = int(model.aggregator.patch_start_idx)
    tokens_per_frame = patch_start_idx + (height // 14) * (width // 14)
    attn_mod = model.aggregator.global_blocks[layer_idx].attn
    captured: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _pre_hook(_module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        x = args[0]
        pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
        bsz, seq_len, dim = x.shape
        if bsz != 1 or seq_len != n_frames * tokens_per_frame:
            return
        num_heads = attn_mod.num_heads
        head_dim = dim // num_heads
        qkv = attn_mod.qkv(x).reshape(bsz, seq_len, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        q = attn_mod.q_norm(q)
        k = attn_mod.k_norm(k)
        if attn_mod.rope is not None and pos is not None:
            q = attn_mod.rope(q, pos)
            k = attn_mod.rope(k, pos)
        k_cos, attn_sym = compute_k_cosine_and_attn_mass_chunked(
            q[0], k[0], num_frames=n_frames, tokens_per_frame=tokens_per_frame, patch_start_idx=patch_start_idx
        )
        captured["k_cos"] = k_cos
        captured["attn_patch"] = attn_sym

    handle = attn_mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    agg_out = None
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg_out = model.aggregator(imgs_low_gpu)
    finally:
        handle.remove()
        del agg_out
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    gc.collect()
    torch.cuda.empty_cache()
    if "k_cos" not in captured:
        raise RuntimeError(f"Failed to capture VGGT global_blocks[{layer_idx}] K_cosine/attn_patch.")
    return {
        "k_cos": captured["k_cos"],
        "attn_patch": captured["attn_patch"],
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak_vram,
    }


def _probe_vggt_layer_k_only(
    model: Any,
    imgs_gpu: torch.Tensor,
    layer_idx: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Run VGGT aggregator with a lightweight K_cosine-only pre-hook and release all output tensors."""
    _, n_frames, _, height, width = imgs_gpu.shape
    patch_start_idx = int(model.aggregator.patch_start_idx)
    tokens_per_frame = patch_start_idx + (height // 14) * (width // 14)
    attn_mod = model.aggregator.global_blocks[layer_idx].attn
    captured: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _k_only_pre_hook(_module: Any, h_args: Tuple[Any, ...], h_kwargs: Dict[str, Any]) -> None:
        x = h_args[0]
        pos = h_kwargs.get("pos", h_args[1] if len(h_args) > 1 else None)
        bsz, seq_len, dim = x.shape
        if bsz != 1 or seq_len != n_frames * tokens_per_frame:
            return
        nh = attn_mod.num_heads
        hd = dim // nh
        qkv = attn_mod.qkv(x).reshape(bsz, seq_len, 3, nh, hd).permute(2, 0, 3, 1, 4)
        _, k, _ = qkv.unbind(0)
        k = attn_mod.k_norm(k)
        if attn_mod.rope is not None and pos is not None:
            k = attn_mod.rope(k, pos)
        with torch.amp.autocast(device.type, enabled=False):
            k_f = k[0].float().reshape(nh, n_frames, tokens_per_frame, hd)[:, :, patch_start_idx:, :]
            k_norm = torch.nn.functional.normalize(k_f.mean(dim=2), dim=-1, eps=1e-8)
            captured["k_cos"] = (
                torch.einsum("hnd,hmd->hnm", k_norm, k_norm).mean(dim=0).float().cpu().numpy().astype(np.float32)
            )

    handle = attn_mod.register_forward_pre_hook(_k_only_pre_hook, with_kwargs=True)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    agg_out = None
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg_out = model.aggregator(imgs_gpu)
    finally:
        handle.remove()
        del agg_out
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    gc.collect()
    torch.cuda.empty_cache()
    if "k_cos" not in captured:
        raise RuntimeError(f"Failed to capture VGGT global_blocks[{layer_idx}] K_cosine.")
    return {
        "k_cos": captured["k_cos"],
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak_vram,
    }


def run_vggt_gated_c4(
    n_frames: int,
    k_cos_mat: np.ndarray,
    bridge_mat: np.ndarray,
    pass1_sec: float,
    pass1_vram_mib: float,
    probe_res: List[int],
    high_res: List[int],
    gate_fn: Any,
    partition_fn: Any,
    submap_forward_fn: Any,
    align_sim3_fn: Any,
    joint_c2w: np.ndarray,
    joint_sec: float,
    joint_vram_mib: float,
    num_bridge: int = 8,
    bridge_topk: int = 4,
    force_split: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Execute gated VGGT Auto C4 pipeline: KEEP returns joint poses; SPLIT runs submap C4 + Sim(3) stitch."""
    t_pipe0 = time.perf_counter()
    gate_res = gate_fn(k_cos_mat, bridge_mat)
    do_split = bool(gate_res["should_split"] or force_split)

    if not do_split:
        overhead_sec = time.perf_counter() - t_pipe0
        total_sec = pass1_sec + overhead_sec + joint_sec
        return {
            "probe_res": probe_res,
            "high_res": high_res,
            "branch_taken": "KEEP",
            "force_split": force_split,
            "pass1_sec": round(pass1_sec, 3),
            "pass1_vram_mib": round(pass1_vram_mib, 2),
            "forward_only_sec": round(pass1_sec + joint_sec, 3),
            "total_sec": round(total_sec, 3),
            "peak_vram_mib": round(max(pass1_vram_mib, joint_vram_mib), 2),
            "gate": gate_res,
            "submap_a_len": n_frames,
            "submap_b_len": 0,
            "bridge_ids": [],
            "stitch": None,
        }, joint_c2w.copy()

    part = partition_fn(
        k_cos_mat,
        num_bridge=num_bridge,
        bridge_score_mat=bridge_mat,
        bridge_topk=bridge_topk,
    )
    idx_a = sorted(part["group_a_only"] + part["bridge"])
    idx_b = sorted(part["group_b_only"] + part["bridge"])

    out_a = submap_forward_fn(idx_a)
    out_b = submap_forward_fn(idx_b)

    stitch_res = align_submap_b_to_a_via_bridges(
        pts_a=out_a["pts"],
        conf_a=out_a["conf"],
        poses_a=out_a["c2w"],
        idx_a=idx_a,
        pts_b=out_b["pts"],
        conf_b=out_b["conf"],
        poses_b=out_b["c2w"],
        idx_b=idx_b,
        bridge_orig_ids=part["bridge"],
        align_sim3_fn=align_sim3_fn,
        stride=8,
        conf_percentile=50.0,
    )
    merged = _merge_submap_poses(
        n_frames=n_frames,
        idx_a=idx_a,
        poses_a=out_a["c2w"],
        idx_b=idx_b,
        poses_b_in_a=stitch_res["poses_b_in_a"],
        group_b_only=part["group_b_only"],
    )
    pipeline_sec = time.perf_counter() - t_pipe0
    forward_only_sec = pass1_sec + out_a["elapsed_sec"] + out_b["elapsed_sec"]
    total_sec = pass1_sec + pipeline_sec
    pk_vram = max(pass1_vram_mib, out_a["peak_vram_mib"], out_b["peak_vram_mib"])
    return {
        "probe_res": probe_res,
        "high_res": high_res,
        "branch_taken": "SPLIT",
        "force_split": force_split,
        "pass1_sec": round(pass1_sec, 3),
        "pass1_vram_mib": round(pass1_vram_mib, 2),
        "pass2_submap_a_sec": round(out_a["elapsed_sec"], 3),
        "pass2_submap_b_sec": round(out_b["elapsed_sec"], 3),
        "forward_only_sec": round(forward_only_sec, 3),
        "total_sec": round(total_sec, 3),
        "peak_vram_mib": round(pk_vram, 2),
        "gate": gate_res,
        "cluster_0": part["cluster_0"],
        "cluster_1": part["cluster_1"],
        "submap_a_len": len(idx_a),
        "submap_b_len": len(idx_b),
        "bridge_ids": part["bridge"],
        "stitch": {
            "fit_scale": round(stitch_res["fit_scale"], 5),
            "fit_bridge_inlier_rmse": round(stitch_res["fit_bridge_inlier_rmse"], 5),
            "n_bridge_corresp": stitch_res["n_bridge_corresp"],
        },
    }, merged


def _merge_submap_poses(
    n_frames: int,
    idx_a: List[int],
    poses_a: np.ndarray,
    idx_b: List[int],
    poses_b_in_a: np.ndarray,
    group_b_only: List[int],
) -> np.ndarray:
    merged = np.zeros((n_frames, 4, 4), dtype=np.float64)
    for loc, orig in enumerate(idx_a):
        merged[orig] = poses_a[loc]
    b_only_set = set(group_b_only)
    for loc, orig in enumerate(idx_b):
        if orig in b_only_set:
            merged[orig] = poses_b_in_a[loc]
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1/combined/images")
    parser.add_argument("--gt-npz", default="/gt-out/apart1_96_gt_covisibility.npz")
    parser.add_argument("--weights", default="/weights/vggt_slam2/model.pt")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--layer-idx", type=int, default=22)
    parser.add_argument("--num-bridge", type=int, default=8)
    parser.add_argument("--bridge-topk", type=int, default=4)
    parser.add_argument("--low-width", type=int, default=252)
    parser.add_argument("--low-height", type=int, default=140)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--vggt-path", default=os.environ.get("VGGT_SRC_PATH", "/vggt-src"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.vggt_path)
    sys.path.insert(0, args.probe_path)

    from vggt.models.vggt import VGGT  # type: ignore
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore
    from src.backbone_vggt.wide_margin_gate import WideMarginGateConfig, evaluate_wide_margin_gate
    from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction
    from src.interventions.auto_partition import partition_from_similarity_matrix

    device = torch.device("cuda:0")
    model = VGGT()
    ckpt = torch.load(args.weights, map_location="cpu")
    load_stats = load_vggt_c4_checkpoint_checked(model, ckpt)
    del ckpt
    model = model.to(device).eval()

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    n_frames = len(keys)

    with np.load(args.gt_npz, allow_pickle=True) as gt:
        if len(set(keys)) != n_frames or not np.array_equal(np.array(keys), gt["keys"]):
            raise ValueError("Key mismatch between images and GT NPZ.")
        gt_centers = gt["c2w_poses"][:, :3, 3].copy()
        gt_rooms = gt["owned_rooms"].tolist()
        gt_is_bridge = gt["is_bridge"].astype(bool).copy()

    # 1. VGGT Joint Baseline (96f full-res)
    imgs_full = _load_images_tensor(paths, args.width, args.height, device)
    joint_out = _run_vggt_forward(model, imgs_full, pose_encoding_to_extri_intri, device)
    joint_eval = evaluate_reconstruction(joint_out["c2w"][:, :3, 3], gt_centers, gt_rooms)
    del imgs_full
    gc.collect()
    torch.cuda.empty_cache()

    def _submap_forward(frame_indices: List[int]) -> Dict[str, Any]:
        imgs_sub = _load_images_tensor([paths[i] for i in frame_indices], args.width, args.height, device)
        out_sub = _run_vggt_forward(model, imgs_sub, pose_encoding_to_extri_intri, device)
        del imgs_sub
        gc.collect()
        torch.cuda.empty_cache()
        return out_sub

    def _attach_posthoc_eval(res_dict: Dict[str, Any], poses_c2w: np.ndarray) -> Dict[str, Any]:
        ev = evaluate_reconstruction(poses_c2w[:, :3, 3], gt_centers, gt_rooms)
        res_dict["eval"] = ev
        if "cluster_0" in res_dict:
            c0_set = set(res_dict["cluster_0"])
            pred_labels = np.array([0 if i in c0_set else 1 for i in range(n_frames)])
            gt_room_bin = np.array([0 if r == gt_rooms[0] else 1 for r in gt_rooms])
            res_dict["partition_purity_eval_only"] = round(
                float(max(np.mean(pred_labels == gt_room_bin), np.mean(pred_labels != gt_room_bin))), 4
            )
            res_dict["gt_bridge_hits_eval_only"] = int(sum(1 for i in res_dict["bridge_ids"] if gt_is_bridge[i]))
            res_dict.pop("cluster_0", None)
            res_dict.pop("cluster_1", None)
        else:
            res_dict["partition_purity_eval_only"] = None
            res_dict["gt_bridge_hits_eval_only"] = 0
        return res_dict

    # 2A. Low-res (252x140) L22 K_cosine + attn_patch gated run + forced-split diagnostic
    imgs_low = _load_images_tensor(paths, args.low_width, args.low_height, device)
    pass1_low = _probe_vggt_layer_fast(model, imgs_low, args.layer_idx, device)
    del imgs_low
    gc.collect()
    torch.cuda.empty_cache()

    c4_fast_gated, merged_fast_gated = run_vggt_gated_c4(
        n_frames=n_frames,
        k_cos_mat=pass1_low["k_cos"],
        bridge_mat=pass1_low["attn_patch"],
        pass1_sec=pass1_low["elapsed_sec"],
        pass1_vram_mib=pass1_low["peak_vram_mib"],
        probe_res=[args.low_width, args.low_height],
        high_res=[args.width, args.height],
        gate_fn=evaluate_wide_margin_gate,
        partition_fn=partition_from_similarity_matrix,
        submap_forward_fn=_submap_forward,
        align_sim3_fn=align_sim3_umeyama,
        joint_c2w=joint_out["c2w"],
        joint_sec=joint_out["elapsed_sec"],
        joint_vram_mib=joint_out["peak_vram_mib"],
        num_bridge=args.num_bridge,
        bridge_topk=args.bridge_topk,
        force_split=False,
    )
    _attach_posthoc_eval(c4_fast_gated, merged_fast_gated)

    # 2B. Native-res (518x294) L22 K_cosine-only gated run (k_contrast >= 0.25)
    imgs_native = _load_images_tensor(paths, args.width, args.height, device)
    pass1_nat = _probe_vggt_layer_k_only(model, imgs_native, args.layer_idx, device)
    del imgs_native
    gc.collect()
    torch.cuda.empty_cache()

    k_only_gate_cfg = WideMarginGateConfig(min_k_contrast=0.25, max_attn_cross_ratio=1.0)
    c4_native_summary, merged_native = run_vggt_gated_c4(
        n_frames=n_frames,
        k_cos_mat=pass1_nat["k_cos"],
        bridge_mat=pass1_nat["k_cos"],
        pass1_sec=pass1_nat["elapsed_sec"],
        pass1_vram_mib=pass1_nat["peak_vram_mib"],
        probe_res=[args.width, args.height],
        high_res=[args.width, args.height],
        gate_fn=lambda k_m, a_m: evaluate_wide_margin_gate(k_m, a_m, cfg=k_only_gate_cfg),
        partition_fn=partition_from_similarity_matrix,
        submap_forward_fn=_submap_forward,
        align_sim3_fn=align_sim3_umeyama,
        joint_c2w=joint_out["c2w"],
        joint_sec=joint_out["elapsed_sec"],
        joint_vram_mib=joint_out["peak_vram_mib"],
        num_bridge=args.num_bridge,
        bridge_topk=args.bridge_topk,
        force_split=False,
    )
    _attach_posthoc_eval(c4_native_summary, merged_native)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "backbone": "VGGT",
        "scene": "Apart-1",
        "n_frames": n_frames,
        "layer_idx": args.layer_idx,
        "checkpoint_load_stats": load_stats,
        "joint_baseline": {
            "resolution": [args.width, args.height],
            "elapsed_sec": round(joint_out["elapsed_sec"], 3),
            "peak_vram_mib": round(joint_out["peak_vram_mib"], 2),
            "eval": joint_eval,
        },
        "auto_c4_fast_lowres_gated": c4_fast_gated,
        "auto_c4_native_k_only": c4_native_summary,
    }
    (out_dir / "vggt_apart1_96_c4_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / "vggt_apart1_96_c4_poses.npz",
        keys=np.array(keys),
        joint_c2w=joint_out["c2w"],
        auto_c4_fast_gated_c2w=merged_fast_gated,
        auto_c4_native_c2w=merged_native,
        l22_k_cos_low=pass1_low["k_cos"],
        l22_attn_patch_low=pass1_low["attn_patch"],
        l22_k_cos_native=pass1_nat["k_cos"],
    )

    print("=== F-08 VGGT Apart-1 96f Summary ===")
    print(
        f"Joint Baseline:        ATE={joint_eval['global_sim3']['rmse_m']*100:.2f} cm "
        f"({joint_out['elapsed_sec']:.2f}s, {joint_out['peak_vram_mib']:.0f} MiB)"
    )
    print(
        f"Auto C4 (LowRes Gated): branch={c4_fast_gated['branch_taken']} "
        f"ATE={c4_fast_gated['eval']['global_sim3']['rmse_m']*100:.2f} cm "
        f"({c4_fast_gated['total_sec']:.2f}s, {c4_fast_gated['peak_vram_mib']:.0f} MiB)"
    )
    print(
        f"Auto C4 (Native K):    branch={c4_native_summary['branch_taken']} "
        f"ATE={c4_native_summary['eval']['global_sim3']['rmse_m']*100:.2f} cm "
        f"({c4_native_summary['total_sec']:.2f}s, {c4_native_summary['peak_vram_mib']:.0f} MiB), "
        f"purity={(c4_native_summary['partition_purity_eval_only'] or 0.0)*100:.1f}%, "
        f"gt_bridge_hits={c4_native_summary['gt_bridge_hits_eval_only']}/8"
    )


if __name__ == "__main__":
    main()
