"""GPU0 runner for F-04 interventions (Candidate 1 layer masking + Candidate 2 Bridge KV)
and 3D point-cloud map export for visualization.

Runs inside docker image 2bf5675ba5c8 on physical GPU 0 with READ-ONLY live mounts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend
from torch.nn.functional import scaled_dot_product_attention


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if q.dtype == torch.bfloat16:
        with torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return scaled_dot_product_attention(q, k, v)
    with torch.nn.attention.sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):
        return scaled_dot_product_attention(q, k, v)


def build_54_mask_conditions(
    all_global_layers: Sequence[int],
) -> List[Tuple[str, Set[int]]]:
    """Generate the full 54-condition layer sweep for 18 global layers:
    18 single-layer + 18 front-cumulative + 18 back-cumulative.
    """
    layers = list(all_global_layers)
    conds: List[Tuple[str, Set[int]]] = []
    for l_id in layers:
        conds.append((f"C1_oracle_single_L{l_id:02d}", {l_id}))
    for k in range(1, len(layers) + 1):
        conds.append((f"C1_oracle_front_{k:02d}_L{layers[0]:02d}_L{layers[k - 1]:02d}", set(layers[:k])))
    for k in range(1, len(layers) + 1):
        conds.append((f"C1_oracle_back_{k:02d}_L{layers[-k]:02d}_L{layers[-1]:02d}", set(layers[-k:])))
    return conds


def _validate_aligned_keys(img_keys: Sequence[str], gt_keys: np.ndarray, probe_keys: np.ndarray) -> None:
    if len(set(img_keys)) != len(img_keys):
        raise ValueError("Duplicate image keys detected.")
    img_arr = np.array(img_keys)
    if not np.array_equal(img_arr, gt_keys):
        raise ValueError("Image keys do not match GT NPZ keys order/set.")
    if not np.array_equal(img_arr, probe_keys):
        raise ValueError("Image keys do not match Pi3 probe NPZ keys order/set.")


def select_fixed_auto_export_condition(
    condition_names: Sequence[str],
    fixed_name: str = "C1_auto_L31_front_5",
) -> str | None:
    """Select the pre-specified GT-free automatic export condition without consulting GT metrics."""
    return fixed_name if fixed_name in condition_names else None


def _install_bridge_preserving_attention(
    model: Any,
    masked_layers: Set[int],
    group_a_idx: Sequence[int],
    group_b_idx: Sequence[int],
    bridge_idx: Sequence[int],
    num_frames: int,
    tokens_per_frame: int,
    applied_layers: Set[int] | None = None,
) -> List[Tuple[Any, Any]]:
    """Temporarily wrap FlashAttentionRope.forward on `masked_layers` for exact bridge-preserving
    group-isolated FlashAttention (mathematically identical to blocking G_A <-> G_B while keeping
    Bridge open to both, with zero mask memory).

    Fail-fast invariant: any active masked layer that receives an unexpected batch size,
    token count, or kv_cache raises ValueError instead of silently falling back to unmasked attention.
    """
    originals: List[Tuple[Any, Any]] = []
    dev = next(model.parameters()).device

    def _frame_to_token_idx(frame_ids: Sequence[int]) -> torch.Tensor:
        if not frame_ids:
            return torch.zeros((0,), dtype=torch.long, device=dev)
        f = torch.tensor(frame_ids, dtype=torch.long, device=dev)
        offsets = torch.arange(tokens_per_frame, dtype=torch.long, device=dev)
        return (f[:, None] * tokens_per_frame + offsets[None, :]).reshape(-1)

    tok_a = _frame_to_token_idx(group_a_idx)
    tok_b = _frame_to_token_idx(group_b_idx)
    tok_br = _frame_to_token_idx(bridge_idx)
    tok_a_br = _frame_to_token_idx(sorted(list(group_a_idx) + list(bridge_idx)))
    tok_b_br = _frame_to_token_idx(sorted(list(group_b_idx) + list(bridge_idx)))

    for layer_idx in sorted(masked_layers):
        attn_mod = model.decoder[layer_idx].attn
        for req_attr in ("qkv", "num_heads", "q_norm", "k_norm", "rope", "proj", "proj_drop"):
            if not hasattr(attn_mod, req_attr):
                raise AttributeError(f"Pi3 decoder[{layer_idx}].attn missing expected attribute '{req_attr}'")
        orig_fwd = attn_mod.forward
        originals.append((attn_mod, orig_fwd))

        def _make_wrapped(mod: Any, bound_layer_idx: int):
            def _wrapped_forward(
                x: torch.Tensor,
                attn_mask=None,
                xpos=None,
                kv_cache=None,
                ret_kv: bool = False,
            ):
                bsz, seq_len, dim = x.shape
                expected_seq = num_frames * tokens_per_frame
                if bsz != 1 or seq_len != expected_seq or kv_cache is not None:
                    raise ValueError(
                        f"Active masked layer {bound_layer_idx} received unsupported input: "
                        f"bsz={bsz}, seq_len={seq_len} (expected {expected_seq}), kv_cache={kv_cache is not None}"
                    )

                qkv = (
                    mod.qkv(x)
                    .reshape(bsz, seq_len, 3, mod.num_heads, dim // mod.num_heads)
                    .transpose(1, 3)
                )
                q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                q = mod.q_norm(q).to(v.dtype)
                k = mod.k_norm(k).to(v.dtype)
                if mod.rope is not None and xpos is not None:
                    q = mod.rope(q, xpos)
                    k = mod.rope(k, xpos)

                out = torch.zeros_like(q)
                if tok_a.numel() > 0:
                    out[:, :, tok_a, :] = _sdpa(
                        q[:, :, tok_a, :], k[:, :, tok_a_br, :], v[:, :, tok_a_br, :]
                    )
                if tok_b.numel() > 0:
                    out[:, :, tok_b, :] = _sdpa(
                        q[:, :, tok_b, :], k[:, :, tok_b_br, :], v[:, :, tok_b_br, :]
                    )
                if tok_br.numel() > 0:
                    out[:, :, tok_br, :] = _sdpa(q[:, :, tok_br, :], k, v)

                out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
                out = mod.proj(out)
                out = mod.proj_drop(out)
                if applied_layers is not None:
                    applied_layers.add(bound_layer_idx)
                if ret_kv:
                    return out, k, v
                return out

            return _wrapped_forward

        attn_mod.forward = _make_wrapped(attn_mod, layer_idx)

    return originals


def _restore_attention(originals: List[Tuple[Any, Any]]) -> None:
    for mod, orig_fwd in originals:
        mod.forward = orig_fwd


def _run_candidate2_bridge_kv(
    model: Any,
    imgs_gpu: torch.Tensor,
    group_a_idx: Sequence[int],
    group_b_idx: Sequence[int],
    bridge_idx: Sequence[int],
    tokens_per_frame: int,
    kv_mode: str = "bridge_only",
    cam_only: bool = True,
) -> Dict[str, Any]:
    """Candidate 2 ablation: Run Room A + Bridge with store_cache=True, then inject cached KV
    (either bridge_only or roomA_plus_bridge) into Room B inference via use_cache=True.

    Note: Pi3 applies 2D spatial RoPE per frame (no absolute frame-index PE), so cached K/V
    already carry frame-local 2D RoPE and require no frame-index offset adjustment. Empirically
    this multi-frame use_cache injection failed (192-260 cm) and is retained as a negative ablation.
    """
    if kv_mode not in {"bridge_only", "roomA_plus_bridge"}:
        raise ValueError(f"Unsupported kv_mode: {kv_mode}")
    a_with_br = sorted(list(group_a_idx) + list(bridge_idx))
    b_only = sorted(list(group_b_idx))
    if not a_with_br or not b_only:
        raise ValueError(
            f"Candidate 2 requires non-empty groups; got a_with_br={len(a_with_br)}, b_only={len(b_only)}"
        )
    bridge_pos_in_a = [a_with_br.index(i) for i in bridge_idx]

    model.cache = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_a = model(imgs_gpu[:, a_with_br], cam_only=cam_only, store_cache=True, use_cache=False)

    if kv_mode == "bridge_only":
        dev = imgs_gpu.device
        f = torch.tensor(bridge_pos_in_a, dtype=torch.long, device=dev)
        offsets = torch.arange(tokens_per_frame, dtype=torch.long, device=dev)
        br_tok = (f[:, None] * tokens_per_frame + offsets[None, :]).reshape(-1)
        for layer_idx in list(model.cache.keys()):
            model.cache[layer_idx] = {
                "k": model.cache[layer_idx]["k"][:, :, br_tok, :].contiguous(),
                "v": model.cache[layer_idx]["v"][:, :, br_tok, :].contiguous(),
            }

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res_b = model(imgs_gpu[:, b_only], cam_only=cam_only, store_cache=False, use_cache=True)

    model.cache = {}

    n_total = imgs_gpu.shape[1]
    poses = np.zeros((n_total, 4, 4), dtype=np.float32)
    poses_a = res_a["camera_poses"][0].float().cpu().numpy()
    poses_b = res_b["camera_poses"][0].float().cpu().numpy()
    for local_i, orig_i in enumerate(a_with_br):
        poses[orig_i] = poses_a[local_i]
    for local_i, orig_i in enumerate(b_only):
        poses[orig_i] = poses_b[local_i]

    out: Dict[str, Any] = {"camera_poses": poses}
    if not cam_only:
        pts_a = res_a["points"][0].float().cpu().numpy()
        conf_a = torch.sigmoid(res_a["conf"][0]).float().cpu().numpy()
        pts_b = res_b["points"][0].float().cpu().numpy()
        conf_b = torch.sigmoid(res_b["conf"][0]).float().cpu().numpy()
        h, w = pts_a.shape[1], pts_a.shape[2]
        pts = np.zeros((n_total, h, w, 3), dtype=np.float32)
        conf = np.zeros((n_total, h, w, 1), dtype=np.float32)
        for local_i, orig_i in enumerate(a_with_br):
            pts[orig_i] = pts_a[local_i]
            conf[orig_i] = conf_a[local_i]
        for local_i, orig_i in enumerate(b_only):
            pts[orig_i] = pts_b[local_i]
            conf[orig_i] = conf_b[local_i]
        out["points"] = pts
        out["conf"] = conf
    return out


def _subsample_colored_pointcloud(
    points: np.ndarray,
    conf: np.ndarray,
    imgs_rgb: np.ndarray,
    stride: int = 4,
    conf_percentile: float = 35.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample confident 3D points & RGB colors (0..255 uint8) for compact visualization."""
    pts_s = points[:, ::stride, ::stride, :].reshape(-1, 3)
    conf_s = conf[:, ::stride, ::stride, 0].reshape(-1)
    rgb_s = (imgs_rgb[:, ::stride, ::stride, :] * 255.0).clip(0, 255).astype(np.uint8).reshape(-1, 3)
    thresh = float(np.percentile(conf_s, conf_percentile))
    mask = np.isfinite(pts_s).all(axis=1) & (conf_s >= thresh)
    return pts_s[mask].astype(np.float32), rgb_s[mask]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1/combined/images")
    parser.add_argument("--weights-dir", default="/weights/pi3")
    parser.add_argument("--probe-npz", default="/probe-out/pi3_apart1_96_e1_probe.npz")
    parser.add_argument("--gt-npz", default="/gt-out/apart1_96_gt_covisibility.npz")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--sweep-mode", choices=["quick", "full54"], default="quick")
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)
    from pi3.models.pi3 import Pi3  # type: ignore
    from src.eval.sim3_eval import evaluate_reconstruction
    from src.interventions.auto_partition import partition_from_similarity_matrix

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")

    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()
    patch_size = int(getattr(model, "patch_size", 14))
    tokens_per_frame = int(model.patch_start_idx) + (args.height // patch_size) * (args.width // patch_size)
    all_global_layers = [i for i in range(len(model.decoder)) if i % 2 == 1]

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)
    n_frames = len(keys)

    gt = np.load(args.gt_npz, allow_pickle=True)
    pr = np.load(args.probe_npz, allow_pickle=True)
    _validate_aligned_keys(keys, gt["keys"], pr["keys"])
    gt_centers = gt["c2w_poses"][:, :3, 3]
    rooms = gt["owned_rooms"].tolist()
    is_bridge = gt["is_bridge"].astype(bool)

    # Oracle partition (GT rooms + 8 manual doorway bridges)
    oracle_br = [i for i in range(n_frames) if is_bridge[i]]
    oracle_a = [i for i in range(n_frames) if rooms[i] == "living" and not is_bridge[i]]
    oracle_b = [i for i in range(n_frames) if rooms[i] == "dining" and not is_bridge[i]]

    # Auto partition from L31 K_cosine (ZERO GT!)
    t_part0 = time.perf_counter()
    l31_idx = int(np.where(pr["layer_indices"] == 31)[0][0])
    auto_part = partition_from_similarity_matrix(pr["k_cosine_patch"][l31_idx], num_bridge=8)
    partition_elapsed_sec = round(time.perf_counter() - t_part0, 4)

    probe_meta_path = Path(args.probe_npz).with_name("pi3_apart1_96_e1_meta.json")
    probe_meta = json.loads(probe_meta_path.read_text(encoding="utf-8")) if probe_meta_path.exists() else {}
    probe_sec = float(probe_meta.get("inference_with_probe_sec", 0.0))
    probe_vram = float(probe_meta.get("peak_vram_mib", 0.0))

    # Measure auto partition purity against GT rooms (diagnostic only)
    c0_rooms = [rooms[i] for i in auto_part["cluster_0"]]
    c1_rooms = [rooms[i] for i in auto_part["cluster_1"]]
    auto_purity = max(
        (c0_rooms.count("living") + c1_rooms.count("dining")) / n_frames,
        (c0_rooms.count("dining") + c1_rooms.count("living")) / n_frames,
    )

    if args.sweep_mode == "full54":
        oracle_54 = [
            (cname, "mask", {"layers": lset, "part": (oracle_a, oracle_b, oracle_br)})
            for cname, lset in build_54_mask_conditions(all_global_layers)
        ]
        conditions = [("E1_baseline_k0", "mask", {"layers": set(), "part": (oracle_a, oracle_b, oracle_br)})] + oracle_54
    else:
        conditions = [
            ("E1_baseline_k0", "mask", {"layers": set(), "part": (oracle_a, oracle_b, oracle_br)}),
            # Candidate 1: Oracle front cumulative
            ("C1_oracle_front_1_L01", "mask", {"layers": set(all_global_layers[:1]), "part": (oracle_a, oracle_b, oracle_br)}),
            ("C1_oracle_front_3_L01_05", "mask", {"layers": set(all_global_layers[:3]), "part": (oracle_a, oracle_b, oracle_br)}),
            ("C1_oracle_front_5_L01_09", "mask", {"layers": set(all_global_layers[:5]), "part": (oracle_a, oracle_b, oracle_br)}),
            ("C1_oracle_front_9_L01_17", "mask", {"layers": set(all_global_layers[:9]), "part": (oracle_a, oracle_b, oracle_br)}),
            ("C1_oracle_front_13_L01_25", "mask", {"layers": set(all_global_layers[:13]), "part": (oracle_a, oracle_b, oracle_br)}),
            ("C1_oracle_all_18", "mask", {"layers": set(all_global_layers), "part": (oracle_a, oracle_b, oracle_br)}),
            # Candidate 1: Oracle back cumulative
            ("C1_oracle_back_3_L31_35", "mask", {"layers": set(all_global_layers[-3:]), "part": (oracle_a, oracle_b, oracle_br)}),
            ("C1_oracle_back_5_L27_35", "mask", {"layers": set(all_global_layers[-5:]), "part": (oracle_a, oracle_b, oracle_br)}),
            ("C1_oracle_back_9_L19_35", "mask", {"layers": set(all_global_layers[-9:]), "part": (oracle_a, oracle_b, oracle_br)}),
            # Candidate 2: Oracle Bridge KV injection
            ("C2_oracle_bridge_kv_only", "kv", {"kv_mode": "bridge_only", "part": (oracle_a, oracle_b, oracle_br)}),
            ("C2_oracle_roomA_plus_bridge_kv", "kv", {"kv_mode": "roomA_plus_bridge", "part": (oracle_a, oracle_b, oracle_br)}),
            # Auto L31 K_cosine (ZERO GT!) on Candidate 2 & Candidate 1
            ("C2_auto_L31_bridge_kv_only", "kv", {"kv_mode": "bridge_only", "part": (auto_part["group_a_only"], auto_part["group_b_only"], auto_part["bridge"])}),
            ("C2_auto_L31_roomA_plus_bridge_kv", "kv", {"kv_mode": "roomA_plus_bridge", "part": (auto_part["group_a_only"], auto_part["group_b_only"], auto_part["bridge"])}),
            ("C1_auto_L31_all_18", "mask", {"layers": set(all_global_layers), "part": (auto_part["group_a_only"], auto_part["group_b_only"], auto_part["bridge"])}),
            ("C1_auto_L31_front_5", "mask", {"layers": set(all_global_layers[:5]), "part": (auto_part["group_a_only"], auto_part["group_b_only"], auto_part["bridge"])}),
            ("C1_auto_L31_back_5", "mask", {"layers": set(all_global_layers[-5:]), "part": (auto_part["group_a_only"], auto_part["group_b_only"], auto_part["bridge"])}),
        ]

    results: Dict[str, Any] = {
        "auto_l31_partition": {
            "purity_vs_gt_rooms": round(auto_purity, 4),
            "group_a_only_n": len(auto_part["group_a_only"]),
            "group_b_only_n": len(auto_part["group_b_only"]),
            "bridge_indices": auto_part["bridge"],
            "bridge_keys": [keys[i] for i in auto_part["bridge"]],
        },
        "conditions": {},
    }
    saved_poses: Dict[str, np.ndarray] = {}

    for name, kind, cfg in conditions:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        ga, gb, br = cfg["part"]
        if kind == "mask":
            applied: Set[int] = set()
            originals = _install_bridge_preserving_attention(
                model, cfg["layers"], ga, gb, br, n_frames, tokens_per_frame, applied_layers=applied
            )
            try:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    poses = model(imgs_gpu, cam_only=True)["camera_poses"][0].float().cpu().numpy()
                if applied != cfg["layers"]:
                    raise RuntimeError(
                        f"Condition {name}: expected masked layers {sorted(cfg['layers'])}, applied {sorted(applied)}"
                    )
            finally:
                _restore_attention(originals)
        else:
            out_kv = _run_candidate2_bridge_kv(
                model, imgs_gpu, ga, gb, br, tokens_per_frame, kv_mode=cfg["kv_mode"], cam_only=True
            )
            poses = out_kv["camera_poses"]

        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        ev = evaluate_reconstruction(poses[:, :3, 3], gt_centers, rooms)
        ev["intervention_elapsed_sec"] = round(dt, 3)
        ev["intervention_peak_vram_mib"] = round(peak_vram_mib, 2)
        if "auto_L31" in name and probe_meta:
            ev["probe_elapsed_sec"] = round(probe_sec, 3)
            ev["partition_elapsed_sec"] = partition_elapsed_sec
            ev["end_to_end_elapsed_sec"] = round(probe_sec + partition_elapsed_sec + dt, 3)
            ev["end_to_end_peak_vram_mib"] = round(max(probe_vram, peak_vram_mib), 2)
        results["conditions"][name] = ev
        saved_poses[name] = poses
        print(
            f"{name:34s} | global={ev['global_sim3']['rmse_m']*100:6.2f}cm "
            f"| living={ev['inter_room_relative_error']['intra_room_independent_sim3']['living']['rmse_m']*100:5.2f}cm "
            f"| dining={ev['inter_room_relative_error']['intra_room_independent_sim3']['dining']['rmse_m']*100:5.2f}cm "
            f"| shift={ev['inter_room_relative_error']['rel_centroid_shift_m']*100:6.2f}cm "
            f"| rot={ev['inter_room_relative_error']['rel_rot_deg']:5.2f}deg | {dt:.1f}s",
            flush=True,
        )

    # Export FULL 3D colored point clouds (cam_only=False):
    # - Baseline E1 (no intervention)
    # - Best Oracle intervention (upper-bound diagnostic)
    # - Pre-specified fixed Auto L31 condition (ZERO GT used in selection!)
    oracle_names = [k for k in results["conditions"] if "oracle" in k]
    auto_names = [k for k in results["conditions"] if "auto_L31" in k]
    best_oracle = min(oracle_names, key=lambda k: results["conditions"][k]["global_sim3"]["rmse_m"]) if oracle_names else None
    fixed_auto = select_fixed_auto_export_condition(list(results["conditions"].keys()))
    oracle_selected_auto_diag = (
        min(auto_names, key=lambda k: results["conditions"][k]["global_sim3"]["rmse_m"]) if auto_names else None
    )
    results["best_oracle"] = best_oracle
    results["fixed_auto_l31_export"] = fixed_auto
    results["oracle_selected_best_auto_diagnostic"] = oracle_selected_auto_diag

    cond_map = {name: (kind, cfg) for name, kind, cfg in conditions}
    export_targets = [("baseline", "E1_baseline_k0")]
    if best_oracle is not None:
        export_targets.append(("best_oracle", best_oracle))
    if fixed_auto is not None:
        export_targets.append(("fixed_auto", fixed_auto))

    map_exports: Dict[str, Any] = {"keys": np.array(keys)}
    for tag, cname in export_targets:
        kind, cfg = cond_map[cname]
        ga, gb, br = cfg["part"]
        if kind == "mask":
            originals = _install_bridge_preserving_attention(
                model, cfg["layers"], ga, gb, br, n_frames, tokens_per_frame
            )
            try:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res_full = model(imgs_gpu, cam_only=False)
                pts = res_full["points"][0].float().cpu().numpy()
                conf = torch.sigmoid(res_full["conf"][0]).float().cpu().numpy()
                poses_full = res_full["camera_poses"][0].float().cpu().numpy()
            finally:
                _restore_attention(originals)
        else:
            res_full = _run_candidate2_bridge_kv(
                model, imgs_gpu, ga, gb, br, tokens_per_frame, kv_mode=cfg["kv_mode"], cam_only=False
            )
            pts = res_full["points"]
            conf = res_full["conf"]
            poses_full = res_full["camera_poses"]

        pc_xyz, pc_rgb = _subsample_colored_pointcloud(pts, conf, imgs_np, stride=4, conf_percentile=40.0)
        map_exports[f"{tag}_name"] = np.array(cname)
        map_exports[f"{tag}_poses"] = poses_full
        map_exports[f"{tag}_xyz"] = pc_xyz
        map_exports[f"{tag}_rgb"] = pc_rgb
        print(f"Exported 3D map [{tag}={cname}]: {pc_xyz.shape[0]} points", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "f04_interventions_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "f04_3d_maps_for_vis.npz", **map_exports)
    print(f"DONE. Best oracle={best_oracle}, Fixed auto export={fixed_auto}")


if __name__ == "__main__":
    main()
