"""GPU0 verification for F-11C: Online KV-Cache L31 Map/Room Recognition & Out-of-Map Detection.

Tests whether L31 K_cosine from a frozen Pi3 model with submap KF KV caches (NO external VPR, NO GT):
  1. Recognizes which room an unseen held-out query belongs to (Apart-1 Living vs Dining).
  2. Distinguishes In-Map queries (Apart-1) from Out-of-Map queries (Apart-2, Office-0).
Compares two query modes:
  - Mode A (`kv_cache_cross`): query runs with `use_cache=True` against each submap's KF KV cache.
  - Mode B (`solo_n1`): query runs alone (`N=1, use_cache=False`) once, then matched against cached key banks.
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


def _extract_l31_frame_keys(
    model: Any,
    imgs_gpu: torch.Tensor,
    device: torch.device,
    store_cache: bool = False,
    use_cache: bool = False,
    layer_idx: int = 31,
) -> np.ndarray:
    """Run Pi3 forward (`cam_only=True`) and capture normalized frame-averaged patch Keys at `layer_idx` -> (H, N, D)."""
    _, n_frames, _, _, _ = imgs_gpu.shape
    patch_start_idx = int(getattr(model, "patch_start_idx", 5))
    blk = model.decoder[layer_idx]
    attn_mod = blk.attn
    captured: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _pre_hook(_module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        x = args[0]
        xpos = kwargs.get("xpos", args[1] if len(args) > 1 else None)
        bsz, seq_len, dim = x.shape
        if bsz != 1 or seq_len % n_frames != 0:
            return
        tpf = seq_len // n_frames
        nh = attn_mod.num_heads
        hd = dim // nh
        x_norm = blk.norm1(x)
        qkv = attn_mod.qkv(x_norm).reshape(bsz, seq_len, 3, nh, hd).transpose(1, 3)
        k = qkv[:, :, 1]
        if getattr(attn_mod, "k_norm", None) is not None:
            k = attn_mod.k_norm(k)
        if getattr(attn_mod, "rope", None) is not None and xpos is not None:
            k = attn_mod.rope(k, xpos)
        with torch.amp.autocast(device.type, enabled=False):
            k_f = k[0].float().reshape(nh, n_frames, tpf, hd)[:, :, patch_start_idx:, :]
            k_mean = k_f.mean(dim=2)  # (H, N, D)
            k_norm = torch.nn.functional.normalize(k_mean, dim=-1, eps=1e-8)
            captured["keys"] = k_norm.cpu().numpy().astype(np.float32)

    handle = blk.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    out = None
    try:
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(imgs_gpu, cam_only=True, store_cache=store_cache, use_cache=use_cache)
    finally:
        handle.remove()
        del out
    if "keys" not in captured:
        raise RuntimeError(f"Failed to capture L{layer_idx} keys for shape {tuple(imgs_gpu.shape)}.")
    return captured["keys"]


def split_map_pool_and_heldout_queries(n_frames: int) -> Tuple[List[int], List[int]]:
    """Deterministic zero-GT split into strictly disjoint map-building pool (even) and unseen held-out queries (odd)."""
    if n_frames < 8:
        raise ValueError(f"Need at least 8 frames to split map pool and held-out queries, got {n_frames}.")
    map_pool = [i for i in range(n_frames) if i % 2 == 0]
    heldout = [i for i in range(n_frames) if i % 2 == 1]
    return map_pool, heldout


def allocate_submap_kf_budgets(
    n_a_only: int,
    n_b_only: int,
    n_bridge: int,
    k_total: int,
) -> Tuple[int, int]:
    """Allocate per-submap KF budgets (including shared bridges), guaranteeing >=1 non-bridge KF per submap."""
    if n_a_only < 1 or n_b_only < 1:
        raise ValueError(f"Each submap needs >=1 non-bridge frame, got n_a_only={n_a_only}, n_b_only={n_b_only}.")
    min_required = int(n_bridge) + 2
    if int(k_total) < min_required:
        raise ValueError(
            f"k_total ({k_total}) must be >= n_bridge + 2 ({min_required}) so each submap gets >=1 non-bridge KF."
        )
    max_possible = int(n_bridge) + int(n_a_only) + int(n_b_only)
    eff_total = min(int(k_total), max_possible)
    rem_nonbr = eff_total - int(n_bridge) - 2  # reserve 1 non-bridge for A and 1 for B
    extra_a = min(int(round(rem_nonbr * (n_a_only / float(n_a_only + n_b_only)))), n_a_only - 1)
    extra_b = min(rem_nonbr - extra_a, n_b_only - 1)
    # Redistribute any leftover if one cluster saturated
    leftover = rem_nonbr - extra_a - extra_b
    if leftover > 0 and extra_a < n_a_only - 1:
        add_a = min(leftover, (n_a_only - 1) - extra_a)
        extra_a += add_a
        leftover -= add_a
    if leftover > 0 and extra_b < n_b_only - 1:
        extra_b += min(leftover, (n_b_only - 1) - extra_b)
    return int(n_bridge) + 1 + extra_a, int(n_bridge) + 1 + extra_b


def _load_images(paths: List[Path], width: int, height: int, device: torch.device) -> torch.Tensor:
    arr = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((width, height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    return torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apart1-dir", default="/data/apart1/combined/images")
    parser.add_argument("--apart2-dir", default="/data/apart2/combined/images")
    parser.add_argument("--office0-dir", default="/office0/combined/images")
    parser.add_argument("--probe-npz", default="/probe-out/pi3_apart1_96_e1_probe.npz")
    parser.add_argument("--gt-npz", default="/gt-out/apart1_96_gt_covisibility.npz")
    parser.add_argument("--weights-dir", default="/weights/kv_tracker/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--k-total", type=int, default=24)
    parser.add_argument("--n-oom-per-scene", type=int, default=24)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.benchmark_rigor.run_f10_rigor_gpu0 import _run_pi3_lowres_l31_probe
    from src.interventions.auto_partition import partition_from_similarity_matrix
    from src.kf_select.map_recognition import compute_binary_roc_auc, score_query_against_key_banks
    from src.kf_select.minimal_kf import select_minimal_covis_keyframes

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()

    a1_paths = sorted(p for p in Path(args.apart1_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    a1_keys = [p.stem for p in a1_paths]
    with np.load(args.gt_npz, allow_pickle=True) as gt:
        if not np.array_equal(np.array(a1_keys), gt["keys"]):
            raise ValueError("Apart-1 key mismatch with GT NPZ.")
        gt_rooms = gt["owned_rooms"].tolist()
        gt_is_bridge = gt["is_bridge"].astype(bool).copy()

    # 1. STRICTLY disjoint split BEFORE any probing or map building (ZERO GT, ZERO query leakage!)
    map_pool_ids, heldout_all_ids = split_map_pool_and_heldout_queries(len(a1_paths))
    assert set(map_pool_ids).isdisjoint(set(heldout_all_ids))

    # 2. Run 1st-pass low-res probe STRICTLY on map_pool_ids (never touching held-out queries)
    imgs_map_low = _load_images([a1_paths[i] for i in map_pool_ids], 252, 140, device)
    map_probe = _run_pi3_lowres_l31_probe(model, imgs_map_low, device)
    del imgs_map_low
    gc.collect()
    torch.cuda.empty_cache()

    l31_k_map = map_probe["k_cos"]
    l31_attn_map = map_probe["attn_patch"]

    part = partition_from_similarity_matrix(l31_k_map, num_bridge=8, bridge_score_mat=l31_attn_map, bridge_topk=4)
    bridge_loc = part["bridge"]
    sub_a_loc = sorted(part["group_a_only"] + bridge_loc)
    sub_b_loc = sorted(part["group_b_only"] + bridge_loc)
    tau_attn_conn = float(np.percentile(l31_attn_map[l31_attn_map > 0], 40.0))
    k_a, k_b = allocate_submap_kf_budgets(len(part["group_a_only"]), len(part["group_b_only"]), len(bridge_loc), args.k_total)

    kfs_a_loc = select_minimal_covis_keyframes(
        sub_a_loc, l31_k_map, l31_attn_map, mandatory_indices=bridge_loc, max_kf=k_a, tau_cov=0.70, tau_conn_min=tau_attn_conn
    )["selected_kfs"]
    kfs_b_loc = select_minimal_covis_keyframes(
        sub_b_loc, l31_k_map, l31_attn_map, mandatory_indices=bridge_loc, max_kf=k_b, tau_cov=0.70, tau_conn_min=tau_attn_conn
    )["selected_kfs"]

    # Map local pool indices back to original Apart-1 frame IDs
    kfs_a = [map_pool_ids[loc] for loc in kfs_a_loc]
    kfs_b = [map_pool_ids[loc] for loc in kfs_b_loc]
    bridge = [map_pool_ids[loc] for loc in bridge_loc]

    # Identify majority GT room label for submap A and B (post-hoc eval mapping only!)
    a_only_rooms = [gt_rooms[map_pool_ids[loc]] for loc in part["group_a_only"]]
    b_only_rooms = [gt_rooms[map_pool_ids[loc]] for loc in part["group_b_only"]]
    room_name_a = max(set(a_only_rooms), key=a_only_rooms.count)
    room_name_b = max(set(b_only_rooms), key=b_only_rooms.count)

    # Strictly unseen held-out In-Map queries: odd frames (never seen in 1st-pass probe OR KF caches!), excluding GT bridges
    inmap_query_ids = [i for i in heldout_all_ids if not gt_is_bridge[i]]

    # Out-of-Map queries: evenly sampled frames from Apart-2 and Office-0
    a2_all = sorted(p for p in Path(args.apart2_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    o0_all = sorted(p for p in Path(args.office0_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    a2_pick = [a2_all[i] for i in np.linspace(0, len(a2_all) - 1, num=args.n_oom_per_scene, dtype=int)]
    o0_pick = [o0_all[i] for i in np.linspace(0, len(o0_all) - 1, num=args.n_oom_per_scene, dtype=int)]

    imgs_a1 = _load_images(a1_paths, args.width, args.height, device)
    imgs_a2 = _load_images(a2_pick, args.width, args.height, device)
    imgs_o0 = _load_images(o0_pick, args.width, args.height, device)

    # Build Submap A & B KF KV caches (store non-bridge KF keys for crisp room banks + keep caches on CPU/GPU)
    bank_a_full = _extract_l31_frame_keys(model, imgs_a1[:, kfs_a], device, store_cache=True, use_cache=False)
    cache_a = {k: {kk: vv.detach().cpu() for kk, vv in v.items()} for k, v in model.cache.items()}
    model.cache = {}
    gc.collect()
    torch.cuda.empty_cache()

    bank_b_full = _extract_l31_frame_keys(model, imgs_a1[:, kfs_b], device, store_cache=True, use_cache=False)
    cache_b = {k: {kk: vv.detach().cpu() for kk, vv in v.items()} for k, v in model.cache.items()}
    model.cache = {}
    gc.collect()
    torch.cuda.empty_cache()

    # Use non-bridge KF keys in each bank so room identity is sharp (zero GT: uses auto bridge set!)
    br_set = set(bridge)
    nonbr_a_loc = [loc for loc, orig in enumerate(kfs_a) if orig not in br_set]
    nonbr_b_loc = [loc for loc, orig in enumerate(kfs_b) if orig not in br_set]
    banks = {
        "A": bank_a_full[:, nonbr_a_loc, :],
        "B": bank_b_full[:, nonbr_b_loc, :],
    }

    def _load_cache_to_gpu(c_cpu: Dict[int, Dict[str, torch.Tensor]]) -> None:
        model.cache = {k: {kk: vv.to(device) for kk, vv in v.items()} for k, v in c_cpu.items()}

    # Evaluate Mode A (KV-Cache use_cache=True) and Mode B (Solo N=1)
    mode_results: Dict[str, Any] = {}
    for mode in ["kv_cache_cross", "solo_n1"]:
        t0 = time.perf_counter()
        in_correct = 0
        in_best_scores: List[float] = []
        oom_a2_scores: List[float] = []
        oom_o0_scores: List[float] = []

        if mode == "kv_cache_cross":
            # Run all queries against cache A, then against cache B
            def _score_batch_kv(q_tensors: List[torch.Tensor]) -> List[Dict[str, Any]]:
                q_keys_a: List[np.ndarray] = []
                _load_cache_to_gpu(cache_a)
                for qt in q_tensors:
                    q_keys_a.append(_extract_l31_frame_keys(model, qt, device, store_cache=False, use_cache=True)[:, 0, :])
                model.cache = {}
                torch.cuda.empty_cache()

                q_keys_b: List[np.ndarray] = []
                _load_cache_to_gpu(cache_b)
                for qt in q_tensors:
                    q_keys_b.append(_extract_l31_frame_keys(model, qt, device, store_cache=False, use_cache=True)[:, 0, :])
                model.cache = {}
                torch.cuda.empty_cache()

                outs: List[Dict[str, Any]] = []
                for ka, kb in zip(q_keys_a, q_keys_b):
                    sa = score_query_against_key_banks(ka, {"A": banks["A"]}, topk=4)["best_score"]
                    sb = score_query_against_key_banks(kb, {"B": banks["B"]}, topk=4)["best_score"]
                    best_sub = "A" if sa >= sb else "B"
                    outs.append({"best_submap": best_sub, "best_score": max(sa, sb), "sa": sa, "sb": sb})
                return outs

            in_res = _score_batch_kv([imgs_a1[:, [i]] for i in inmap_query_ids])
            a2_res = _score_batch_kv([imgs_a2[:, [i]] for i in range(args.n_oom_per_scene)])
            o0_res = _score_batch_kv([imgs_o0[:, [i]] for i in range(args.n_oom_per_scene)])
        else:
            in_res = [
                score_query_against_key_banks(
                    _extract_l31_frame_keys(model, imgs_a1[:, [i]], device, store_cache=False, use_cache=False)[:, 0, :],
                    banks,
                    topk=4,
                )
                for i in inmap_query_ids
            ]
            a2_res = [
                score_query_against_key_banks(
                    _extract_l31_frame_keys(model, imgs_a2[:, [i]], device, store_cache=False, use_cache=False)[:, 0, :],
                    banks,
                    topk=4,
                )
                for i in range(args.n_oom_per_scene)
            ]
            o0_res = [
                score_query_against_key_banks(
                    _extract_l31_frame_keys(model, imgs_o0[:, [i]], device, store_cache=False, use_cache=False)[:, 0, :],
                    banks,
                    topk=4,
                )
                for i in range(args.n_oom_per_scene)
            ]

        elapsed = time.perf_counter() - t0
        for qid, r in zip(inmap_query_ids, in_res):
            pred_room = room_name_a if r["best_submap"] == "A" else room_name_b
            if pred_room == gt_rooms[qid]:
                in_correct += 1
            in_best_scores.append(float(r["best_score"]))
        oom_a2_scores = [float(r["best_score"]) for r in a2_res]
        oom_o0_scores = [float(r["best_score"]) for r in o0_res]

        oom_all = oom_a2_scores + oom_o0_scores
        auc_all = compute_binary_roc_auc(in_best_scores + oom_all, [True] * len(in_best_scores) + [False] * len(oom_all))
        auc_a2 = compute_binary_roc_auc(in_best_scores + oom_a2_scores, [True] * len(in_best_scores) + [False] * len(oom_a2_scores))
        auc_o0 = compute_binary_roc_auc(in_best_scores + oom_o0_scores, [True] * len(in_best_scores) + [False] * len(oom_o0_scores))
        acc = in_correct / float(len(inmap_query_ids))
        ms_per_q = (elapsed / float(len(inmap_query_ids) + len(oom_all))) * 1000.0

        mode_results[mode] = {
            "n_inmap_queries": len(inmap_query_ids),
            "n_oom_apart2": len(oom_a2_scores),
            "n_oom_office0": len(oom_o0_scores),
            "room_recognition_top1_acc": round(acc, 4),
            "room_recognition_correct": f"{in_correct}/{len(inmap_query_ids)}",
            "inmap_mean_score": round(float(np.mean(in_best_scores)), 4),
            "oom_apart2_mean_score": round(float(np.mean(oom_a2_scores)), 4),
            "oom_office0_mean_score": round(float(np.mean(oom_o0_scores)), 4),
            "oom_detection_auc_all": round(auc_all, 4),
            "oom_detection_auc_vs_apart2": round(auc_a2, 4),
            "oom_detection_auc_vs_office0": round(auc_o0, 4),
            "ms_per_query": round(ms_per_q, 2),
        }
        print(
            f"[{mode:14s}] Room Top-1={acc*100:5.1f}% ({in_correct}/{len(inmap_query_ids)}) "
            f"| InMap={np.mean(in_best_scores):.3f} vs A2={np.mean(oom_a2_scores):.3f}, O0={np.mean(oom_o0_scores):.3f} "
            f"| OOM_AUC(all)={auc_all:.4f} (vsA2={auc_a2:.4f}, vsO0={auc_o0:.4f}) | {ms_per_q:.1f}ms/q",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "map_scene": "Apart-1",
        "k_total_kf": args.k_total,
        "room_map_eval_only": {"A": room_name_a, "B": room_name_b},
        "modes": mode_results,
    }
    (out_dir / "f11c_map_recognition_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
