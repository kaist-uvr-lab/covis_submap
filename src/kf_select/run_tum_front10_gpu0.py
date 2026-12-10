"""GPU0 verification for F-11D: TUM longoffice First-10-KF Front-Only -> Side/Back L31_K Unmapped Detection.

Builds a Pi3 KF KV cache using ONLY the first 10 frames (front view) of TUM longoffice,
then tracks all remaining 86 frames (going around the side, back, and returning to front)
with `use_cache=True`. Checks whether L31 K_cosine predicts:
  1. Unmapped viewpoints (low GT covisibility < 0.05 or viewing angle >= 60 deg from first 10 KFs).
  2. Actual KV-tracked pose jumps (pose error >= 10 cm / 20 cm under the 10-KF Sim(3) gauge).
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
from scipy.stats import spearmanr

from src.kf_select.map_recognition import compute_binary_roc_auc, score_query_against_key_banks


def compute_max_view_alignment_to_kfs(
    query_c2w: np.ndarray,
    kf_c2w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute max cosine alignment and min viewing-angle deviation (deg) of each query camera +Z axis to KFs."""
    q = np.asarray(query_c2w, dtype=np.float64)
    k = np.asarray(kf_c2w, dtype=np.float64)
    if q.ndim != 3 or q.shape[1:] != (4, 4) or k.ndim != 3 or k.shape[1:] != (4, 4):
        raise ValueError(f"Expected (N, 4, 4) poses, got q={q.shape}, k={k.shape}")
    q_dir = q[:, :3, 2]
    k_dir = k[:, :3, 2]
    q_dir = q_dir / np.maximum(np.linalg.norm(q_dir, axis=1, keepdims=True), 1e-8)
    k_dir = k_dir / np.maximum(np.linalg.norm(k_dir, axis=1, keepdims=True), 1e-8)
    dots = np.clip(q_dir @ k_dir.T, -1.0, 1.0)  # (Nq, Nkf)
    max_cos = dots.max(axis=1)
    min_deg = np.degrees(np.arccos(max_cos))
    return max_cos, min_deg


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    val = float(spearmanr(x, y).statistic)
    return round(val, 4) if np.isfinite(val) else None


def summarize_front_vs_unmapped_detection(
    l31_scores: np.ndarray,
    pose_errs_cm: np.ndarray,
    angle_degs: np.ndarray,
    gt_covis_max: np.ndarray | None = None,
    err_jump_thr_cm: float = 10.0,
    unmapped_deg_thr: float = 60.0,
    covis_thr: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate how accurately lower L31_K scores detect pose jumps and unmapped viewpoints."""
    s = np.asarray(l31_scores, dtype=np.float64)
    e = np.asarray(pose_errs_cm, dtype=np.float64)
    a = np.asarray(angle_degs, dtype=np.float64)
    if not (s.shape == e.shape == a.shape) or s.ndim != 1 or s.size < 2:
        raise ValueError("l31_scores, pose_errs_cm, angle_degs must be 1D arrays of equal length >= 2.")
    if not (np.isfinite(s).all() and np.isfinite(e).all() and np.isfinite(a).all()):
        raise ValueError("l31_scores, pose_errs_cm, and angle_degs must contain only finite values.")
    if gt_covis_max is not None:
        g_chk = np.asarray(gt_covis_max, dtype=np.float64)
        if g_chk.shape != s.shape or not np.isfinite(g_chk).all():
            raise ValueError("gt_covis_max must match l31_scores shape and contain only finite values.")

    # Negative score (-l31) is anomaly / unmapped score
    anomaly = -s
    jump_labels = e >= float(err_jump_thr_cm)
    angle_labels = a >= float(unmapped_deg_thr)

    auc_jump = compute_binary_roc_auc(anomaly, jump_labels) if (np.any(jump_labels) and np.any(~jump_labels)) else None
    auc_angle = compute_binary_roc_auc(anomaly, angle_labels) if (np.any(angle_labels) and np.any(~angle_labels)) else None
    rho_err = _safe_spearman(s, e)
    rho_angle = _safe_spearman(s, a)

    out: Dict[str, Any] = {
        "n_queries": int(s.size),
        "n_pose_jumps": int(jump_labels.sum()),
        "n_unmapped_angle": int(angle_labels.sum()),
        "auc_detect_pose_jump": round(auc_jump, 4) if auc_jump is not None else None,
        "auc_detect_unmapped_angle": round(auc_angle, 4) if auc_angle is not None else None,
        "spearman_l31_vs_pose_err": rho_err,
        "spearman_l31_vs_view_angle": rho_angle,
        "mean_l31_mapped_angle": round(float(s[~angle_labels].mean()), 4) if np.any(~angle_labels) else None,
        "mean_l31_unmapped_angle": round(float(s[angle_labels].mean()), 4) if np.any(angle_labels) else None,
        "mean_err_mapped_angle_cm": round(float(e[~angle_labels].mean()), 2) if np.any(~angle_labels) else None,
        "mean_err_unmapped_angle_cm": round(float(e[angle_labels].mean()), 2) if np.any(angle_labels) else None,
    }
    if gt_covis_max is not None:
        g = np.asarray(gt_covis_max, dtype=np.float64)
        unmapped_cov = g < float(covis_thr)
        auc_cov = compute_binary_roc_auc(anomaly, unmapped_cov) if (np.any(unmapped_cov) and np.any(~unmapped_cov)) else None
        out["n_unmapped_gt_covis"] = int(unmapped_cov.sum())
        out["auc_detect_unmapped_gt_covis"] = round(auc_cov, 4) if auc_cov is not None else None
        out["spearman_l31_vs_gt_covis"] = _safe_spearman(s, g)
    return out


def _extract_l31_and_poses(
    model: Any,
    imgs_gpu: torch.Tensor,
    device: torch.device,
    store_cache: bool = False,
    use_cache: bool = False,
    layer_idx: int = 31,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Pi3 forward (`cam_only=True`) and return (L31 normalized keys (H, N, D), c2w poses (N, 4, 4))."""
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
            k_norm = torch.nn.functional.normalize(k_f.mean(dim=2), dim=-1, eps=1e-8)
            captured["keys"] = k_norm.cpu().numpy().astype(np.float32)

    handle = blk.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    out = None
    try:
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(imgs_gpu, cam_only=True, store_cache=store_cache, use_cache=use_cache)
        poses = out["camera_poses"][0].float().cpu().numpy()
    finally:
        handle.remove()
        del out
    if "keys" not in captured:
        raise RuntimeError(f"Failed to capture L{layer_idx} keys.")
    return captured["keys"], poses


def aggregate_trajectory_segments(
    per_frame_rows: List[Dict[str, Any]],
    bins: List[Tuple[int, int, str]] | None = None,
) -> List[Dict[str, Any]]:
    """Aggregate per-frame L31_K / pose-error metrics across trajectory segments safely (no NaN on empty bins)."""
    use_bins = bins or [
        (10, 30, "front_to_side"),
        (30, 55, "side_to_back"),
        (55, 75, "back_to_side"),
        (75, 96, "return_to_front"),
    ]
    traj_bins: List[Dict[str, Any]] = []
    for lo, hi, label in use_bins:
        sub_r = [r for r in per_frame_rows if lo <= int(r["frame_id"]) < hi]
        if not sub_r:
            traj_bins.append(
                {
                    "segment": label,
                    "frames": f"{lo}..{hi-1}",
                    "n_frames": 0,
                    "mean_l31_k": None,
                    "mean_pose_err_cm": None,
                    "mean_angle_deg": None,
                    "mean_gt_covis": None,
                }
            )
            continue
        traj_bins.append(
            {
                "segment": label,
                "frames": f"{lo}..{hi-1}",
                "n_frames": len(sub_r),
                "mean_l31_k": round(float(np.mean([r["l31_k_cos"] for r in sub_r])), 4),
                "mean_pose_err_cm": round(float(np.mean([r["pose_err_cm"] for r in sub_r])), 2),
                "mean_angle_deg": round(float(np.mean([r["min_view_angle_deg"] for r in sub_r])), 1),
                "mean_gt_covis": round(float(np.mean([r["max_gt_covis_to_front10"] for r in sub_r])), 4),
            }
        )
    return traj_bins


def run_front_kf_tracking_eval(
    model: Any,
    imgs_gpu: torch.Tensor,
    gt_c2w: np.ndarray,
    gt_covis: np.ndarray,
    n_kf: int,
    device: torch.device,
    align_sim3_fn: Any,
    layer_idx: int = 31,
) -> Dict[str, Any]:
    """Build KV cache on first `n_kf` frames, track remaining frames 1-by-1, and evaluate under fixed KF Sim(3)."""
    n_total = int(imgs_gpu.shape[1])
    if n_kf < 3 or n_kf > n_total - 2:
        raise ValueError(f"Invalid n_init_kf={n_kf} for {n_total} frames (need >=3 KFs and >=2 queries).")

    kf_keys_bank, kf_poses = _extract_l31_and_poses(
        model, imgs_gpu[:, :n_kf], device, store_cache=True, use_cache=False, layer_idx=layer_idx
    )
    fit_kf = align_sim3_fn(kf_poses[:, :3, 3], gt_c2w[:n_kf, :3, 3])

    q_ids = list(range(n_kf, n_total))
    l31_scores: List[float] = []
    pose_errs_cm: List[float] = []
    per_frame_rows: List[Dict[str, Any]] = []

    _, min_angle_degs = compute_max_view_alignment_to_kfs(gt_c2w[q_ids], gt_c2w[:n_kf])
    gt_covis_max = gt_covis[q_ids, :n_kf].max(axis=1)

    t0 = time.perf_counter()
    for idx_pos, fid in enumerate(q_ids):
        qk, qp = _extract_l31_and_poses(
            model, imgs_gpu[:, [fid]], device, store_cache=False, use_cache=True, layer_idx=layer_idx
        )
        sc = score_query_against_key_banks(qk[:, 0, :], {"front10": kf_keys_bank}, topk=4)["best_score"]
        pred_t = fit_kf.scale * (fit_kf.rotation @ qp[0, :3, 3]) + fit_kf.translation
        err_cm = float(np.linalg.norm(pred_t - gt_c2w[fid, :3, 3])) * 100.0
        l31_scores.append(float(sc))
        pose_errs_cm.append(err_cm)
        per_frame_rows.append(
            {
                "frame_id": fid,
                "l31_k_cos": round(float(sc), 4),
                "pose_err_cm": round(err_cm, 2),
                "min_view_angle_deg": round(float(min_angle_degs[idx_pos]), 1),
                "max_gt_covis_to_front10": round(float(gt_covis_max[idx_pos]), 4),
            }
        )
    elapsed = time.perf_counter() - t0
    if hasattr(model, "cache"):
        model.cache = {}
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary_10 = summarize_front_vs_unmapped_detection(
        np.array(l31_scores), np.array(pose_errs_cm), min_angle_degs, gt_covis_max, err_jump_thr_cm=10.0, unmapped_deg_thr=60.0
    )
    summary_20 = summarize_front_vs_unmapped_detection(
        np.array(l31_scores), np.array(pose_errs_cm), min_angle_degs, gt_covis_max, err_jump_thr_cm=20.0, unmapped_deg_thr=60.0
    )
    traj_bins = aggregate_trajectory_segments(per_frame_rows)

    return {
        "scene": "TUM_longoffice",
        "n_init_kf": n_kf,
        "init_kf_ate_cm": round(float(fit_kf.rmse_m) * 100.0, 2),
        "track_elapsed_sec": round(elapsed, 3),
        "summary_jump_10cm": summary_10,
        "summary_jump_20cm": summary_20,
        "trajectory_segments": traj_bins,
        "per_frame": per_frame_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/tum_longoffice")
    parser.add_argument("--gt-npz", default="/gt-out/tum_longoffice_96_gt_covisibility.npz")
    parser.add_argument("--weights-dir", default="/weights/kv_tracker/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--n-init-kf", type=int, default=10)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--pi3-path", default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"))
    parser.add_argument("--probe-path", default=os.environ.get("PROBE_SRC_PATH", "/probe-src"))
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)

    from pi3.models.pi3 import Pi3  # type: ignore
    from src.eval.sim3_eval import align_sim3_umeyama

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    with np.load(args.gt_npz, allow_pickle=True) as gt:
        if not np.array_equal(np.array(keys), gt["keys"]):
            raise ValueError("TUM longoffice key mismatch with GT NPZ.")
        gt_c2w = gt["c2w_poses"].copy()
        gt_covis = gt["sym_mean"].copy()

    n_kf = int(args.n_init_kf)
    if n_kf < 3 or n_kf > len(keys) - 2:
        raise ValueError(f"Invalid n_init_kf={n_kf} for {len(keys)} frames (need >=3 KFs and >=2 queries).")

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()

    imgs_np = np.stack(
        [np.asarray(Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC), dtype=np.float32) / 255.0 for p in paths],
        axis=0,
    )
    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)

    result = run_front_kf_tracking_eval(
        model=model,
        imgs_gpu=imgs_gpu,
        gt_c2w=gt_c2w,
        gt_covis=gt_covis,
        n_kf=n_kf,
        device=device,
        align_sim3_fn=align_sim3_umeyama,
        layer_idx=31,
    )
    summary_10 = result["summary_jump_10cm"]
    summary_20 = result["summary_jump_20cm"]
    traj_bins = result["trajectory_segments"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "f11d_tum_front10_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )

    print(f"=== F-11D TUM longoffice Front-10-KF (init ATE={result['init_kf_ate_cm']:.2f}cm) ===")
    print(
        f"L31_K vs PoseErr Spearman={summary_10['spearman_l31_vs_pose_err']} | "
        f"vs GT_Covis Spearman={summary_10['spearman_l31_vs_gt_covis']}"
    )
    print(
        f"Detect PoseJump>=10cm AUC={summary_10['auc_detect_pose_jump']} | "
        f">=20cm AUC={summary_20['auc_detect_pose_jump']} | "
        f"Unmapped(GT<0.05) AUC={summary_10['auc_detect_unmapped_gt_covis']} | "
        f"Unmapped(Angle>=60deg) AUC={summary_10['auc_detect_unmapped_angle']}"
    )
    for b in traj_bins:
        if b["n_frames"] == 0:
            print(f"  {b['segment']:16s} ({b['frames']:6s}) | empty")
        else:
            print(
                f"  {b['segment']:16s} ({b['frames']:6s}) | L31_K={b['mean_l31_k']:.3f} "
                f"| PoseErr={b['mean_pose_err_cm']:6.1f}cm | Angle={b['mean_angle_deg']:5.1f}deg | GT_Cov={b['mean_gt_covis']:.3f}"
            )


if __name__ == "__main__":
    main()
