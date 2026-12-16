"""GPU benchmark runner for F-22: Joint vs Naive max-delta_K vs Marginal-Gain Multi-Way Spectral K on Oxford CSD."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.eval.sim3_eval import align_sim3_umeyama
from src.kway_submap.recursive_kway import stitch_kway_mst_sim3
from src.multiway_spectral.csd_loader import get_default_csd_root, load_csd_sampled_scene
from src.multiway_spectral.partitioner import MultiWaySpectralConfig, multiway_spectral_partition

DEFAULT_PI3_SRC = Path(r"D:\_code\DynaMapBridge_SLAM\tmp_pi3_source")
DEFAULT_PI3_WEIGHTS = Path(
    r"D:\AI_Workspace\cache\huggingface\hub\models--yyfz233--Pi3\snapshots\ae722e7039287d0c8fde9f11f197f804f44b510c"
)
DEFAULT_OUT_JSON = Path("docs/multiway_spectral/csd_benchmark_results.json")

CSD_BENCHMARK_SCENES: List[Tuple[str, str, List[str]]] = [
    ("csd_house_dining2kitchen", "House", ["diningroom2kitchen"]),
    ("csd_flat_study2sitting", "Flat", ["study2sittingroom"]),
    ("csd_priory_living2dining", "Priory", ["living2dining"]),
    ("csd_flat_4rooms", "Flat", ["bathroom2study", "kitchen2study", "study2sittingroom", "turret2sittingroom"]),
    ("csd_priory_3rooms", "Priory", ["kitchen2dining", "living2dining", "dining2guest"]),
]

REQUIRED_JSON_FIELDS = {
    "scene",
    "subset",
    "seqs",
    "joint_ate_cm",
    "joint_med_cm",
    "joint_time_s",
    "joint_vram_gb",
    "naive_k",
    "naive_ate_cm",
    "mg_k",
    "mg_delta_k",
    "mg_cluster_sizes",
    "mg_ate_cm",
    "mg_med_cm",
    "mg_time_s",
    "mg_vram_gb",
    "peak_vram_ok",
}


def eval_global_sim3_ate_cm(pred_centers: np.ndarray, gt_centers: np.ndarray) -> Tuple[float, float]:
    """Single global Umeyama Sim(3) ATE RMSE and median (cm) using F-01 align_sim3_umeyama."""
    fit = align_sim3_umeyama(np.asarray(pred_centers, dtype=np.float64), np.asarray(gt_centers, dtype=np.float64))
    errs_cm = np.asarray(fit.errors_m, dtype=np.float64) * 100.0
    return float(fit.rmse_m * 100.0), float(np.median(errs_cm))


def _run_pi3_forward(model: Any, imgs_np: np.ndarray, device: Any, extract_l31: bool = False):
    import torch

    n_frames, h_img, w_img, _ = imgs_np.shape
    hp, wp = h_img // 14, w_img // 14
    psi = int(model.patch_start_idx)
    tpf = psi + hp * wp
    captured: Dict[str, np.ndarray] = {}
    handle = None

    if extract_l31:
        attn_mod = model.decoder[31].attn

        def _hook(_m: Any, args: Any, kwargs: Any) -> None:
            x = args[0]
            xpos = kwargs.get("xpos", args[2] if len(args) > 2 else None)
            bsz, seq_len, dim = x.shape
            if bsz != 1 or seq_len != n_frames * tpf:
                return
            nh = attn_mod.num_heads
            hd = dim // nh
            qkv = attn_mod.qkv(x).reshape(bsz, seq_len, 3, nh, hd).transpose(1, 3)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q = attn_mod.q_norm(q).to(v.dtype)
            k = attn_mod.k_norm(k).to(v.dtype)
            if attn_mod.rope is not None and xpos is not None:
                q = attn_mod.rope(q, xpos)
                k = attn_mod.rope(k, xpos)

            k_p = k[0].float().reshape(nh, n_frames, tpf, hd)[:, :, psi:, :]
            km = k_p.mean(dim=2)
            km = km / km.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            s_k = torch.einsum("hid,hjd->ij", km, km) / nh
            captured["S_K"] = s_k.cpu().numpy().astype(np.float32)

            scale = float(getattr(attn_mod, "scale", hd ** -0.5))
            q_s = q[0].float() * scale
            k_t = k[0].float().transpose(1, 2)
            a_mat = torch.zeros((n_frames, n_frames), device=q.device, dtype=torch.float32)
            for i in range(n_frames):
                qs = q_s[:, i * tpf + psi : (i + 1) * tpf, :]
                logits = torch.matmul(qs, k_t)
                probs = torch.softmax(logits, dim=-1).reshape(nh, hp * wp, n_frames, tpf)
                a_mat[i] = probs[:, :, :, psi:].sum(dim=-1).mean(dim=(0, 1))
            captured["S_A"] = (0.5 * (a_mat + a_mat.T)).cpu().numpy().astype(np.float32)

        handle = attn_mod.register_forward_pre_hook(_hook, with_kwargs=True)

    imgs_gpu = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    out = None
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(imgs_gpu)
        poses = out["camera_poses"][0].float().cpu().numpy()
        pts = out["points"][0].float().cpu().numpy()
        conf = torch.sigmoid(out["conf"][0]).float().cpu().numpy()  # (N, H, W, 1)
    finally:
        if handle is not None:
            handle.remove()
        del out, imgs_gpu
    dt = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    torch.cuda.empty_cache()
    gc.collect()
    return poses, pts, conf, captured, dt, peak_gb


def _run_partition_and_stitch(
    model: Any,
    imgs_hi: np.ndarray,
    gt_centers: np.ndarray,
    s_k: np.ndarray,
    s_a: np.ndarray,
    t_probe: float,
    v_probe: float,
    joint_ate: float,
    joint_med: float,
    joint_t: float,
    joint_v: float,
    cfg: MultiWaySpectralConfig,
    device: Any,
) -> Tuple[Dict[str, Any], float, float, float, float]:
    plan = multiway_spectral_partition(s_k, s_a, cfg=cfg)
    if plan["num_clusters"] == 1:
        return plan, joint_ate, joint_med, t_probe + joint_t, max(v_probe, joint_v)

    sub_outputs: Dict[int, Dict[str, Any]] = {}
    t_sub = 0.0
    max_v = v_probe
    for cid, flist in enumerate(plan["submap_frame_lists"]):
        p, pts, cf, _, dt, vram = _run_pi3_forward(model, imgs_hi[flist], device, extract_l31=False)
        sub_outputs[cid] = {"frame_ids": flist, "poses": p, "pts": pts, "conf": cf}
        t_sub += dt
        max_v = max(max_v, vram)

    stitched = stitch_kway_mst_sim3(
        n_frames=len(imgs_hi),
        core_clusters=plan["core_clusters"],
        mst_edges=plan["mst_edges"],
        submap_outputs=sub_outputs,
        align_sim3_fn=align_sim3_umeyama,
        stride=4,
        conf_percentile=50.0,
    )
    ate, med = eval_global_sim3_ate_cm(stitched["global_poses"][:, :3, 3], gt_centers)
    return plan, ate, med, t_probe + t_sub, max_v


def validate_results_json(out_path: Path, max_vram_gb: float = 12.0) -> None:
    data = json.loads(out_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != len(CSD_BENCHMARK_SCENES):
        raise ValueError(f"Expected {len(CSD_BENCHMARK_SCENES)} scene records, got {len(data) if isinstance(data, list) else type(data)}")
    for rec in data:
        missing = REQUIRED_JSON_FIELDS - set(rec.keys())
        if missing:
            raise ValueError(f"Missing required JSON fields in {rec.get('scene')}: {missing}")
        for num_k in ("joint_ate_cm", "naive_ate_cm", "mg_ate_cm", "mg_med_cm", "mg_vram_gb"):
            if not np.isfinite(float(rec[num_k])):
                raise ValueError(f"Non-finite metric {num_k}={rec[num_k]} in {rec['scene']}")
        if not rec["peak_vram_ok"] or float(rec["mg_vram_gb"]) >= max_vram_gb:
            raise ValueError(f"Peak VRAM budget exceeded in {rec['scene']}: {rec['mg_vram_gb']} GB >= {max_vram_gb} GB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csd-root", type=Path, default=get_default_csd_root())
    parser.add_argument("--pi3-src", type=Path, default=DEFAULT_PI3_SRC)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_PI3_WEIGHTS)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--validate-output", action="store_true")
    args = parser.parse_args()

    import torch

    sys.path.insert(0, str(args.pi3_src))
    from pi3.models.pi3 import Pi3  # type: ignore

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(str(args.weights_dir)).to(device).eval()

    cfg_mg = MultiWaySpectralConfig(mode="marginal_gain")
    cfg_naive = MultiWaySpectralConfig(mode="naive_max")
    records: List[Dict[str, Any]] = []

    for sname, subset, seqs in CSD_BENCHMARK_SCENES:
        try:
            imgs_hi, poses_gt, _, _ = load_csd_sampled_scene(subset, seqs, total_frames=96, width=448, height=252, csd_root=args.csd_root)
            imgs_lo, _, _, _ = load_csd_sampled_scene(subset, seqs, total_frames=96, width=252, height=140, csd_root=args.csd_root)
            gt_centers = poses_gt[:, :3, 3]

            p_joint, _, _, _, t_joint, v_joint = _run_pi3_forward(model, imgs_hi, device, extract_l31=False)
            ate_j, med_j = eval_global_sim3_ate_cm(p_joint[:, :3, 3], gt_centers)

            _, _, _, cap, t_probe, v_probe = _run_pi3_forward(model, imgs_lo, device, extract_l31=True)
            s_k, s_a = cap["S_K"], cap["S_A"]

            plan_n, ate_n, _, _, _ = _run_partition_and_stitch(
                model, imgs_hi, gt_centers, s_k, s_a, t_probe, v_probe, ate_j, med_j, t_joint, v_joint, cfg_naive, device
            )
            plan_mg, ate_mg, med_mg, t_mg, v_mg = _run_partition_and_stitch(
                model, imgs_hi, gt_centers, s_k, s_a, t_probe, v_probe, ate_j, med_j, t_joint, v_joint, cfg_mg, device
            )

            rec = {
                "scene": sname,
                "subset": subset,
                "seqs": seqs,
                "joint_ate_cm": round(ate_j, 2),
                "joint_med_cm": round(med_j, 2),
                "joint_time_s": round(t_joint, 2),
                "joint_vram_gb": round(v_joint, 2),
                "naive_k": int(plan_n["num_clusters"]),
                "naive_ate_cm": round(ate_n, 2),
                "mg_k": int(plan_mg["num_clusters"]),
                "mg_delta_k": float(plan_mg["delta_k"]),
                "mg_cluster_sizes": [len(c) for c in plan_mg["core_clusters"]],
                "mg_ate_cm": round(ate_mg, 2),
                "mg_med_cm": round(med_mg, 2),
                "mg_time_s": round(t_mg, 2),
                "mg_vram_gb": round(v_mg, 2),
                "peak_vram_ok": bool(v_mg < 12.0),
                "k_sweep": plan_mg["k_sweep"],
            }
            records.append(rec)
            print(
                f"[{sname}] Joint={ate_j:.2f}cm | Naive(K={plan_n['num_clusters']})={ate_n:.2f}cm | "
                f"MG(K={plan_mg['num_clusters']}, dK={plan_mg['delta_k']:.3f})={ate_mg:.2f}cm "
                f"(med {med_mg:.2f}cm, {t_mg:.2f}s, {v_mg:.2f}GB)",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise RuntimeError(f"CUDA OOM on CSD scene {sname}: {exc}") from exc

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
    if args.validate_output:
        validate_results_json(args.out_json)
        print(f"VALIDATED OK -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
