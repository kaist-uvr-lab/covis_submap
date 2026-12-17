"""192-frame Oxford CSD corridor/stair ablation: Joint vs Raw Multi-Way K vs +Leakage Cleanup."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.eval.sim3_eval import align_sim3_umeyama
from src.kway_submap.recursive_kway import stitch_kway_mst_sim3
from src.leakage_cleanup.cleanup import LeakageCleanupConfig, cleanup_and_rebuild_mst
from src.multiway_spectral.csd_loader import get_default_csd_root, load_csd_sampled_scene
from src.multiway_spectral.partitioner import MultiWaySpectralConfig, multiway_spectral_partition
from src.multiway_spectral.run_csd_benchmark import (
    DEFAULT_PI3_SRC,
    DEFAULT_PI3_WEIGHTS,
    _run_pi3_forward,
    eval_global_sim3_ate_cm,
)

DEFAULT_OUT_JSON = Path("docs/leakage_cleanup/csd_192f_ablation.json")

ABLATION_SCENES: List[Tuple[str, str, str, int]] = [
    ("house_dining2kitchen", "House", "diningroom2kitchen", 4),
    ("flat_study2sitting", "Flat", "study2sittingroom", 2),
    ("priory_dining2guest_stairs", "Priory", "dining2guest", 2),
]


def _eval_plan(
    model: Any,
    imgs_hi: np.ndarray,
    gt_c: np.ndarray,
    plan: Dict[str, Any],
    t_probe: float,
    v_probe: float,
    device: Any,
) -> Dict[str, Any]:
    sub_outputs: Dict[int, Dict[str, Any]] = {}
    sub_ates: List[float] = []
    t_sub = 0.0
    max_v = v_probe
    for cid, flist in enumerate(plan["submap_frame_lists"]):
        p, pts, cf, _, dt, vram = _run_pi3_forward(model, imgs_hi[flist], device, extract_l31=False)
        sub_outputs[cid] = {"frame_ids": flist, "poses": p, "pts": pts, "conf": cf}
        t_sub += dt
        max_v = max(max_v, vram)
        s_ate, _ = eval_global_sim3_ate_cm(p[:, :3, 3], gt_c[flist])
        sub_ates.append(round(s_ate, 2))

    stitched = stitch_kway_mst_sim3(
        n_frames=len(imgs_hi),
        core_clusters=plan["core_clusters"],
        mst_edges=plan["mst_edges"],
        submap_outputs=sub_outputs,
        align_sim3_fn=align_sim3_umeyama,
        stride=4,
        conf_percentile=50.0,
    )
    ate, med = eval_global_sim3_ate_cm(stitched["global_poses"][:, :3, 3], gt_c)
    return {
        "num_clusters": int(plan["num_clusters"]),
        "sizes": [len(c) for c in plan["core_clusters"]],
        "moved_affinity": int(plan.get("moved_affinity", 0)),
        "moved_temporal": int(plan.get("moved_temporal", 0)),
        "internal_submap_ates_cm": sub_ates,
        "edge_inlier_rmses": [e["edge_inlier_rmse"] for e in stitched["edge_fits"]],
        "global_ate_cm": round(ate, 2),
        "global_med_cm": round(med, 2),
        "total_time_s": round(t_probe + t_sub, 2),
        "peak_vram_gb": round(max_v, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csd-root", type=Path, default=get_default_csd_root())
    parser.add_argument("--pi3-src", type=Path, default=DEFAULT_PI3_SRC)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_PI3_WEIGHTS)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--n-frames", type=int, default=192)
    parser.add_argument("--validate-output", action="store_true")
    args = parser.parse_args()

    import torch

    sys.path.insert(0, str(args.pi3_src))
    from pi3.models.pi3 import Pi3  # type: ignore

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(str(args.weights_dir)).to(device).eval()

    results: List[Dict[str, Any]] = []
    for sname, subset, seq, k_target in ABLATION_SCENES:
        imgs_hi, poses_gt, _, _ = load_csd_sampled_scene(
            subset, [seq], total_frames=args.n_frames, width=448, height=252, csd_root=args.csd_root
        )
        imgs_lo, _, _, _ = load_csd_sampled_scene(
            subset, [seq], total_frames=args.n_frames, width=252, height=140, csd_root=args.csd_root
        )
        gt_c = poses_gt[:, :3, 3]

        p_j, _, _, _, t_j, v_j = _run_pi3_forward(model, imgs_hi, device, extract_l31=False)
        ate_j, med_j = eval_global_sim3_ate_cm(p_j[:, :3, 3], gt_c)

        _, _, _, cap, t_p, v_p = _run_pi3_forward(model, imgs_lo, device, extract_l31=True)
        s_k, s_a = cap["S_K"], cap["S_A"]

        raw_plan = multiway_spectral_partition(
            s_k,
            s_a,
            MultiWaySpectralConfig(
                delta_thr=0.10, marginal_eps=0.0, n_min=24, k_max=k_target, mode="naive_max", num_bridge_per_edge=10
            ),
        )
        aff_plan = cleanup_and_rebuild_mst(
            raw_plan, s_k, s_a, LeakageCleanupConfig(use_affinity_cleanup=True, use_temporal_cleanup=False)
        )
        full_plan = cleanup_and_rebuild_mst(
            raw_plan, s_k, s_a, LeakageCleanupConfig(use_affinity_cleanup=True, use_temporal_cleanup=True)
        )

        m_raw = _eval_plan(model, imgs_hi, gt_c, raw_plan, t_p, v_p, device)
        m_aff = _eval_plan(model, imgs_hi, gt_c, aff_plan, t_p, v_p, device)
        m_full = _eval_plan(model, imgs_hi, gt_c, full_plan, t_p, v_p, device)

        rec = {
            "scene": sname,
            "n_frames": args.n_frames,
            "k_target": k_target,
            "joint": {
                "global_ate_cm": round(ate_j, 2),
                "global_med_cm": round(med_j, 2),
                "time_s": round(t_j, 2),
                "peak_vram_gb": round(v_j, 2),
            },
            "raw_multiway": m_raw,
            "plus_affinity": m_aff,
            "plus_affinity_temporal": m_full,
        }
        results.append(rec)
        print(
            f"[{sname} K={k_target}] Joint={ate_j:.2f}cm | "
            f"Raw={m_raw['global_ate_cm']:.2f}cm (int={m_raw['internal_submap_ates_cm']}) | "
            f"+Aff={m_aff['global_ate_cm']:.2f}cm (mv={m_aff['moved_affinity']}, int={m_aff['internal_submap_ates_cm']}) | "
            f"+Aff+Tmp={m_full['global_ate_cm']:.2f}cm (mv={m_full['moved_affinity']}+{m_full['moved_temporal']}, "
            f"int={m_full['internal_submap_ates_cm']}, edges={m_full['edge_inlier_rmses']})",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.validate_output:
        for r in results:
            for key in ("raw_multiway", "plus_affinity", "plus_affinity_temporal"):
                assert np.isfinite(r[key]["global_ate_cm"])
                assert r[key]["peak_vram_gb"] < 12.0
        print(f"VALIDATED OK -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
