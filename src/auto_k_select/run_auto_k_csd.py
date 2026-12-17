"""192-frame CSD Auto-K* verification + per-cluster RGB space-assignment gallery renderer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.auto_k_select.selector import AutoKConfig, select_auto_k_partition
from src.eval.sim3_eval import align_sim3_umeyama
from src.kway_submap.recursive_kway import stitch_kway_mst_sim3
from src.multiway_spectral.csd_loader import get_default_csd_root, load_csd_sampled_scene
from src.multiway_spectral.run_csd_benchmark import (
    DEFAULT_PI3_SRC,
    DEFAULT_PI3_WEIGHTS,
    _run_pi3_forward,
    eval_global_sim3_ate_cm,
)

DEFAULT_OUT_DIR = Path("docs/auto_k_select")

CSD_SCENES_192F: List[Tuple[str, str, str]] = [
    ("house_dining2kitchen", "House", "diningroom2kitchen"),
    ("flat_study2sitting", "Flat", "study2sittingroom"),
    ("priory_dining2guest_stairs", "Priory", "dining2guest"),
]


def render_per_cluster_gallery(
    out_png: Path,
    title: str,
    imgs: np.ndarray,
    fids: List[int],
    plan: Dict[str, Any],
    sub_ates: List[float],
    n_cols: int = 8,
) -> None:
    """Render one row per discovered cluster C1..CK showing 8 evenly spaced RGB frames."""
    clusters = plan["core_clusters"]
    cohs = plan["cluster_cohesions"]
    k = len(clusters)
    colors = ["#1F618D", "#B03A2E", "#1E8449", "#B7950B", "#6C3483"]

    fig, axes = plt.subplots(
        k,
        n_cols,
        figsize=(n_cols * 1.95 + 1.8, k * 1.45 + 0.7),
        gridspec_kw={"wspace": 0.04, "hspace": 0.22},
    )
    if k == 1:
        axes = axes[None, :]

    for r, cl in enumerate(clusters):
        col = colors[r % len(colors)]
        picks = np.rint(np.linspace(0, len(cl) - 1, min(n_cols, len(cl)))).astype(int)
        for c in range(n_cols):
            ax = axes[r, c]
            if c < len(picks):
                fi = cl[int(picks[c])]
                ax.imshow(imgs[fi])
                ax.set_title(f"#{fids[fi]} (t={fi})", fontsize=7.2, fontweight="bold", color=col, pad=2)
                for sp in ax.spines.values():
                    sp.set_edgecolor(col)
                    sp.set_linewidth(1.8)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])

        axes[r, 0].set_ylabel(
            f"C{r+1} ({len(cl)}f)\nATE: {sub_ates[r]:.1f} cm\nintra: {cohs[r]:.2f}",
            fontsize=8.2,
            fontweight="bold",
            color=col,
            rotation=0,
            ha="right",
            va="center",
            labelpad=8,
        )

    fig.suptitle(title, fontsize=11.0, fontweight="bold", y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csd-root", type=Path, default=get_default_csd_root())
    parser.add_argument("--pi3-src", type=Path, default=DEFAULT_PI3_SRC)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_PI3_WEIGHTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-frames", type=int, default=192)
    parser.add_argument("--validate-output", action="store_true")
    args = parser.parse_args()

    import torch

    sys.path.insert(0, str(args.pi3_src))
    from pi3.models.pi3 import Pi3  # type: ignore

    device = torch.device("cuda:0")
    model = Pi3.from_pretrained(str(args.weights_dir)).to(device).eval()

    cfg = AutoKConfig()  # Fixed zero-tuning parameters across ALL scenes
    results: List[Dict[str, Any]] = []

    for sname, subset, seq in CSD_SCENES_192F:
        imgs_hi, poses_gt, _, fids = load_csd_sampled_scene(
            subset, [seq], total_frames=args.n_frames, width=448, height=252, csd_root=args.csd_root
        )
        imgs_lo, _, _, _ = load_csd_sampled_scene(
            subset, [seq], total_frames=args.n_frames, width=252, height=140, csd_root=args.csd_root
        )
        gt_c = poses_gt[:, :3, 3]

        p_j, _, _, _, t_j, v_j = _run_pi3_forward(model, imgs_hi, device, extract_l31=False)
        ate_j, med_j = eval_global_sim3_ate_cm(p_j[:, :3, 3], gt_c)

        _, _, _, cap, t_p, v_p = _run_pi3_forward(model, imgs_lo, device, extract_l31=True)
        plan = select_auto_k_partition(cap["S_K"], cap["S_A"], cfg=cfg)

        if plan["num_clusters"] == 1:
            sub_ates = [round(ate_j, 2)]
            ate_o, med_o, t_o, v_o, edges = ate_j, med_j, t_p + t_j, max(v_p, v_j), []
        else:
            sub_outputs: Dict[int, Dict[str, Any]] = {}
            sub_ates = []
            t_sub = 0.0
            max_v = v_p
            for cid, flist in enumerate(plan["submap_frame_lists"]):
                p, pts, cf, _, dt, vram = _run_pi3_forward(model, imgs_hi[flist], device, extract_l31=False)
                sub_outputs[cid] = {"frame_ids": flist, "poses": p, "pts": pts, "conf": cf}
                t_sub += dt
                max_v = max(max_v, vram)
                s_ate, _ = eval_global_sim3_ate_cm(p[:, :3, 3], gt_c[flist])
                sub_ates.append(round(s_ate, 2))

            stitched = stitch_kway_mst_sim3(
                n_frames=args.n_frames,
                core_clusters=plan["core_clusters"],
                mst_edges=plan["mst_edges"],
                submap_outputs=sub_outputs,
                align_sim3_fn=align_sim3_umeyama,
                stride=4,
                conf_percentile=50.0,
            )
            ate_o, med_o = eval_global_sim3_ate_cm(stitched["global_poses"][:, :3, 3], gt_c)
            t_o, v_o = t_p + t_sub, max_v
            edges = stitched["edge_fits"]

        gallery_png = args.out_dir / f"{sname}_auto_k_clusters.png"
        render_per_cluster_gallery(
            gallery_png,
            f"CSD {subset}/{seq} (192f) | Auto-K*={plan['num_clusters']} ({plan['stop_reason']}) | "
            f"Joint={ate_j:.1f}cm -> Ours={ate_o:.1f}cm (moved={plan['moved_affinity']})",
            imgs_hi,
            fids,
            plan,
            sub_ates,
            n_cols=8,
        )

        rec = {
            "scene": sname,
            "n_frames": args.n_frames,
            "joint_ate_cm": round(ate_j, 2),
            "joint_med_cm": round(med_j, 2),
            "joint_time_s": round(t_j, 2),
            "joint_vram_gb": round(v_j, 2),
            "auto_k": int(plan["num_clusters"]),
            "stop_reason": plan["stop_reason"],
            "delta_k": float(plan["delta_k"]),
            "sizes": [len(c) for c in plan["core_clusters"]],
            "cluster_cohesions": plan["cluster_cohesions"],
            "moved_affinity": int(plan["moved_affinity"]),
            "internal_submap_ates_cm": sub_ates,
            "edge_inlier_rmses": [e["edge_inlier_rmse"] for e in edges],
            "ours_ate_cm": round(ate_o, 2),
            "ours_med_cm": round(med_o, 2),
            "ours_time_s": round(t_o, 2),
            "ours_vram_gb": round(v_o, 2),
            "gallery_png": str(gallery_png),
        }
        results.append(rec)
        print(
            f"[{sname}] Joint={ate_j:.2f}cm ({t_j:.2f}s, {v_j:.2f}GB) -> "
            f"Auto-K*={plan['num_clusters']} ({plan['stop_reason']}, mv={plan['moved_affinity']}, "
            f"sz={rec['sizes']}, int={sub_ates}, edges={rec['edge_inlier_rmses']}) -> "
            f"Ours={ate_o:.2f}cm (med {med_o:.2f}cm, {t_o:.2f}s, {v_o:.2f}GB)",
            flush=True,
        )

    out_json = args.out_dir / "csd_192f_auto_k.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.validate_output:
        for r in results:
            assert np.isfinite(r["ours_ate_cm"])
            assert r["ours_vram_gb"] < 12.0
            assert Path(r["gallery_png"]).exists()
        print(f"VALIDATED OK -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
