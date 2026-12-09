"""Generate publication-quality visualizations for F-03/F-04:
1. 96x96 Covisibility Heatmaps (GT vs Pi3 L31 K_cosine vs XFeat vs SALAD)
2. Top-down 3D Colored Point Cloud + GT/Pred Trajectory comparison (Baseline E1 vs Oracle C4 vs Auto C4)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.compare_baselines import compare_score_matrix_against_gt
from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction


def render_covisibility_heatmaps(
    gt_npz: Path,
    probe_npz: Path,
    xfeat_npz: Path,
    salad_npz: Path,
    out_png: Path,
) -> None:
    gt = np.load(gt_npz, allow_pickle=True)
    pr = np.load(probe_npz, allow_pickle=True)
    xf = np.load(xfeat_npz, allow_pickle=True)
    sl = np.load(salad_npz, allow_pickle=True)

    for tag, arr in [("probe", pr["keys"]), ("xfeat", xf["keys"]), ("salad", sl["keys"])]:
        if not np.array_equal(gt["keys"], arr):
            raise ValueError(f"Key mismatch between GT and {tag} NPZ in visualize_f04.")

    rooms = gt["owned_rooms"]
    bridge = gt["is_bridge"].astype(bool)
    gt_sym = gt["sym_mean"]
    # Sort indices: living first, then dining
    living_idx = [i for i, r in enumerate(rooms) if r == "living"]
    dining_idx = [i for i, r in enumerate(rooms) if r == "dining"]
    order = np.array(living_idx + dining_idx, dtype=np.int64)
    split_pos = len(living_idx) - 0.5

    l31 = int(np.where(pr["layer_indices"] == 31)[0][0])
    m_k = compare_score_matrix_against_gt(pr["k_cosine_patch"][l31], gt_sym, rooms, bridge)
    m_xf = compare_score_matrix_against_gt(xf["inlier_counts"], gt_sym, rooms, bridge)
    m_sl = compare_score_matrix_against_gt(sl["salad_cosine"], gt_sym, rooms, bridge)

    mats = [
        ("GT z-buffer Covisibility\n(Ground Truth)", gt_sym, 0.0, 0.8),
        (
            f"Pi3 L31 K_cosine (Ours)\nρ={m_k['spearman_gt']:.3f} | Room AUC={m_k['same_room_non_bridge_auc']:.3f}",
            pr["k_cosine_patch"][l31],
            0.0,
            1.0,
        ),
        (
            f"XFeat RANSAC Inliers\nρ={m_xf['spearman_gt']:.3f} | Room AUC={m_xf['same_room_non_bridge_auc']:.3f}",
            np.log1p(xf["inlier_counts"]),
            0.0,
            float(np.log1p(np.percentile(xf["inlier_counts"], 98))),
        ),
        (
            f"SALAD (DINOv2-B)\nρ={m_sl['spearman_gt']:.3f} | Room AUC={m_sl['same_room_non_bridge_auc']:.3f}",
            sl["salad_cosine"],
            0.0,
            0.8,
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), dpi=180)
    for ax, (title, m, vmin, vmax) in zip(axes, mats):
        m_ord = m[np.ix_(order, order)]
        im = ax.imshow(m_ord, cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal")
        ax.axhline(split_pos, color="red", linestyle="--", linewidth=1.2)
        ax.axvline(split_pos, color="red", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([25, 73])
        ax.set_xticklabels(["Living (50)", "Dining (46)"], fontsize=9)
        ax.set_yticks([25, 73])
        ax.set_yticklabels(["Living", "Dining"], fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Apart-1 (96 Frames): GT Covisibility vs Pi3 L31 K_cosine (Zero Extra Models) vs External Baselines",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_3d_map_comparison(
    gt_npz: Path,
    f04_maps_npz: Path,
    c4_maps_npz: Path,
    out_png: Path,
) -> None:
    gt = np.load(gt_npz, allow_pickle=True)
    m_base = np.load(f04_maps_npz, allow_pickle=True)
    m_c4 = np.load(c4_maps_npz, allow_pickle=True)

    gt_keys = gt["keys"]
    if len(set(gt_keys.tolist())) != len(gt_keys):
        raise ValueError("Duplicate keys detected in GT NPZ.")
    for tag, npz_obj in [("f04_maps", m_base), ("c4_maps", m_c4)]:
        if "keys" not in npz_obj:
            raise ValueError(f"Missing 'keys' array in {tag} NPZ; cannot verify frame alignment.")
        if not np.array_equal(gt_keys, npz_obj["keys"]):
            raise ValueError(f"Key order/set mismatch between GT and {tag} NPZ.")

    gt_centers = gt["c2w_poses"][:, :3, 3]
    rooms = gt["owned_rooms"].tolist()
    is_living = np.array([r == "living" for r in rooms])
    is_dining = ~is_living

    panels = [
        (
            "Baseline E1: Pi3 96-Frame Joint\n(No Intervention)",
            m_base["baseline_poses"],
            m_base["baseline_xyz"],
            m_base["baseline_rgb"],
        ),
        (
            "Oracle C4: Manual Split +\nBridge Sim(3) Stitch",
            m_c4["C4_oracle_split_bridge_stitch_poses"],
            m_c4["C4_oracle_split_bridge_stitch_xyz"],
            m_c4["C4_oracle_split_bridge_stitch_rgb"],
        ),
        (
            "Ours (Auto C4, ZERO GT):\nL31 K_cosine Split + L31 Attn Bridge Stitch",
            m_c4["C4_auto_L31_split_bridge_stitch_poses"],
            m_c4["C4_auto_L31_split_bridge_stitch_xyz"],
            m_c4["C4_auto_L31_split_bridge_stitch_rgb"],
        ),
    ]

    # Replica world coordinate system: X-Y is floor plane, Z is up!
    # Verify axis with smallest variance among GT camera centers = vertical axis
    axis_vars = np.var(gt_centers, axis=0)
    up_axis = int(np.argmin(axis_vars))
    horiz_axes = [a for a in (0, 1, 2) if a != up_axis]
    ax0, ax1 = horiz_axes[0], horiz_axes[1]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=180)
    for ax, (title, poses, xyz, rgb) in zip(axes, panels):
        pred_c = poses[:, :3, 3]
        fit = align_sim3_umeyama(pred_c, gt_centers)
        ev = evaluate_reconstruction(pred_c, gt_centers, rooms)

        # Transform point cloud into GT world coordinates using the SINGLE global Sim(3)
        xyz_gt = fit.scale * (xyz @ fit.rotation.T) + fit.translation
        # Clip top 20% ceiling points & far outliers for crisp top-down floorplan view
        z_hi = float(np.percentile(xyz_gt[:, up_axis], 80.0))
        z_lo = float(np.percentile(xyz_gt[:, up_axis], 2.0))
        keep = (xyz_gt[:, up_axis] <= z_hi) & (xyz_gt[:, up_axis] >= z_lo)
        # Keep within reasonable bounding box around GT trajectory
        c_min = gt_centers.min(axis=0) - 4.0
        c_max = gt_centers.max(axis=0) + 4.0
        keep &= (xyz_gt >= c_min).all(axis=1) & (xyz_gt <= c_max).all(axis=1)

        pts_v = xyz_gt[keep]
        rgb_v = rgb[keep].astype(np.float32) / 255.0
        if pts_v.shape[0] > 80000:
            step = max(1, pts_v.shape[0] // 80000)
            pts_v = pts_v[::step]
            rgb_v = rgb_v[::step]

        ax.scatter(pts_v[:, ax0], pts_v[:, ax1], c=rgb_v, s=0.35, alpha=0.65, linewidths=0)

        # Plot GT vs Aligned Predicted camera positions + error lines
        aligned_c = fit.aligned_points
        for i in range(gt_centers.shape[0]):
            ax.plot(
                [gt_centers[i, ax0], aligned_c[i, ax0]],
                [gt_centers[i, ax1], aligned_c[i, ax1]],
                color="#ff3333",
                linewidth=0.8,
                alpha=0.75,
            )
        ax.scatter(gt_centers[is_living, ax0], gt_centers[is_living, ax1], c="#00e5ff", s=16, edgecolors="k", linewidths=0.3, label="GT Living", zorder=5)
        ax.scatter(gt_centers[is_dining, ax0], gt_centers[is_dining, ax1], c="#ffea00", s=16, edgecolors="k", linewidths=0.3, label="GT Dining", zorder=5)
        ax.scatter(aligned_c[:, ax0], aligned_c[:, ax1], c="#ff1744", s=10, marker="x", linewidths=0.8, label="Pred (Global Sim3)", zorder=6)

        g_cm = ev["global_sim3"]["rmse_m"] * 100.0
        liv_cm = ev["inter_room_relative_error"]["intra_room_independent_sim3"]["living"]["rmse_m"] * 100.0
        din_cm = ev["inter_room_relative_error"]["intra_room_independent_sim3"]["dining"]["rmse_m"] * 100.0
        sh_cm = ev["inter_room_relative_error"]["rel_centroid_shift_m"] * 100.0

        ax.set_title(
            f"{title}\nGlobal ATE: {g_cm:.2f} cm | Living: {liv_cm:.2f} cm | Dining: {din_cm:.2f} cm | Shift: {sh_cm:.1f} cm",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_aspect("equal")
        ax.set_facecolor("#111111")
        ax.set_xlabel(f"World Axis {ax0} (m)", fontsize=9)
        ax.set_ylabel(f"World Axis {ax1} (m)", fontsize=9)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.85)

    fig.suptitle(
        "Apart-1 (96 Frames) Top-Down 3D Map & Global Sim(3) Trajectory Comparison (Red lines = Pose Error)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    base = Path("D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209")
    parser.add_argument("--gt-npz", default=str(base / "f01_apart1_gt_covis/apart1_96_gt_covisibility.npz"))
    parser.add_argument("--probe-npz", default=str(base / "f02_pi3_e1_probe/pi3_apart1_96_e1_probe.npz"))
    parser.add_argument("--xfeat-npz", default=str(base / "f03_baselines/apart1_96_xfeat_baseline.npz"))
    parser.add_argument("--salad-npz", default=str(base / "f03_baselines/apart1_96_salad_baseline.npz"))
    parser.add_argument("--f04-maps-npz", default=str(base / "f04_interventions/f04_3d_maps_for_vis.npz"))
    parser.add_argument("--c4-maps-npz", default=str(base / "f04_interventions/f04_c4_3d_maps.npz"))
    parser.add_argument("--out-dir", default=str(base / "f04_interventions"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    hm_png = out_dir / "f04_covisibility_heatmaps.png"
    map_png = out_dir / "f04_3d_map_comparison.png"

    render_covisibility_heatmaps(
        Path(args.gt_npz), Path(args.probe_npz), Path(args.xfeat_npz), Path(args.salad_npz), hm_png
    )
    render_3d_map_comparison(
        Path(args.gt_npz), Path(args.f04_maps_npz), Path(args.c4_maps_npz), map_png
    )
    print(json.dumps({"heatmaps_png": str(hm_png), "maps_3d_png": str(map_png)}, indent=2))


if __name__ == "__main__":
    main()
