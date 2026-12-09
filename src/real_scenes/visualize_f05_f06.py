"""Render top-down 3D colored point-cloud & trajectory comparisons for Apart-2, Office-0, and TUM real scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval.sim3_eval import align_sim3_umeyama


def _plot_3d_panel(
    ax: plt.Axes,
    title: str,
    poses: np.ndarray,
    xyz: np.ndarray,
    rgb: np.ndarray,
    gt_centers: np.ndarray,
    rooms: np.ndarray,
    ax0: int,
    ax1: int,
    up_axis: int,
) -> None:
    pred_c = poses[:, :3, 3]
    fit = align_sim3_umeyama(pred_c, gt_centers)
    if xyz.shape[0] > 0:
        xyz_gt = fit.scale * (xyz @ fit.rotation.T) + fit.translation
        z_hi = float(np.percentile(xyz_gt[:, up_axis], 82.0))
        z_lo = float(np.percentile(xyz_gt[:, up_axis], 2.0))
        keep = (xyz_gt[:, up_axis] <= z_hi) & (xyz_gt[:, up_axis] >= z_lo)
        c_min = gt_centers.min(axis=0) - 4.0
        c_max = gt_centers.max(axis=0) + 4.0
        keep &= (xyz_gt >= c_min).all(axis=1) & (xyz_gt <= c_max).all(axis=1)

        pts_v = xyz_gt[keep]
        rgb_v = rgb[keep].astype(np.float32) / 255.0
        if pts_v.shape[0] > 80000:
            step = max(1, pts_v.shape[0] // 80000)
            pts_v = pts_v[::step]
            rgb_v = rgb_v[::step]
        if pts_v.shape[0] > 0:
            ax.scatter(pts_v[:, ax0], pts_v[:, ax1], c=rgb_v, s=0.35, alpha=0.65, linewidths=0)
    else:
        ax.text(0.5, 0.95, "[Empty Point Cloud]", color="orange", transform=ax.transAxes, ha="center", va="top", fontsize=8)

    aligned_c = fit.aligned_points
    for i in range(gt_centers.shape[0]):
        ax.plot(
            [gt_centers[i, ax0], aligned_c[i, ax0]],
            [gt_centers[i, ax1], aligned_c[i, ax1]],
            color="#ff3333",
            linewidth=0.8,
            alpha=0.75,
        )

    uniq = sorted(set(rooms.tolist()))
    colors = ["#00e5ff", "#ffea00", "#76ff03"]
    for idx, rname in enumerate(uniq):
        m = rooms == rname
        ax.scatter(
            gt_centers[m, ax0],
            gt_centers[m, ax1],
            c=colors[idx % len(colors)],
            s=16,
            edgecolors="k",
            linewidths=0.3,
            label=f"GT {rname}",
            zorder=5,
        )
    ax.scatter(
        aligned_c[:, ax0],
        aligned_c[:, ax1],
        c="#ff1744",
        s=10,
        marker="x",
        linewidths=0.8,
        label="Pred (Global Sim3)",
        zorder=6,
    )
    ax.set_title(f"{title}\nGlobal Sim(3) ATE: {fit.rmse_m * 100.0:.2f} cm (median {fit.median_m * 100.0:.2f} cm)", fontsize=10, fontweight="bold")
    ax.set_aspect("equal")
    ax.set_facecolor("#111111")
    ax.set_xlabel(f"World Axis {ax0} (m)", fontsize=9)
    ax.set_ylabel(f"World Axis {ax1} (m)", fontsize=9)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.85)


def render_pair_comparison(
    gt_npz: Path,
    gen_maps_npz: Path,
    scene_title: str,
    gate_label: str,
    out_png: Path,
    gate_decision: str | None = None,
) -> None:
    with np.load(gt_npz, allow_pickle=True) as gt_f, np.load(gen_maps_npz, allow_pickle=True) as mp_f:
        gt = {k: gt_f[k] for k in gt_f.files}
        mp = {k: mp_f[k] for k in mp_f.files}
    if "keys" not in mp or not np.array_equal(gt["keys"], mp["keys"]):
        raise ValueError(f"Key mismatch between {gt_npz} and {gen_maps_npz}")

    decision = gate_decision.upper() if gate_decision is not None else ("KEEP" if "KEEP" in gate_label.upper() else "SPLIT")
    if decision not in {"SPLIT", "KEEP"}:
        raise ValueError(f"Unsupported gate_decision '{decision}'; expected 'SPLIT' or 'KEEP'.")

    gt_centers = gt["c2w_poses"][:, :3, 3]
    rooms = gt["owned_rooms"]
    up_axis = int(np.argmin(np.var(gt_centers, axis=0)))
    horiz = [a for a in (0, 1, 2) if a != up_axis]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=180)
    _plot_3d_panel(
        axes[0],
        f"{scene_title} — Baseline E1 (Pi3 Joint)",
        mp["e1_poses"],
        mp["e1_xyz"],
        mp["e1_rgb"],
        gt_centers,
        rooms,
        horiz[0],
        horiz[1],
        up_axis,
    )

    if decision == "SPLIT":
        if "c4_poses" not in mp:
            raise ValueError(f"SPLIT visualization requires 'c4_poses' in {gen_maps_npz}.")
        right_title = f"{scene_title} — Ours Gate-Selected Auto C4\n[Auto Gate: {gate_label}]"
        r_poses, r_xyz, r_rgb = mp["c4_poses"], mp["c4_xyz"], mp["c4_rgb"]
    else:
        # KEEP: gate selected E1; never fail if optional C4 ablation keys are absent.
        if "c4_poses" in mp:
            right_title = f"{scene_title} — Optional C4 Ablation (Not Selected)\n[Auto Gate: {gate_label} -> Kept E1]"
            r_poses, r_xyz, r_rgb = mp["c4_poses"], mp["c4_xyz"], mp["c4_rgb"]
        else:
            right_title = f"{scene_title} — Gate-Selected Keep E1\n[Auto Gate: {gate_label} (C4 skipped/aborted)]"
            r_poses, r_xyz, r_rgb = mp["e1_poses"], mp["e1_xyz"], mp["e1_rgb"]

    _plot_3d_panel(
        axes[1],
        right_title,
        r_poses,
        r_xyz,
        r_rgb,
        gt_centers,
        rooms,
        horiz[0],
        horiz[1],
        up_axis,
    )
    fig.suptitle(f"{scene_title}: 3D Map & Trajectory Comparison (Red lines = Global Sim(3) Pose Error)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-npz", required=True)
    parser.add_argument("--maps-npz", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--gate-label", required=True)
    parser.add_argument("--out-png", required=True)
    args = parser.parse_args()
    render_pair_comparison(
        Path(args.gt_npz), Path(args.maps_npz), args.title, args.gate_label, Path(args.out_png)
    )
    print(json.dumps({"out_png": args.out_png}))


if __name__ == "__main__":
    main()
