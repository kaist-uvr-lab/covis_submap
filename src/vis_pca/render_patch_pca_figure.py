"""Render publication-grade DINO-style Patch Key 3-Axis PCA & Cross-Room Attention figure (Pi3 & VGGT)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


F16_DIR = Path("D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f16_patch_pca")
OUT_RAL = Path("D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/ral_figures")


def _upsample_nearest_or_bilinear(arr: np.ndarray, h_out: int, w_out: int, bilinear: bool = True) -> np.ndarray:
    resample = Image.BILINEAR if bilinear else Image.NEAREST
    if arr.ndim == 3:
        img = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
        return np.asarray(img.resize((w_out, h_out), resample), dtype=np.float32) / 255.0
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(img.resize((w_out, h_out), resample), dtype=np.float32)


def _align_vggt_to_pi3_indices(
    pi3_indices: np.ndarray,
    vg_indices: np.ndarray,
    *vg_arrays: np.ndarray,
) -> list[np.ndarray]:
    """Ensure VGGT selected frames match Pi3 selected_indices; reorder if permuted, else raise ValueError."""
    p_list = [int(x) for x in pi3_indices.tolist()]
    v_list = [int(x) for x in vg_indices.tolist()]
    if set(p_list) != set(v_list) or len(p_list) != len(v_list):
        raise ValueError(f"Selected frame index mismatch between Pi3 ({p_list}) and VGGT ({v_list}).")
    pos_map = {idx: pos for pos, idx in enumerate(v_list)}
    order = [pos_map[idx] for idx in p_list]
    return [arr[order] for arr in vg_arrays]


def render_figure(f16_dir: Path = F16_DIR, out_dir: Path = OUT_RAL) -> None:
    pi3_npz = np.load(f16_dir / "f16_pi3_apart1_patch_pca.npz", allow_pickle=True)
    vg_npz = np.load(f16_dir / "f16_vggt_apart1_patch_pca.npz", allow_pickle=True)
    pi3_meta = json.loads((f16_dir / "f16_pi3_apart1_patch_pca.json").read_text(encoding="utf-8"))
    vg_meta = json.loads((f16_dir / "f16_vggt_apart1_patch_pca.json").read_text(encoding="utf-8"))

    sel_idx = pi3_npz["selected_indices"]
    rgb_imgs = pi3_npz["selected_rgb"].astype(np.float32) / 255.0  # (6, H, W, 3)
    h_img, w_img = rgb_imgs.shape[1], rgb_imgs.shape[2]

    pi3_s = pi3_npz["pca_rgb_shallow_selected"]
    pi3_d = pi3_npz["pca_rgb_deep_selected"]
    pi3_attn = pi3_npz["cross_room_attn_deep_selected"]
    vg_s, vg_d, vg_attn = _align_vggt_to_pi3_indices(
        sel_idx,
        vg_npz["selected_indices"],
        vg_npz["pca_rgb_shallow_selected"],
        vg_npz["pca_rgb_deep_selected"],
        vg_npz["cross_room_attn_deep_selected"],
    )

    pi3_attn_vmax = max(float(np.percentile(pi3_attn, 99.0)), 1e-6)
    vg_attn_vmin = float(np.percentile(vg_attn, 5.0))
    vg_attn_vmax = max(float(np.percentile(vg_attn, 99.0)), vg_attn_vmin + 1e-6)
    cmap = plt.get_cmap("inferno")

    col_titles = [
        f"Living #{sel_idx[0]}",
        f"Living #{sel_idx[1]}",
        f"Doorway Bridge #{sel_idx[2]}",
        f"Doorway Bridge #{sel_idx[3]}",
        f"Dining #{sel_idx[4]}",
        f"Dining #{sel_idx[5]}",
    ]
    col_colors = ["#1F618D", "#1F618D", "#B7950B", "#B7950B", "#B03A2E", "#B03A2E"]

    row_labels = [
        "Input RGB\n(Apart-1, 518x294)",
        f"Pi3 Shallow L1\nKey PCA (3-Axis)\nSep: {pi3_meta['shallow_room_pca_separation']['separation_ratio']:.2f}x",
        f"Pi3 Deep L31 (89%)\nKey PCA (3-Axis)\nSep: {pi3_meta['deep_room_pca_separation']['separation_ratio']:.2f}x",
        "Pi3 Deep L31\nCross-Room\nPatch Attention",
        f"VGGT Shallow G0\nKey PCA (3-Axis)\nSep: {vg_meta['shallow_room_pca_separation']['separation_ratio']:.2f}x",
        f"VGGT Deep G22 (96%)\nKey PCA (3-Axis)\nSep: {vg_meta['deep_room_pca_separation']['separation_ratio']:.2f}x",
        "VGGT Deep G22\nCross-Room\nPatch Attention",
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(7, 6, figsize=(11.2, 8.0), gridspec_kw={"wspace": 0.05, "hspace": 0.08})

    for c in range(6):
        axes[0, c].imshow(rgb_imgs[c])
        axes[0, c].set_title(col_titles[c], fontsize=8.8, fontweight="bold", color=col_colors[c], pad=4)

        axes[1, c].imshow(_upsample_nearest_or_bilinear(pi3_s[c], h_img, w_img, bilinear=True))
        axes[2, c].imshow(_upsample_nearest_or_bilinear(pi3_d[c], h_img, w_img, bilinear=True))

        amap_p = _upsample_nearest_or_bilinear(pi3_attn[c], h_img, w_img, bilinear=True)
        anorm_p = np.clip(amap_p / pi3_attn_vmax, 0.0, 1.0)
        overlay_p = (1.0 - (0.15 + 0.72 * anorm_p[..., None])) * rgb_imgs[c] + (0.15 + 0.72 * anorm_p[..., None]) * cmap(anorm_p)[..., :3]
        axes[3, c].imshow(np.clip(overlay_p, 0.0, 1.0))

        axes[4, c].imshow(_upsample_nearest_or_bilinear(vg_s[c], h_img, w_img, bilinear=True))
        axes[5, c].imshow(_upsample_nearest_or_bilinear(vg_d[c], h_img, w_img, bilinear=True))

        amap_v = _upsample_nearest_or_bilinear(vg_attn[c], h_img, w_img, bilinear=True)
        anorm_v = np.clip((amap_v - vg_attn_vmin) / (vg_attn_vmax - vg_attn_vmin), 0.0, 1.0)
        overlay_v = (1.0 - (0.15 + 0.72 * anorm_v[..., None])) * rgb_imgs[c] + (0.15 + 0.72 * anorm_v[..., None]) * cmap(anorm_v)[..., :3]
        axes[6, c].imshow(np.clip(overlay_v, 0.0, 1.0))

        for r in range(7):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col_colors[c] if r in (2, 5) else "#D5D8DC")
                sp.set_linewidth(1.5 if r in (2, 5) else 0.6)

    for r, lab in enumerate(row_labels):
        axes[r, 0].set_ylabel(lab, fontsize=8.0, fontweight="bold", color="#1B2631", rotation=0,
                              ha="right", va="center", labelpad=8)

    fig.suptitle(
        "Patch-Level Key 3-Axis PCA (DINO-Style) & Cross-Room Attention: Shallow (2D Texture) vs. Deep ~90% Layer (3D Room Subspace)",
        fontsize=10.5, fontweight="bold", color="#1B2631", y=0.985,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig6_patch_key_pca_pi3_vggt.pdf"
    png_path = out_dir / "fig6_patch_key_pca_pi3_vggt.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--f16-dir", type=Path, default=F16_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_RAL)
    cli_args = parser.parse_args()
    render_figure(f16_dir=cli_args.f16_dir, out_dir=cli_args.out_dir)
