"""Unified comparison of Pi3 18-layer internal signals vs XFeat and SALAD against GT covisibility."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.stats import rankdata, spearmanr


def _roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=bool)
    pos = scores_arr[labels_arr]
    neg = scores_arr[~labels_arr]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    ranks = rankdata(np.concatenate([pos, neg]), method="average")
    n_pos = pos.size
    n_neg = neg.size
    u_stat = float(np.sum(ranks[:n_pos])) - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compare_score_matrix_against_gt(
    score_mat: np.ndarray,
    gt_sym_mean: np.ndarray,
    owned_rooms: np.ndarray,
    is_bridge: np.ndarray,
    covis_thresh: float = 0.05,
) -> Dict[str, float]:
    """Evaluate a symmetric (N, N) pairwise score matrix against GT covisibility & room separation."""
    n = gt_sym_mean.shape[0]
    if score_mat.shape != (n, n):
        raise ValueError(f"Expected score_mat shape ({n}, {n}), got {score_mat.shape}")

    sym_score = 0.5 * (score_mat + score_mat.T)
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)

    s_vec = sym_score[triu]
    gt_vec = gt_sym_mean[triu]
    same_room = (owned_rooms[:, None] == owned_rooms[None, :])[triu]
    non_bridge = ((~is_bridge[:, None]) & (~is_bridge[None, :]))[triu]

    covis_pos = gt_vec > covis_thresh
    rho = float(spearmanr(s_vec, gt_vec).statistic)
    if np.isnan(rho):
        rho = 0.0

    return {
        "spearman_gt": rho,
        "covis_gt005_auc": _roc_auc_binary(s_vec, covis_pos),
        "same_room_all_auc": _roc_auc_binary(s_vec, same_room),
        "same_room_non_bridge_auc": _roc_auc_binary(s_vec[non_bridge], same_room[non_bridge]),
        "same_room_mean": float(s_vec[same_room].mean()),
        "diff_room_mean": float(s_vec[~same_room].mean()),
    }


def run_full_comparison(
    gt_npz: Path | str,
    probe_npz: Path | str,
    xfeat_npz: Path | str,
    salad_npz: Path | str,
    out_json: Path | str | None = None,
) -> Dict[str, Any]:
    gt = np.load(Path(gt_npz), allow_pickle=True)
    pr = np.load(Path(probe_npz), allow_pickle=True)
    xf = np.load(Path(xfeat_npz), allow_pickle=True)
    sl = np.load(Path(salad_npz), allow_pickle=True)

    keys = gt["keys"]
    for name, arr in [("pi3_probe", pr["keys"]), ("xfeat", xf["keys"]), ("salad", sl["keys"])]:
        if not np.array_equal(keys, arr):
            raise ValueError(f"Key mismatch between GT and {name}")

    gt_sym = gt["sym_mean"]
    rooms = gt["owned_rooms"]
    bridge = gt["is_bridge"].astype(bool)

    baselines = {
        "xfeat_ransac_inliers": compare_score_matrix_against_gt(xf["inlier_counts"], gt_sym, rooms, bridge),
        "xfeat_mnn_matches": compare_score_matrix_against_gt(xf["mnn_counts"], gt_sym, rooms, bridge),
        "salad_cosine": compare_score_matrix_against_gt(sl["salad_cosine"], gt_sym, rooms, bridge),
    }

    pi3_layers = []
    for idx, layer_id in enumerate(pr["layer_indices"]):
        pi3_layers.append(
            {
                "layer": int(layer_id),
                "attn_patch": compare_score_matrix_against_gt(pr["attn_mass_patch"][idx], gt_sym, rooms, bridge),
                "k_cosine": compare_score_matrix_against_gt(pr["k_cosine_patch"][idx], gt_sym, rooms, bridge),
            }
        )

    best_k = max(pi3_layers, key=lambda r: r["k_cosine"]["spearman_gt"])
    best_attn = max(pi3_layers, key=lambda r: r["attn_patch"]["spearman_gt"])

    summary = {
        "baselines": baselines,
        "pi3_best_k_cosine": {"layer": best_k["layer"], **best_k["k_cosine"]},
        "pi3_best_attn_patch": {"layer": best_attn["layer"], **best_attn["attn_patch"]},
        "pi3_layers": pi3_layers,
    }
    if out_json is not None:
        out = Path(out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    base = "D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209"
    parser.add_argument("--gt-npz", default=f"{base}/f01_apart1_gt_covis/apart1_96_gt_covisibility.npz")
    parser.add_argument("--probe-npz", default=f"{base}/f02_pi3_e1_probe/pi3_apart1_96_e1_probe.npz")
    parser.add_argument("--xfeat-npz", default=f"{base}/f03_baselines/apart1_96_xfeat_baseline.npz")
    parser.add_argument("--salad-npz", default=f"{base}/f03_baselines/apart1_96_salad_baseline.npz")
    parser.add_argument("--out-json", default=f"{base}/f03_baselines/f03_covisibility_comparison.json")
    args = parser.parse_args()
    res = run_full_comparison(args.gt_npz, args.probe_npz, args.xfeat_npz, args.salad_npz, args.out_json)
    print(json.dumps({k: v for k, v in res.items() if k != "pi3_layers"}, indent=2))


if __name__ == "__main__":
    main()
