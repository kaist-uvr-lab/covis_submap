"""Evaluate Pi3 96-frame joint baseline (E1) and summarize 18-layer covisibility signals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import rankdata, spearmanr

from src.eval.sim3_eval import evaluate_reconstruction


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


def evaluate_e1_and_layers(
    gt_npz_path: Path | str,
    probe_npz_path: Path | str,
    out_json_path: Path | str | None = None,
) -> Dict[str, Any]:
    gt = np.load(Path(gt_npz_path), allow_pickle=True)
    pr = np.load(Path(probe_npz_path), allow_pickle=True)

    if not np.array_equal(gt["keys"], pr["keys"]):
        raise ValueError("Frame key order mismatch between GT and Pi3 probe NPZ.")

    pred_centers = pr["camera_poses"][:, :3, 3]
    gt_centers = gt["c2w_poses"][:, :3, 3]
    rooms = gt["owned_rooms"].tolist()

    e1_eval = evaluate_reconstruction(pred_centers, gt_centers, rooms)

    n = len(rooms)
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    gt_sym = gt["sym_mean"][triu]
    same_room = (gt["owned_rooms"][:, None] == gt["owned_rooms"][None, :])[triu]
    covis_pos = gt_sym > 0.05

    layer_rows: List[Dict[str, Any]] = []
    layers = pr["layer_indices"]
    for idx, layer_id in enumerate(layers):
        a_all = 0.5 * (pr["attn_mass_all"][idx] + pr["attn_mass_all"][idx].T)
        a_pat = 0.5 * (pr["attn_mass_patch"][idx] + pr["attn_mass_patch"][idx].T)
        k_cos = pr["k_cosine_patch"][idx]

        v_all = a_all[triu]
        v_pat = a_pat[triu]
        v_k = k_cos[triu]

        row = {
            "layer": int(layer_id),
            "spearman_attn_all": float(spearmanr(v_all, gt_sym).statistic),
            "spearman_attn_patch": float(spearmanr(v_pat, gt_sym).statistic),
            "spearman_k_cosine": float(spearmanr(v_k, gt_sym).statistic),
            "covis_gt005_auc_attn_patch": _roc_auc_binary(v_pat, covis_pos),
            "covis_gt005_auc_k_cosine": _roc_auc_binary(v_k, covis_pos),
            "same_room_auc_attn_patch": _roc_auc_binary(v_pat, same_room),
            "same_room_auc_k_cosine": _roc_auc_binary(v_k, same_room),
        }
        layer_rows.append(row)

    best_spearman = max(layer_rows, key=lambda r: r["spearman_attn_patch"])
    best_room_auc = max(layer_rows, key=lambda r: r["same_room_auc_attn_patch"])
    best_covis_auc = max(layer_rows, key=lambda r: r["covis_gt005_auc_attn_patch"])

    result = {
        "e1_pi3_96_joint_eval": e1_eval,
        "best_layers": {
            "best_spearman_attn_patch": best_spearman,
            "best_covis_gt005_auc_attn_patch": best_covis_auc,
            "best_same_room_auc_attn_patch": best_room_auc,
        },
        "layers": layer_rows,
    }
    if out_json_path is not None:
        out = Path(out_json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gt-npz",
        default="D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f01_apart1_gt_covis/apart1_96_gt_covisibility.npz",
    )
    parser.add_argument(
        "--probe-npz",
        default="D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f02_pi3_e1_probe/pi3_apart1_96_e1_probe.npz",
    )
    parser.add_argument(
        "--out-json",
        default="D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f02_pi3_e1_probe/pi3_apart1_96_e1_eval.json",
    )
    args = parser.parse_args()
    res = evaluate_e1_and_layers(args.gt_npz, args.probe_npz, args.out_json)
    print("=== PI3 96-FRAME JOINT BASELINE (E1) ===")
    print(json.dumps(res["e1_pi3_96_joint_eval"], indent=2))
    print("=== 18-LAYER COVISIBILITY CURVE ===")
    for r in res["layers"]:
        print(
            f"L{r['layer']:02d} | rho(pat)={r['spearman_attn_patch']:+.4f} "
            f"| rho(all)={r['spearman_attn_all']:+.4f} "
            f"| rho(K)={r['spearman_k_cosine']:+.4f} "
            f"| covisAUC(pat)={r['covis_gt005_auc_attn_patch']:.4f} "
            f"| roomAUC(pat)={r['same_room_auc_attn_patch']:.4f}"
        )


if __name__ == "__main__":
    main()
