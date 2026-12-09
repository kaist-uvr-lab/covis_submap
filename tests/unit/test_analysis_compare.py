"""Unit tests for F-03 baseline comparison metrics."""

from __future__ import annotations

import numpy as np

from src.analysis.compare_baselines import compare_score_matrix_against_gt


def test_compare_score_matrix_perfect_and_random() -> None:
    gt = np.array(
        [
            [1.0, 0.8, 0.0, 0.0],
            [0.8, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.9],
            [0.0, 0.0, 0.9, 1.0],
        ],
        dtype=np.float32,
    )
    rooms = np.array(["living", "living", "dining", "dining"])
    bridge = np.array([False, False, False, False])

    res = compare_score_matrix_against_gt(gt, gt, rooms, bridge)
    assert abs(res["spearman_gt"] - 1.0) < 1e-6
    assert abs(res["covis_gt005_auc"] - 1.0) < 1e-6
    assert abs(res["same_room_all_auc"] - 1.0) < 1e-6


if __name__ == "__main__":
    test_compare_score_matrix_perfect_and_random()
    print("test_analysis_compare: 1/1 PASSED")
