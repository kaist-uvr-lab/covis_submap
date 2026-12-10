"""Frozen contract tests for F-11D: TUM longoffice First-10-KF Unmapped Viewpoint Detection via L31 K_cosine."""

from __future__ import annotations

import unittest
import numpy as np


class TestTumUnmappedDetectContract(unittest.TestCase):
    def test_viewing_angle_and_error_correlation_helpers(self) -> None:
        from src.kf_select.run_tum_front10_gpu0 import (
            compute_max_view_alignment_to_kfs,
            summarize_front_vs_unmapped_detection,
        )

        # 3 KF poses facing +Z; queries: 0 faces +Z (aligned), 1 faces +X (90 deg), 2 faces -Z (180 deg)
        kf_c2w = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
        q_c2w = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
        # Rotate query 1 by 90 deg around Y (z -> +x), query 2 by 180 deg around Y (z -> -z)
        q_c2w[1, :3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        q_c2w[2, :3, :3] = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64)

        cos_align, min_deg = compute_max_view_alignment_to_kfs(q_c2w, kf_c2w)
        self.assertAlmostEqual(float(cos_align[0]), 1.0, places=5)
        self.assertAlmostEqual(float(min_deg[0]), 0.0, places=4)
        self.assertAlmostEqual(float(min_deg[1]), 90.0, places=4)
        self.assertAlmostEqual(float(min_deg[2]), 180.0, places=4)

        # Higher L31_K on low-error front frames, lower L31_K on high-error unmapped frames
        l31_scores = np.array([0.92, 0.88, 0.35, 0.28], dtype=np.float64)
        pose_errs_cm = np.array([1.5, 2.0, 25.0, 40.0], dtype=np.float64)
        angle_degs = np.array([10.0, 20.0, 95.0, 150.0], dtype=np.float64)
        summary = summarize_front_vs_unmapped_detection(l31_scores, pose_errs_cm, angle_degs, err_jump_thr_cm=10.0, unmapped_deg_thr=60.0)
        self.assertAlmostEqual(summary["auc_detect_pose_jump"], 1.0, places=5)
        self.assertAlmostEqual(summary["auc_detect_unmapped_angle"], 1.0, places=5)
        self.assertLess(summary["spearman_l31_vs_pose_err"], -0.8)


if __name__ == "__main__":
    unittest.main()
