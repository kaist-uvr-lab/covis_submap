"""Frozen contract tests for F-10A: Statistical Rigor, Bridge M Sensitivity, and 3D Surface Chamfer Metrics."""

from __future__ import annotations

import unittest
import numpy as np


class TestBenchmarkRigorContract(unittest.TestCase):
    def test_chamfer_acc_comp_exact_zero_under_known_sim3(self) -> None:
        from src.benchmark_rigor.surface_metrics import compute_chamfer_acc_comp

        rng = np.random.default_rng(13)
        gt_xyz = rng.uniform(-2.0, 2.0, size=(500, 3)).astype(np.float64)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        s = 1.6
        t = np.array([0.5, -1.2, 0.8], dtype=np.float64)
        # pred_xyz such that s * R @ pred_xyz + t == gt_xyz
        pred_xyz = np.einsum("ij,nj->ni", q.T, (gt_xyz - t)) / s

        m = compute_chamfer_acc_comp(pred_xyz, gt_xyz, sim3_scale=s, sim3_rot=q, sim3_trans=t, max_points=500, seed=0)
        self.assertLess(m["accuracy_mean_cm"], 1e-4)
        self.assertLess(m["completeness_mean_cm"], 1e-4)
        self.assertLess(m["chamfer_mean_cm"], 1e-4)
        self.assertAlmostEqual(m["fscore_5cm"], 1.0, places=5)

    def test_chamfer_known_translation_shift(self) -> None:
        from src.benchmark_rigor.surface_metrics import compute_chamfer_acc_comp

        rng = np.random.default_rng(21)
        gt_xyz = rng.uniform(-5.0, 5.0, size=(300, 3)).astype(np.float64)
        pred_xyz = gt_xyz + np.array([0.08, 0.0, 0.0], dtype=np.float64)  # 8 cm shift
        m = compute_chamfer_acc_comp(pred_xyz, gt_xyz, sim3_scale=1.0, sim3_rot=np.eye(3), sim3_trans=np.zeros(3), max_points=300, seed=0)
        self.assertGreater(m["chamfer_mean_cm"], 0.0)
        self.assertLessEqual(m["chamfer_mean_cm"], 8.01)

    def test_summarize_seed_metrics_mean_std(self) -> None:
        from src.benchmark_rigor.surface_metrics import summarize_seed_runs

        s = summarize_seed_runs([4.40, 4.50, 4.60])
        self.assertAlmostEqual(s["mean"], 4.5, places=4)
        self.assertAlmostEqual(s["std"], float(np.std([4.40, 4.50, 4.60], ddof=0)), places=4)
        self.assertEqual(s["n_seeds"], 3)


if __name__ == "__main__":
    unittest.main()
