"""Frozen contract tests for F-11A: Covisibility-Based Minimal Keyframe Selection."""

from __future__ import annotations

import unittest
import numpy as np


class TestKFSelectContract(unittest.TestCase):
    def test_mandatory_bridges_always_kept_and_unique(self) -> None:
        from src.kf_select.minimal_kf import select_minimal_covis_keyframes

        rng = np.random.default_rng(7)
        n = 12
        a = rng.uniform(0.1, 0.9, size=(n, n))
        sim = 0.5 * (a + a.T)
        np.fill_diagonal(sim, 1.0)

        res = select_minimal_covis_keyframes(
            submap_indices=list(range(n)),
            cov_mat=sim,
            conn_mat=sim,
            mandatory_indices=[2, 9],
            max_kf=5,
            tau_cov=0.6,
            tau_conn_min=0.15,
        )
        kfs = res["selected_kfs"]
        self.assertIn(2, kfs)
        self.assertIn(9, kfs)
        self.assertEqual(len(kfs), len(set(kfs)))
        self.assertLessEqual(len(kfs), 5)

    def test_saturated_coverage_suppresses_near_duplicates(self) -> None:
        from src.kf_select.minimal_kf import select_minimal_covis_keyframes

        # Cluster 0: frames 0,1,2 are near-identical (0.98); Cluster 1: frames 3,4,5 are near-identical (0.98)
        # Weak bridge between 2 and 3 (0.35) so connectivity lower bound (0.20) is satisfied.
        sim = np.full((6, 6), 0.05, dtype=np.float64)
        for grp in ([0, 1, 2], [3, 4, 5]):
            for i in grp:
                for j in grp:
                    sim[i, j] = 1.0 if i == j else 0.98
        sim[2, 3] = sim[3, 2] = 0.35

        # Starting from mandatory bridge [2], selecting 1 more KF must pick from {3,4,5} (new space),
        # NOT from {0,1} (already saturated by frame 2 at 0.98 >= tau_cov=0.6).
        res = select_minimal_covis_keyframes(
            submap_indices=[0, 1, 2, 3, 4, 5],
            cov_mat=sim,
            conn_mat=sim,
            mandatory_indices=[2],
            max_kf=2,
            tau_cov=0.6,
            tau_conn_min=0.20,
        )
        self.assertEqual(len(res["selected_kfs"]), 2)
        added = [k for k in res["selected_kfs"] if k != 2][0]
        self.assertIn(added, [3, 4, 5])

    def test_connectivity_constraint_prefers_connected_chain(self) -> None:
        from src.kf_select.minimal_kf import select_minimal_covis_keyframes

        # Frame 0 connected to 1 (0.4), 1 connected to 2 (0.4), 0 disconnected from 2 (0.0)
        # Frame 2 covers {2,3,4} (3 frames), frame 1 covers {1} (1 frame), but frame 2 has 0 overlap with {0}.
        # With tau_conn_min=0.25, starting from [0], step 1 MUST pick 1 first to preserve chain connectivity.
        sim = np.zeros((5, 5), dtype=np.float64)
        np.fill_diagonal(sim, 1.0)
        sim[0, 1] = sim[1, 0] = 0.40
        sim[1, 2] = sim[2, 1] = 0.40
        for i in [2, 3, 4]:
            for j in [2, 3, 4]:
                if i != j:
                    sim[i, j] = 0.90

        res = select_minimal_covis_keyframes(
            submap_indices=[0, 1, 2, 3, 4],
            cov_mat=sim,
            conn_mat=sim,
            mandatory_indices=[0],
            max_kf=3,
            tau_cov=0.5,
            tau_conn_min=0.25,
        )
        self.assertEqual(res["selection_order"][:2], [0, 1])
        self.assertIn(2, res["selected_kfs"])

    def test_gt_coverage_evaluator_bounds(self) -> None:
        from src.kf_select.minimal_kf import evaluate_kf_gt_coverage

        gt = np.eye(4, dtype=np.float64)
        gt[0, 1] = gt[1, 0] = 0.5
        gt[1, 2] = gt[2, 1] = 0.4
        gt[2, 3] = gt[3, 2] = 0.3
        ev = evaluate_kf_gt_coverage([0, 2], [0, 1, 2, 3], gt)
        self.assertAlmostEqual(ev["mean_best_gt_covis"], (1.0 + 0.5 + 1.0 + 0.3) / 4.0, places=5)
        self.assertAlmostEqual(ev["min_best_gt_covis"], 0.3, places=5)
        self.assertAlmostEqual(ev["frac_covered_gt_020"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
