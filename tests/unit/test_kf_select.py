"""Unit tests for F-11A minimal covisibility keyframe selection."""

from __future__ import annotations

import unittest
import numpy as np

from src.kf_select.benchmark_apart1_offline import (
    summarize_adaptive_kf_pair,
    validate_aligned_keys_and_matrices,
)
from src.kf_select.minimal_kf import (
    evaluate_kf_gt_coverage,
    select_minimal_covis_keyframes,
    select_naive_max_sim_keyframes,
    select_uniform_keyframes,
)
from src.kf_select.run_kf_c4_gpu0 import evaluate_kf_subset_poses, validate_submap_kf_selection


class TestKFSelectUnit(unittest.TestCase):
    def test_adaptive_early_stop_uses_minimal_kfs(self) -> None:
        # Two tight clusters of 4 frames each with a weak bridge; 2 KFs suffice to saturate all 8 frames
        sim = np.full((8, 8), 0.05, dtype=np.float64)
        for grp in ([0, 1, 2, 3], [4, 5, 6, 7]):
            for i in grp:
                for j in grp:
                    sim[i, j] = 1.0 if i == j else 0.85
        sim[3, 4] = sim[4, 3] = 0.30

        res = select_minimal_covis_keyframes(
            submap_indices=list(range(8)),
            cov_mat=sim,
            conn_mat=sim,
            mandatory_indices=[3],
            max_kf=8,
            tau_cov=0.60,
            tau_conn_min=0.20,
            stop_min_cov=0.60,
        )
        self.assertTrue(res["stopped_early"])
        self.assertEqual(res["n_selected"], 2)
        self.assertGreaterEqual(res["min_internal_cov"], 0.60)

    def test_uniform_and_naive_baselines_respect_mandatory_and_budget(self) -> None:
        sim = np.eye(10, dtype=np.float64) + 0.1
        np.fill_diagonal(sim, 1.0)
        u = select_uniform_keyframes(list(range(10)), [2, 7], max_kf=5)
        n = select_naive_max_sim_keyframes(list(range(10)), sim, [2, 7], max_kf=5)
        self.assertEqual(len(u), 5)
        self.assertEqual(len(n), 5)
        self.assertIn(2, u)
        self.assertIn(7, u)
        self.assertIn(2, n)
        self.assertIn(7, n)

    def test_disconnected_component_falls_back_gracefully(self) -> None:
        sim = np.eye(4, dtype=np.float64)
        res = select_minimal_covis_keyframes(
            submap_indices=[0, 1, 2, 3],
            cov_mat=sim,
            conn_mat=sim,
            mandatory_indices=[0],
            max_kf=3,
            tau_cov=0.5,
            tau_conn_min=0.3,
        )
        self.assertEqual(res["n_selected"], 3)
        self.assertGreater(res["conn_fallbacks"], 0)

    def test_invalid_inputs_raise(self) -> None:
        sim = np.eye(4, dtype=np.float64)
        with self.assertRaises(ValueError):
            select_minimal_covis_keyframes([0, 1, 2], sim, mandatory_indices=[3])
        with self.assertRaises(ValueError):
            select_minimal_covis_keyframes([0, 1], sim, tau_cov=0.0)
        with self.assertRaises(ValueError):
            evaluate_kf_gt_coverage([], [0, 1], sim)

    def test_stepping_stone_zero_gain_bridge_reaches_uncovered_frame(self) -> None:
        cov = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        conn = np.array([[1.0, 0.4, 0.0], [0.4, 1.0, 0.4], [0.0, 0.4, 1.0]], dtype=np.float64)
        res = select_minimal_covis_keyframes(
            submap_indices=[0, 1, 2],
            cov_mat=cov,
            conn_mat=conn,
            mandatory_indices=[0],
            max_kf=3,
            tau_cov=0.6,
            tau_conn_min=0.25,
            stop_min_cov=0.6,
        )
        self.assertEqual(res["selected_kfs"], [0, 1, 2])
        self.assertEqual(res["selection_order"], [0, 1, 2])
        self.assertGreaterEqual(res["min_internal_cov"], 0.6)
        self.assertEqual(res["stop_reason"], "target_reached")

    def test_offline_benchmark_rejects_permuted_keys(self) -> None:
        k1 = np.array(["f0", "f1", "f2"])
        k2 = np.array(["f0", "f2", "f1"])
        eye = np.eye(3)
        with self.assertRaises(ValueError):
            validate_aligned_keys_and_matrices({"gt": k1, "probe": k2}, {"gt_sym": eye, "l31_k": eye})
        with self.assertRaises(ValueError):
            validate_aligned_keys_and_matrices({"gt": k1, "probe": k1}, {"gt_sym": np.eye(2)})

    def test_stop_min_cov_validation_rejects_above_tau_and_nan(self) -> None:
        sim = np.ones((3, 3), dtype=np.float64)
        with self.assertRaises(ValueError):
            select_minimal_covis_keyframes([0, 1, 2], sim, mandatory_indices=[0], tau_cov=0.6, stop_min_cov=0.8)
        with self.assertRaises(ValueError):
            select_minimal_covis_keyframes([0, 1, 2], sim, mandatory_indices=[0], tau_cov=0.6, stop_min_cov=float("nan"))

    def test_strict_connectivity_rejects_disconnected_selection(self) -> None:
        eye = np.eye(3, dtype=np.float64)
        sel_a = select_minimal_covis_keyframes([0, 1, 2], eye, eye, mandatory_indices=[0], max_kf=3, tau_cov=0.6, tau_conn_min=0.3)
        sel_b = {"conn_fallbacks": 0, "connectivity_satisfied": True}
        self.assertFalse(sel_a["connectivity_satisfied"])
        with self.assertRaises(ValueError):
            validate_submap_kf_selection(sel_a, sel_b, strict_connectivity=True)
        relaxed = validate_submap_kf_selection(sel_a, sel_b, strict_connectivity=False)
        self.assertEqual(relaxed["selection_status"], "fallback_relaxed")

    def test_evaluate_kf_subset_poses_labels_scope_and_order(self) -> None:
        seen = {}
        gt_centers = np.array([[float(i), 0.0, 0.0] for i in range(8)], dtype=np.float64)
        gt_rooms = ["living", "living", "living", "living", "dining", "dining", "dining", "dining"]
        pose_map = {}
        subset = [6, 1, 5, 0, 7, 2]
        for i in subset:
            p = np.eye(4, dtype=np.float64)
            p[:3, 3] = gt_centers[i]
            pose_map[i] = p

        def _fake_eval(pred, gt, rooms):
            seen["pred_x"] = pred[:, 0].tolist()
            seen["gt_x"] = gt[:, 0].tolist()
            seen["rooms"] = list(rooms)
            return {
                "global_sim3": {"rmse_m": 0.01, "median_m": 0.01},
                "inter_room_relative_error": {"rel_centroid_shift_m": 0.02, "rel_rot_deg": 0.5},
            }

        pack = evaluate_kf_subset_poses(pose_map, subset, gt_centers, gt_rooms, _fake_eval, n_total_frames=8)
        self.assertEqual(pack["eval_scope"], "kf_subset_only")
        self.assertEqual(pack["n_evaluated_frames"], 6)
        self.assertEqual(pack["evaluated_frame_ids"], [0, 1, 2, 5, 6, 7])
        self.assertEqual(seen["pred_x"], [0.0, 1.0, 2.0, 5.0, 6.0, 7.0])
        self.assertEqual(seen["gt_x"], [0.0, 1.0, 2.0, 5.0, 6.0, 7.0])
        self.assertEqual(seen["rooms"], ["living", "living", "living", "dining", "dining", "dining"])

    def test_disconnected_mandatory_bridges_flagged_infeasible(self) -> None:
        cov = np.ones((4, 4), dtype=np.float64)
        conn = np.zeros((4, 4), dtype=np.float64)
        np.fill_diagonal(conn, 1.0)
        conn[0, 1] = conn[1, 0] = 0.5
        conn[2, 3] = conn[3, 2] = 0.5
        sel_a = select_minimal_covis_keyframes(
            [0, 1, 2, 3], cov, conn, mandatory_indices=[0, 2], max_kf=4, tau_cov=0.65, tau_conn_min=0.3, stop_min_cov=0.65
        )
        self.assertFalse(sel_a["kf_graph_connected"])
        self.assertFalse(sel_a["connectivity_satisfied"])
        with self.assertRaises(ValueError):
            validate_submap_kf_selection(sel_a, {"conn_fallbacks": 0, "connectivity_satisfied": True}, strict_connectivity=True)

    def test_adaptive_summary_preserves_fallback_diagnostics(self) -> None:
        eye = np.eye(3, dtype=np.float64)
        ada_a = select_minimal_covis_keyframes([0, 1, 2], eye, eye, mandatory_indices=[0], max_kf=3, tau_cov=0.6, tau_conn_min=0.3, stop_min_cov=0.6)
        ada_b = select_minimal_covis_keyframes([0, 1, 2], eye, eye, mandatory_indices=[0], max_kf=3, tau_cov=0.6, tau_conn_min=0.3, stop_min_cov=0.6)
        summary = summarize_adaptive_kf_pair(ada_a, ada_b, [0, 1, 2], eye)
        self.assertEqual(summary["selection_status"], "fallback_relaxed")
        self.assertFalse(summary["connectivity_satisfied"])
        self.assertGreater(summary["conn_fallbacks"], 0)
        self.assertIn("stop_reason_a", summary)
        self.assertIn("target_reached", summary)

    def test_adaptive_bridges_two_mandatory_components_within_budget(self) -> None:
        cov = np.ones((3, 3), dtype=np.float64)
        conn = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]], dtype=np.float64)
        res = select_minimal_covis_keyframes(
            [0, 1, 2], cov, conn, mandatory_indices=[0, 2], max_kf=3, tau_cov=0.6, tau_conn_min=0.3, stop_min_cov=0.6
        )
        self.assertEqual(res["selected_kfs"], [0, 1, 2])
        self.assertTrue(res["kf_graph_connected"])
        self.assertTrue(res["connectivity_satisfied"])
        self.assertEqual(res["stop_reason"], "target_reached")

    def test_max_kf_smaller_than_mandatory_raises_across_all_selectors(self) -> None:
        sim = np.eye(3, dtype=np.float64)
        with self.assertRaises(ValueError):
            select_minimal_covis_keyframes([0, 1, 2], sim, mandatory_indices=[0, 1], max_kf=1)
        with self.assertRaises(ValueError):
            select_uniform_keyframes([0, 1, 2], [0, 1], max_kf=1)
        with self.assertRaises(ValueError):
            select_naive_max_sim_keyframes([0, 1, 2], sim, [0, 1], max_kf=1)

    def test_adaptive_bridges_multihop_chain_within_budget(self) -> None:
        cov = np.ones((4, 4), dtype=np.float64)
        conn = np.eye(4, dtype=np.float64)
        conn[0, 1] = conn[1, 0] = 0.5
        conn[1, 2] = conn[2, 1] = 0.5
        conn[2, 3] = conn[3, 2] = 0.5
        res = select_minimal_covis_keyframes(
            [0, 1, 2, 3], cov, conn, mandatory_indices=[0, 3], max_kf=4, tau_cov=0.6, tau_conn_min=0.3, stop_min_cov=0.6
        )
        self.assertEqual(res["selected_kfs"], [0, 1, 2, 3])
        self.assertTrue(res["kf_graph_connected"])
        self.assertTrue(res["connectivity_satisfied"])
        self.assertEqual(res["stop_reason"], "target_reached")

    def test_connectivity_repair_takes_priority_over_positive_gain_competitor(self) -> None:
        cov = np.eye(4, dtype=np.float64)
        cov[0, 1] = cov[1, 0] = 0.9
        cov[1, 3] = cov[3, 1] = 0.3
        conn = np.eye(4, dtype=np.float64)
        conn[0, 1] = conn[1, 0] = 0.5
        conn[1, 2] = conn[2, 1] = 0.5
        conn[0, 3] = conn[3, 0] = 0.5
        res = select_minimal_covis_keyframes(
            [0, 1, 2, 3], cov, conn, mandatory_indices=[0, 2], max_kf=3, tau_cov=0.6, tau_conn_min=0.3, stop_min_cov=0.3
        )
        self.assertEqual(res["selected_kfs"], [0, 1, 2])
        self.assertTrue(res["kf_graph_connected"])
        self.assertTrue(res["connectivity_satisfied"])
        self.assertGreaterEqual(res["min_internal_cov"], 0.3)

    def test_zero_budget_empty_mandatory_returns_empty_across_all_selectors(self) -> None:
        sim = np.eye(2, dtype=np.float64)
        self.assertEqual(select_minimal_covis_keyframes([0, 1], sim, mandatory_indices=[], max_kf=0)["selected_kfs"], [])
        self.assertEqual(select_uniform_keyframes([0, 1], [], max_kf=0), [])
        self.assertEqual(select_naive_max_sim_keyframes([0, 1], sim, [], max_kf=0), [])

    def test_mandatory_outside_submap_rejected_across_all_selectors(self) -> None:
        sim = np.eye(3, dtype=np.float64)
        with self.assertRaises(ValueError):
            select_minimal_covis_keyframes([0, 1], sim, mandatory_indices=[2], max_kf=2)
        with self.assertRaises(ValueError):
            select_uniform_keyframes([0, 1], [2], max_kf=2)
        with self.assertRaises(ValueError):
            select_naive_max_sim_keyframes([0, 1], sim, [2], max_kf=2)
        with self.assertRaises(ValueError):
            select_naive_max_sim_keyframes([0, 5], sim, [0], max_kf=2)

    def test_evaluate_kf_subset_real_evaluator_small_room_graceful(self) -> None:
        from src.eval.sim3_eval import evaluate_reconstruction

        # 2 frames per room (<3 per room): must not crash, reports global Sim(3) ATE and null inter-room metrics
        gt_centers = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64
        )
        gt_rooms = ["living", "living", "dining", "dining"]
        pose_map = {}
        for i in range(4):
            p = np.eye(4, dtype=np.float64)
            p[:3, 3] = gt_centers[i]
            pose_map[i] = p
        pack = evaluate_kf_subset_poses(pose_map, [0, 1, 2, 3], gt_centers, gt_rooms, evaluate_reconstruction, n_total_frames=8)
        self.assertEqual(pack["eval_scope"], "kf_subset_only")
        self.assertAlmostEqual(pack["kf_subset_ate_cm"], 0.0, places=4)
        self.assertIsNone(pack["kf_subset_shift_cm"])
        self.assertIsNone(pack["kf_subset_rot_deg"])
        self.assertIn("insufficient_room_samples", pack["inter_room_eval_status"])


if __name__ == "__main__":
    unittest.main()
