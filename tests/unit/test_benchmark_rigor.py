"""Unit tests for F-10A 3D surface metrics and multi-seed aggregation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.benchmark_rigor.eval_3d_chamfer_local import load_checked_poses_and_xyz, validate_scene_npz_keys
from src.benchmark_rigor.run_f10_rigor_gpu0 import (
    aggregate_rigor_seed_summary,
    format_rigor_run_record,
)
from src.benchmark_rigor.surface_metrics import (
    backproject_gt_depth_pointcloud,
    compute_chamfer_acc_comp,
    summarize_seed_runs,
)


class TestBenchmarkRigorUnit(unittest.TestCase):
    def test_backproject_gt_depth_identity_pose(self) -> None:
        depths = np.full((1, 4, 4), 2.0, dtype=np.float64)
        c2w = np.eye(4, dtype=np.float64)[None]
        pts = backproject_gt_depth_pointcloud(depths, c2w, fx=2.0, fy=2.0, cx=0.0, cy=0.0, stride=2)
        self.assertEqual(pts.shape, (4, 3))
        self.assertTrue(np.allclose(pts[:, 2], 2.0))

    def test_backproject_filters_invalid_depth_and_raises_if_empty(self) -> None:
        depths = np.zeros((1, 4, 4), dtype=np.float64)
        c2w = np.eye(4, dtype=np.float64)[None]
        with self.assertRaises(ValueError):
            backproject_gt_depth_pointcloud(depths, c2w, stride=2)

    def test_compute_chamfer_invalid_inputs_raise(self) -> None:
        pts = np.ones((10, 3), dtype=np.float64)
        with self.assertRaises(ValueError):
            compute_chamfer_acc_comp(pts, pts, sim3_scale=0.0, sim3_rot=np.eye(3), sim3_trans=np.zeros(3))
        with self.assertRaises(ValueError):
            compute_chamfer_acc_comp(np.zeros((0, 3)), pts, sim3_scale=1.0, sim3_rot=np.eye(3), sim3_trans=np.zeros(3))

    def test_summarize_seed_runs_rejects_empty_or_nan(self) -> None:
        with self.assertRaises(ValueError):
            summarize_seed_runs([])
        with self.assertRaises(ValueError):
            summarize_seed_runs([1.0, float("nan")])

    def test_large_cloud_query_subsampling_preserves_zero_chamfer_and_unit_fscore(self) -> None:
        rng = np.random.default_rng(99)
        gt = rng.uniform(-3.0, 3.0, size=(5000, 3)).astype(np.float64)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        s = 1.4
        t = np.array([0.4, -0.5, 0.2], dtype=np.float64)
        pred = np.einsum("ij,nj->ni", q.T, (gt - t)) / s
        m = compute_chamfer_acc_comp(pred, gt, sim3_scale=s, sim3_rot=q, sim3_trans=t, max_points=500, seed=7)
        self.assertLess(m["chamfer_mean_cm"], 1e-6)
        self.assertAlmostEqual(m["fscore_5cm"], 1.0, places=6)
        self.assertEqual(m["n_pred_eval"], 500)
        self.assertEqual(m["n_pred_full"], 5000)

    def test_rigor_record_and_summary_preserve_inter_room_scale_and_per_room_ates(self) -> None:
        from src.eval.sim3_eval import evaluate_reconstruction

        gt = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [5.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [5.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        rooms = ["living", "living", "living", "dining", "dining", "dining"]
        ev = evaluate_reconstruction(gt + np.array([0.0, 0.0, 0.01]), gt, rooms)

        seed_runs = [format_rigor_run_record(ev, sd, 8, 0.014, 7.5, 7400.0) for sd in (33, 42, 77)]
        for r in seed_runs:
            self.assertIn("inter_room_scale_ratio", r)
            self.assertIn("inter_room_log_scale_err", r)
            self.assertEqual(set(r["per_room_global_ate_cm"].keys()), {"living", "dining"})
            self.assertEqual(set(r["per_room_independent_ate_cm"].keys()), {"living", "dining"})
        summary = aggregate_rigor_seed_summary(seed_runs, summarize_seed_runs)
        self.assertIn("living", summary["per_room_global_ate_cm"])
        self.assertIn("dining", summary["per_room_independent_ate_cm"])
        self.assertEqual(summary["inter_room_scale_ratio"]["n_seeds"], 3)

    def test_load_checked_poses_and_xyz_rejects_missing_or_permuted_keys(self) -> None:
        exp = ["a", "b", "c"]
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        xyz = np.zeros((10, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.npz"
            np.savez(p_ok, keys=np.array(exp), poses=poses, xyz=xyz)
            got_p, got_x = load_checked_poses_and_xyz(p_ok, exp, "poses", "xyz", "ok")
            self.assertEqual(got_p.shape, (3, 4, 4))
            self.assertEqual(got_x.shape, (10, 3))

            p_missing = Path(td) / "missing.npz"
            np.savez(p_missing, poses=poses, xyz=xyz)
            with self.assertRaises(ValueError):
                load_checked_poses_and_xyz(p_missing, exp, "poses", "xyz", "missing")

            p_perm = Path(td) / "perm.npz"
            np.savez(p_perm, keys=np.array(["a", "c", "b"]), poses=poses, xyz=xyz)
            with self.assertRaises(ValueError):
                load_checked_poses_and_xyz(p_perm, exp, "poses", "xyz", "perm")

    def test_validate_scene_npz_keys_rejects_permuted_duplicate_and_missing(self) -> None:
        exp = ["a", "b", "c"]
        validate_scene_npz_keys(exp, np.array(["a", "b", "c"]), "ok", require_keys=True)
        with self.assertRaises(ValueError):
            validate_scene_npz_keys(exp, np.array(["a", "c", "b"]), "permuted", require_keys=True)
        with self.assertRaises(ValueError):
            validate_scene_npz_keys(exp, np.array(["a", "a", "c"]), "duplicate", require_keys=True)
        with self.assertRaises(ValueError):
            validate_scene_npz_keys(exp, None, "missing", require_keys=True)


if __name__ == "__main__":
    unittest.main()
