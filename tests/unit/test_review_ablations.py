"""Unit tests for F-14 2x2 bridge selection, signal swap, and runner validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.review_ablations.run_f14_gpu0 import _eval_partition_in_auto_c4, _load_salad_matrix
from src.review_ablations.signal_swap import (
    compute_pooled_token_cosine,
    make_temporal_half_partition,
    make_uniform_interleaved_partition,
    select_bridges_with_aggregation,
)


class _DummyPi3Model:
    def __call__(self, imgs: torch.Tensor, cam_only: bool = False) -> dict:
        _, k, _, _, _ = imgs.shape
        poses = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(k, 1, 1).unsqueeze(0)
        pts = torch.zeros((1, k, 2, 2, 3), dtype=torch.float32)
        conf = torch.ones((1, k, 2, 2), dtype=torch.float32)
        return {"camera_poses": poses, "points": pts, "conf": conf}


class TestReviewAblationsUnit(unittest.TestCase):
    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            compute_pooled_token_cosine(np.zeros((1, 4, 8)))
        with self.assertRaises(ValueError):
            select_bridges_with_aggregation([0, 1], [2, 3], np.eye(4), agg="invalid")
        with self.assertRaises(ValueError):
            select_bridges_with_aggregation([0, 1], [1, 2], np.eye(3), agg="mean")
        with self.assertRaises(ValueError):
            make_temporal_half_partition(4, num_bridge=4)
        with self.assertRaises(ValueError):
            make_uniform_interleaved_partition(4, num_bridge=1)

    def test_load_salad_matrix_validation(self) -> None:
        keys = ["f0", "f1", "f2", "f3"]
        with self.assertRaises(FileNotFoundError):
            _load_salad_matrix("apart1", "/nonexistent/salad.npz", keys)
        with self.assertRaises(FileNotFoundError):
            _load_salad_matrix("apart1", "", keys, allow_omit_salad=False)

        mat_omit, status_omit = _load_salad_matrix("apart1", "", keys, allow_omit_salad=True)
        self.assertIsNone(mat_omit)
        self.assertFalse(status_omit["included"])
        self.assertEqual(status_omit["omission_reason"], "omitted_by_flag")

        mat_a2, status_a2 = _load_salad_matrix("apart2", "", keys, allow_omit_salad=False)
        self.assertIsNone(mat_a2)
        self.assertFalse(status_a2["included"])
        self.assertEqual(status_a2["omission_reason"], "not_provided_for_scene")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "salad.npz"
            np.savez(p, keys=np.array(keys), salad_cosine=np.eye(4, dtype=np.float32))
            mat_ok, status_ok = _load_salad_matrix("apart1", str(p), keys)
            self.assertIsNotNone(mat_ok)
            self.assertTrue(status_ok["included"])
            with self.assertRaises(ValueError):
                _load_salad_matrix("apart1", str(p), ["x0", "x1", "x2", "x3"])

    def test_eval_partition_preserves_spec_metrics(self) -> None:
        imgs = torch.zeros((1, 6, 3, 14, 14), dtype=torch.float32)
        part = {
            "group_a_only": [0, 1],
            "group_b_only": [4, 5],
            "bridge": [2, 3],
            "cluster_0": [0, 1, 2],
            "cluster_1": [3, 4, 5],
        }
        gt_centers = np.zeros((6, 3), dtype=np.float64)
        gt_rooms = ["living", "living", "living", "dining", "dining", "dining"]
        gt_is_bridge = np.array([False, False, True, True, False, False])

        def _fake_align_bridge(pts_a, conf_a, poses_a, idx_a, pts_b, conf_b, poses_b, idx_b, bridge, align_fn):
            return {"poses_b_in_a": poses_b, "fit_bridge_inlier_rmse": 0.01234}

        expected_per_room = {
            "living": {"n": 3, "rmse_m": 0.03, "median_m": 0.025, "max_m": 0.04},
            "dining": {"n": 3, "rmse_m": 0.04, "median_m": 0.035, "max_m": 0.05},
        }
        expected_intra = {
            "living": {"n": 3, "rmse_m": 0.02, "median_m": 0.018, "max_m": 0.03, "scale": 1.01},
            "dining": {"n": 3, "rmse_m": 0.025, "median_m": 0.022, "max_m": 0.035, "scale": 0.99},
        }

        def _fake_eval(pred_c, gt_c, rooms):
            return {
                "global_sim3": {"n": 6, "rmse_m": 0.045, "median_m": 0.04, "max_m": 0.06, "scale": 1.0},
                "per_room_under_global_sim3": expected_per_room,
                "inter_room_relative_error": {
                    "rel_centroid_shift_m": 0.063,
                    "rel_rot_deg": 1.5,
                    "rel_scale_ratio": 1.0202,
                    "rel_log_scale_err": 0.02,
                    "intra_room_independent_sim3": expected_intra,
                },
            }

        res = _eval_partition_in_auto_c4(
            model=_DummyPi3Model(),
            imgs_high_gpu=imgs,
            part=part,
            gt_centers=gt_centers,
            gt_rooms=gt_rooms,
            gt_is_bridge=gt_is_bridge,
            device=torch.device("cpu"),
            align_sim3_fn=None,
            align_bridge_fn=_fake_align_bridge,
            evaluate_fn=_fake_eval,
        )
        self.assertAlmostEqual(res["global_ate_cm"], 4.5)
        self.assertAlmostEqual(res["rel_scale_ratio"], 1.0202)
        self.assertAlmostEqual(res["rel_log_scale_err"], 0.02)
        self.assertEqual(res["per_room_under_global_sim3"], expected_per_room)
        self.assertEqual(res["intra_room_independent_sim3"], expected_intra)
        self.assertIn("peak_vram_mib", res)
        self.assertEqual(res["gt_bridge_hits_eval_only"], 2)


if __name__ == "__main__":
    unittest.main()
