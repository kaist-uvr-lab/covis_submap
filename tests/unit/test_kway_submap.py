"""Unit tests for F-09A recursive K-way partitioning, MST Sim(3) stitching, and ScanNet loader."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.eval.sim3_eval import align_sim3_umeyama
from src.kway_submap.recursive_kway import (
    _estimate_edge_sim3,
    _select_edge_bridges,
    recursive_kway_partition,
    stitch_kway_mst_sim3,
)
from src.kway_submap.run_kway_scannet_gpu0 import load_scannet_valid_frames


class TestKWaySubmapUnit(unittest.TestCase):
    def test_max_depth_and_min_submap_size_guards(self) -> None:
        # 4 distinct rooms of 8 frames each -> max_depth=1 caps at K<=2
        n = 32
        k = np.full((n, n), 0.1, dtype=np.float64)
        a = np.full((n, n), 0.001, dtype=np.float64)
        for r in range(4):
            s, e = r * 8, (r + 1) * 8
            k[s:e, s:e] = 0.9
            a[s:e, s:e] = 0.05
        np.fill_diagonal(k, 1.0)
        np.fill_diagonal(a, 0.08)

        p_d1 = recursive_kway_partition(k, a, min_submap_size=6, max_depth=1, num_bridge_per_edge=2)
        self.assertLessEqual(p_d1["num_submaps"], 2)

        p_d3 = recursive_kway_partition(k, a, min_submap_size=6, max_depth=3, num_bridge_per_edge=2)
        self.assertEqual(p_d3["num_submaps"], 4)
        self.assertEqual(len(p_d3["mst_edges"]), 3)

    def test_single_submap_stitch_passthrough(self) -> None:
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        out = stitch_kway_mst_sim3(
            n_frames=4,
            core_clusters=[[0, 1, 2, 3]],
            mst_edges=[],
            submap_outputs={0: {"frame_ids": [0, 1, 2, 3], "poses": poses, "pts": np.zeros((4, 4, 4, 3)), "conf": np.ones((4, 4, 4, 1))}},
            align_sim3_fn=align_sim3_umeyama,
        )
        self.assertEqual(out["root_cluster"], 0)
        self.assertTrue(np.allclose(out["global_poses"], poses))

    def test_load_scannet_valid_frames_filters_inf_poses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "color").mkdir()
            (root / "pose").mkdir()
            for i in range(6):
                (root / "color" / f"frame-{i:06d}.color.jpg").write_bytes(b"jpg")
                mat = np.eye(4)
                if i == 2:
                    mat[0, 3] = float("inf")
                np.savetxt(root / "pose" / f"frame-{i:06d}.pose.txt", mat)
            paths, poses, keys = load_scannet_valid_frames(root, num_frames=4)
            self.assertEqual(len(paths), 4)
            self.assertEqual(poses.shape, (4, 4, 4))
            self.assertNotIn("frame-000002", keys)

    def test_mst_uses_unrounded_weights_and_rejects_nonpositive_bridge_budget(self) -> None:
        # 3 clusters of 6 frames with very close cross-attention weights: (0,2)=0.0010002 > (0,1)=0.0010001
        n = 18
        k = np.full((n, n), 0.1, dtype=np.float64)
        a = np.full((n, n), 0.0001, dtype=np.float64)
        for r in range(3):
            s, e = r * 6, (r + 1) * 6
            k[s:e, s:e] = 0.9
            a[s:e, s:e] = 0.05
        # Make (1,2) strongest, and (0,2) slightly stronger than (0,1) beyond 6th decimal place
        a[0:6, 6:12] = a[6:12, 0:6] = 0.0010001
        a[0:6, 12:18] = a[12:18, 0:6] = 0.0010002
        a[6:12, 12:18] = a[12:18, 6:12] = 0.0200001
        np.fill_diagonal(k, 1.0)
        np.fill_diagonal(a, 0.08)

        part = recursive_kway_partition(k, a, min_submap_size=5, max_depth=3, num_bridge_per_edge=2)
        self.assertEqual(part["num_submaps"], 3)
        edge_pairs = {(e["u"], e["v"]) for e in part["mst_edges"]}
        self.assertEqual(edge_pairs, {(1, 2), (0, 2)})

        with self.assertRaises(ValueError):
            recursive_kway_partition(k, a, min_submap_size=5, num_bridge_per_edge=0)
        with self.assertRaises(ValueError):
            recursive_kway_partition(k, a, min_submap_size=5, num_bridge_per_edge=-2)

    def test_single_bridge_selection_is_cluster_order_symmetric(self) -> None:
        a = np.zeros((6, 6), dtype=np.float64)
        a[0, 3] = a[3, 0] = 0.9
        a[1, 3] = a[3, 1] = 0.1
        a[2, 3] = a[3, 2] = 0.1
        br_uv, w_uv = _select_edge_bridges([0, 1, 2], [3, 4, 5], a, num_bridge=1, bridge_topk=1)
        br_vu, w_vu = _select_edge_bridges([3, 4, 5], [0, 1, 2], a, num_bridge=1, bridge_topk=1)
        self.assertEqual(br_uv, br_vu)
        self.assertAlmostEqual(w_uv, w_vu, places=8)
        self.assertAlmostEqual(w_uv, 0.9, places=6)

    def test_degenerate_constant_parent_pointmap_rejected_and_partial_nan_conf_survives(self) -> None:
        rng = np.random.default_rng(7)
        pts_nondeg = rng.normal(size=(1, 8, 8, 3)).astype(np.float32)
        pts_const = np.ones((1, 8, 8, 3), dtype=np.float32)
        conf_ok = np.ones((1, 8, 8, 1), dtype=np.float32)

        # Constant parent pointmap must fail (never return scale=0)
        with self.assertRaises(ValueError):
            _estimate_edge_sim3(
                {"frame_ids": [0], "pts": pts_const, "conf": conf_ok},
                {"frame_ids": [0], "pts": pts_nondeg, "conf": conf_ok},
                bridge_ids=[0],
                align_sim3_fn=align_sim3_umeyama,
                stride=2,
            )

        # Single NaN in confidence must not poison percentile for remaining valid pixels
        conf_nan = conf_ok.copy()
        conf_nan[0, 0, 0, 0] = float("nan")
        s, _, _, rmse, n_corr = _estimate_edge_sim3(
            {"frame_ids": [0], "pts": pts_nondeg, "conf": conf_nan},
            {"frame_ids": [0], "pts": pts_nondeg, "conf": conf_ok},
            bridge_ids=[0],
            align_sim3_fn=align_sim3_umeyama,
            stride=2,
        )
        self.assertAlmostEqual(s, 1.0, places=4)
        self.assertLess(rmse, 1e-4)
        self.assertGreaterEqual(n_corr, 10)


if __name__ == "__main__":
    unittest.main()
