"""Frozen contract tests for F-09A: Recursive K-Way Weak-Bridge Split & MST Sim(3) Stitching."""

from __future__ import annotations

import unittest
import numpy as np


class TestKWaySubmapContract(unittest.TestCase):
    def _make_kroom_matrices(self, n_rooms: int, per_room: int = 16) -> tuple[np.ndarray, np.ndarray]:
        n = n_rooms * per_room
        k_mat = np.full((n, n), 0.15, dtype=np.float64)
        a_mat = np.full((n, n), 0.001, dtype=np.float64)
        for r in range(n_rooms):
            s, e = r * per_room, (r + 1) * per_room
            k_mat[s:e, s:e] = 0.88
            a_mat[s:e, s:e] = 0.045
        # Weak chain doorway links between adjacent rooms r and r+1 (last 2 of r <-> first 2 of r+1)
        for r in range(n_rooms - 1):
            a_end = (r + 1) * per_room
            for i in [a_end - 2, a_end - 1]:
                for j in [a_end, a_end + 1]:
                    k_mat[i, j] = k_mat[j, i] = 0.42
                    a_mat[i, j] = a_mat[j, i] = 0.025
        np.fill_diagonal(k_mat, 1.0)
        np.fill_diagonal(a_mat, 0.08)
        return k_mat, a_mat

    def test_recursive_kway_auto_finds_1_2_and_3_rooms(self) -> None:
        from src.kway_submap.recursive_kway import recursive_kway_partition

        # 1 room -> K=1 (KEEP)
        k1, a1 = self._make_kroom_matrices(1, per_room=16)
        p1 = recursive_kway_partition(k1, a1, min_submap_size=8, num_bridge_per_edge=4)
        self.assertEqual(p1["num_submaps"], 1)
        self.assertEqual(len(p1["mst_edges"]), 0)

        # 2 rooms -> K=2
        k2, a2 = self._make_kroom_matrices(2, per_room=16)
        p2 = recursive_kway_partition(k2, a2, min_submap_size=8, num_bridge_per_edge=4)
        self.assertEqual(p2["num_submaps"], 2)
        self.assertEqual(len(p2["mst_edges"]), 1)

        # 3 rooms -> K=3, 2 MST edges
        k3, a3 = self._make_kroom_matrices(3, per_room=16)
        p3 = recursive_kway_partition(k3, a3, min_submap_size=8, num_bridge_per_edge=4)
        self.assertEqual(p3["num_submaps"], 3)
        self.assertEqual(len(p3["mst_edges"]), 2)
        all_core = sorted(i for c in p3["core_clusters"] for i in c)
        self.assertEqual(all_core, list(range(48)))

    def test_3room_mst_sim3_composition_exact_recovery(self) -> None:
        from src.eval.sim3_eval import align_sim3_umeyama
        from src.kway_submap.recursive_kway import recursive_kway_partition, stitch_kway_mst_sim3

        rng = np.random.default_rng(31)
        k3, a3 = self._make_kroom_matrices(3, per_room=12)
        part = recursive_kway_partition(k3, a3, min_submap_size=8, num_bridge_per_edge=4)
        self.assertEqual(part["num_submaps"], 3)

        n, h, w = 36, 12, 12
        true_poses = np.repeat(np.eye(4, dtype=np.float64)[None], n, axis=0)
        for i in range(n):
            true_poses[i, :3, 3] = [float(i) * 0.2, np.sin(i * 0.2), 0.1 * i]
        true_pts = rng.normal(size=(n, h, w, 3)).astype(np.float32)

        # Apply a distinct unknown Sim(3) gauge to each of the 3 submaps
        submap_outputs = {}
        for sid, frame_ids in enumerate(part["submap_frames"]):
            s_g = 1.0 + 0.4 * sid
            q_g, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q_g) < 0:
                q_g[:, 0] *= -1
            t_g = rng.normal(size=3)

            poses_local = np.zeros((len(frame_ids), 4, 4), dtype=np.float64)
            pts_local = np.zeros((len(frame_ids), h, w, 3), dtype=np.float32)
            for loc, fid in enumerate(frame_ids):
                p = true_poses[fid].copy()
                p[:3, :3] = q_g.T @ p[:3, :3]
                p[:3, 3] = (q_g.T @ (p[:3, 3] - t_g)) / s_g
                poses_local[loc] = p
                pts_local[loc] = np.einsum("ij,hwj->hwi", q_g.T, (true_pts[fid] - t_g)) / s_g
            submap_outputs[sid] = {
                "frame_ids": frame_ids,
                "poses": poses_local,
                "pts": pts_local,
                "conf": np.ones((len(frame_ids), h, w, 1), dtype=np.float32),
            }

        stitched = stitch_kway_mst_sim3(
            n_frames=n,
            core_clusters=part["core_clusters"],
            mst_edges=part["mst_edges"],
            submap_outputs=submap_outputs,
            align_sim3_fn=align_sim3_umeyama,
            stride=2,
        )
        # Align stitched poses to true_poses via 1 global Sim(3) -> must be exact (<1e-4)
        fit = align_sim3_umeyama(stitched["global_poses"][:, :3, 3], true_poses[:, :3, 3])
        self.assertLess(fit.rmse_m, 1e-4)


if __name__ == "__main__":
    unittest.main()
