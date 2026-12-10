"""Frozen contract tests for F-14: 2x2 Bridge Ablation & Same-Pipeline Signal Swap (Co-VGGT/SALAD/Temporal/Ours)."""

from __future__ import annotations

import unittest
import numpy as np


class TestReviewAblationsContract(unittest.TestCase):
    def test_2x2_bridge_selection_mean_vs_topk_distinct(self) -> None:
        from src.review_ablations.signal_swap import select_bridges_with_aggregation

        # Cluster 0 = [0..5], Cluster 1 = [6..11]
        # Frame 5 has 2 very strong doorway links to {6,7} (0.9) and 0 elsewhere -> top2=0.9, mean=0.3
        # Frame 0 has weak uniform links (0.4) to all of Cluster 1 -> top2=0.4, mean=0.4
        mat = np.zeros((12, 12), dtype=np.float64)
        for j in range(6, 12):
            mat[0, j] = mat[j, 0] = 0.4
        for j in [6, 7]:
            mat[5, j] = mat[j, 5] = 0.9
        # Mirror on cluster 1: frame 6 has strong links to {4,5}, frame 11 has uniform 0.4 to cluster 0
        for i in range(0, 6):
            mat[11, i] = mat[i, 11] = 0.4
        mat[6, 4] = mat[4, 6] = 0.9

        br_mean = select_bridges_with_aggregation(list(range(6)), list(range(6, 12)), mat, num_bridge=2, agg="mean")
        br_top2 = select_bridges_with_aggregation(list(range(6)), list(range(6, 12)), mat, num_bridge=2, agg="topk", topk=2)
        self.assertEqual(br_mean, [0, 11])
        self.assertEqual(br_top2, [5, 6])

    def test_temporal_and_uniform_split_contracts(self) -> None:
        from src.review_ablations.signal_swap import make_temporal_half_partition, make_uniform_interleaved_partition

        p_temp = make_temporal_half_partition(n_frames=20, num_bridge=4)
        self.assertEqual(len(p_temp["bridge"]), 4)
        self.assertEqual(
            sorted(p_temp["group_a_only"] + p_temp["group_b_only"] + p_temp["bridge"]),
            list(range(20)),
        )

        p_uni = make_uniform_interleaved_partition(n_frames=20, num_bridge=4)
        self.assertEqual(len(p_uni["bridge"]), 4)
        self.assertEqual(
            sorted(p_uni["group_a_only"] + p_uni["group_b_only"] + p_uni["bridge"]),
            list(range(20)),
        )

    def test_pooled_hidden_cosine_symmetric_unit_diag(self) -> None:
        from src.review_ablations.signal_swap import compute_pooled_token_cosine

        rng = np.random.default_rng(7)
        tokens = rng.normal(size=(6, 10, 16)).astype(np.float32)  # (N, P, D)
        sim = compute_pooled_token_cosine(tokens)
        self.assertEqual(sim.shape, (6, 6))
        self.assertTrue(np.allclose(sim, sim.T, atol=1e-5))
        self.assertTrue(np.allclose(np.diag(sim), np.ones(6), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
