"""Frozen contract tests for F-11C: KV-Cache L31 Map/Room Recognition & Out-of-Map Detection."""

from __future__ import annotations

import unittest
import numpy as np


class TestMapRecognitionContract(unittest.TestCase):
    def test_score_query_against_submap_banks_top1_and_margin(self) -> None:
        from src.kf_select.map_recognition import score_query_against_key_banks

        # 2 heads, dim=4; Bank A points along +x, Bank B points along +y
        bank_a = np.array([[[1.0, 0.0, 0.0, 0.0], [0.99, 0.14, 0.0, 0.0]]] * 2, dtype=np.float32)  # (H=2, Ka=2, D=4)
        bank_b = np.array([[[0.0, 1.0, 0.0, 0.0], [0.14, 0.99, 0.0, 0.0]]] * 2, dtype=np.float32)  # (H=2, Kb=2, D=4)

        q_in_a = np.array([[0.98, 0.2, 0.0, 0.0]] * 2, dtype=np.float32)  # (H=2, D=4)
        q_in_b = np.array([[0.1, 0.99, 0.0, 0.0]] * 2, dtype=np.float32)
        q_oom = np.array([[0.0, 0.0, 1.0, 0.0]] * 2, dtype=np.float32)  # orthogonal -> out-of-map

        r_a = score_query_against_key_banks(q_in_a, {"A": bank_a, "B": bank_b}, topk=2)
        r_b = score_query_against_key_banks(q_in_b, {"A": bank_a, "B": bank_b}, topk=2)
        r_o = score_query_against_key_banks(q_oom, {"A": bank_a, "B": bank_b}, topk=2)

        self.assertEqual(r_a["best_submap"], "A")
        self.assertEqual(r_b["best_submap"], "B")
        self.assertGreater(r_a["best_score"], 0.9)
        self.assertGreater(r_b["best_score"], 0.9)
        self.assertLess(r_o["best_score"], 0.1)

    def test_roc_auc_binary_exact(self) -> None:
        from src.kf_select.map_recognition import compute_binary_roc_auc

        scores = np.array([0.9, 0.85, 0.8, 0.2, 0.15, 0.1], dtype=np.float64)
        labels = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
        self.assertAlmostEqual(compute_binary_roc_auc(scores, labels), 1.0, places=6)
        self.assertAlmostEqual(compute_binary_roc_auc(-scores, labels), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
