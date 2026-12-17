"""Unit tests for F-23 Cross-Room Leakage Suppression."""

from __future__ import annotations

import numpy as np

from src.leakage_cleanup.cleanup import (
    LeakageCleanupConfig,
    cleanup_and_rebuild_mst,
    reassign_by_local_affinity,
    temporal_median_cleanup,
)


def _make_two_room_mats(n1: int = 30, n2: int = 30) -> tuple[np.ndarray, np.ndarray]:
    n = n1 + n2
    s_k = np.full((n, n), 0.22, dtype=np.float64)
    s_a = np.full((n, n), 0.002, dtype=np.float64)
    s_k[:n1, :n1] = 0.86
    s_k[n1:, n1:] = 0.86
    s_a[:n1, :n1] = 0.035
    s_a[n1:, n1:] = 0.035
    # Doorway bridge around n1-1, n1
    s_a[n1 - 2 : n1, n1 : n1 + 2] = 0.018
    s_a[n1 : n1 + 2, n1 - 2 : n1] = 0.018
    np.fill_diagonal(s_k, 1.0)
    np.fill_diagonal(s_a, 0.05)
    return s_k, s_a


def test_affinity_cleanup_purges_leaked_frames() -> None:
    s_k, s_a = _make_two_room_mats(30, 30)
    # Contaminate C0 with 2 frames from room 2 (indices 45, 50) and C1 with index 10
    c0 = [i for i in range(30) if i != 10] + [45, 50]
    c1 = [i for i in range(30, 60) if i not in (45, 50)] + [10]

    cleaned, moved = reassign_by_local_affinity([c0, c1], s_k, s_a, top_m=5, n_iters=2)
    assert moved == 3
    assert cleaned == [list(range(30)), list(range(30, 60))]


def test_temporal_median_cleanup_removes_isolated_blank_wall_flips() -> None:
    # 2 rooms (0..39 and 40..79), but frames 15, 16 (blank door) flipped to C1 and frame 60 (upstairs wall) flipped to C0
    c0 = [i for i in range(40) if i not in (15, 16)] + [60]
    c1 = [i for i in range(40, 80) if i != 60] + [15, 16]

    cleaned, moved = temporal_median_cleanup([c0, c1], n_frames=80, window=7, min_island_len=4)
    assert moved == 3
    assert cleaned == [list(range(40)), list(range(40, 80))]


def test_cleanup_and_rebuild_mst_produces_valid_f09a_interface() -> None:
    s_k, s_a = _make_two_room_mats(30, 30)
    c0 = [i for i in range(30) if i != 12] + [48]
    c1 = [i for i in range(30, 60) if i != 48] + [12]
    plan = {"num_clusters": 2, "delta_k": 0.45, "core_clusters": [c0, c1]}

    out = cleanup_and_rebuild_mst(plan, s_k, s_a, LeakageCleanupConfig())
    assert out["decision"] == "SPLIT"
    assert out["num_clusters"] == 2
    assert out["core_clusters"] == [list(range(30)), list(range(30, 60))]
    assert len(out["mst_edges"]) == 1
    assert set(out["mst_edges"][0].keys()) == {"u", "v", "bridges", "weight"}
    assert len(out["submap_frame_lists"]) == 2


def test_single_cluster_keep_is_noop() -> None:
    s_k, s_a = _make_two_room_mats(20, 20)
    plan = {"num_clusters": 1, "delta_k": 0.0, "core_clusters": [list(range(40))]}
    out = cleanup_and_rebuild_mst(plan, s_k, s_a, LeakageCleanupConfig())
    assert out["decision"] == "KEEP"
    assert out["num_clusters"] == 1
    assert out["moved_affinity"] == 0
    assert out["moved_temporal"] == 0
