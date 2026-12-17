"""Unit tests for F-24 Unified Zero-Tuning Auto-K* Selector."""

from __future__ import annotations

import numpy as np

from src.auto_k_select.selector import AutoKConfig, select_auto_k_partition


def _make_blocks(sizes: list[int], intra: float = 0.85, cross: float = 0.22) -> tuple[np.ndarray, np.ndarray]:
    n = sum(sizes)
    s_k = np.full((n, n), cross, dtype=np.float64)
    s_a = np.full((n, n), 0.002, dtype=np.float64)
    off = 0
    for sz in sizes:
        s_k[off : off + sz, off : off + sz] = intra
        s_a[off : off + sz, off : off + sz] = 0.035
        off += sz
    np.fill_diagonal(s_k, 1.0)
    np.fill_diagonal(s_a, 0.05)
    return s_k, s_a


def test_open_single_room_stays_keep() -> None:
    rng = np.random.default_rng(11)
    n = 96
    noise = rng.uniform(-0.04, 0.04, size=(n, n))
    s_k = np.clip(0.84 + 0.5 * (noise + noise.T), 0.0, 1.0)
    np.fill_diagonal(s_k, 1.0)
    s_a = np.full((n, n), 1.0 / n, dtype=np.float64)

    res = select_auto_k_partition(s_k, s_a, AutoKConfig())
    assert res["decision"] == "KEEP"
    assert res["num_clusters"] == 1


def test_96f_two_room_stops_at_k2_without_oversplitting() -> None:
    s_k, s_a = _make_blocks([48, 48], intra=0.86, cross=0.22)
    res = select_auto_k_partition(s_k, s_a, AutoKConfig(max_submap_size=72, min_cluster_cohesion=0.55))
    assert res["decision"] == "SPLIT"
    assert res["num_clusters"] == 2
    assert res["sizes"] if "sizes" in res else [len(c) for c in res["core_clusters"]] == [48, 48]


def test_192f_oversized_four_room_expands_automatically_to_k4() -> None:
    # 192 frames across 4 cohesive 48-frame rooms -> K=2 has max_size=96 > 72 -> automatically expands to K=4
    s_k, s_a = _make_blocks([48, 48, 48, 48], intra=0.85, cross=0.22)
    res = select_auto_k_partition(s_k, s_a, AutoKConfig(max_submap_size=72, min_cluster_cohesion=0.55, k_max=5))
    assert res["decision"] == "SPLIT"
    assert res["num_clusters"] == 4
    assert [len(c) for c in res["core_clusters"]] == [48, 48, 48, 48]
    assert len(res["mst_edges"]) == 3


def test_weak_internal_cohesion_triggers_expansion() -> None:
    # 3 rooms of 30 frames each (total 90 <= 72 after K=2? No, K=2 gives [30, 60] where 60<=72,
    # but the 60-frame cluster mixes two 30-frame rooms so its internal cohesion < 0.55 -> expands to K=3!)
    s_k, s_a = _make_blocks([30, 30, 30], intra=0.84, cross=0.20)
    res = select_auto_k_partition(s_k, s_a, AutoKConfig(max_submap_size=72, min_cluster_cohesion=0.55, k_max=4))
    assert res["decision"] == "SPLIT"
    assert res["num_clusters"] == 3
    assert [len(c) for c in res["core_clusters"]] == [30, 30, 30]
