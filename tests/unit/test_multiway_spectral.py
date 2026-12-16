"""Unit tests for F-22 Multi-Way Spectral K Partitioner & CSD Dual-Quaternion Loader."""

from __future__ import annotations

import numpy as np
import pytest

from src.multiway_spectral.csd_loader import parse_dual_quat_line
from src.multiway_spectral.partitioner import (
    MultiWaySpectralConfig,
    compute_multiway_contrast,
    multiway_spectral_partition,
)


def _make_block_graph(block_sizes: list[int], intra: float = 0.85, cross: float = 0.25, bridge: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
    n = sum(block_sizes)
    s_k = np.full((n, n), cross, dtype=np.float64)
    s_a = np.full((n, n), 0.002, dtype=np.float64)
    offset = 0
    starts = []
    for sz in block_sizes:
        s_k[offset : offset + sz, offset : offset + sz] = intra
        s_a[offset : offset + sz, offset : offset + sz] = 0.03
        starts.append((offset, offset + sz))
        offset += sz
    # Add light chain doorway bridges between adjacent blocks
    for i in range(len(starts) - 1):
        a_end = starts[i][1]
        b_start = starts[i + 1][0]
        s_k[a_end - 2 : a_end, b_start : b_start + 2] = bridge
        s_k[b_start : b_start + 2, a_end - 2 : a_end] = bridge
        s_a[a_end - 2 : a_end, b_start : b_start + 2] = 0.015
        s_a[b_start : b_start + 2, a_end - 2 : a_end] = 0.015
    np.fill_diagonal(s_k, 1.0)
    np.fill_diagonal(s_a, 0.05)
    return s_k, s_a


def test_open_single_room_returns_keep() -> None:
    rng = np.random.default_rng(7)
    n = 64
    noise = rng.uniform(-0.04, 0.04, size=(n, n))
    s_k = np.clip(0.82 + 0.5 * (noise + noise.T), 0.0, 1.0)
    np.fill_diagonal(s_k, 1.0)
    s_a = np.full((n, n), 1.0 / n, dtype=np.float64)

    res = multiway_spectral_partition(s_k, s_a, MultiWaySpectralConfig(n_min=12))
    assert res["decision"] == "KEEP"
    assert res["num_clusters"] == 1
    assert len(res["core_clusters"]) == 1
    assert res["mst_edges"] == []


@pytest.mark.parametrize("k_true", [2, 3, 4])
def test_exact_block_diagonal_recovery_without_oversplitting(k_true: int) -> None:
    sizes = [24] * k_true
    s_k, s_a = _make_block_graph(sizes, intra=0.86, cross=0.20, bridge=0.50)
    cfg = MultiWaySpectralConfig(delta_thr=0.25, marginal_eps=0.05, n_min=16, k_max=4)
    res = multiway_spectral_partition(s_k, s_a, cfg)

    assert res["decision"] == "SPLIT"
    assert res["num_clusters"] == k_true
    assert sorted(len(c) for c in res["core_clusters"]) == sorted(sizes)
    assert len(res["mst_edges"]) == k_true - 1
    # Verify 100% purity against ground-truth blocks
    for u, cl in enumerate(res["core_clusters"]):
        assert cl == list(range(u * 24, (u + 1) * 24))


def test_non_monotonic_delta_k_stops_at_first_plateau() -> None:
    # 2 clean rooms with slight intra-room sub-variation -> K=2 is strong, K=3 dips or plateaus
    s_k, s_a = _make_block_graph([40, 40], intra=0.84, cross=0.22, bridge=0.45)
    cfg = MultiWaySpectralConfig(delta_thr=0.25, marginal_eps=0.05, n_min=16, k_max=4)
    res = multiway_spectral_partition(s_k, s_a, cfg)

    assert res["num_clusters"] == 2
    assert res["k_sweep"][3]["delta_k"] - res["k_sweep"][2]["delta_k"] < cfg.marginal_eps


def test_perturbation_sensitivity_and_determinism() -> None:
    s_k, s_a = _make_block_graph([24, 24, 24], intra=0.85, cross=0.25, bridge=0.48)
    cfg = MultiWaySpectralConfig(n_min=16, k_max=4, seed=42)
    r1 = multiway_spectral_partition(s_k, s_a, cfg)
    r2 = multiway_spectral_partition(s_k, s_a, cfg)
    assert r1["core_clusters"] == r2["core_clusters"]
    assert r1["mst_edges"] == r2["mst_edges"]

    # Perturb delta_thr slightly around 0.25 and scale similarity slightly
    for thr in (0.22, 0.25, 0.28):
        r_pert = multiway_spectral_partition(
            np.clip(s_k * 0.96, 0.0, 1.0),
            s_a,
            MultiWaySpectralConfig(delta_thr=thr, n_min=16, k_max=4),
        )
        assert r_pert["num_clusters"] == 3


def test_csd_dual_quaternion_parser_identity_and_se3() -> None:
    name_id, t_id = parse_dual_quat_line("turret2sittingroom [(1,0),(0,0),(0,0),(0,0)]")
    assert name_id == "turret2sittingroom"
    assert np.allclose(t_id, np.eye(4), atol=1e-7)

    # Known pure translation t=(2, -4, 6), identity rotation => qr=(1,0,0,0), qd=(0, 1, -2, 3)
    name_tr, t_tr = parse_dual_quat_line("roomA [(1,0),(0,1),(0,-2),(0,3)]")
    assert name_tr == "roomA"
    assert np.allclose(t_tr[:3, :3], np.eye(3), atol=1e-7)
    assert np.allclose(t_tr[:3, 3], [2.0, -4.0, 6.0], atol=1e-7)
    # Verify inv(T) roundtrip
    assert np.allclose(np.linalg.inv(t_tr) @ t_tr, np.eye(4), atol=1e-7)
