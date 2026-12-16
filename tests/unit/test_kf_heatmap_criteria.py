"""Unit tests for F-21 full-map KV L31 patch-heatmap & 3x3 grid-coverage KF selector."""
from __future__ import annotations

import numpy as np
import pytest

from src.kf_heatmap_criteria.heatmap import compute_patch_heatmap, summarize_heatmap
from src.kf_heatmap_criteria.policy import HeatmapKFConfig, HeatmapKFSelector


def test_patch_heatmap_exact_and_revisit_suppression():
    rng = np.random.default_rng(7)
    # 2 KFs, 2 heads, 12 patches (3x4), dim 8
    k_map = rng.normal(size=(2, 2, 12, 8))
    # Query matches KF0 exactly on first 6 patches, and is orthogonal/different on last 6
    k_q = k_map[0].copy()
    k_q[:, 6:, :] = -k_map[0, :, 6:, :]
    # Make KF1 also orthogonal to those last 6 patches
    k_map[1, :, :, :] = -k_q[:, 0:1, :]
    hm = compute_patch_heatmap(k_map, k_q, grid_hw=(3, 4))
    assert hm.shape == (3, 4)
    assert np.allclose(hm.ravel()[:6], 1.0, atol=1e-6)
    assert np.all(hm.ravel()[6:] < 0.99)

    # Revisit test: query equals KF0 even though KF1 is different -> full-map max is 1.0!
    hm_revisit = compute_patch_heatmap(k_map, k_map[0], grid_hw=(3, 4))
    assert np.allclose(hm_revisit, 1.0, atol=1e-6)

    # Multi-view topk=2 test: when only KF0 matches (1.0) and KF1 does not (<1.0), topk=2 < topk=1
    hm_tk2 = compute_patch_heatmap(k_map, k_map[0], grid_hw=(3, 4), topk=2)
    assert np.all(hm_tk2 < hm_revisit)
    with pytest.raises(ValueError):
        compute_patch_heatmap(k_map, k_map[0], topk=0)


def test_summarize_heatmap_3x3_spread_vs_localized():
    # Both heatmaps have identical supported_ratio = 6/9 (0.667),
    # but one is spread across all 9 cells while the other leaves 3 cells completely empty.
    hm_spread = np.full((9, 9), 0.70, dtype=np.float64)
    # Put 6 supported patches in each 3x3 cell -> 6/9 = 0.667 in every cell (grid3x3 = 1.0)
    for r in range(3):
        for c in range(3):
            hm_spread[3 * r : 3 * r + 2, 3 * c : 3 * c + 3] = 0.90

    hm_localized = np.full((9, 9), 0.70, dtype=np.float64)
    # Put all supported patches in top 6 rows (6 cells full, bottom 3 cells empty -> grid3x3 = 6/9)
    hm_localized[:6, :] = 0.90

    s_spread = summarize_heatmap(hm_spread, tau_support=0.80, cell_min_frac=0.20)
    s_loc = summarize_heatmap(hm_localized, tau_support=0.80, cell_min_frac=0.20)

    assert np.isclose(s_spread.supported_ratio, s_loc.supported_ratio, atol=1e-9)
    assert np.isclose(s_spread.grid3x3_cov, 1.0)
    assert np.isclose(s_loc.grid3x3_cov, 6.0 / 9.0)
    assert s_loc.max_novel_cc_ratio > s_spread.max_novel_cc_ratio


def test_selector_priority_gates_and_commit_abort():
    cfg = HeatmapKFConfig(
        tau_support=0.80,
        min_novel_ratio=0.35,
        min_grid3x3_cov=7.0 / 9.0,
        enable_grid_trigger=True,
        enable_anchor_gate=True,
        min_anchor_support=0.15,
        min_anchor_mean=0.70,
        min_frame_gap=5,
        max_kf_budget=3,
    )
    sel = HeatmapKFSelector(cfg, initial_kf_idx=0)

    hm_high = np.full((9, 9), 0.90)
    hm_disconnected = np.full((9, 9), 0.60)
    hm_grid_drop = np.full((9, 9), 0.90)
    hm_grid_drop[6:, :] = 0.70  # novel_ratio = 3/9 = 0.333 < 0.35, but grid3x3 = 6/9 < 7/9!

    # Cooldown skip
    d1 = sel.evaluate(3, 0, hm_grid_drop)
    assert d1.action == "SKIP" and d1.reason_code == "SKIP_COOLDOWN"

    # Disconnected skip
    d2 = sel.evaluate(6, 0, hm_disconnected)
    assert d2.action == "SKIP" and d2.reason_code == "SKIP_DISCONNECTED"

    # Sufficient coverage skip
    d3 = sel.evaluate(7, 0, hm_high)
    assert d3.action == "SKIP" and d3.reason_code == "SKIP_SUFFICIENT_COVERAGE"

    # Grid coverage drop triggers ADD_KF even when novel_ratio (0.333) < min_novel_ratio (0.35)
    d4 = sel.evaluate(8, 0, hm_grid_drop)
    assert d4.action == "ADD_KF" and d4.reason_code == "ADD_GRID_COVERAGE_DROP"
    assert sel.pending_add == (8, 0)

    # Cannot evaluate another frame while rebuild is pending
    d_rej = sel.evaluate(9, 0, hm_high)
    assert d_rej.action == "REJECT_INVALID"

    # Wrong revision commit raises and preserves state
    with pytest.raises(ValueError):
        sel.commit_kv_rebuild(8, 1)
    assert sel.pending_add == (8, 0)

    # Valid commit advances revision and selected KFs
    sel.commit_kv_rebuild(8, 0)
    assert sel.kv_revision == 1
    assert sel.selected_kf_indices == (0, 8)
    assert sel.pending_add is None

    # Second ADD_KF up to budget=3
    hm_novel = np.full((9, 9), 0.90)
    hm_novel[:4, :] = 0.72  # novel_ratio = 4/9 = 0.444 >= 0.35, hm_mean = 0.82
    d5 = sel.evaluate(15, 1, hm_novel)
    assert d5.action == "ADD_KF"
    sel.commit_kv_rebuild(15, 1)
    assert len(sel.selected_kf_indices) == 3

    # Budget full skips subsequent candidates
    d6 = sel.evaluate(25, 2, hm_novel)
    assert d6.action == "SKIP" and d6.reason_code == "SKIP_BUDGET_FULL"

    # Abort test on fresh selector
    sel2 = HeatmapKFSelector(cfg, initial_kf_idx=0)
    assert sel2.evaluate(10, 0, hm_novel).action == "ADD_KF"
    sel2.abort_rebuild(10, 0)
    assert sel2.status == "REBUILD_FAILED"
    assert sel2.evaluate(11, 0, hm_novel).action == "REJECT_INVALID"


def test_validation_rejects_bool_and_nonfinite():
    with pytest.raises(ValueError):
        HeatmapKFConfig(min_frame_gap=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HeatmapKFConfig(tau_support=float("nan"))
    with pytest.raises(ValueError):
        summarize_heatmap(np.full((2, 2), 0.8))
    with pytest.raises(ValueError):
        summarize_heatmap(np.full((3, 3), np.nan))
    with pytest.raises(ValueError):
        compute_patch_heatmap(np.zeros((1, 1, 4, 4)), np.ones((1, 4, 4)))

