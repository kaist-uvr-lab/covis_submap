"""Frozen acceptance contract tests for F-01 (GT Covisibility & Unified Evaluator).

DO NOT MODIFY during scoped sessions. Enforces SPEC.md §3 invariants:
1. Z-buffer occlusion check MUST reject points behind opaque walls.
2. Apart-1 96-frame spec MUST match 50 living / 46 dining / 8 bridge counts.
3. Global Sim(3) evaluator MUST apply a single Sim(3) fit and expose inter-room drift.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.covis_gt.covisibility import CovisibilityConfig, compute_covisibility_matrix
from src.covis_gt.replica_io import CameraIntrinsics, load_apart1_96_spec
from src.eval.sim3_eval import evaluate_reconstruction


def test_contract_apart1_96_counts() -> None:
    specs = load_apart1_96_spec()
    assert len(specs) == 96
    assert sum(1 for s in specs if s.owned_room == "living") == 50
    assert sum(1 for s in specs if s.owned_room == "dining") == 46
    assert sum(1 for s in specs if s.is_bridge) == 8


def test_contract_z_buffer_blocks_wall_occlusion() -> None:
    intr = CameraIntrinsics(width=64, height=48, fx=50.0, fy=50.0, cx=31.5, cy=23.5)
    cfg = CovisibilityConfig(sample_stride=2, z_abs_tol_m=0.05, z_rel_tol=0.02)
    d_a = np.full((48, 64), 2.0, dtype=np.float32)
    d_b = np.full((48, 64), 3.0, dtype=np.float32)
    c2w_a = np.eye(4)
    c2w_b = np.eye(4)
    c2w_b[2, 3] = 3.0
    mats = compute_covisibility_matrix([d_a, d_b], np.stack([c2w_a, c2w_b]), intrinsics=intr, cfg=cfg)
    assert mats["directed"][0, 1] == 0.0
    assert mats["directed"][1, 0] == 0.0


def test_contract_global_sim3_exposes_inter_room_shift() -> None:
    rng = np.random.default_rng(123)
    gt_a = rng.normal(size=(20, 3))
    gt_b = rng.normal(size=(20, 3)) + np.array([5.0, 0.0, 0.0])
    gt = np.vstack([gt_a, gt_b])
    labels = ["living"] * 20 + ["dining"] * 20

    pred = np.vstack([gt_a, gt_b + np.array([1.5, 0.0, 0.0])])
    res = evaluate_reconstruction(pred, gt, labels)
    assert res["global_sim3"]["n"] == 40
    assert res["global_sim3"]["rmse_m"] > 0.3
    assert res["inter_room_relative_error"]["rel_centroid_shift_m"] == pytest.approx(1.5, abs=1e-6)
    assert res["inter_room_relative_error"]["intra_room_independent_sim3"]["living"]["rmse_m"] == pytest.approx(0.0, abs=1e-9)
    assert res["inter_room_relative_error"]["intra_room_independent_sim3"]["dining"]["rmse_m"] == pytest.approx(0.0, abs=1e-9)
