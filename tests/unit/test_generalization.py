"""Unit tests for F-05 split-or-keep gate and multi-scene specifications."""

from __future__ import annotations

import numpy as np

from src.generalization.scene_specs import load_scene_96_spec
from src.generalization.split_gate import evaluate_split_gate


def test_split_gate_decision_boundary_and_errors() -> None:
    n = 20
    # Clear two-room modular graph -> SPLIT
    two_room = np.full((n, n), 0.20, dtype=np.float32)
    two_room[:10, :10] = 0.85
    two_room[10:, 10:] = 0.85
    np.fill_diagonal(two_room, 1.0)
    r_split = evaluate_split_gate(two_room)
    assert r_split["should_split"] is True
    assert r_split["contrast"] > 0.5
    assert r_split["ncut"] < 0.5

    # Open space dense graph -> KEEP
    open_space = np.full((n, n), 0.75, dtype=np.float32)
    np.fill_diagonal(open_space, 1.0)
    r_keep = evaluate_split_gate(open_space)
    assert r_keep["should_split"] is False
    assert r_keep["contrast"] < 0.05

    # NaN / Inf / bad shape -> ValueError
    for bad in [np.full((6, 6), np.nan), np.full((6, 6), np.inf), np.ones((1, 1))]:
        raised = False
        try:
            evaluate_split_gate(bad)
        except ValueError:
            raised = True
        assert raised


def test_scene_96_specs_apart2_and_office0() -> None:
    sp_a2, _, _ = load_scene_96_spec("apart2")
    assert len(sp_a2) == 96
    assert len({s.key for s in sp_a2}) == 96
    assert sum(1 for s in sp_a2 if s.owned_room == "living") == 46
    assert sum(1 for s in sp_a2 if s.owned_room == "dining") == 50
    assert sum(1 for s in sp_a2 if s.is_bridge) == 8

    sp_o0, _, _ = load_scene_96_spec("office0")
    assert len(sp_o0) == 96
    assert len({s.key for s in sp_o0}) == 96
    assert all(s.owned_room == "office" for s in sp_o0)
    assert sum(1 for s in sp_o0 if s.is_bridge) == 0


def test_keep_preserves_e1_when_c4_ablation_raises_and_single_room_computes_auc() -> None:
    from src.generalization.run_scene_generalization_gpu0 import (
        compute_signal_metrics_for_scene,
        resolve_gate_with_optional_c4,
    )

    def _failing_c4():
        raise ValueError("Insufficient valid bridge 3D correspondences")

    e1 = {"global_sim3": {"rmse_m": 0.0174}}
    res = resolve_gate_with_optional_c4({"should_split": False}, e1, _failing_c4)
    assert res["gate_selected_method"] == "Keep_E1"
    assert res["gate_selected_global_ate_m"] == 0.0174
    assert res["auto_c4_stitch"]["status"] == "FAILED_ABLATION_UNDER_KEEP"

    # Single-room scene with both positive (>0.05) and negative (<=0.05) GT covisibility pairs
    gt_sym = np.array(
        [
            [1.0, 0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.4],
            [0.0, 0.0, 0.4, 1.0],
        ],
        dtype=np.float32,
    )
    rooms = np.array(["office", "office", "office", "office"])
    bridge = np.zeros(4, dtype=bool)
    m = compute_signal_metrics_for_scene(gt_sym, gt_sym, rooms, bridge, has_two_rooms=False)
    assert abs(m["spearman_gt"] - 1.0) < 1e-6
    assert abs(m["covis_gt005_auc"] - 1.0) < 1e-6
    assert m["same_room_all_auc"] is None


if __name__ == "__main__":
    test_split_gate_decision_boundary_and_errors()
    test_scene_96_specs_apart2_and_office0()
    test_keep_preserves_e1_when_c4_ablation_raises_and_single_room_computes_auc()
    print("test_generalization: 3/3 PASSED")
