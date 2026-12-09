"""Unit tests for global Sim(3) ATE and inter-room relative placement error."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.sim3_eval import align_sim3_umeyama, evaluate_reconstruction


def _rot_z(deg: float) -> np.ndarray:
    rad = np.radians(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_umeyama_exact_sim3_recovery() -> None:
    rng = np.random.default_rng(42)
    gt = rng.normal(size=(40, 3)) * 2.5
    true_scale = 2.75
    true_rot = _rot_z(37.0)
    true_t = np.array([1.2, -3.4, 0.8], dtype=np.float64)

    # Construct pred such that true_scale * (true_rot @ pred) + true_t == gt
    pred = ((gt - true_t) @ true_rot) / true_scale

    fit = align_sim3_umeyama(pred, gt)
    assert fit.scale == pytest.approx(true_scale, abs=1e-9)
    assert np.allclose(fit.rotation, true_rot, atol=1e-9)
    assert np.allclose(fit.translation, true_t, atol=1e-9)
    assert fit.rmse_m == pytest.approx(0.0, abs=1e-9)


def test_inter_room_error_zero_for_consistent_rooms_and_detects_room_drift() -> None:
    rng = np.random.default_rng(7)
    gt_a = rng.normal(size=(25, 3)) + np.array([0.0, 0.0, 0.0])
    gt_b = rng.normal(size=(25, 3)) + np.array([6.0, 0.0, 0.0])
    gt = np.vstack([gt_a, gt_b])
    labels = ["living"] * 25 + ["dining"] * 25

    # Case 1: globally consistent prediction under an arbitrary Sim(3)
    pred_ok = (gt @ _rot_z(-25.0)) / 1.5 + np.array([3.0, -2.0, 1.0])
    res_ok = evaluate_reconstruction(pred_ok, gt, labels)
    assert res_ok["global_sim3"]["rmse_m"] == pytest.approx(0.0, abs=1e-9)
    assert res_ok["inter_room_relative_error"]["rel_rot_deg"] == pytest.approx(0.0, abs=1e-6)
    assert res_ok["inter_room_relative_error"]["rel_scale_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert res_ok["inter_room_relative_error"]["rel_centroid_shift_m"] == pytest.approx(0.0, abs=1e-9)

    # Case 2a: pure +2.0m translation drift of Room B relative to Room A
    pred_shift = np.vstack([gt_a, gt_b + np.array([2.0, 0.0, 0.0])])
    res_shift = evaluate_reconstruction(pred_shift, gt, labels)
    inter_s = res_shift["inter_room_relative_error"]
    assert inter_s["rel_rot_deg"] == pytest.approx(0.0, abs=1e-6)
    assert inter_s["rel_centroid_shift_m"] == pytest.approx(2.0, abs=1e-6)
    assert inter_s["rel_centroid_shift_b_in_a_m"] == pytest.approx(2.0, abs=1e-6)

    # Case 2b: each room is internally PERFECT (intra ATE = 0),
    # but Room B is shifted by +2.0m in X and rotated by 30 deg relative to Room A.
    pred_a = gt_a.copy()
    centroid_b = gt_b.mean(axis=0)
    pred_b = (gt_b - centroid_b) @ _rot_z(30.0).T + centroid_b + np.array([2.0, 0.0, 0.0])
    pred_drift = np.vstack([pred_a, pred_b])

    res_drift = evaluate_reconstruction(pred_drift, gt, labels)
    inter = res_drift["inter_room_relative_error"]
    assert inter["intra_room_independent_sim3"]["living"]["rmse_m"] == pytest.approx(0.0, abs=1e-9)
    assert inter["intra_room_independent_sim3"]["dining"]["rmse_m"] == pytest.approx(0.0, abs=1e-9)
    assert inter["rel_rot_deg"] == pytest.approx(30.0, abs=1e-6)
    assert inter["rel_centroid_shift_b_in_a_m"] == pytest.approx(2.0, abs=1e-6)
    assert res_drift["global_sim3"]["rmse_m"] > 0.5
