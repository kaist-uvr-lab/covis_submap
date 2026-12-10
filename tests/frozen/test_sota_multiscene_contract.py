"""F-17 frozen acceptance contract. Freeze before feature session starts."""
import numpy as np
import pytest
from src.sota_multiscene.protocol import evaluate_full96, validate_launch, GPU0_UUID


def sample():
    ids = [f'f{i:03d}' for i in range(96)]
    p = np.repeat(np.eye(4)[None], 96, axis=0)
    p[:, :3, 3] = np.random.default_rng(42).normal(size=(96, 3))
    return ids, p


def test_one_global_similarity_recovers_exact_trajectory():
    ids, pred = sample()
    gt = pred.copy()
    rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    gt[:, :3, 3] = 2.3 * (pred[:, :3, 3] @ rot.T) + [3, -2, 1]
    result = evaluate_full96(ids, pred, ids, gt)
    assert result['n_frames'] == 96
    assert result['alignment'] == 'single_global_sim3'
    assert result['ate_rmse_m'] < 1e-10
    assert result['ate_rmse_cm'] == pytest.approx(100 * result['ate_rmse_m'])


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'order', 'nan', 'bad_pose'])
def test_incomplete_or_invalid_prediction_is_not_scored(kind):
    ids, pred = sample()
    gt = pred.copy()
    bad_ids = ids.copy()
    if kind == 'missing': bad_ids, pred = bad_ids[:-1], pred[:-1]
    if kind == 'duplicate': bad_ids[-1] = bad_ids[0]
    if kind == 'order': bad_ids = bad_ids[::-1]
    if kind == 'nan': pred[4, 0, 3] = np.nan
    if kind == 'bad_pose': pred[4, 3, 3] = 0
    with pytest.raises(ValueError): evaluate_full96(bad_ids, pred, ids, gt)


def test_roomwise_distortion_is_not_fitted_away():
    ids, pred = sample()
    gt = pred.copy()
    pred[48:, 0, 3] += 5
    assert evaluate_full96(ids, pred, ids, gt)['ate_rmse_m'] > .1


def test_only_physical_gpu0_and_readonly_sources():
    validate_launch(GPU0_UUID, [('/safe/src', '/probe-src', 'ro'), ('/safe/run', '/out', 'rw')])
    for device in ['0', '1', '2', 'all', 'GPU-e5927838-4ba8-9f7b-8280-7d5201a5d1ad']:
        with pytest.raises(ValueError): validate_launch(device, [])
    with pytest.raises(ValueError): validate_launch(GPU0_UUID, [('/safe/src', '/probe-src', 'rw')])
    with pytest.raises(ValueError): validate_launch(GPU0_UUID, [('/safe/gt', '/gt', 'ro')])
    with pytest.raises(ValueError): validate_launch(GPU0_UUID, [('/home/jeonjw/inference_hub/thirdparty/kv_tracker', '/model-src', 'rw')])
