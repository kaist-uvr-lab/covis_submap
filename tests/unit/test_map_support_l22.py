"""Unit tests for VGGT L22 key extraction, L31+L22 score fusion, and frozen calibration invariants."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/map_support'))

import numpy as np
import pytest

from fusion import (
    extract_patch_keys_from_k_tensor,
    fuse_support_scores,
    calibrate_and_classify_fusion,
)
from core import patch_support


def test_viewer_partial_l22_scene_uses_matching_backbone_calibration():
    import subprocess
    html=(Path(__file__).resolve().parents[2]/'src/map_support/viewer_template.html').read_text(encoding='utf-8')
    functions=html[html.index('function backboneId()'):html.index('function methodKey()')]
    script="""const assert=require('assert');
    const elements={backbone:{value:'vggt_l22'},scene:{value:'partial'}};
    const $=id=>elements[id];
    const D={scenes:{partial:{name:'pi3'},complete:{vggt_l22:{name:'vggt'}}},calibration:{name:'pi3cal'},vggt_l22_calibration:{name:'vggtcal'}};
    """+functions+"""
    assert.equal(backboneId(),'pi3_l31');
    assert.equal(elements.backbone.value,'pi3_l31');
    assert.equal(activeCal().name,'pi3cal');
    assert.equal(activePack(D.scenes.partial).name,'pi3');
    elements.scene.value='complete';elements.backbone.value='vggt_l22';
    assert.equal(backboneId(),'vggt_l22');assert.equal(activeCal().name,'vggtcal');
    assert.equal(activePack(D.scenes.complete).name,'vggt');
    """
    subprocess.run(['node','-e',script],check=True,capture_output=True,text=True)


@pytest.mark.parametrize('zero_side', ['query', 'bank', 'both'])
def test_zero_pooled_descriptor_preserves_dense_support(zero_side):
    balanced = np.array([[[1., 0.], [-1., 0.]]])
    regular = np.array([[[1., 0.], [0., 1.]]])
    q = balanced if zero_side in ('query', 'both') else regular
    b = (balanced if zero_side in ('bank', 'both') else regular)[None]
    result = patch_support(q, b, topk=1)
    assert np.isfinite(result['max']).all()
    assert result['best_patch'].shape == (2,)
    assert not result['frame_valid'].any()
    assert np.isnan(result['frame']).all()


def test_json_hash_is_exact_saved_bytes(tmp_path):
    from provenance import write_json_hashed
    import hashlib
    p = tmp_path / 'calibration.json'
    digest = write_json_hashed(p, {'thresholds': {'low': .2, 'high': .8}})
    assert digest == hashlib.sha256(p.read_bytes()).hexdigest()
    assert b'\r\n' not in p.read_bytes()


def test_undefined_frame_baseline_remains_unknown_in_metrics():
    from evaluate import metrics
    from core import classify,fit_thresholds
    scores=np.array([np.nan,.9,.1]); labels=np.array([1,1,0])
    p=classify(scores,{'low':.2,'high':.8})
    r=metrics(scores,labels,p)
    assert r['auc']==1.0 and r['n_score_valid']==2
    assert r['decision_coverage']==pytest.approx(2/3)
    thr=fit_thresholds(np.r_[np.nan,np.ones(20)*.9,np.ones(20)*.1],np.r_[1,np.ones(20),np.zeros(20)])
    assert np.isfinite(thr['low']) and np.isfinite(thr['high'])


def test_joint_bank_archive_reproduces_scores(tmp_path):
    from provenance import save_joint_key_archive, verify_joint_key_archive
    rng = np.random.default_rng(9)
    banks = rng.normal(size=(2, 3, 1, 4, 2)).astype(np.float32)
    queries = banks[:, 1].copy()
    rows = [patch_support(q, b, topk=3) for q, b in zip(queries, banks)]
    scores = {f'cache_pre_{k}': np.stack([r[k] for r in rows])
              for k in ('max', 'topk', 'best_frame', 'best_patch', 'mutual')}
    path = tmp_path / 'keys.npz'
    save_joint_key_archive(path, {'pre': banks}, {'pre': queries},
                           map_ids=[0, 1, 2], query_ids=[3, 4])
    verify_joint_key_archive(path, scores)
    scores['cache_pre_topk'][0, 0] -= .2
    with pytest.raises(ValueError, match='mismatch'):
        verify_joint_key_archive(path, scores)


def test_undefined_frame_evaluation_and_viewer_packet():
    from eval_vggt_l22 import _evaluate_method
    from provenance import pack_scores
    import json
    score=np.full((1,40),np.nan);labels=np.array([[1]*20+[0]*20]);pred=np.full((1,40),-1)
    row={'scene':'fixture','role':'evaluation','canonical_ids':list(range(11))}
    report,_=_evaluate_method(score,labels,pred,row,'cache_pre_frame')
    assert report['mixed_frame_min20_macro_auc'] is None
    assert report['mixed_frame_min20_count']==0
    packet=pack_scores({'cache_pre_frame':score},{'cache_pre_frame':pred})
    assert packet['scores']['cache_pre_frame']==[[None]*40]
    json.dumps({'scenes':{'fixture':packet}},allow_nan=False)


def test_summary_formats_undefined_metrics():
    from eval_vggt_l22 import format_metric
    assert format_metric(None)=='N/A'
    assert format_metric(float('nan'))=='N/A'
    assert format_metric(.125)=='0.1250'


def test_all_unknown_evaluation_has_complete_schema():
    from eval_vggt_l22 import _evaluate_method,format_metric
    from evaluate import metrics
    report,_=_evaluate_method(np.zeros((24,40)),np.full((24,40),-1),np.full((24,40),-1),
                             {'scene':'fixture','role':'evaluation','canonical_ids':list(range(34))},'frame')
    normal=metrics(np.array([.2,.8]),np.array([0,1]),np.array([0,1]))
    assert set(normal)<=set(report)
    assert report['n_valid']==report['n_score_valid']==0
    assert report['label_coverage']==0
    assert [format_metric(report[k]) for k in ['auc','unseen_ap','mixed_frame_macro_auc']]==['N/A']*3


@pytest.mark.parametrize('mode',['empty','missing_ids','bad_version','extra_scores','overlap'])
def test_joint_archive_rejects_incomplete_evidence(tmp_path,mode):
    from provenance import verify_joint_key_archive
    b=np.ones((1,2,1,3,2));q=np.ones((1,1,3,2));path=tmp_path/'invalid.npz'
    a=dict(archive_version=np.array(1),map_frame_ids=np.array([0,1]),query_frame_ids=np.array([2]),joint_map_pre=b,joint_query_pre=q)
    r=patch_support(q[0],b[0]);scores={f'cache_pre_{k}':v[None] for k,v in r.items()}
    if mode=='empty':a['joint_map_pre']=b[:0];a['joint_query_pre']=q[:0]
    if mode=='missing_ids':del a['map_frame_ids']
    if mode=='bad_version':a['archive_version']=np.array(99)
    if mode=='extra_scores':scores={k:np.concatenate([v,v]) for k,v in scores.items()}
    if mode=='overlap':a['query_frame_ids']=np.array([1])
    np.savez(path,**a)
    with pytest.raises(ValueError):verify_joint_key_archive(path,scores)


def test_extract_patch_keys_shapes_and_normalization():
    # (B=1, H=2, N*T=3*5=15, D=4), patch_start_idx=2 -> P=3 patches per frame
    rng = np.random.default_rng(42)
    k = rng.normal(size=(1, 2, 15, 4)).astype(np.float32) * 3.0
    out = extract_patch_keys_from_k_tensor(k, num_frames=3, tokens_per_frame=5, patch_start_idx=2)
    assert out.shape == (3, 2, 3, 4)
    norms = np.linalg.norm(out, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_extract_patch_keys_fails_closed_on_bad_inputs():
    with pytest.raises(ValueError, match='Expected k_tensor shape'):
        extract_patch_keys_from_k_tensor(np.ones((2, 2, 10, 4)), 2, 5, 1)
    with pytest.raises(ValueError, match='seq_len'):
        extract_patch_keys_from_k_tensor(np.ones((1, 2, 12, 4)), 2, 5, 1)
    bad = np.ones((1, 2, 10, 4), dtype=np.float32)
    bad[0, 0, 2, :] = 0.0
    with pytest.raises(ValueError, match='Zero-norm'):
        extract_patch_keys_from_k_tensor(bad, 2, 5, 1)
    bad_nan = np.ones((1, 2, 10, 4), dtype=np.float32)
    bad_nan[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='Non-finite'):
        extract_patch_keys_from_k_tensor(bad_nan, 2, 5, 1)


def test_extracted_l22_keys_compatible_with_patch_support():
    # Map bank (2 frames) + Query (1 frame) -> identical patch_support readout
    rng = np.random.default_rng(7)
    k = rng.normal(size=(1, 4, 3 * 6, 8)).astype(np.float32)
    # Make query (frame 2) identical to map frame 1
    k = k.reshape(1, 4, 3, 6, 8)
    k[:, :, 2, :, :] = k[:, :, 1, :, :]
    k = k.reshape(1, 4, 18, 8)
    keys = extract_patch_keys_from_k_tensor(k, num_frames=3, tokens_per_frame=6, patch_start_idx=2)
    res = patch_support(keys[2], keys[:2], topk=2)
    assert np.allclose(res['max'], 1.0, atol=1e-5)
    assert np.all(res['best_frame'] == 1)
    assert res['best_patch'].tolist() == [0, 1, 2, 3]
    assert res['mutual'].all()


def test_fuse_support_scores_mean_and_min():
    a = np.array([[0.8, 0.2], [0.9, 0.4]], dtype=np.float32)
    b = np.array([[0.6, 0.4], [0.5, 0.2]], dtype=np.float32)
    assert np.allclose(fuse_support_scores(a, b, mode='mean'), [[0.7, 0.3], [0.7, 0.3]])
    assert np.allclose(fuse_support_scores(a, b, mode='min'), [[0.6, 0.2], [0.5, 0.2]])
    with pytest.raises(ValueError, match='Unsupported fusion mode'):
        fuse_support_scores(a, b, mode='max')
    with pytest.raises(ValueError, match='shape mismatch'):
        fuse_support_scores(a, b[:1], mode='mean')


def test_calibrate_and_classify_fusion_frozen_thresholds():
    # Overlapping calibration distributions so positive_q10 < negative_q90 (non-crossed)
    pos = np.linspace(0.50, 0.95, 50)
    neg = np.linspace(0.15, 0.70, 50)
    cal_l31 = np.r_[pos, neg]
    cal_l22 = np.r_[pos, neg]
    cal_y = np.r_[np.ones(50, dtype=np.int8), np.zeros(50, dtype=np.int8)]
    eval_l31 = np.array([0.92, 0.60, 0.15])
    eval_l22 = np.array([0.88, 0.60, 0.25])
    thr, scores, pred = calibrate_and_classify_fusion(
        cal_l31, cal_l22, cal_y, eval_l31, eval_l22, mode='mean'
    )
    assert thr['low'] < thr['high'] and not thr['crossed']
    assert np.allclose(scores, [0.90, 0.60, 0.20])
    assert pred.tolist() == [1, -1, 0]
