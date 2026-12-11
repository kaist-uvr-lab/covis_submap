import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/map_support'))
import numpy as np
import pytest
from core import patch_support,visibility_labels,patch_labels,fit_thresholds,classify

def test_exact_match_and_distinct_frame_topk():
    q=np.eye(3)[None];bank=np.stack([q,q])
    r=patch_support(q,bank,topk=2)
    assert np.allclose(r['max'],1) and np.allclose(r['topk'],1)
    assert r['best_patch'].tolist()==[0,1,2]
    assert r['mutual'].all()

def test_invalid_keys_fail_closed():
    with pytest.raises(ValueError):patch_support(np.zeros((1,3,3)),np.ones((2,1,3,3)))

def test_identity_visibility_and_missing_depth_unknown():
    d=np.ones((4,4));k=np.array([[2,0,1.5],[0,2,1.5],[0,0,1.]])
    p=np.eye(4)
    assert np.all(visibility_labels(d,p,np.array([d]),np.array([p]),k)==1)
    assert np.all(visibility_labels(d,p,np.array([d*0]),np.array([p]),k)==-1)

def test_occluded_surface_unseen_not_supported():
    d=np.ones((4,4));k=np.array([[2,0,1.5],[0,2,1.5],[0,0,1.]])
    assert np.all(visibility_labels(d*2,np.eye(4),np.array([d]),np.eye(4)[None],k)==0)

def test_mixed_patch_unknown():
    x=np.ones((4,4),int);x[:2,:2]=0;x[0,0]=-1
    assert patch_labels(x,patch=2).tolist()==[[-1,1],[1,1]]

def test_thresholds_and_unknown_band():
    c=fit_thresholds(np.r_[np.ones(100)*.9,np.ones(100)*.2],np.r_[np.ones(100),np.zeros(100)])
    assert c['low']<c['high']
    assert classify(np.array([.1,(c['low']+c['high'])/2,.95]),c).tolist()==[0,-1,1]

def test_offscreen_map_does_not_mark_whole_query_invalid():
    d=np.ones((4,4));k=np.array([[2,0,1.5],[0,2,1.5],[0,0,1.]])
    m=np.eye(4);m[0,3]=100
    assert np.all(visibility_labels(d,np.eye(4),d[None],m[None],k)==0)

def test_foreground_geometric_inconsistency_unknown():
    d=np.ones((4,4));k=np.array([[2,0,1.5],[0,2,1.5],[0,0,1.]])
    assert np.all(visibility_labels(d,np.eye(4),(d*2)[None],np.eye(4)[None],k)==-1)

def test_known_observation_overrides_missing_other_view():
    d=np.ones((4,4));k=np.array([[2,0,1.5],[0,2,1.5],[0,0,1.]])
    assert np.all(visibility_labels(d,np.eye(4),np.array([d*0,d]),np.array([np.eye(4)]*2),k)==1)

def test_tied_ap_and_unknown_exclusion():
    from evaluate import ap,metrics
    assert ap(np.ones(4),np.array([1,0,1,0],bool))==.5
    r=metrics(np.array([.9,.2,1.]),np.array([1,0,-1]),np.array([1,0,1]))
    assert r['n_valid']==2 and r['auc']==1 and r['selective_error']==0

def test_readout_does_not_mutate_keys():
    q=np.eye(3,dtype=np.float32)[None]*2;bank=np.stack([q,q]);copy=bank.copy()
    patch_support(q,bank)
    assert np.array_equal(bank,copy) and q.max()==2
