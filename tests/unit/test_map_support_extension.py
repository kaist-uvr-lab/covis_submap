import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/map_support'))
import numpy as np
import pytest
from extension import evaluation_depth,parse_frozen_calibration,coarse_summary
from evaluate import require_original_scenes

def test_dynamic_depth_mask_is_evaluation_only_copy():
    d=np.ones((2,2,2));valid=np.ones_like(d,bool);valid[0,0,0]=False
    out=evaluation_depth({'depth':d,'static_valid':valid})
    assert out[0,0,0]==0 and d[0,0,0]==1

def test_calibration_hash_mismatch_rejected():
    b=json.dumps({'thresholds':{},'calibration_scenes':['original']}).encode()
    assert parse_frozen_calibration(b,hashlib.sha256(b).hexdigest())['calibration_scenes']==['original']
    with pytest.raises(ValueError):parse_frozen_calibration(b,'wrong')

def test_coarse_monotone_and_insufficient_coverage():
    s=np.array([[.1,.1],[.5,.5],[.9,.9]]);y=np.array([[0,0],[0,1],[1,1]])
    r=coarse_summary(s,y);assert r['n_frames']==3 and r['spearman_mean_support_vs_observed_fraction']==1
    r=coarse_summary(s,np.full_like(y,-1));assert r['n_frames']==0 and r['spearman_mean_support_vs_observed_fraction'] is None

def test_original_evaluator_rejects_extended_manifest():
    with pytest.raises(ValueError,match='extension.py'):
        require_original_scenes([{'scene':'adt_party_kitchen'}])
    require_original_scenes([{'scene':'tum_cabinet'},{'scene':'replica_apart1'}])
