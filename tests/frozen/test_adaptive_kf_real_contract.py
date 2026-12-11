"""Frozen negative acceptance: no synthetic or incomplete run is real evidence."""
import json
import pytest

def complete_summary():
    return {'phase':'real','cells':[{'mapper':b,'method':m,'n_pose':96,'n_render':12,'quality_pass':False,'timing_valid':True} for b in ('pi3','vggt') for m in ('full96','adaptive','uniform')]}

def test_complete_negative_experiment_is_valid_summary():
    from src.adaptive_kf.verify_real import check_summary
    check_summary(complete_summary())

@pytest.mark.parametrize('fault',['missing','duplicate','pose','render','timing'])
def test_summary_contract_rejects_missing_or_invalid_cells(fault):
    from src.adaptive_kf.verify_real import check_summary
    s=complete_summary()
    if fault=='missing':s['cells'].pop()
    if fault=='duplicate':s['cells'][-1]=dict(s['cells'][0])
    if fault=='pose':s['cells'][0]['n_pose']=95
    if fault=='render':s['cells'][0]['n_render']=0
    if fault=='timing':s['cells'][0]['timing_valid']=False
    with pytest.raises(ValueError):check_summary(s)

def test_declared_file_hash_tamper_rejected(tmp_path):
    from src.adaptive_kf.verify_real import check_file
    from hashlib import sha256
    p=tmp_path/'pose.bin';p.write_bytes(b'pose')
    check_file(p,sha256(b'pose').hexdigest())
    p.write_bytes(b'changed')
    with pytest.raises(ValueError):check_file(p,sha256(b'pose').hexdigest())

def test_exact_uniform_mapping_contract():
    from src.adaptive_kf.verify_real import check_selection
    check_selection([0,1,2,3,20,70],[0,1,2,3,4,95])
    with pytest.raises(ValueError):check_selection([0,1,2,3,20,70],[0,1,2,3,4,94])

def test_keys_scores_and_membership_recomputed():
    import numpy as np
    from src.adaptive_kf.verify_real import check_query
    q=np.array([[[1.,0.],[0.,1.]]],dtype=np.float32);b=q[None]
    check_query(q,b,['a'],['a'],[1.,1.])
    changed=q.copy();changed[0,0]=[-1,0]
    with pytest.raises(ValueError):check_query(changed,b,['a'],['a'],[1.,1.])
    with pytest.raises(ValueError):check_query(q,b,['b'],['a'],[1.,1.])
    with pytest.raises(ValueError):check_query(q,b,['a'],['a'],[0.,1.])

def test_known_rotation_scale_translation_and_raster():
    import numpy as np
    from src.adaptive_kf.real_core import fit_sim3,transform_points,transform_poses,render_points
    source=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    target=np.array([[3,4,5],[3,6,5],[1,4,5],[3,4,7]],float)
    fit=fit_sim3(source,target)
    assert np.allclose(transform_points(source,fit),target,atol=1e-10)
    pose=transform_poses(np.eye(4)[None],fit)[0]
    assert np.allclose(pose[:3,:3],[[0,-1,0],[1,0,0],[0,0,1]],atol=1e-10)
    assert np.allclose(pose[:3,3],[3,4,5],atol=1e-10)
    points=np.array([[1,0,1],[2,0,2],[1,0,1],[-1,0,1]],float)
    colors=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,1]],float)
    rendered,coverage=render_points(points,colors,np.eye(4),np.eye(3),3,3,radius=0)
    assert np.array_equal(rendered[0,1],[1,0,0]) and rendered.sum()==1
    assert coverage==pytest.approx(1/9)

def test_actual_metrics_identity_and_preprocessing():
    import numpy as np
    import torch
    from src.adaptive_kf.evaluate_real import image_metrics,metric_model
    net=metric_model()
    class Checked:
        def __call__(self,a,b):
            assert a.dtype==torch.float32 and a.shape==(1,3,64,64)
            assert torch.min(a)>=-1 and torch.max(a)<=1
            return net(a,b)
    zero=np.zeros((64,64,3),np.float32)
    same=image_metrics(zero,zero,Checked())
    assert same['psnr_perfect'] and same['psnr_db'] is None
    assert same['ssim']==pytest.approx(1) and same['lpips']==pytest.approx(0,abs=1e-7)
    different=image_metrics(zero,np.ones_like(zero),Checked())
    assert different['psnr_db']==pytest.approx(0,abs=1e-7)
    assert different['ssim']==pytest.approx(.0001/1.0001,abs=1e-7)
    assert different['lpips']>0

def test_absent_real_evidence_rejected(tmp_path):
    from src.adaptive_kf.verify_real import validate_run
    with pytest.raises((ValueError,FileNotFoundError)):
        validate_run(tmp_path)

def test_synthetic_or_incomplete_run_rejected(tmp_path):
    from src.adaptive_kf.verify_real import validate_run
    (tmp_path/'run.json').write_text(json.dumps({'phase':'synthetic','cells':[]}))
    with pytest.raises(ValueError):validate_run(tmp_path)
    (tmp_path/'run.json').write_text(json.dumps({'phase':'real','cells':[]}))
    with pytest.raises((ValueError,FileNotFoundError)):validate_run(tmp_path)
