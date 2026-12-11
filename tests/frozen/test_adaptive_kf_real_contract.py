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

import numpy as np

def test_two_camera_common_map_and_sim3_reprojection():
    from src.adaptive_kf.real_core import camera_points_to_map,transform_points,transform_poses
    poses=np.repeat(np.eye(4)[None],2,axis=0)
    poses[1,:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];poses[1,:3,3]=[1,0,0]
    world=np.array([1.,1.,2.])
    local=np.array([(world-p[:3,3])@p[:3,:3] for p in poses])[:,None,None,:]
    assert np.allclose(camera_points_to_map(local,poses),world)
    fit=dict(scale=2.,rotation=[[0,0,1],[1,0,0],[0,1,0]],translation=[3.,4.,5.])
    mapped=transform_points(world,fit);newposes=transform_poses(poses,fit)
    for i,p in enumerate(newposes):
        point=(mapped-p[:3,3])@p[:3,:3]
        assert np.allclose(point[:2]/point[2],local[i,0,0,:2]/local[i,0,0,2])

def test_frozen_complete_validator_structure_accepts_negative_result_and_rejects_rehashed_attempt(tmp_path,monkeypatch):
    """Structure fixture only: expensive evidence/metric boundaries are mocked, never CLI."""
    import json
    from src.adaptive_kf import verify_real as v
    import src.adaptive_kf.evaluate_real as evaluator
    from src.adaptive_kf.real_core import file_sha,save_json
    from src.map_support.core import fit_thresholds
    root=tmp_path;gpu=root/'gpu';gpu.mkdir();attempt='unit-structure-fixture'
    scores=np.r_[np.full(20,.9),np.full(20,.1)];labels=np.r_[np.ones(20),np.zeros(20)]
    np.savez(root/'calibration.npz',scores=scores,labels=labels)
    save_json(root/'profile.json',dict(calibration_sha=file_sha(root/'calibration.npz'),thresholds=fit_thresholds(scores,labels),origin={}))
    for scene in ('room','desk'):
        np.savez(root/f'{scene}_input.npz',ids=np.array([str(i) for i in range(96)]),rgb=np.zeros((96,1,1,3),np.uint8))
        np.savez(root/f'{scene}_eval.npz',heldout_ids=np.array([f'q{i}' for i in range(12)]))
    inputs=dict(profile_sha=file_sha(root/'profile.json'),scenes={s:dict(input_sha=file_sha(root/f'{s}_input.npz'),eval_sha=file_sha(root/f'{s}_eval.npz')) for s in ('room','desk')})
    save_json(root/'inputs.json',inputs)
    save_json(root/'attempt_manifest.json',dict(files={'inputs.json':file_sha(root/'inputs.json'),'desk_eval.npz':file_sha(root/'desk_eval.npz')},code={},models={}))
    attempt_sha=file_sha(root/'attempt_manifest.json')
    from dataclasses import asdict,replace
    from src.adaptive_kf.policy import Profile,PolicyConfig,State,Evidence,observe
    from src.adaptive_kf.audit import evidence_digest
    import hashlib
    for scene in ('room','desk'):
        directory=gpu/f'{scene}_trace';directory.mkdir()
        binding=dict(scene_id=scene,input_manifest_sha=inputs['scenes'][scene]['input_sha'],attempt_manifest_sha=attempt_sha)
        cfg=PolicyConfig();state=State();records=[];decisions=[];rows=[];calls=[]
        ids=[str(i) for i in range(96)];key=np.tile([1.,0.],(1,432,1)).astype(np.float32)
        bank=np.stack([key]*4);sha=hashlib.sha256(bytes(3)).hexdigest()
        thresholds=fit_thresholds(scores,labels)
        profile=Profile('pi3_l31',31,'post',(18,24),thresholds['low'],thresholds['high'],'a'*64,'b'*64,file_sha(root/'profile.json'),sha)
        np.savez(directory/'bank_v004.npz',keys=bank,derived=bank,cache=bank,ids=np.array(ids[:4]),attempt_id=attempt,map_version=4,**binding)
        for i,fid in enumerate(ids):
            evidence=None
            if i>=4:
                evidence=Evidence(fid,i,4,tuple(ids[:4]),profile,tuple([1.]*432))
                q=f'q{i:03}.npz';np.savez(directory/q,keys=key,derived=key,attempt_id=attempt,ordinal=i,**binding)
                records.append(dict(ordinal=i,query=q,bank='bank_v004.npz',map_ids=ids[:4],map_version=4,query_sha=file_sha(directory/q),bank_sha=file_sha(directory/'bank_v004.npz'),scores=[1.]*432,frame_sha=sha))
                calls.append(dict(role='selector_query',ordinal=i,seconds=.001,input_ids=[fid],map_ids=ids[:4]))
            state,decision=observe(state,fid,i,evidence,cfg);decisions.append(asdict(decision));rows.append(dict(frame_id=fid,ordinal=i,evidence=evidence))
            if i==3:calls.append(dict(role='selector_rebuild',seconds=.001,input_ids=ids[:4],map_version=4))
        save_json(directory/'trace.json',dict(schema_version=1,attempt_id=attempt,profile=asdict(profile),config=asdict(cfg),input_ids=ids,records=records,decisions=decisions,selected_ids=ids[:4],selected_indices=list(range(4)),evidence_sha=evidence_digest(rows),calls=calls,wall_seconds=1.,score_seconds=.01,edges=[(a,b) for a in range(4) for b in range(a)],graph_connected=True,nondegenerate=False,**binding))
        np.savez(gpu/f'{scene}_hook.npz',plain=np.eye(4),hooked=np.eye(4),native=bank,derived=bank,cache=bank,attempt_id=attempt,**binding)
    fake=dict(ate_m=1.,psnr_db=1.,ssim=.1,lpips=1.)
    renders=np.zeros((12,252,336,3),np.float32)
    monkeypatch.setattr(evaluator,'metric_model',lambda:None)
    monkeypatch.setattr(evaluator,'evaluate_cell',lambda *a,**kw:(fake,renders))
    comparisons={b+'_adaptive':{'research_success':False} for b in ('pi3','vggt')}
    monkeypatch.setattr(evaluator,'compare_all',lambda *a:comparisons)
    cells=[];metrics={}
    for b in ('pi3','vggt'):
        for method in ('full96','adaptive','uniform'):
            ids=list(range(96)) if method=='full96' else [0,1,2,3];key=b+'_'+method
            binding=dict(scene_id='desk',input_manifest_sha=inputs['scenes']['desk']['input_sha'],attempt_manifest_sha=attempt_sha)
            np.savez(gpu/f'{key}.npz',poses=np.repeat(np.eye(4)[None],96,axis=0),points=np.zeros((len(ids),2,2,3)),kf_indices=np.array(ids),mapping_seconds=np.ones(3),attempt_id=attempt,mapper=b,method=method,repeat=2,**binding)
            meta=dict(mapper=b,method=method,path=key+'.npz',sha=file_sha(gpu/f'{key}.npz'),attempt_id=attempt,cache_before_sha='a',cache_after_sha='a',query_order_max_diff=0,**binding)
            cells.append(meta);metrics[key]=fake
            np.savez(root/f'{key}_renders.npz',rgb=renders)
    save_json(root/'results.json',dict(metrics=metrics,comparisons=comparisons,overall_research_success=False))
    run=dict(phase='real',complete=True,schema_version=1,attempt_id=attempt,attempt_manifest_sha=attempt_sha,cells=cells,code={},inputs={},gpu_start_epoch=1.,gpu_end_epoch=2.)
    save_json(gpu/'run.json',run)
    rows=[dict(time=t,uuid='GPU-e87ace67-d816-41b2-5444-743c700186e8',allowed_pid=10,pids=[10],foreign_pids=[],container_id='test-container',container_started='test-start',query_ok=True) for t in (1.,1.5,2.)]
    (gpu/'gpu_monitor.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    assert v.validate_run(root)['integration_complete']
    monitor_path=gpu/'gpu_monitor.jsonl';monitor_bytes=monitor_path.read_bytes();monitor_path.write_text('')
    with pytest.raises(ValueError,match='unmonitored'):v.validate_run(root)
    monitor_path.write_bytes(monitor_bytes)
    bank_path=gpu/'desk_trace/bank_v004.npz';bank_bytes=bank_path.read_bytes();bank_path.write_bytes(b'corrupt-bank')
    with pytest.raises((ValueError,OSError)):v.validate_run(root)
    bank_path.write_bytes(bank_bytes)
    original_eval=(root/'desk_eval.npz').read_bytes();original_inputs=(root/'inputs.json').read_bytes()
    np.savez(root/'desk_eval.npz',changed_gt=np.ones(3));inputs['scenes']['desk']['eval_sha']=file_sha(root/'desk_eval.npz');save_json(root/'inputs.json',inputs)
    with pytest.raises(ValueError,match='hash'):v.validate_run(root)
    (root/'desk_eval.npz').write_bytes(original_eval);(root/'inputs.json').write_bytes(original_inputs)
    raw=dict(np.load(gpu/cells[0]['path']));raw['scene_id']='room'
    np.savez(gpu/cells[0]['path'],**raw);run['cells'][0]['sha']=file_sha(gpu/cells[0]['path']);save_json(gpu/'run.json',run)
    with pytest.raises(ValueError,match='scene'):v.validate_run(root)
    raw['scene_id']='desk';np.savez(gpu/cells[0]['path'],**raw)
    raw=dict(np.load(gpu/cells[0]['path']));raw['attempt_id']='different-attempt'
    np.savez(gpu/cells[0]['path'],**raw);run['cells'][0]['sha']=file_sha(gpu/cells[0]['path']);save_json(gpu/'run.json',run)
    with pytest.raises(ValueError,match='attempt'):v.validate_run(root)

