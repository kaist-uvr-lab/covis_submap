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

def test_code_closure_detects_each_algorithm_change_and_omission(tmp_path):
    from src.adaptive_kf.verify_real import check_code
    from src.adaptive_kf.real_core import file_sha
    names=['adaptive_kf/policy.py','map_support/core.py','adaptive_kf/run_real_gpu0.py','adaptive_kf/evaluate_real.py','adaptive_kf/verify_real.py']
    for name in names:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original')
    hashes={name:file_sha(tmp_path/name) for name in names};check_code(tmp_path,hashes)
    for name in names:
        reduced=dict(hashes);del reduced[name]
        with pytest.raises(ValueError,match='incomplete'):check_code(tmp_path,reduced)
        (tmp_path/name).write_text('modified')
        with pytest.raises(ValueError,match='hash'):check_code(tmp_path,hashes)
        (tmp_path/name).write_text('original')

def test_bootstrap_edges_use_joint_context_key_slices():
    from src.adaptive_kf.verify_real import bootstrap_edges
    a=np.tile([1.,0.],(1,8,1)).astype(np.float32)
    b=np.tile([0.,1.],(1,8,1)).astype(np.float32);b[0,0]=[1,0]
    joint=np.stack([a,b,a,b])
    independent=np.stack([a,a,a,a])
    assert bootstrap_edges(joint,.8)==[(2,0),(2,1),(3,1)]
    assert bootstrap_edges(joint,.8)!=bootstrap_edges(independent,.8)

@pytest.mark.parametrize('case',['boundary','all_perfect','reference_perfect','partial_perfect','speed_fail','k4','k96','disconnected'])
def test_research_success_is_separate_from_complete_negative(tmp_path,case):
    from src.adaptive_kf.evaluate_real import aggregate_psnr,compare_all
    inputs=dict(scenes={'desk':dict(input_ids=[str(i) for i in range(96)],heldout_ids=[f'h{i}' for i in range(12)])})
    (tmp_path/'inputs.json').write_text(json.dumps(inputs))
    base=dict(ate_m=.1,psnr_db=20.,psnr_perfect=False,ssim=.8,lpips=.1,n_kf=96,mapping_seconds=2.)
    metrics={b+'_'+m:dict(base) for b in ('pi3','vggt') for m in ('full96','adaptive','uniform')}
    candidate=metrics['pi3_adaptive'];candidate.update(n_kf=8,mapping_seconds=1.)
    trace=dict(graph_connected=True,nondegenerate=True)
    if case=='boundary':candidate.update(ate_m=.11,psnr_db=19.5,ssim=.79,lpips=.12)
    if case=='all_perfect':
        for m in (metrics['pi3_full96'],candidate):m.update(psnr_db=None,psnr_perfect=True)
    if case=='reference_perfect':metrics['pi3_full96'].update(psnr_db=None,psnr_perfect=True)
    if case=='partial_perfect':
        psnr,perfect=aggregate_psnr([dict(mse=0)]*6+[dict(mse=.02)]*6)
        assert psnr==pytest.approx(20.) and perfect is False
        candidate.update(psnr_db=psnr,psnr_perfect=perfect)
    if case=='speed_fail':candidate['mapping_seconds']=2.
    if case in ('k4','k96'):candidate['n_kf']=int(case[1:]);trace['nondegenerate']=False
    if case=='disconnected':trace['graph_connected']=False
    result=compare_all(tmp_path,metrics,inputs,trace)['pi3_adaptive']
    assert result['research_success']==(case in ('boundary','all_perfect','partial_perfect'))
    assert result['quality_status']!='INCOMPLETE'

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

@pytest.mark.parametrize('mode',['dynamic','k4','disconnected'])
def test_frozen_complete_validator_structure_accepts_negative_result_and_rejects_rehashed_attempt(tmp_path,monkeypatch,mode):
    """Full validator fixture: only image evaluation values are supplied deterministically."""
    import json
    from pathlib import Path
    from src.adaptive_kf import verify_real as v
    import src.adaptive_kf.evaluate_real as evaluator
    from src.adaptive_kf.real_core import file_sha,save_json
    from src.map_support.core import fit_thresholds
    root=tmp_path;gpu=root/'gpu';gpu.mkdir();attempt='unit-structure-fixture'
    originals=root/'originals';originals.mkdir();calroot=root/'calibration_source';calroot.mkdir()
    monkeypatch.setattr(v,'DATASET_ROOT',originals);monkeypatch.setattr(v,'CALIBRATION_ROOT',calroot)
    for scene in ('room','desk'):
        folder=originals/scene;folder.mkdir()
        for i in range(108):(folder/f'{i}.rgb').write_bytes(str(i).encode())
        (folder/'rgb.txt').write_text('\n'.join(f'{i}.0 {i}.rgb' for i in range(108)))
    scores=np.r_[np.full(20,.9),np.full(20,.1)];labels=np.r_[np.ones(20),np.zeros(20)]
    np.savez(root/'calibration.npz',scores=scores,labels=labels)
    np.savez(calroot/'tum_cabinet_scores.npz',cache_post_topk=scores)
    np.savez(calroot/'tum_cabinet_labels.npz',labels=labels)
    save_json(calroot/'tum_cabinet_run.json',dict(fixture=True))
    save_json(calroot/'manifest.json',dict(scenes=[dict(scene='tum_cabinet',role='calibration',source_rgb_sha256=['f'*64])]))
    save_json(root/'profile.json',dict(calibration_sha=file_sha(root/'calibration.npz'),thresholds=fit_thresholds(scores,labels),origin={n:file_sha(calroot/n) for n in ('tum_cabinet_scores.npz','tum_cabinet_labels.npz','tum_cabinet_run.json','manifest.json')}))
    for scene in ('room','desk'):
        np.savez(root/f'{scene}_input.npz',ids=np.array([str(i) for i in range(96)]),rgb=np.zeros((96,252,336,3),np.uint8))
        np.savez_compressed(root/f'{scene}_eval.npz',heldout_ids=np.array([f'q{i}' for i in range(12)]),poses=np.repeat(np.eye(4)[None],96,axis=0),heldout_poses=np.repeat(np.eye(4)[None],12,axis=0),heldout_rgb=np.zeros((12,252,336,3),np.uint8),intrinsics=np.eye(3))
    inputs=dict(profile_sha=file_sha(root/'profile.json'),scenes={s:dict(input_sha=file_sha(root/f'{s}_input.npz'),eval_sha=file_sha(root/f'{s}_eval.npz'),input_ids=[str(i) for i in range(96)],heldout_ids=[f'q{i}' for i in range(12)],source_rgb_sha=[__import__('hashlib').sha256(str(i).encode()).hexdigest() for i in range(108)],source_indices=list(range(108)),folder=s) for s in ('room','desk')})
    save_json(root/'inputs.json',inputs)
    models=dict(pi3_source={'test.py':'a'*64},vggt_source={'test.py':'b'*64},pi3_weights={'model.pt':'c'*64},vggt_weights='d'*64)
    save_json(root/'model_preflight.json',models)
    codebase=Path(v.__file__).resolve().parents[1]
    code={str(p.relative_to(codebase)).replace('\\','/'):file_sha(p) for p in codebase.rglob('*.py')}
    save_json(root/'attempt_manifest.json',dict(files={n:file_sha(root/n) for n in ('inputs.json','profile.json','calibration.npz','room_input.npz','room_eval.npz','desk_input.npz','desk_eval.npz','model_preflight.json')},code=code,models=models))
    attempt_sha=file_sha(root/'attempt_manifest.json')
    from dataclasses import asdict,replace
    from src.adaptive_kf.policy import Profile,PolicyConfig,State,Evidence,observe
    from src.adaptive_kf.audit import evidence_digest
    import hashlib
    for scene in ('room','desk'):
        directory=gpu/f'{scene}_trace';directory.mkdir()
        binding=dict(scene_id=scene,input_manifest_sha=inputs['scenes'][scene]['input_sha'],attempt_manifest_sha=attempt_sha)
        from src.map_support.core import patch_support
        cfg=PolicyConfig();state=State();records=[];decisions=[];rows=[];calls=[];edges=[];bank_path=None
        ids=[str(i) for i in range(96)];key=np.tile([1.,0.],(1,432,1)).astype(np.float32)
        query_keys={i:key.copy() for i in range(96)}
        if mode=='dynamic':
            for i in (5,7):query_keys[i][:,:60]=[0.,1.]
        if mode=='disconnected':
            for i in (2,3):query_keys[i][:]=[0.,1.]
        sha=hashlib.sha256(bytes(252*336*3)).hexdigest();thresholds=fit_thresholds(scores,labels)
        profile=Profile('pi3_l31',31,'post',(18,24),thresholds['low'],thresholds['high'],'a'*64,'b'*64,file_sha(root/'profile.json'),sha)
        for i,fid in enumerate(ids):
            evidence=None;before=state
            if i>=4:
                query=query_keys[i];support=patch_support(query,bank);values=tuple(float(x) for x in support['topk'])
                evidence=Evidence(fid,i,state.version,state.selected_ids,profile,values)
                q=f'q{i:03}.npz';np.savez(directory/q,keys=query,derived=query,attempt_id=attempt,ordinal=i,**binding)
                records.append(dict(ordinal=i,query=q,bank=bank_path.name,map_ids=list(state.selected_ids),map_version=state.version,query_sha=file_sha(directory/q),bank_sha=file_sha(bank_path),scores=list(values),frame_sha=sha))
                calls.append(dict(role='selector_query',ordinal=i,seconds=.001,input_ids=[fid],map_ids=list(state.selected_ids)))
            state,decision=observe(state,fid,i,evidence,cfg);decisions.append(asdict(decision));rows.append(dict(frame_id=fid,ordinal=i,evidence=evidence))
            if decision.action=='ADD':
                for j in range(len(before.selected_ids)):
                    if np.mean((np.array(values)>=profile.high)&(support['best_frame']==j))>=.15:edges.append((j,len(state.selected_ids)-1))
            if i==3 or decision.action=='ADD':
                bank=np.stack([query_keys[int(j)] for j in state.selected_ids]);bank_path=directory/f'bank_v{state.version:03}.npz'
                np.savez(bank_path,keys=bank,derived=bank,cache=bank,ids=np.array(state.selected_ids),attempt_id=attempt,map_version=state.version,**binding)
                calls.append(dict(role='selector_rebuild',seconds=.001,input_ids=list(state.selected_ids),map_version=state.version))
                if i==3:edges=[(1,0),(3,2)] if mode=='disconnected' else [(a,b) for a in range(4) for b in range(a)]
        expected_selected=('0','1','2','3','5','7') if mode=='dynamic' else ('0','1','2','3')
        assert state.selected_ids==expected_selected
        save_json(directory/'trace.json',dict(schema_version=1,attempt_id=attempt,profile=asdict(profile),config=asdict(cfg),input_ids=ids,records=records,decisions=decisions,selected_ids=list(state.selected_ids),selected_indices=[int(i) for i in state.selected_ids],evidence_sha=evidence_digest(rows),calls=calls,wall_seconds=1.,score_seconds=.01,edges=edges,graph_connected=mode!='disconnected',nondegenerate=mode=='dynamic',**binding))
        np.savez(gpu/f'{scene}_hook.npz',plain=np.repeat(np.eye(4,dtype=np.float32)[None],4,axis=0),hooked=np.repeat(np.eye(4,dtype=np.float32)[None],4,axis=0),native=bank[:4],derived=bank[:4],cache=bank[:4],attempt_id=attempt,**binding)
    def fake_metric(meta):
        full=meta['method']=='full96'
        return dict(ate_m=1. if full else 2.,psnr_db=10.,psnr_perfect=False,ssim=.1,lpips=1.,n_kf=96 if full else len(expected_selected),mapping_seconds=1.,coverage=0.,per_view=[dict(mse=.1,psnr_db=10.,psnr_perfect=False,ssim=.1,lpips=1.,coverage=0.) for _ in range(12)],alignment=dict(scale=1.,rotation=np.eye(3).tolist(),translation=[0.,0.,0.],source_singular=[1.,1.,0.],target_singular=[1.,1.,0.],normalized_residual=0.),mapping_repeats=[1.,1.,1.],tracking_seconds=sum(.01 for _ in range(0 if full else 96-len(expected_selected))))
    fake=fake_metric(dict(method='full96'))
    renders=np.zeros((12,252,336,3),np.float32)
    masks=np.zeros((12,252,336),bool)
    monkeypatch.setattr(evaluator,'metric_model',lambda:None)
    monkeypatch.setattr(evaluator,'evaluate_cell',lambda root,meta,*a,**kw:(fake_metric(meta),renders,masks) if kw.get('return_masks') else (fake_metric(meta),renders))
    cells=[];metrics={}
    for b in ('pi3','vggt'):
        for method in ('full96','adaptive','uniform'):
            ids=list(range(96)) if method=='full96' else [int(i) for i in expected_selected] if method=='adaptive' else __import__('src.adaptive_kf.protocol',fromlist=['uniform_ids']).uniform_ids(96,len(expected_selected));key=b+'_'+method
            binding=dict(scene_id='desk',input_manifest_sha=inputs['scenes']['desk']['input_sha'],attempt_manifest_sha=attempt_sha)
            np.savez_compressed(gpu/f'{key}.npz',intrinsics=np.repeat(np.eye(3)[None],len(ids),axis=0),poses=np.repeat(np.eye(4)[None],96,axis=0),points=np.zeros((len(ids),252,336,3),np.float32),kf_indices=np.array(ids),mapping_seconds=np.ones(3),attempt_id=attempt,mapper=b,method=method,repeat=2,**binding)
            meta=dict(mapper=b,method=method,path=key+'.npz',sha=file_sha(gpu/f'{key}.npz'),attempt_id=attempt,cache_before_sha='a'*64,cache_after_sha='a'*64,query_order_max_diff=0,**binding)
            calls=[dict(role='mapping',repeat=r,input_ids=[str(i) for i in ids],seconds=1.) for r in range(3)]
            calls += [dict(role='tracking',query=i,input_ids=[str(j) for j in ids+[i]] if b=='vggt' else [str(i)],seconds=.01) for i in range(96) if i not in ids]
            meta.update(calls=calls,tracking_seconds=sum(c['seconds'] for c in calls if c['role']=='tracking'),cache_ids=[str(i) for i in ids],cache_query_checks=96-len(ids),cache_signature_before=[[31,'k',100,None,[1,1,432,2]]],cache_signature_after=[[31,'k',100,None,[1,1,432,2]]])
            cells.append(meta);metrics[key]=fake_metric(meta)
            np.savez(root/f'{key}_renders.npz',rgb=renders,mask=masks)
    comparisons=evaluator.compare_all(root,metrics,inputs,dict(graph_connected=mode!='disconnected',nondegenerate=mode=='dynamic'))
    assert comparisons['pi3_adaptive']['quality_status']=='FAIL' and not comparisons['pi3_adaptive']['research_success']
    save_json(root/'results.json',dict(metrics=metrics,comparisons=comparisons,overall_research_success=False,common_coverage_diagnostic=evaluator.common_coverage(root)))
    run=dict(phase='real',complete=True,schema_version=1,attempt_id=attempt,attempt_manifest_sha=attempt_sha,cells=cells,code=code,inputs={},gpu_start_epoch=1.,gpu_end_epoch=2.,**models)
    save_json(gpu/'run.json',run)
    rows=[dict(time=t,uuid='GPU-e87ace67-d816-41b2-5444-743c700186e8',allowed_pid=10,pids=[10],foreign_pids=[],container_id='test-container',container_started='test-start',query_ok=True) for t in (1.,1.5,2.)]
    (gpu/'gpu_monitor.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    assert v.validate_run(root)['integration_complete']
    if mode!='dynamic':return
    source=originals/'desk/0.rgb';source_bytes=source.read_bytes();source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):v.validate_run(root)
    source.unlink()
    with pytest.raises(FileNotFoundError):v.validate_run(root)
    source.write_bytes(source_bytes)
    paths=[root/'profile.json',root/'inputs.json',root/'attempt_manifest.json',gpu/'run.json',calroot/'manifest.json']
    snapshots={p:p.read_bytes() for p in paths}
    for fault in ('missing_origin','calibration_overlap'):
        profile_data=json.loads((root/'profile.json').read_text())
        if fault=='missing_origin':profile_data['origin']={}
        else:
            calibration_manifest=json.loads((calroot/'manifest.json').read_text())
            calibration_manifest['scenes'][0]['source_rgb_sha256']=[inputs['scenes']['desk']['source_rgb_sha'][0]]
            save_json(calroot/'manifest.json',calibration_manifest);profile_data['origin']['manifest.json']=file_sha(calroot/'manifest.json')
        save_json(root/'profile.json',profile_data)
        modified_inputs=json.loads((root/'inputs.json').read_text());modified_inputs['profile_sha']=file_sha(root/'profile.json');save_json(root/'inputs.json',modified_inputs)
        sealed=json.loads((root/'attempt_manifest.json').read_text())
        for name in ('profile.json','inputs.json'):sealed['files'][name]=file_sha(root/name)
        save_json(root/'attempt_manifest.json',sealed);run['attempt_manifest_sha']=file_sha(root/'attempt_manifest.json');save_json(gpu/'run.json',run)
        with pytest.raises(ValueError,match='calibration'):v.validate_run(root)
        for p,data in snapshots.items():p.write_bytes(data)
        run['attempt_manifest_sha']=attempt_sha
    original_meta=json.loads(json.dumps(run['cells'][1]))
    for fault in ('missing_calls','repeat','timing','query','cache_hash','cache_signature'):
        meta=run['cells'][1]
        if fault=='missing_calls':meta['calls']=[]
        if fault=='repeat':meta['calls'][0]['repeat']=2
        if fault=='timing':meta['calls'][0]['seconds']=9.
        if fault=='query':meta['calls'][3]['query']=0
        if fault=='cache_hash':meta['cache_before_sha']='bad'
        if fault=='cache_signature':meta['cache_signature_after']=[]
        save_json(gpu/'run.json',run)
        with pytest.raises(ValueError):v.validate_run(root)
        run['cells'][1]=json.loads(json.dumps(original_meta))
    save_json(gpu/'run.json',run)
    sealed_path=root/'attempt_manifest.json';sealed_original=sealed_path.read_bytes()
    for field in ('models','code'):
        sealed=json.loads(sealed_original);sealed[field]={};save_json(sealed_path,sealed)
        run['attempt_manifest_sha']=file_sha(sealed_path);save_json(gpu/'run.json',run)
        with pytest.raises(ValueError,match='provenance'):v.validate_run(root)
    sealed_path.write_bytes(sealed_original);run['attempt_manifest_sha']=attempt_sha;save_json(gpu/'run.json',run)
    original_inputs=(root/'inputs.json').read_bytes()
    altered=json.loads(original_inputs);del altered['scenes']['desk']['source_rgb_sha'];save_json(root/'inputs.json',altered)
    with pytest.raises(ValueError):v.validate_run(root)
    (root/'inputs.json').write_bytes(original_inputs)
    for field in ('poses','intrinsics','heldout_rgb'):
        path=root/'desk_eval.npz';original=path.read_bytes();values=dict(np.load(path));del values[field];np.savez_compressed(path,**values)
        with pytest.raises((ValueError,KeyError)):v.validate_run(root)
        path.write_bytes(original)
    cell_path=gpu/cells[3]['path'];original=cell_path.read_bytes();original_sha=run['cells'][3]['sha']
    for fault in ('resolution','missing_K','negative_K','rotation','nonfinite'):
        values=dict(np.load(cell_path))
        if fault=='resolution':values['points']=values['points'][:,:2,:2]
        if fault=='missing_K':del values['intrinsics']
        if fault=='negative_K':values['intrinsics'][0,0,0]=-1
        if fault=='rotation':values['poses'][0,0,0]=2
        if fault=='nonfinite':values['points'][0,0,0,0]=np.nan
        np.savez_compressed(cell_path,**values);run['cells'][3]['sha']=file_sha(cell_path);save_json(gpu/'run.json',run)
        with pytest.raises(ValueError):v.validate_run(root)
        cell_path.write_bytes(original)
    run['cells'][3]['sha']=original_sha;save_json(gpu/'run.json',run)
    trace_path=gpu/'desk_trace/trace.json';trace_bytes=trace_path.read_bytes()
    for fault in ('old_bank','delayed_rebuild','query_in_bank','version','edges','impossible_k96'):
        t=json.loads(trace_bytes)
        if fault=='old_bank':t['records'][2]['bank']='bank_v004.npz'
        if fault=='delayed_rebuild':t['calls']=[c for c in t['calls'] if not(c['role']=='selector_rebuild' and c['map_version']==5)]
        if fault=='query_in_bank':t['records'][2]['map_ids'][-1]='6'
        if fault=='version':t['records'][2]['map_version']=4
        if fault=='edges':t['edges']=t['edges'][:-1]
        if fault=='impossible_k96':t['selected_ids']=t['input_ids'];t['selected_indices']=list(range(96))
        save_json(trace_path,t)
        with pytest.raises(ValueError):v.validate_run(root)
    trace_path.write_bytes(trace_bytes)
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



def test_actual_cell_alignment_render_aggregation_and_rank_failure(tmp_path):
    import torch
    from src.adaptive_kf.evaluate_real import evaluate_cell
    root=tmp_path;(root/'gpu').mkdir()
    poses=np.repeat(np.eye(4)[None],96,axis=0)
    poses[:,:3,3]=np.array([[i%4*.01,(i//4)%4*.01,0] for i in range(96)])
    predicted=poses.copy();predicted[:,:3,3]=poses[:,:3,3]*2+[3,4,5]
    yy,xx=np.indices((252,336));world=np.stack([xx,yy,np.ones_like(xx)],axis=-1).astype(float)
    points=np.repeat((world*2+[3,4,5])[None],4,axis=0).astype(np.float32)
    np.savez_compressed(root/'desk_input.npz',rgb=np.full((96,252,336,3),255,np.uint8))
    np.savez_compressed(root/'desk_eval.npz',poses=poses,heldout_poses=np.repeat(np.eye(4)[None],12,axis=0),heldout_rgb=np.full((12,252,336,3),255,np.uint8),intrinsics=np.eye(3))
    raw=dict(poses=predicted,points=points,kf_indices=np.arange(4),mapping_seconds=np.array([1.,2.,3.]))
    np.savez_compressed(root/'gpu/cell.npz',**raw)
    meta=dict(path='cell.npz',mapper='pi3',method='adaptive',tracking_seconds=0.)
    model=lambda a,b:torch.zeros((1,1,1,1))
    result,renders=evaluate_cell(root,meta,model,save=False)
    assert result['ate_m']<1e-10 and result['psnr_perfect'] and result['psnr_db'] is None
    assert result['ssim']==pytest.approx(1.) and result['coverage']==1 and np.all(renders==1)
    for rank in (0,1):
        bad=predicted.copy();bad[:,:3,3]=0
        if rank==1:bad[:,0,3]=np.arange(96)
        np.savez_compressed(root/'gpu/cell.npz',**{**raw,'poses':bad})
        with pytest.raises(ValueError,match='degenerate'):evaluate_cell(root,meta,model,save=False)
    wrong=points.copy();wrong[...,2]+=1000
    np.savez_compressed(root/'gpu/cell.npz',**{**raw,'points':wrong})
    bad,_=evaluate_cell(root,meta,model,save=False)
    assert bad['coverage']<.1 and not bad['psnr_perfect']


def test_actual_source_preparation_and_rehashed_wrong_packet(tmp_path,monkeypatch):
    from PIL import Image
    from src.adaptive_kf import prepare_real as prep
    from src.adaptive_kf.verify_real import check_prepared
    from src.adaptive_kf.real_core import save_json,file_sha
    raw=tmp_path/'raw';raw.mkdir();cal=tmp_path/'cal';cal.mkdir()
    monkeypatch.setattr(prep,'DATASET_ROOT',raw);monkeypatch.setattr(prep,'CALIBRATION_ROOT',cal)
    scores=np.r_[np.full(12*432,.9),np.full(12*432,.1)].reshape(24,432)
    labels=np.r_[np.ones(12*432),np.zeros(12*432)].reshape(24,432)
    np.savez(cal/'tum_cabinet_scores.npz',cache_post_topk=scores);np.savez(cal/'tum_cabinet_labels.npz',labels=labels)
    save_json(cal/'tum_cabinet_run.json',dict(fixture=True));save_json(cal/'manifest.json',dict(scenes=[dict(scene='tum_cabinet',role='calibration',source_rgb_sha256=['f'*64])]))
    for folder in ('rgbd_dataset_freiburg1_room','rgbd_dataset_freiburg2_desk'):
        seq=raw/folder;seq.mkdir();rgb=[];depth=[];gt=[]
        Image.fromarray(np.full((480,640),1000,np.uint16)).save(seq/'depth.png')
        for i in range(108):
            Image.fromarray(np.full((480,640,3),i,np.uint8)).save(seq/f'{i}.png')
            t=1+i*.03;rgb.append(f'{t:.6f} {i}.png');depth.append(f'{t+.001:.6f} depth.png')
            gt.append(f'{t:.6f} {i%4*.01} {i//4*.01} 0 0 0 0 2')
        (seq/'rgb.txt').write_text('\n'.join(rgb));(seq/'depth.txt').write_text('\n'.join(depth));(seq/'groundtruth.txt').write_text('\n'.join(gt))
    first=tmp_path/'prepared';second=tmp_path/'reprepared';prep.prepare(first);prep.prepare(second);check_prepared(first,second)
    inp=np.load(first/'desk_input.npz');ev=np.load(first/'desk_eval.npz')
    assert inp['rgb'].shape==(96,252,336,3) and ev['heldout_rgb'].shape==(12,252,336,3)
    assert np.all(inp['rgb'][0]==0) and np.all(ev['heldout_rgb'][0]==8)
    assert np.allclose(ev['poses'][:,:3,:3],np.eye(3))
    expected=np.array([[520.9*336/640,0,(325.1+.5)*336/640-.5],[0,521*252/480,(249.7+.5)*252/480-.5],[0,0,1]])
    assert np.allclose(ev['intrinsics'],expected)
    values=dict(ev);values['poses'][0,0,3]+=1;np.savez_compressed(first/'desk_eval.npz',**values)
    manifest=json.loads((first/'inputs.json').read_text());manifest['scenes']['desk']['eval_sha']=file_sha(first/'desk_eval.npz');save_json(first/'inputs.json',manifest)
    with pytest.raises(ValueError,match='hash'):check_prepared(first,second)
    seq=raw/'rgbd_dataset_freiburg2_desk';(seq/'depth.txt').write_text('100.0 depth.png')
    with pytest.raises(ValueError):prep.prepare(tmp_path/'bad_association')
