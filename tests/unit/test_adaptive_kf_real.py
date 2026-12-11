import numpy as np
import pytest
from src.adaptive_kf.real_core import fit_sim3, transform_points, render_points, check_cell

def test_joint_vggt_disables_upstream_token_merging():
    from types import SimpleNamespace
    from src.adaptive_kf.run_real_gpu0 import make_joint_vggt
    class UpstreamConfig:
        def __init__(self,merging=0,**kwargs):
            self.aggregator=SimpleNamespace(global_merging=merging is not None,merging=merging)
    assert UpstreamConfig(merging=0).aggregator.global_merging
    assert not make_joint_vggt(UpstreamConfig).aggregator.global_merging

@pytest.mark.parametrize('fault',['nan','inf','shape'])
def test_reordered_query_only_bad_output_rejected(fault):
    from src.adaptive_kf.run_real_gpu0 import probe_query_order
    class Adapter:
        def run(self,*args,**kwargs):
            q=np.eye(4,dtype=np.float32)[None]
            if fault=='shape':q=q[0]
            else:q[0,0,0]=float(fault)
            return q,None,0.,None
    with pytest.raises(ValueError):probe_query_order(Adapter(),np.zeros((1,96)),list(range(4)),np.repeat(np.eye(4)[None],96,axis=0))

def test_all_forward_outputs_and_native_error_are_finite():
    from src.adaptive_kf.run_real_gpu0 import validate_forward_output,finite_error
    p=np.eye(4,dtype=np.float32)[None];points=np.zeros((1,252,336,3),np.float32)
    validate_forward_output(p,points,1)
    for value in (np.nan,np.inf):
        bad=p.copy();bad[0,0,0]=value
        with pytest.raises(ValueError):validate_forward_output(bad,None,1)
        with pytest.raises(ValueError):finite_error(bad,bad)
        q=points.copy();q.flat[0]=value
        with pytest.raises(ValueError):validate_forward_output(p,q,1)
    with pytest.raises(ValueError):validate_forward_output(p[0],None,1)
    bad=p.copy();bad[0,0,0]=2
    with pytest.raises(ValueError):validate_forward_output(bad,None,1)

def test_reordered_query_cache_check_is_applied():
    from src.adaptive_kf.run_real_gpu0 import probe_query_order
    class Adapter:
        def run(self,*args,**kwargs):return np.eye(4)[None],None,0.,None
    def changed():raise ValueError('cache changed')
    with pytest.raises(ValueError,match='cache changed'):probe_query_order(Adapter(),np.zeros((1,96)),list(range(4)),np.repeat(np.eye(4)[None],96,axis=0),changed)

def test_key_derivation_restores_native_value_dtype_after_norm():
    import torch
    from types import SimpleNamespace
    from src.adaptive_kf.run_real_gpu0 import derive_native_key
    z=torch.arange(12,dtype=torch.bfloat16).reshape(1,3,4)/7
    attn=SimpleNamespace(num_heads=2,qkv=lambda x:torch.cat([x,x,x],-1),k_norm=lambda x:x.float()+.001,rope=lambda k,p:k)
    blk=SimpleNamespace(attn=attn,norm1=lambda x:x)
    native=(z.reshape(1,3,2,2).transpose(1,2).float()+.001).to(torch.bfloat16)
    actual=derive_native_key(blk,z,torch.zeros(1))
    assert actual.dtype==torch.bfloat16 and torch.equal(actual,native)

def test_cli_repreparation_cannot_be_bypassed_by_rehashed_gt(tmp_path,monkeypatch):
    import json
    from pathlib import Path
    from src.adaptive_kf import verify_real as v,prepare_real as prep
    from src.adaptive_kf.real_core import file_sha
    names=('inputs.json','profile.json','calibration.npz','room_input.npz','room_eval.npz','desk_input.npz','desk_eval.npz')
    original={name:('source-derived-'+name).encode() for name in names};events=[]
    def prepare(path):
        events.append('prepare')
        for name,data in original.items():(Path(path)/name).write_bytes(data)
    prepare(tmp_path);events.clear()
    monkeypatch.setattr(prep,'prepare',prepare)
    monkeypatch.setattr(v,'check_selected_attempt',lambda root:{})
    def validate(root):events.append('validate');return dict(integration_complete=True)
    monkeypatch.setattr(v,'validate_run',validate)
    monkeypatch.setattr(v,'verify_report',lambda root:None)
    assert v.main(['--root',str(tmp_path)])==0 and events==['prepare','validate']
    events.clear();(tmp_path/'desk_eval.npz').write_bytes(b'wrong GT')
    (tmp_path/'inputs.json').write_text(json.dumps(dict(eval_sha=file_sha(tmp_path/'desk_eval.npz'))))
    assert v.main(['--root',str(tmp_path)])==1 and events==['prepare']

@pytest.mark.parametrize('fault',['foreign','query','gap','start','end','container','pid','started'])
def test_cli_monitor_failure_is_nonzero(tmp_path,monkeypatch,fault):
    from src.adaptive_kf import verify_real as v
    rows=[dict(time=t,uuid='GPU-e87ace67-d816-41b2-5444-743c700186e8',allowed_pid=10,pids=[10],foreign_pids=[],container_id='container',container_started='started',query_ok=True) for t in (1.,1.5,2.)]
    if fault=='foreign':rows[1]['foreign_pids']=[11]
    if fault=='query':rows[1]['query_ok']=False
    if fault=='gap':rows[1]['time']=4.;rows[2]['time']=4.5
    if fault=='start':rows=rows[1:]
    if fault=='end':rows=rows[:-1]
    if fault=='container':rows[1]['container_id']='other'
    if fault=='pid':rows[1]['allowed_pid']=11;rows[1]['pids']=[11]
    if fault=='started':rows[1]['container_started']='other-start'
    monkeypatch.setattr(v,'verify_source_preparation',lambda root:None)
    monkeypatch.setattr(v,'check_selected_attempt',lambda root:{})
    def validate(root):v.check_monitor(rows,1.,2.);return dict(integration_complete=True)
    monkeypatch.setattr(v,'validate_run',validate)
    assert v.main(['--root',str(tmp_path)])==1

def test_attempt_pointer_is_explicit_and_matches_owned_review_binding(tmp_path,monkeypatch):
    from src.adaptive_kf import verify_real as v
    from src.adaptive_kf.real_core import save_json,file_sha
    gpu=tmp_path/'gpu';gpu.mkdir();owned=tmp_path/'owned_selection.json';monkeypatch.setattr(v,'OWNED_SELECTION',owned)
    (tmp_path/'attempt_manifest.json').write_text('{}');sha=file_sha(tmp_path/'attempt_manifest.json')
    save_json(gpu/'run.json',dict(attempt_id='attempt_1',attempt_manifest_sha=sha))
    save_json(gpu/'attempt.json',dict(path='/remote/attempt_1',exit_code=0,container_exit_code=0,container_id='a'*64,monitor_failed=False,attempt_status='SUCCEEDED'))
    (gpu/'gpu_monitor.jsonl').write_text(__import__('json').dumps(dict(container_id='a'*64))+'\n')
    selected=dict(schema_version=1,attempt_id='attempt_1',attempt_manifest_sha=sha,run_sha=file_sha(gpu/'run.json'))
    save_json(owned,selected);save_json(tmp_path/'selected_attempt.json',selected)
    assert v.check_selected_attempt(tmp_path)==selected
    save_json(tmp_path/'selected_attempt.json',[selected,selected])
    with pytest.raises(ValueError):v.check_selected_attempt(tmp_path)
    save_json(tmp_path/'selected_attempt.json',{**selected,'attempt_id':'attempt_2'})
    with pytest.raises(ValueError):v.check_selected_attempt(tmp_path)
    (tmp_path/'selected_attempt.json').unlink()
    with pytest.raises(FileNotFoundError):v.check_selected_attempt(tmp_path)
    save_json(tmp_path/'selected_attempt.json',selected);(gpu/'run.json').write_text('{}')
    with pytest.raises(ValueError,match='hash'):v.check_selected_attempt(tmp_path)

def test_pooled_psnr_partial_perfect_does_not_mask_errors():
    from src.adaptive_kf.evaluate_real import aggregate_psnr
    a=aggregate_psnr([dict(mse=0),dict(mse=.1)])
    b=aggregate_psnr([dict(mse=.1),dict(mse=0)])
    assert a==b and a[0]==pytest.approx(10*np.log10(20)) and a[1] is False
    assert aggregate_psnr([dict(mse=0),dict(mse=1)])[0]<a[0]
    assert aggregate_psnr([dict(mse=0),dict(mse=0)])==(None,True)

def test_global_sim3_and_rank_failure():
    x=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    y=2*x+[3,4,5]
    fit=fit_sim3(x,y)
    assert np.allclose(transform_points(x,fit),y)
    with pytest.raises(ValueError):fit_sim3(np.zeros((4,3)),y)

def test_planar_similarity_and_radius_one_coverage():
    x=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],float)
    rotation=np.array([[0,0,1],[1,0,0],[0,1,0]],float)
    y=2*(x@rotation.T)+[3,4,5]
    fit=fit_sim3(x,y)
    assert np.allclose(transform_points(x,fit),y)
    assert fit['normalized_residual']<1e-12
    assert fit['source_singular'][-1]==0
    k=np.eye(3);k[:2,2]=2
    image,coverage,mask=render_points([[0,0,1]],[[1,0,0]],np.eye(4),k,5,5,return_mask=True)
    assert coverage==pytest.approx(9/25) and mask.sum()==9
    assert np.array_equal(mask,np.sum(image,axis=2)>0)

def test_zbuffer_tie_holes_and_behind_camera():
    points=np.array([[0,0,2],[0,0,1],[0,0,1],[0,0,-1]],float)
    colors=np.array([[0,1,0],[1,0,0],[0,0,1],[1,1,1]],float)
    image,coverage=render_points(points,colors,np.eye(4),np.eye(3),3,3,radius=0)
    assert np.array_equal(image[0,0],[1,0,0]) and np.sum(image)==1
    assert coverage==pytest.approx(1/9)

def test_missing_pose_and_mismatched_kf_rejected():
    cell=dict(poses=np.repeat(np.eye(4)[None],96,axis=0),points=np.zeros((4,2,2,3)),kf_indices=np.arange(4),mapping_seconds=np.ones(3))
    check_cell(cell)
    with pytest.raises(ValueError):check_cell({**cell,'poses':cell['poses'][:95]})
    with pytest.raises(ValueError):check_cell({**cell,'kf_indices':np.array([0,1,1,3])})

def test_corrupt_rotation_and_intrinsics_rejected():
    cell=dict(poses=np.repeat(np.eye(4)[None],96,axis=0),points=np.zeros((4,2,2,3)),kf_indices=np.arange(4),mapping_seconds=np.ones(3))
    bad=cell['poses'].copy();bad[0,0,0]=2
    with pytest.raises(ValueError):check_cell({**cell,'poses':bad})
    k=np.repeat(np.eye(3)[None],4,axis=0);k[0,0,0]=-1
    with pytest.raises(ValueError):check_cell({**cell,'intrinsics':k})

def test_monitor_missing_gap_and_wrong_uuid_rejected():
    from src.adaptive_kf.verify_real import check_monitor
    uuid='GPU-e87ace67-d816-41b2-5444-743c700186e8'
    rows=[dict(time=t,uuid=uuid,allowed_pid=10,pids=[10],foreign_pids=[],container_id='test-container',container_started='test-start',query_ok=True) for t in (1.,1.5,2.)]
    check_monitor(rows,1.,2.)
    for bad in ([],rows[:1],[rows[0],{**rows[-1],'time':5.}], [{**r,'uuid':'wrong'} for r in rows]):
        with pytest.raises(ValueError):check_monitor(bad,1.,2.)

def test_bootstrap_fixed_uniform_all_budgets():
    from src.adaptive_kf.protocol import uniform_ids
    assert uniform_ids(96,4)==[0,1,2,3]
    assert uniform_ids(96,5)==[0,1,2,3,4]
    assert uniform_ids(96,6)==[0,1,2,3,4,95]
    assert uniform_ids(96,95)==list(range(94))+[95]
    assert uniform_ids(96,96)==list(range(96))
    for k in range(4,97):
        ids=uniform_ids(96,k)
        assert len(ids)==k and ids==sorted(set(ids)) and ids[:4]==[0,1,2,3]

def test_graph_direction_ties_and_isolation():
    from src.adaptive_kf.verify_real import bootstrap_edges,connected
    from src.map_support.core import patch_support
    a=np.tile([1.,0.],(1,8,1)).astype(np.float32)
    b=np.tile([0.,1.],(1,8,1)).astype(np.float32);b[0,0]=[1,0]
    assert bootstrap_edges(np.stack([a,b]),.8)==[]
    assert bootstrap_edges(np.stack([b,a]),.8)==[(1,0)]
    assert not connected(2,[]) and connected(2,[(1,0)])
    assert (patch_support(a,np.stack([a,a]))['best_frame']==0).all()



@pytest.fixture
def integrity_bundle(tmp_path,monkeypatch,request):
    mode=getattr(request,'param','k4')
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
        if mode=='final_add':query_keys[95][:,:60]=[0.,1.]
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
        expected_selected=('0','1','2','3','5','7') if mode=='dynamic' else ('0','1','2','3','95') if mode=='final_add' else ('0','1','2','3')
        assert state.selected_ids==expected_selected
        save_json(directory/'trace.json',dict(schema_version=1,attempt_id=attempt,profile=asdict(profile),config=asdict(cfg),input_ids=ids,records=records,decisions=decisions,selected_ids=list(state.selected_ids),selected_indices=[int(i) for i in state.selected_ids],evidence_sha=evidence_digest(rows),calls=calls,wall_seconds=1.,score_seconds=.01,edges=edges,graph_connected=mode!='disconnected',nondegenerate=mode in ('dynamic','final_add'),final_bank=dict(path=bank_path.name,sha=file_sha(bank_path)),**binding))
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
    comparisons=evaluator.compare_all(root,metrics,inputs,dict(graph_connected=mode!='disconnected',nondegenerate=mode in ('dynamic','final_add')))
    assert comparisons['pi3_adaptive']['quality_status']=='FAIL' and not comparisons['pi3_adaptive']['research_success']
    save_json(root/'results.json',dict(metrics=metrics,comparisons=comparisons,overall_research_success=False,common_coverage_diagnostic=evaluator.common_coverage(root)))
    run=dict(phase='real',complete=True,schema_version=1,attempt_id=attempt,attempt_manifest_sha=attempt_sha,cells=cells,code=code,inputs={},gpu_start_epoch=1.,gpu_end_epoch=2.,input_prepare_transfer_seconds=dict(room=.1,desk=.1),**models)
    save_json(gpu/'run.json',run)
    rows=[dict(time=t,uuid='GPU-e87ace67-d816-41b2-5444-743c700186e8',allowed_pid=10,pids=[10],foreign_pids=[],container_id='test-container',container_started='test-start',query_ok=True) for t in (1.,1.5,2.)]
    (gpu/'gpu_monitor.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    report=json.loads((root/'results.json').read_text())
    report.update(evaluator.report_diagnostics(root,run,json.loads((gpu/'desk_trace/trace.json').read_text())))
    save_json(root/'results.json',report)
    return root

def test_integrity_cli_rejects_tampered_evidence(integrity_bundle,monkeypatch):
    import json
    from src.adaptive_kf import verify_real as v
    from src.adaptive_kf.real_core import file_sha,save_json
    root=integrity_bundle
    monkeypatch.setattr(v,'verify_source_preparation',lambda root:None)
    monkeypatch.setattr(v,'check_selected_attempt',lambda root:{})
    assert v.main(['--root',str(root)])==0
    def rejects(path,mutate):
        original=path.read_bytes()
        try:
            mutate(path)
            assert v.main(['--root',str(root)])==1
        finally:path.write_bytes(original)
    for scene in ('room','desk'):
        p=root/f'gpu/{scene}_trace/trace.json'
        for indices in ([0,1,2,5],list(range(96))):
            def change(path):
                t=json.loads(path.read_text());t['selected_indices']=indices;save_json(path,t)
            rejects(p,change)
        for field in ('plain','hooked','native','derived','cache'):
            for value in (float('nan'),float('inf')):
                def corrupt(path):
                    with np.load(path) as z:a={k:z[k] for k in z.files}
                    a[field]=a[field].copy();a[field].flat[0]=value;np.savez(path,**a)
                rejects(root/f'gpu/{scene}_hook.npz',corrupt)
    # Rehash corrupted bank/query files, so rejection must inspect their values.
    trace_path=root/'gpu/desk_trace/trace.json';trace_bytes=trace_path.read_bytes()
    for name in ('bank_v004.npz','q004.npz'):
        path=root/'gpu/desk_trace'/name;original=path.read_bytes()
        try:
            with np.load(path) as z:a={k:z[k] for k in z.files}
            a['derived']=a['derived'].copy();a['derived'].flat[0]=np.nan;np.savez(path,**a)
            t=json.loads(trace_bytes)
            for row in t['records']:
                for role in ('bank','query'):
                    if row[role]==name:row[role+'_sha']=file_sha(path)
            save_json(trace_path,t)
            assert v.main(['--root',str(root)])==1
        finally:path.write_bytes(original);trace_path.write_bytes(trace_bytes)
    path=root/'pi3_full96_renders.npz'
    for fault in ('nan','inf','missing_mask','flipped_mask','float_mask','wrong_shape','float64'):
        def corrupt_render(path):
            with np.load(path) as z:a={k:z[k] for k in z.files}
            if fault in ('nan','inf'):a['rgb'].flat[0]=float(fault)
            elif fault=='missing_mask':del a['mask']
            elif fault=='flipped_mask':a['mask'].flat[0]=~a['mask'].flat[0]
            elif fault=='float_mask':a['mask']=a['mask'].astype(np.float32)
            elif fault=='wrong_shape':a['rgb']=a['rgb'][:1]
            elif fault=='float64':a['rgb']=a['rgb'].astype(np.float64)
            np.savez(path,**a)
        rejects(path,corrupt_render)
    for fault in ('coverage','per_view','common','missing','extra'):
        def corrupt_result(path):
            r=json.loads(path.read_text());m=r['metrics']['pi3_full96']
            if fault=='coverage':m['coverage']=.5
            elif fault=='per_view':m['per_view'][0]['mse']=.5
            elif fault=='common':r['common_coverage_diagnostic']['pi3'][0]['n_pixels']=1
            elif fault=='missing':del m['coverage']
            else:m['extra']=1
            save_json(path,r)
        rejects(root/'results.json',corrupt_result)
    for scene in ('room','desk'):
        for fault in ('order','query_input','query_map','rebuild_version'):
            def corrupt_calls(path):
                t=json.loads(path.read_text())
                if fault=='order':t['calls']=t['calls'][1:]+t['calls'][:1]
                elif fault=='query_input':t['calls'][1]['input_ids']=['wrong']
                elif fault=='query_map':t['calls'][1]['map_ids']=[]
                else:t['calls'][0]['map_version']=5
                save_json(path,t)
            rejects(root/f'gpu/{scene}_trace/trace.json',corrupt_calls)
    def reorder_mapping(path):
        run=json.loads(path.read_text())
        c=run['cells'][1]['calls'];run['cells'][1]['calls']=c[3:]+c[:3]
        save_json(path,run)
    rejects(root/'gpu/run.json',reorder_mapping)
    import src.adaptive_kf.evaluate_real as evaluator
    original_evaluate=evaluator.evaluate_cell
    original_result=(root/'results.json').read_bytes()
    for fault in ('missing_alignment','renamed_alignment','short_rotation'):
        def corrupt(m):
            if fault=='missing_alignment':del m['alignment']
            elif fault=='renamed_alignment':m['alignment']['offset']=m['alignment'].pop('translation')
            else:m['alignment']['rotation']=m['alignment']['rotation'][:2]
        def damaged(*args,**kwargs):
            result=list(original_evaluate(*args,**kwargs));corrupt(result[0]);return tuple(result)
        with monkeypatch.context() as context:
            context.setattr(evaluator,'evaluate_cell',damaged)
            r=json.loads(original_result)
            for m in r['metrics'].values():corrupt(m)
            save_json(root/'results.json',r)
            assert v.main(['--root',str(root)])==1
        (root/'results.json').write_bytes(original_result)

def test_metric_record_tolerances_and_types():
    from src.adaptive_kf.verify_real import equal_record,hook_proof,key_proof
    for key,tol in [('ate_m',1e-8),('lpips',1e-5),('coverage',1e-6),('mapping_seconds',1e-6),('mse',1e-6)]:
        equal_record({key:0.},{key:tol*.99})
        with pytest.raises(ValueError):equal_record({key:0.},{key:tol*1.01})
    for a,b in [(1,True),(1,1.),(1.,1),(None,0.),(False,0),({'a':1},{}),({'a':1},{'a':1,'b':2}),([1],[1,2])]:
        with pytest.raises(ValueError):equal_record(a,b)
    proof=dict(plain=np.zeros((4,4,4),np.float32),hooked=np.zeros((4,4,4),np.float32),native=np.zeros((4,1,432,2),np.float32),derived=np.zeros((4,1,432,2),np.float32),cache=np.zeros((4,1,432,2),np.float32))
    hook_proof(proof)
    for field in proof:
        for altered in (proof[field][:1],proof[field].astype(np.float64)):
            with pytest.raises(ValueError):hook_proof({**proof,field:altered})

def test_common_coverage_hand_computed_black_observation(tmp_path):
    from src.adaptive_kf.evaluate_real import common_coverage
    # Three pixels, two views. Black RGB at a valid pixel must be included.
    truth=np.full((2,1,3,3),255,np.uint8);np.savez(tmp_path/'desk_eval.npz',heldout_rgb=truth)
    masks={'pi3':[[[1,1,0],[0,0,0]],[[1,1,1],[1,1,0]],[[1,1,0],[1,0,1]]],
           'vggt':[[[0,1,1],[1,1,1]],[[1,1,1],[1,1,1]],[[0,0,1],[1,1,1]]]}
    for b in ('pi3','vggt'):
        for j,method in enumerate(('full96','adaptive','uniform')):
            rgb=np.zeros((2,1,3,3),np.float32)
            if method=='adaptive':rgb[:]=.5
            if method=='uniform':rgb[:]=1.
            np.savez(tmp_path/f'{b}_{method}_renders.npz',rgb=rgb,mask=np.array(masks[b][j],bool).reshape(2,1,3))
    r=common_coverage(tmp_path)
    assert [x['n_pixels'] for x in r['pi3']]==[2,0]
    assert [x['n_pixels'] for x in r['vggt']]==[1,3]
    for b,i in [('pi3',0),('vggt',0),('vggt',1)]:
        assert r[b][i]['full96']['psnr_db']==pytest.approx(0.)
        assert r[b][i]['adaptive']['psnr_db']==pytest.approx(-10*np.log10(.25))
        assert r[b][i]['uniform']==dict(psnr_db=None,perfect=True,valid=True)
        assert r[b][i]['coverage']==pytest.approx(r[b][i]['n_pixels']/3)
    assert r['pi3'][1]['full96']==dict(psnr_db=None,perfect=False,valid=False)

def test_report_metadata_required_and_recomputed(integrity_bundle,monkeypatch):
    import json,copy
    from src.adaptive_kf import verify_real as v
    from src.adaptive_kf.real_core import save_json
    root=integrity_bundle;p=root/'results.json';original=json.loads(p.read_text())
    v.verify_report(root)
    for field in ('cost_breakdown','selector','bank_size_diagnostic','metric_environment','replay_module'):
        bad=copy.deepcopy(original);del bad[field];save_json(p,bad)
        with pytest.raises(ValueError):v.verify_report(root)
    for field,key,value in [('selector','n_kf',5),('metric_environment','alexnet_sha','bad'),('replay_module','sha','bad')]:
        bad=copy.deepcopy(original);bad[field][key]=value;save_json(p,bad)
        with pytest.raises(ValueError):v.verify_report(root)
    bad=copy.deepcopy(original);bad['cost_breakdown']['pi3_adaptive']['logical_sum_seconds']+=1;save_json(p,bad)
    with pytest.raises(ValueError):v.verify_report(root)
    bad=copy.deepcopy(original);bad['bank_size_diagnostic'][0]['known_rate']=.123;save_json(p,bad)
    with pytest.raises(ValueError):v.verify_report(root)
    monkeypatch.setattr(v,'verify_source_preparation',lambda root:None)
    monkeypatch.setattr(v,'check_selected_attempt',lambda root:{})
    monkeypatch.setattr(v,'validate_run',lambda root:dict(integration_complete=True))
    assert v.main(['--root',str(root)])==1
    save_json(p,original)
    assert v.main(['--root',str(root)])==0

@pytest.mark.parametrize('scenario',['name_collision','create_failure','wrong_owner','monitor_failure','success','container_failure'])
def test_launcher_never_stops_unowned_container(tmp_path,monkeypatch,scenario):
    import json
    from types import SimpleNamespace
    from src.adaptive_kf import launch_remote as launch
    monkeypatch.setattr(launch,'ROOT',tmp_path)
    commands=[];cid='a'*64;foreign='b'*64
    class Process:
        returncode=None
        polls=0
        def poll(self):
            self.polls+=1
            if scenario in ('success','container_failure') and self.polls>1:self.returncode=0
            return self.returncode
        def wait(self,timeout=None):self.returncode=0;return 0
    process=Process()
    def run(cmd,**kw):
        commands.append(cmd)
        if cmd[:3]==['docker','ps','-aq']:return SimpleNamespace(returncode=0,stdout=foreign if scenario=='name_collision' else '',stderr='')
        if cmd[:2]==['docker','create']:
            return SimpleNamespace(returncode=1 if scenario=='create_failure' else 0,stdout='' if scenario=='create_failure' else cid,stderr='creation failed')
        if cmd[:2]==['docker','inspect']:
            attempt=next((tmp_path/'outputs').iterdir()).name
            owner='other' if scenario=='wrong_owner' else attempt
            obj=dict(Id=cid,Config=dict(Labels={'paper2.f20.attempt':owner}),State=dict(Pid=10,StartedAt='start',Running=process.returncode is None,ExitCode=17 if scenario=='container_failure' else 0))
            return SimpleNamespace(returncode=0,stdout=json.dumps(obj),stderr='')
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(launch.subprocess,'run',run)
    monkeypatch.setattr(launch.subprocess,'check_output',lambda *a,**k:'sha256:92c90149f08d8b4dddbb2b51ea7ba058de45b25ce28c9a73b5103f89354c023a')
    def popen(cmd,**kw):
        commands.append(cmd)
        assert scenario not in ('name_collision','create_failure')
        assert cmd==['docker','start','-a',cid]
        return process
    monkeypatch.setattr(launch.subprocess,'Popen',popen)
    seen=[False]
    def processes():
        if scenario in ('success','container_failure'):return []
        if not seen[0]:seen[0]=True;return []
        raise RuntimeError('monitor failed')
    monkeypatch.setattr(launch,'processes',processes)
    monkeypatch.setattr(launch.time,'sleep',lambda _:None)
    if scenario in ('success','container_failure'):
        with pytest.raises(SystemExit) as result:launch.main()
        assert result.value.code==(17 if scenario=='container_failure' else 0)
        attempt=json.loads(next((tmp_path/'outputs').glob('*/attempt.json')).read_text())
        assert attempt['attempt_status']==('FAILED' if scenario=='container_failure' else 'SUCCEEDED')
        assert attempt['monitor_failed'] is False
        assert ['docker','rm',cid] in commands
    else:
        with pytest.raises(RuntimeError):launch.main()
    stops=[c for c in commands if c[:2]==['docker','stop']]
    assert stops==([['docker','stop',cid]] if scenario=='monitor_failure' else [])
    if scenario in ('wrong_owner','monitor_failure'):
        attempt=json.loads(next((tmp_path/'outputs').glob('*/attempt.json')).read_text())
        assert attempt['monitor_failed'] is True and attempt['attempt_status']=='FAILED' and attempt['exit_code']!=0

def test_monitor_failure_rejects_even_zero_exit_and_complete_coverage(tmp_path,monkeypatch):
    import json
    from src.adaptive_kf import verify_real as v
    from src.adaptive_kf.real_core import file_sha,save_json
    gpu=tmp_path/'gpu';gpu.mkdir();owned=tmp_path/'owned.json';monkeypatch.setattr(v,'OWNED_SELECTION',owned)
    (tmp_path/'attempt_manifest.json').write_text('{}');sha=file_sha(tmp_path/'attempt_manifest.json')
    save_json(gpu/'run.json',dict(attempt_id='attempt_1',attempt_manifest_sha=sha))
    cid='a'*64
    rows=[dict(time=t,uuid='GPU-e87ace67-d816-41b2-5444-743c700186e8',allowed_pid=10,pids=[10],foreign_pids=[],container_id=cid,container_started='started',query_ok=True) for t in (1.,1.5,2.)]
    (gpu/'gpu_monitor.jsonl').write_text('\n'.join(json.dumps(x) for x in rows))
    v.check_monitor(rows,1.,2.)
    selected=dict(schema_version=1,attempt_id='attempt_1',attempt_manifest_sha=sha,run_sha=file_sha(gpu/'run.json'))
    save_json(owned,selected);save_json(tmp_path/'selected_attempt.json',selected)
    good=dict(path='/remote/attempt_1',exit_code=0,container_exit_code=0,container_id=cid,monitor_failed=False,attempt_status='SUCCEEDED')
    monkeypatch.setattr(v,'verify_source_preparation',lambda root:None)
    monkeypatch.setattr(v,'validate_run',lambda root:dict(integration_complete=True))
    monkeypatch.setattr(v,'verify_report',lambda root:None)
    save_json(gpu/'attempt.json',good)
    assert v.main(['--root',str(tmp_path)])==0
    for change in (dict(monitor_failed=True),dict(attempt_status='FAILED'),dict(container_exit_code=1),dict(container_id='b'*64)):
        save_json(gpu/'attempt.json',{**good,**change})
        assert v.main(['--root',str(tmp_path)])==1
    for field in ('monitor_failed','attempt_status','container_exit_code'):
        bad=dict(good);del bad[field];save_json(gpu/'attempt.json',bad)
        assert v.main(['--root',str(tmp_path)])==1

@pytest.mark.parametrize('integrity_bundle',['final_add'],indirect=True)
def test_final_add_bank_required_without_later_query(integrity_bundle,monkeypatch):
    import json
    from src.adaptive_kf import verify_real as v
    from src.adaptive_kf.real_core import file_sha,save_json
    root=integrity_bundle
    for scene in ('room','desk'):
        path=root/f'gpu/{scene}_trace/trace.json';trace=json.loads(path.read_text())
        assert trace['selected_indices']==[0,1,2,3,95] and trace['decisions'][95]['action']=='ADD'
        assert all(r['bank']=='bank_v004.npz' for r in trace['records'])
        v.verify_trace(root,scene,'unit-structure-fixture')
        bank=path.parent/'bank_v005.npz';original=bank.read_bytes();original_trace=path.read_bytes()
        for fault in ('missing','nan','inf','ids','version','binding','missing_hash'):
            try:
                if fault=='missing':bank.unlink()
                elif fault=='missing_hash':
                    t=json.loads(original_trace);del t['final_bank'];save_json(path,t)
                else:
                    with np.load(bank) as z:a={k:z[k] for k in z.files}
                    if fault in ('nan','inf'):a['derived'].flat[0]=float(fault)
                    elif fault=='ids':a['ids'][-1]='94'
                    elif fault=='version':a['map_version']=np.array(6)
                    else:a['scene_id']=np.array('wrong')
                    np.savez(bank,**a)
                    t=json.loads(original_trace);t['final_bank']['sha']=file_sha(bank);save_json(path,t)
                with pytest.raises((ValueError,FileNotFoundError)):v.verify_trace(root,scene,'unit-structure-fixture')
            finally:bank.write_bytes(original);path.write_bytes(original_trace)
