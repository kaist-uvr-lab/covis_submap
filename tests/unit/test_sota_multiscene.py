import numpy as np
import pytest
from src.sota_multiscene.protocol import w2c_to_c2w, parse_colmap_images, validate_launch, GPU0_UUID


def test_w2c_inverse_rotation_translation():
    ext = np.array([[[0., -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3]]])
    c2w = w2c_to_c2w(ext)
    w2c = np.eye(4); w2c[:3] = ext[0]
    np.testing.assert_allclose(w2c @ c2w[0], np.eye(4), atol=1e-10)


def test_colmap_order_reconciled_by_filename(tmp_path):
    p = tmp_path / 'images.txt'
    p.write_text('# header\n2 1 0 0 0 2 0 0 1 b.png\n0 0 -1\n1 1 0 0 0 1 0 0 1 a.jpg\n\n')
    ids, poses = parse_colmap_images(p, ['a', 'b'])
    assert ids == ['a', 'b']
    np.testing.assert_allclose(poses[:, 0, 3], [-1, -2])


def test_colmap_rejects_missing_and_duplicate(tmp_path):
    p = tmp_path / 'images.txt'
    p.write_text('1 1 0 0 0 0 0 0 1 a.jpg\n\n2 1 0 0 0 0 0 0 1 a.png\n\n')
    with pytest.raises(ValueError): parse_colmap_images(p, ['a', 'b'])


def test_live_source_even_readonly_not_mounted():
    with pytest.raises(ValueError):
        validate_launch(GPU0_UUID, [('/home/jeonjw/inference_hub/thirdparty/kv_tracker', '/model-src', 'ro')])


def test_measured_artifacts_match_raw_poses_and_manifests():
    """Promotion requires real run records, not only synthetic evaluator tests."""
    import json, hashlib
    from pathlib import Path
    from src.sota_multiscene.protocol import evaluate_full96, assert_result
    base=Path('D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f17_sota_multiscene')
    rows=json.loads((base/'results/f17_results.json').read_text())
    scenes=['apart2','tum_longoffice','scannet_scene0025_00']
    methods=['vggt_joint','ours_vggt','pi3_joint','ours_pi3','svggt','merg3r_pi3']
    assert {(r['scene'],r['method']) for r in rows} == {(s,m) for s in scenes for m in methods}
    assert len(rows)==18
    for row in rows:
        assert_result(row)
        manifest=base/'results'/row['scene']/'manifest.json'
        assert hashlib.sha256(manifest.read_bytes()).hexdigest()==row['manifest_sha256']
        if row['status']!='measured':
            assert row.get('reason');continue
        prediction=Path(row['prediction'])
        run=prediction.parent
        context=json.loads((run/'run.json').read_text())
        assert row['run_id']==context['run_id']
        registry=base/'results/provenance_runs'/(context['provenance_fingerprint']+'.json')
        provenance=json.loads((registry if registry.exists() else base/'results/provenance.json').read_text())
        fingerprint=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
        assert row['provenance_fingerprint']==context['provenance_fingerprint']==fingerprint
        from src.sota_multiscene.lifecycle import verify_output
        if row['method']=='merg3r_pi3':verify_output(run,'merg3r_colmap',run/'native/colmap/images.txt')
        else:verify_output(run,row['method'],prediction)
        assert hashlib.sha256(prediction.read_bytes()).hexdigest()==row['prediction_sha256']
        gtpath=base/'evaluation_gt'/(row['scene']+'.npz')
        assert hashlib.sha256(gtpath.read_bytes()).hexdigest()==row['gt_sha256']
        with np.load(prediction) as p,np.load(gtpath) as gt:
            result=evaluate_full96(p['ids'].tolist(),p['c2w'],gt['keys'].tolist(),gt['c2w_poses'])
        assert result['ate_rmse_cm']==pytest.approx(row['ate_rmse_cm'],abs=1e-9)
    # At least backbone comparisons must have produced measured poses in each scene.
    for scene in scenes:
        for method in ['vggt_joint','ours_vggt','pi3_joint','ours_pi3']:
            assert next(r for r in rows if r['scene']==scene and r['method']==method)['status']=='measured'


def test_interrupted_run_without_job_is_archived(tmp_path):
    from src.sota_multiscene.lifecycle import prepare_output
    out=tmp_path/'method';out.mkdir();(out/'old.npz').write_bytes(b'stale')
    context,resumed=prepare_output(out,'source1','images1')
    assert resumed is None and context['run_id']
    assert not (out/'old.npz').exists()
    assert len(list(tmp_path.glob('method_previous_*/old.npz')))==1


def test_same_head_dirty_source_changes_fingerprint(tmp_path):
    from src.sota_multiscene.lifecycle import hash_source_tree
    (tmp_path/'model.py').write_text('a=1')
    before=hash_source_tree(tmp_path)
    (tmp_path/'model.py').write_text('a=2')
    assert hash_source_tree(tmp_path)!=before
    before=hash_source_tree(tmp_path)
    (tmp_path/'new.py').write_text('b=3')
    assert hash_source_tree(tmp_path)!=before


def test_missing_required_scene_fails(tmp_path):
    from src.sota_multiscene.lifecycle import require_scenes
    (tmp_path/'apart2').mkdir()
    with pytest.raises(FileNotFoundError):require_scenes(tmp_path)


def test_prediction_bound_to_run_and_bytes(tmp_path):
    from src.sota_multiscene.lifecycle import prepare_output,record_output,verify_output
    context,_=prepare_output(tmp_path/'job','source','images')
    out=tmp_path/'job';p=out/'joint.npz';p.write_bytes(b'current')
    record_output(out,'joint',p)
    assert verify_output(out,'joint',p)['run_id']==context['run_id']
    p.write_bytes(b'stale')
    with pytest.raises(ValueError):verify_output(out,'joint',p)


def test_resume_invalidates_changed_source_and_run_identity(tmp_path):
    import json,hashlib
    from src.sota_multiscene.lifecycle import prepare_output,record_output,verify_output
    out=tmp_path/'job'
    mh=hashlib.sha256(b'{}').hexdigest()
    context,_=prepare_output(out,'source1',mh)
    (out/'manifest.json').write_bytes(b'{}')
    (out/'inference.json').write_text(json.dumps({'joint':{'seconds':1.,'peak_vram_mib':2.}}))
    pred=out/'joint.npz';pred.write_bytes(b'valid')
    record_output(out,'joint',pred)
    (out/'job.json').write_text(json.dumps(dict(context,exit_code=0)))
    reused,job=prepare_output(out,'source1',mh)
    assert job is not None and reused['run_id']==context['run_id']
    replacement,job=prepare_output(out,'source2',mh)
    assert job is None and replacement['run_id']!=context['run_id']
    assert not pred.exists()
    pred.write_bytes(b'new');record_output(out,'joint',pred)
    wrong=dict(replacement,run_id='unrelated')
    (out/'run.json').write_text(json.dumps(wrong))
    with pytest.raises(ValueError):verify_output(out,'joint',pred)


def test_resume_requires_all_method_outputs(tmp_path):
    import json
    from src.sota_multiscene.lifecycle import prepare_output,record_output
    out=tmp_path/'job'
    context,_=prepare_output(out,'source','images',required_outputs=['joint','ours'])
    p=out/'joint.npz';p.write_bytes(b'joint');record_output(out,'joint',p)
    (out/'job.json').write_text(json.dumps(dict(context,exit_code=0)))
    new,job=prepare_output(out,'source','images',required_outputs=['joint','ours'])
    assert job is None and new['run_id']!=context['run_id']
    assert not p.exists()


@pytest.mark.parametrize('filename,bad', [('inference.json','{broken'),('job.json','{broken'),('job.json','[]'),('run.json','[]'),('outputs.json','[]'),('inference.json','[]'),('outputs.json','{"vggt_joint":[],"ours_vggt":[]}')])
def test_corrupt_metadata_emits_failed_rows_and_continues(monkeypatch,filename,bad):
    import json,sys
    from pathlib import Path
    from src.sota_multiscene import evaluate_results
    base=Path('D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f17_sota_multiscene')
    root=base/'results'
    original_read=Path.read_text
    captured={}
    def read(path,*args,**kwargs):
        if path==root/'apart2/vggt'/filename:return bad
        return original_read(path,*args,**kwargs)
    def write(path,data,*args,**kwargs):
        assert path==root/'f17_results.json'
        captured['rows']=json.loads(data)
    monkeypatch.setattr(Path,'read_text',read)
    monkeypatch.setattr(Path,'write_text',write)
    # Existing evaluated MERG3R NPZs are read without rewriting real artifacts.
    monkeypatch.setattr(evaluate_results.np,'savez_compressed',lambda *a,**k:None)
    monkeypatch.setattr(sys,'argv',['evaluate','--results',str(root),'--gt',str(base/'evaluation_gt')])
    evaluate_results.main()
    assert len(captured['rows'])==18
    failed=[r for r in captured['rows'] if r['status']=='failed']
    assert len(failed)==2
    assert all('ate_rmse_cm' not in r and r.get('reason') for r in failed)
    assert sum(r['status']=='measured' for r in captured['rows'])==16


def test_real_room_auxiliary_and_performance_metadata():
    import json
    from pathlib import Path
    rows=json.loads(Path('D:/AI_Workspace/inference_orchestrator/artifacts/paper2_covis_submap_20261209/f17_sota_multiscene/results/f17_results.json').read_text())
    for row in rows:
        if row['status']!='measured':continue
        perf=row['performance']
        assert np.isfinite(perf['seconds']) and perf['seconds']>0
        assert np.isfinite(perf['peak_vram_mib']) and perf['peak_vram_mib']>0
        assert perf['scope']
        aux=row['room_auxiliary']
        if row['scene']=='apart2':
            assert aux['status']=='measured'
            assert sum(v['n'] for v in aux['per_room_under_global_sim3'].values())==96
            rel=aux['inter_room_relative_error']
            for key in ['rel_rot_deg','rel_centroid_shift_m','rel_scale_ratio']:
                assert np.isfinite(rel[key])
        else:
            assert aux['status']=='not_applicable' and aux['reason']


@pytest.mark.parametrize('damage',['missing','broken','missing_entry','negative','manifest_changed','not_object'])
def test_resume_rejects_invalid_required_metadata(tmp_path,damage):
    import json,hashlib
    from src.sota_multiscene.lifecycle import prepare_output,record_output
    out=tmp_path/'job';manifest=b'{}';mh=hashlib.sha256(manifest).hexdigest()
    context,_=prepare_output(out,'source',mh,required_outputs=['joint'])
    (out/'manifest.json').write_bytes(manifest)
    p=out/'joint.npz';p.write_bytes(b'current');record_output(out,'joint',p)
    (out/'job.json').write_text(json.dumps(dict(context,exit_code=0)))
    meta=out/'inference.json';meta.write_text(json.dumps({'joint':{'seconds':1.,'peak_vram_mib':2.}}))
    if damage=='missing':meta.unlink()
    elif damage=='broken':meta.write_text('{broken')
    elif damage=='missing_entry':meta.write_text('{}')
    elif damage=='negative':meta.write_text(json.dumps({'joint':{'seconds':-1.,'peak_vram_mib':2.}}))
    elif damage=='not_object':meta.write_text('[]')
    else:(out/'manifest.json').write_text('{"changed":true}')
    new,job=prepare_output(out,'source',mh,required_outputs=['joint'])
    assert job is None and new['run_id']!=context['run_id']
    assert not p.exists()


def test_collapsed_room_preserves_global_ate_and_global_room_ates():
    from src.sota_multiscene.protocol import evaluate_full96,room_auxiliary
    ids=[f'f{i:03d}' for i in range(96)]
    gt=np.repeat(np.eye(4)[None],96,axis=0)
    gt[:,:3,3]=np.random.default_rng(73).normal(size=(96,3))
    pred=gt.copy();pred[:48,:3,3]=0
    primary=evaluate_full96(ids,pred,ids,gt)
    assert np.isfinite(primary['ate_rmse_cm']) and primary['ate_rmse_cm']>0
    auxiliary=room_auxiliary(pred,gt,['living']*48+['dining']*48,primary)
    assert auxiliary['status']=='partial'
    assert sum(v['n'] for v in auxiliary['per_room_under_global_sim3'].values())==96
    assert all(np.isfinite(v['rmse_m']) for v in auxiliary['per_room_under_global_sim3'].values())
    relative=auxiliary['inter_room_relative_error']
    assert relative['status']=='unavailable' and relative['reason']
    assert primary['n_frames']==96 and primary['alignment']=='single_global_sim3'
