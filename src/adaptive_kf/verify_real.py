"""Fail-closed independent recomputation of real run artifacts (not authenticity)."""
import argparse,json
from pathlib import Path
from dataclasses import asdict,replace
import hashlib
import numpy as np
from src.adaptive_kf.real_core import file_sha,check_cell
from src.adaptive_kf.protocol import uniform_ids
from src.adaptive_kf.policy import Profile,PolicyConfig,Evidence
from src.adaptive_kf.audit import replay
from src.map_support.core import patch_support,fit_thresholds

DATASET_ROOT=Path('Z:/dataset/tum')
CALIBRATION_ROOT=Path('D:/AI_Workspace/paper2_f18_results')
OWNED_SELECTION=Path(__file__).resolve().parents[2]/'docs/adaptive_kf/SELECTED_ATTEMPT.json'

def check_file(path,expected):
    if file_sha(path)!=expected:raise ValueError(f'file hash mismatch: {path}')

def check_binding(record,scene,input_sha,attempt_sha):
    def scalar(x):return x.item() if isinstance(x,np.ndarray) else x
    if scalar(record['scene_id'])!=scene or scalar(record['input_manifest_sha'])!=input_sha or scalar(record['attempt_manifest_sha'])!=attempt_sha:raise ValueError('scene/input binding mismatch')

def check_monitor(rows,start,end):
    if not rows or rows[0]['time']>start or rows[-1]['time']<end:raise ValueError('unmonitored execution')
    times=np.array([r['time'] for r in rows])
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0) or np.any(np.diff(times)>2.):raise ValueError('monitoring gap')
    identities=set()
    for row in rows:
        if row['uuid']!='GPU-e87ace67-d816-41b2-5444-743c700186e8' or row.get('foreign_pids') or row.get('query_ok') is not True or set(row['pids'])-{row['allowed_pid']}:raise ValueError('invalid GPU monitoring')
        if start<=row['time']<=end:
            if row['allowed_pid']<=0 or not row.get('container_id') or not row.get('container_started'):raise ValueError('unknown GPU process owner')
            identities.add((row['container_id'],row['container_started'],row['allowed_pid']))
    if len(identities)!=1:raise ValueError('GPU PID identity changed')

def check_selection(adaptive,uniform):
    if len(adaptive)<4 or len(adaptive)>50 or list(adaptive)!=sorted(set(adaptive)) or list(adaptive[:4])!=[0,1,2,3] or adaptive[-1]>=96:raise ValueError('invalid adaptive selection')
    if list(uniform)!=uniform_ids(96,len(adaptive)):raise ValueError('uniform selection mismatch')

def check_query(query,bank,map_ids,expected_ids,expected_scores,return_details=False):
    if list(map_ids)!=list(expected_ids) or len(bank)!=len(map_ids):raise ValueError('bank membership mismatch')
    support=patch_support(query,bank,topk=3);scores=support['topk']
    if np.shape(expected_scores)!=scores.shape or not np.isfinite(expected_scores).all() or not np.allclose(scores,expected_scores,rtol=0,atol=1e-6):raise ValueError('keys/score mismatch')
    return support if return_details else scores

def bootstrap_edges(keys,high):
    edges=[]
    for a in range(len(keys)):
        for b in range(a):
            if np.mean(patch_support(keys[a],keys[b:b+1],topk=3)['topk']>=high)>=.15:edges.append((a,b))
    return edges

def connected(n,edges):
    seen={0}
    while True:
        previous=len(seen)
        for a,b in edges:
            if a in seen or b in seen:seen.update((a,b))
        if len(seen)==previous:return len(seen)==n

def check_summary(summary):
    expected={(b,m) for b in ('pi3','vggt') for m in ('full96','adaptive','uniform')}
    rows=summary.get('cells',[])
    if summary.get('phase')!='real' or len(rows)!=6 or {(r.get('mapper'),r.get('method')) for r in rows}!=expected:raise ValueError('incomplete experiment matrix')
    if any(r.get('n_pose')!=96 or r.get('n_render')!=12 or r.get('timing_valid') is not True for r in rows):raise ValueError('incomplete/invalid measurements')

def checked_array(value,shape,dtype,label):
    a=np.asarray(value)
    if a.shape!=tuple(shape) or a.dtype!=np.dtype(dtype) or not np.isfinite(a).all():raise ValueError(label+' shape/dtype/nonfinite')
    return a

def key_proof(record,n=None):
    a=np.asarray(record['keys'])
    rank=3 if n is None else 4
    if a.ndim!=rank or a.shape[-2]!=432 or a.shape[-1]<=0 or a.shape[-3]<=0 or (n is not None and a.shape[0]!=n):raise ValueError('key shape')
    checked_array(a,a.shape,np.float32,'key')
    for field in ('derived',) if n is None else ('derived','cache'):
        b=checked_array(record[field],a.shape,np.float32,field)
        if np.max(np.abs(a-b))>1e-6:raise ValueError('native key mismatch')
    return a

def hook_proof(proof):
    plain=checked_array(proof['plain'],(4,4,4),np.float32,'plain pose')
    hooked=checked_array(proof['hooked'],plain.shape,np.float32,'hooked pose')
    if np.max(np.abs(plain-hooked))>1e-6:raise ValueError('hook changes model')
    key_proof(dict(keys=proof['native'],derived=proof['derived'],cache=proof['cache']),4)

def selection_indices(trace):
    ids=trace['input_ids'];selected=trace['selected_ids']
    if len(ids)!=96 or len(set(ids))!=96 or len(selected)!=len(set(selected)):raise ValueError('selection identities')
    computed=[ids.index(fid) for fid in selected]
    stored=trace['selected_indices']
    if any(type(i) is not int for i in stored) or stored!=computed:raise ValueError('selected indices disagree with replay IDs')
    check_selection(computed,uniform_ids(96,len(computed)))
    return computed

def equal_record(actual,saved,label='record'):
    if isinstance(actual,dict):
        if not isinstance(saved,dict) or set(actual)!=set(saved):raise ValueError(label+' keys mismatch')
        for key in actual:equal_record(actual[key],saved[key],label+'.'+key)
    elif isinstance(actual,list):
        if not isinstance(saved,list) or len(actual)!=len(saved):raise ValueError(label+' length mismatch')
        for i,(a,b) in enumerate(zip(actual,saved)):equal_record(a,b,label+f'[{i}]')
    elif isinstance(actual,float):
        tol=1e-5 if 'lpips' in label else 1e-8 if 'ate_m' in label else 1e-6
        if type(saved) is not float or not np.isfinite(actual) or not np.isfinite(saved) or abs(actual-saved)>tol:raise ValueError(label+' value mismatch')
    elif type(actual)!=type(saved) or actual!=saved:raise ValueError(label+' mismatch')

def render_evidence(path,renders,masks):
    expected=checked_array(renders,(12,252,336,3),np.float32,'recomputed render')
    expected_mask=checked_array(masks,(12,252,336),np.bool_,'recomputed mask')
    with np.load(path) as saved:
        rgb=checked_array(saved['rgb'],expected.shape,np.float32,'stored render')
        mask=checked_array(saved['mask'],expected_mask.shape,np.bool_,'stored mask')
        if np.max(np.abs(rgb-expected))>1e-6 or not np.array_equal(mask,expected_mask):raise ValueError('render/mask mismatch')

def schema_check(value,schema):
    if isinstance(schema,dict):
        if type(value) is not dict or set(value)!=set(schema):raise ValueError('metric schema keys')
        for k in schema:schema_check(value[k],schema[k])
    elif isinstance(schema,tuple):
        child,length=schema
        if type(value) is not list or len(value)!=length:raise ValueError('metric schema length')
        for item in value:schema_check(item,child)
    elif schema=='psnr':
        if value is not None:schema_check(value,float)
    elif schema=='tracking':
        if type(value) is int and value==0:return
        schema_check(value,float)
    elif type(value) is not schema or (schema is float and not np.isfinite(value)):raise ValueError('metric schema type/nonfinite')

def metric_schema(value):
    per=dict(psnr_db='psnr',psnr_perfect=bool,mse=float,ssim=float,lpips=float,coverage=float)
    alignment=dict(scale=float,rotation=((float,3),3),translation=(float,3),source_singular=(float,3),target_singular=(float,3),normalized_residual=float)
    schema=dict(ate_m=float,psnr_db='psnr',psnr_perfect=bool,ssim=float,lpips=float,coverage=float,per_view=(per,12),alignment=alignment,n_kf=int,mapping_seconds=float,mapping_repeats=(float,3),tracking_seconds='tracking')
    schema_check(value,schema)
    for record in [value]+value['per_view']:
        if (record['psnr_db'] is None)!=record['psnr_perfect']:raise ValueError('PSNR null/flag mismatch')

def common_schema(value):
    method=dict(psnr_db='psnr',perfect=bool,valid=bool)
    row=dict(coverage=float,n_pixels=int,full96=method,adaptive=method,uniform=method)
    schema_check(value,dict(pi3=(row,12),vggt=(row,12)))
    for rows in value.values():
        for r in rows:
            for m in ('full96','adaptive','uniform'):
                x=r[m]
                if (x['psnr_db'] is None)!=(x['perfect'] or not x['valid']) or x['valid']!=(r['n_pixels']>0) or (not x['valid'] and x['perfect']):raise ValueError('common PSNR validity mismatch')


def verify_rebuild_banks(directory,trace,scene,input_sha,attempt_sha,attempt):
    expected={}
    for i,d in enumerate(trace['decisions']):
        if i==3 or d['action']=='ADD':expected[f"bank_v{d['map_version_after']:03}.npz"]=(d['map_version_after'],d['map_ids_after'])
    hashes={}
    references=[(r['bank'],r['bank_sha']) for r in trace['records']]
    if 'final_bank' in trace:
        final=trace['final_bank']
        if set(final)!={'path','sha'} or final['path']!=next(reversed(expected)):raise ValueError('final bank identity mismatch')
        references.append((final['path'],final['sha']))
    for name,sha in references:
        if name not in expected or (name in hashes and hashes[name]!=sha):raise ValueError('bank hash reference mismatch')
        hashes[name]=sha
    if set(hashes)!=set(expected):raise ValueError('missing rebuild bank hash')
    for name,(version,ids) in expected.items():
        path=directory/name;check_file(path,hashes[name])
        with np.load(path) as bank:
            check_binding(bank,scene,input_sha,attempt_sha)
            if bank['attempt_id'].item()!=attempt or bank['map_version'].item()!=version or bank['ids'].tolist()!=ids:raise ValueError('rebuild bank provenance mismatch')
            key_proof(bank,len(ids))

def verify_trace(root,scene,attempt):
    directory=root/'gpu'/f'{scene}_trace';trace=json.loads((directory/'trace.json').read_text());data=np.load(root/f'{scene}_input.npz');evaldata=np.load(root/f'{scene}_eval.npz')
    if trace.get('attempt_id')!=attempt or trace.get('schema_version')!=1:raise ValueError('trace attempt mismatch')
    input_sha=file_sha(root/f'{scene}_input.npz');attempt_sha=file_sha(root/'attempt_manifest.json');check_binding(trace,scene,input_sha,attempt_sha)
    if trace['config']!=asdict(PolicyConfig()) or trace['input_ids']!=data['ids'].tolist():raise ValueError('policy/input mismatch')
    p=dict(trace['profile']);p['grid']=tuple(p['grid']);profile=Profile(**p)
    calibration=json.loads((root/'profile.json').read_text())
    if profile.calibration_sha!=file_sha(root/'profile.json') or profile.grid!=(18,24) or profile.backbone!='pi3_l31' or profile.rope!='post':raise ValueError('profile identity mismatch')
    if (profile.low,profile.high)!=(calibration['thresholds']['low'],calibration['thresholds']['high']):raise ValueError('threshold mismatch')
    rows=[dict(frame_id=fid,ordinal=i,evidence=None) for i,fid in enumerate(trace['input_ids'])]
    if len(trace['records'])!=92:raise ValueError('incomplete query trace')
    initial_proof=np.load(directory/'bank_v004.npz');initial=key_proof(initial_proof,4);edges=bootstrap_edges(initial,profile.high)
    for row in trace['records']:
        i=row['ordinal'];q=directory/row['query'];b=directory/row['bank'];check_file(q,row['query_sha']);check_file(b,row['bank_sha'])
        query=np.load(q);bank=np.load(b)
        check_binding(query,scene,input_sha,attempt_sha);check_binding(bank,scene,input_sha,attempt_sha)
        if query['attempt_id'].item()!=attempt or bank['attempt_id'].item()!=attempt or bank['map_version'].item()!=row['map_version'] or query['ordinal'].item()!=i:raise ValueError('key provenance mismatch')
        if bank['ids'].tolist()!=row['map_ids'] or trace['input_ids'][i] in row['map_ids']:raise ValueError('bank IDs mismatch')
        key_proof(bank,len(row['map_ids']));key_proof(query)
        if query['keys'].shape!=bank['keys'].shape[1:]:raise ValueError('query/bank shape mismatch')
        support=check_query(query['keys'],bank['keys'],bank['ids'].tolist(),row['map_ids'],row['scores'],return_details=True)
        computed=support['topk'];scores=np.asarray(row['scores'])
        if not np.array_equal(computed>=profile.high,scores>=profile.high) or not np.array_equal(computed<=profile.low,scores<=profile.low):raise ValueError('score recomputation changed decision partition')
        if trace['decisions'][i]['action']=='ADD':
            for j in range(len(row['map_ids'])):
                if np.mean((scores>=profile.high)&(support['best_frame']==j))>=.15:edges.append((j,len(row['map_ids'])))
        frame_sha=hashlib.sha256(data['rgb'][i].tobytes()).hexdigest()
        if frame_sha!=row['frame_sha']:raise ValueError('frame bytes mismatch')
        rows[i]['evidence']=Evidence(trace['input_ids'][i],i,row['map_version'],tuple(row['map_ids']),replace(profile,frame_sha=frame_sha),tuple(float(v) for v in scores))
    replay(rows,PolicyConfig(),trace['decisions'],trace['selected_ids'],trace['input_ids'],evaldata['heldout_ids'].tolist(),expected_evidence_sha=trace['evidence_sha'])
    verify_rebuild_banks(directory,trace,scene,input_sha,attempt_sha,attempt)
    selection_indices(trace)
    check_selector_calls(trace)
    if any(not np.isfinite(c['seconds']) or c['seconds']<=0 for c in trace['calls']) or not np.isfinite(trace['wall_seconds']) or not np.isfinite(trace['score_seconds']) or trace['score_seconds']<0 or trace['wall_seconds']+1e-6<sum(c['seconds'] for c in trace['calls'])+trace['score_seconds']:raise ValueError('invalid selector cost accounting')
    if sorted(edges)!=sorted(map(tuple,trace['edges'])) or connected(len(trace['selected_ids']),edges)!=trace['graph_connected'] or (4<len(trace['selected_ids'])<96)!=trace['nondegenerate']:raise ValueError('graph diagnostic mismatch')
    proof=np.load(root/'gpu'/f'{scene}_hook.npz')
    check_binding(proof,scene,input_sha,attempt_sha)
    if proof['attempt_id'].item()!=attempt:raise ValueError('hook attempt mismatch')
    hook_proof(proof)
    return trace

def validate_run(root):
    root=Path(root)
    # Reject fixtures before any expensive dependency/model loading.
    path=root/'gpu/run.json' if (root/'gpu/run.json').exists() else root/'run.json'
    run=json.loads(path.read_text())
    if run.get('phase')!='real' or run.get('complete') is not True or len(run.get('cells',[]))!=6 or run.get('schema_version')!=1 or not run.get('attempt_id'):raise ValueError('real complete run required')
    check_file(root/'attempt_manifest.json',run['attempt_manifest_sha']);sealed=json.loads((root/'attempt_manifest.json').read_text())
    for name,sha in sealed['files'].items():check_file(root/name,sha)
    check_required_inputs(root,sealed,run)
    if run['code']!=sealed['code'] or any(run.get(k)!=value for k,value in sealed['models'].items()):raise ValueError('sealed source/model mismatch')
    inputs=json.loads((root/'inputs.json').read_text());check_file(root/'profile.json',inputs['profile_sha'])
    profile=json.loads((root/'profile.json').read_text());check_file(root/'calibration.npz',profile['calibration_sha']);a=np.load(root/'calibration.npz')
    if fit_thresholds(a['scores'].ravel(),a['labels'].ravel())!=profile['thresholds']:raise ValueError('calibration mismatch')
    required_origin={'tum_cabinet_scores.npz','tum_cabinet_labels.npz','tum_cabinet_run.json','manifest.json'}
    if set(profile.get('origin',{}))!=required_origin:raise ValueError('missing calibration provenance')
    for name,sha in profile['origin'].items():check_file(CALIBRATION_ROOT/name,sha)
    if not np.array_equal(a['scores'],np.load(CALIBRATION_ROOT/'tum_cabinet_scores.npz')['cache_post_topk']) or not np.array_equal(a['labels'].ravel(),np.load(CALIBRATION_ROOT/'tum_cabinet_labels.npz')['labels'].ravel()):raise ValueError('calibration source mismatch')
    manifest=json.loads((CALIBRATION_ROOT/'manifest.json').read_text());cabinet=next(x for x in manifest['scenes'] if x['scene']=='tum_cabinet')
    if cabinet['role']!='calibration' or any(set(cabinet['source_rgb_sha256'])&set(spec['source_rgb_sha']) for spec in inputs['scenes'].values()):raise ValueError('calibration overlap/role mismatch')
    for scene,spec in inputs['scenes'].items():
        check_file(root/f'{scene}_input.npz',spec['input_sha']);check_file(root/f'{scene}_eval.npz',spec['eval_sha'])
    codebase=Path(__file__).resolve().parents[1]
    check_code(codebase,run['code'])
    for name,sha in run['inputs'].items():check_file(root/name,sha)
    traces={s:verify_trace(root,s,run['attempt_id']) for s in ('room','desk')};selected=selection_indices(traces['desk'])
    monitor=[json.loads(line) for line in (root/'gpu/gpu_monitor.jsonl').read_text().splitlines() if line.strip()]
    check_monitor(monitor,run['gpu_start_epoch'],run['gpu_end_epoch'])
    from src.adaptive_kf.evaluate_real import metric_model,evaluate_cell,compare_all,common_coverage
    result=json.loads((root/'results.json').read_text());model=metric_model();summary=[];fresh_metrics={}
    for meta in run['cells']:
        check_file(root/'gpu'/meta['path'],meta['sha']);raw=np.load(root/'gpu'/meta['path']);check_cell(raw)
        if raw['points'].shape!=(len(raw['kf_indices']),252,336,3) or raw['points'].dtype!=np.float32:raise ValueError('pointmap resolution/dtype mismatch')
        if meta['mapper']=='vggt' and 'intrinsics' not in raw:raise ValueError('predicted intrinsics missing')
        check_binding(meta,'desk',inputs['scenes']['desk']['input_sha'],run['attempt_manifest_sha']);check_binding(raw,'desk',inputs['scenes']['desk']['input_sha'],run['attempt_manifest_sha'])
        if meta.get('attempt_id')!=run['attempt_id'] or raw['attempt_id'].item()!=run['attempt_id'] or raw['mapper'].item()!=meta['mapper'] or raw['method'].item()!=meta['method'] or raw['repeat'].item()!=2:raise ValueError('cell attempt/repeat mismatch')
        indices=raw['kf_indices'].tolist();method=meta['method'];key=meta['mapper']+'_'+method
        expected=list(range(96)) if method=='full96' else selected if method=='adaptive' else uniform_ids(96,len(selected))
        if indices!=expected:raise ValueError('mapping selected IDs mismatch')
        check_call_evidence(meta,raw,inputs['scenes']['desk']['input_ids'])
        if meta['mapper']=='pi3' and (not meta['cache_before_sha'] or meta['cache_before_sha']!=meta['cache_after_sha'] or not np.isfinite(meta['query_order_max_diff']) or not 0<=meta['query_order_max_diff']<=1e-6):raise ValueError('KF cache/query order mismatch')
        check_selection(selected,uniform_ids(96,len(selected)))
        fresh,renders,masks=evaluate_cell(root,meta,model,save=False,return_masks=True);saved=result['metrics'][key]
        fresh_metrics[key]=fresh
        metric_schema(fresh);metric_schema(saved)
        equal_record(fresh,saved,key)
        render_evidence(root/f'{key}_renders.npz',renders,masks)
        summary.append(dict(mapper=meta['mapper'],method=method,n_pose=96,n_render=12,timing_valid=True,quality_pass=False))
    check_summary(dict(phase='real',cells=summary))
    fresh_common=common_coverage(root);saved_common=result['common_coverage_diagnostic']
    common_schema(fresh_common);common_schema(saved_common)
    equal_record(fresh_common,saved_common,'common_coverage')
    comparisons=compare_all(root,fresh_metrics,inputs,traces['desk'])
    if comparisons!=result['comparisons']:raise ValueError('quality/speed decisions mismatch')
    overall=comparisons['pi3_adaptive']['research_success']
    if overall!=result['overall_research_success']:raise ValueError('overall research decision mismatch')
    return dict(integration_complete=True,n_cells=6,provenance_consistency=True,physical_authenticity_verified=False)

def check_required_inputs(root,sealed,run):
    required={'inputs.json','profile.json','calibration.npz','room_input.npz','room_eval.npz','desk_input.npz','desk_eval.npz','model_preflight.json'}
    if not required.issubset(sealed.get('files',{})):raise ValueError('missing required sealed inputs')
    models=sealed.get('models',{})
    if set(models)!={'pi3_source','vggt_source','pi3_weights','vggt_weights'} or any(not models[k] for k in models):raise ValueError('missing model provenance')
    if not sealed.get('code') or 'adaptive_kf/run_real_gpu0.py' not in sealed['code']:raise ValueError('missing code provenance')
    inputs=json.loads((root/'inputs.json').read_text())
    if set(inputs['scenes'])!={'room','desk'}:raise ValueError('invalid input scenes')
    for scene,spec in inputs['scenes'].items():
        a=np.load(root/f'{scene}_input.npz');b=np.load(root/f'{scene}_eval.npz')
        if a['rgb'].shape!=(96,252,336,3) or a['rgb'].dtype!=np.uint8 or a['ids'].tolist()!=spec['input_ids']:raise ValueError('invalid RGB inputs')
        if b['heldout_rgb'].shape!=(12,252,336,3) or b['heldout_rgb'].dtype!=np.uint8 or b['poses'].shape!=(96,4,4) or b['heldout_poses'].shape!=(12,4,4) or b['intrinsics'].shape!=(3,3):raise ValueError('invalid GT/K schema')
        if not all(np.isfinite(b[k]).all() for k in ('poses','heldout_poses','intrinsics')) or b['intrinsics'][0,0]<=0 or b['intrinsics'][1,1]<=0:raise ValueError('invalid GT/K values')
        if b['heldout_ids'].tolist()!=spec['heldout_ids'] or len(set(spec['input_ids']+spec['heldout_ids']))!=108:raise ValueError('invalid split identities')
        hashes=spec.get('source_rgb_sha',[])
        if len(hashes)!=108 or any(len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in hashes) or set(hashes[:96])&set(hashes[96:]):raise ValueError('missing/overlapping RGB provenance')
        if len(spec.get('source_indices',[]))!=108 or len(set(spec['source_indices']))!=108:raise ValueError('missing source indices')
        folder=DATASET_ROOT/spec['folder']
        from src.real_scenes.tum_io import _read_tum_list
        _,records=_read_tum_list(folder/'rgb.txt')
        for index,sha in zip(spec['source_indices'],hashes):check_file(folder/records[index][0],sha)

def check_selector_calls(trace):
    expected=[]
    for i,d in enumerate(trace['decisions']):
        if i>=4:expected.append(dict(role='selector_query',ordinal=i,input_ids=[trace['input_ids'][i]],map_ids=d['map_ids_before']))
        if i==3 or d['action']=='ADD':expected.append(dict(role='selector_rebuild',input_ids=d['map_ids_after'],map_version=d['map_version_after']))
    actual=[{k:v for k,v in c.items() if k!='seconds'} for c in trace['calls']]
    if actual!=expected:raise ValueError('selector call sequence/identity mismatch')

def check_call_evidence(meta,raw,input_ids):
    calls=meta.get('calls',[]);mapping=[c for c in calls if c['role']=='mapping'];tracking=[c for c in calls if c['role']=='tracking']
    indices=raw['kf_indices'].tolist();ids=[input_ids[i] for i in indices];queries=[i for i in range(96) if i not in indices]
    expected=[dict(role='mapping',repeat=i,input_ids=ids) for i in range(3)]+[dict(role='tracking',query=i,input_ids=ids+[input_ids[i]] if meta['mapper']=='vggt' else [input_ids[i]]) for i in queries]
    if [{k:v for k,v in c.items() if k!='seconds'} for c in calls]!=expected:raise ValueError('mapping/tracking call sequence mismatch')
    if len(calls)!=3+len(queries) or [c['repeat'] for c in mapping]!=[0,1,2] or any(c['input_ids']!=ids for c in mapping):raise ValueError('mapping call evidence mismatch')
    if not np.array_equal([c['seconds'] for c in mapping],raw['mapping_seconds']) or any(not np.isfinite(c['seconds']) or c['seconds']<=0 for c in calls):raise ValueError('call timing mismatch')
    if [c['query'] for c in tracking]!=queries or any(c['input_ids']!=(ids+[input_ids[c['query']]] if meta['mapper']=='vggt' else [input_ids[c['query']]]) for c in tracking):raise ValueError('tracking call evidence mismatch')
    if abs(meta['tracking_seconds']-sum(c['seconds'] for c in tracking))>1e-8:raise ValueError('tracking total mismatch')
    if meta['mapper']=='pi3':
        for key in ('cache_before_sha','cache_after_sha'):
            value=meta.get(key,'')
            if len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('invalid cache hash')
        if meta['cache_ids']!=ids or meta['cache_query_checks']!=len(queries) or meta['cache_signature_before']!=meta['cache_signature_after']:raise ValueError('cache stability evidence mismatch')

def check_code(codebase,hashes):
    codebase=Path(codebase)
    expected={str(p.relative_to(codebase)).replace('\\','/') for p in codebase.rglob('*.py')}
    if set(hashes)!=expected:raise ValueError('incomplete code provenance')
    for name,sha in hashes.items():check_file(codebase/name,sha)

def check_prepared(root,prepared):
    names=('inputs.json','profile.json','calibration.npz','room_input.npz','room_eval.npz','desk_input.npz','desk_eval.npz')
    for name in names:check_file(Path(root)/name,file_sha(Path(prepared)/name))

def verify_source_preparation(root):
    import tempfile
    from src.adaptive_kf.prepare_real import prepare
    with tempfile.TemporaryDirectory(prefix='f20_reprepare_',dir='D:/AI_Workspace/temp') as temp:
        prepare(temp)
        check_prepared(root,temp)

def check_selected_attempt(root):
    root=Path(root)
    selected=json.loads((root/'selected_attempt.json').read_text())
    owned=json.loads(OWNED_SELECTION.read_text())
    if not isinstance(selected,dict) or set(selected)!={'schema_version','attempt_id','attempt_manifest_sha','run_sha'} or selected!=owned or selected['schema_version']!=1:raise ValueError('ambiguous/changed attempt selection')
    check_file(root/'gpu/run.json',selected['run_sha']);check_file(root/'attempt_manifest.json',selected['attempt_manifest_sha'])
    run=json.loads((root/'gpu/run.json').read_text());attempt=json.loads((root/'gpu/attempt.json').read_text())
    if attempt.get('monitor_failed') is not False or attempt.get('attempt_status')!='SUCCEEDED' or type(attempt.get('exit_code')) is not int or attempt['exit_code']!=0:raise ValueError('selected attempt failed or monitor status missing')
    cid=attempt.get('container_id','')
    if type(attempt.get('container_exit_code')) is not int or attempt['container_exit_code']!=0 or len(cid)!=64 or any(c not in '0123456789abcdef' for c in cid):raise ValueError('invalid selected container status')
    monitor=[json.loads(line) for line in (root/'gpu/gpu_monitor.jsonl').read_text().splitlines() if line.strip()]
    if not monitor or any(row.get('container_id')!=cid for row in monitor):raise ValueError('selected container/monitor mismatch')
    if run['attempt_id']!=selected['attempt_id'] or run['attempt_manifest_sha']!=selected['attempt_manifest_sha'] or Path(attempt['path']).name!=selected['attempt_id']:raise ValueError('selected attempt identity mismatch')
    return selected

def verify_report(root):
    from src.adaptive_kf.evaluate_real import report_diagnostics
    root=Path(root)
    run=json.loads((root/'gpu/run.json').read_text());trace=json.loads((root/'gpu/desk_trace/trace.json').read_text())
    report=json.loads((root/'results.json').read_text())
    fresh=report_diagnostics(root,run,trace)
    if set(report)!=set(fresh)|{'metrics','comparisons','overall_research_success','common_coverage_diagnostic'}:raise ValueError('required report fields mismatch')
    for key,value in fresh.items():equal_record(value,report[key],key)

def main(argv=None):
    import sys
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args(argv)
    try:
        verify_source_preparation(args.root)
        selected=check_selected_attempt(args.root)
        result=validate_run(args.root)
        verify_report(args.root)
        result['selected_attempt']=selected
    except Exception as exc:
        print(json.dumps(dict(integration_complete=False,error=str(exc))),file=sys.stderr)
        return 1
    print(json.dumps(result,indent=2))
    return 0

if __name__=='__main__':raise SystemExit(main())
