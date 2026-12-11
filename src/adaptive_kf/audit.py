"""Logical audits only. Supplied measurements do not prove research provenance."""
from dataclasses import asdict
import math
import hashlib
import json
import numpy as np
from .policy import State, observe, integer, real, sha

TOLERANCES={'ate_abs_m':.01,'ate_rel':.1,'psnr_drop':.5,'ssim_drop':.01,'lpips_rise':.02}

def _same(a,b):
    if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(_same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return isinstance(b,(list,tuple)) and len(a)==len(b) and all(_same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return real(b) and abs(a-b)<=1e-12
    if integer(a) and integer(b):return int(a)==int(b)
    return type(a)==type(b) and a==b

def evidence_digest(rows):
    """Local declaration digest, not producer authentication. Nonfinite has explicit JSON tokens."""
    def encode(x):
        if hasattr(x,'__dataclass_fields__'):return asdict(x)
        if isinstance(x,(np.integer,np.floating)):return x.item()
        raise TypeError('unsupported evidence object')
    return hashlib.sha256(json.dumps(rows,default=encode,sort_keys=True,separators=(',',':'),allow_nan=True).encode('utf-8')).hexdigest()

def replay(evidence_rows,config,expected_decisions,expected_kf_ids,input_ids,heldout_ids,*,expected_evidence_sha):
    if not sha(expected_evidence_sha) or evidence_digest(evidence_rows)!=expected_evidence_sha:raise ValueError('declared evidence digest mismatch')
    if not all(isinstance(x,str) and x for x in list(input_ids)+list(heldout_ids)):raise ValueError('invalid frame identity')
    if not input_ids or len(set(input_ids))!=len(input_ids) or len(set(heldout_ids))!=len(heldout_ids) or set(input_ids)&set(heldout_ids):raise ValueError('invalid input/heldout identities')
    if not all(isinstance(x,str) and x for x in list(input_ids)+list(heldout_ids)):raise ValueError('invalid frame identity')
    if len(evidence_rows)!=len(input_ids) or len(expected_decisions)!=len(input_ids):raise ValueError('incomplete trace')
    state=State(); mode=None; profiles=None
    for ordinal,(row,expected,frame_id) in enumerate(zip(evidence_rows,expected_decisions,input_ids)):
        if not isinstance(row,dict) or set(row)!={'frame_id','ordinal','evidence'} or row['frame_id']!=frame_id or row['ordinal']!=ordinal:raise ValueError('trace order/schema mismatch')
        if ordinal>=4:
            current_mode='consensus' if isinstance(row['evidence'],tuple) else 'single'
            if mode is not None and mode!=current_mode:raise ValueError('mixed evidence modes')
            mode=current_mode
            sources=row['evidence'] if current_mode=='consensus' else (row['evidence'],)
            current={}
            for source in sources:
                p=asdict(source.profile);p.pop('frame_sha');current[source.profile.backbone]=p
            if profiles is not None and current!=profiles:raise ValueError('stream profile changed')
            profiles=current
        state,decision=observe(state,frame_id,ordinal,row['evidence'],config)
        if not _same(asdict(decision),expected):raise ValueError('decision replay mismatch')
    if list(state.selected_ids)!=list(expected_kf_ids):raise ValueError('final mapping IDs mismatch')
    return {'selected_ids':list(state.selected_ids),'decisions_verified':True,'provenance_verified':False,'research_certified':False}

def _measurement_valid(m):
    required={'split_sha','input_ids','holdout_ids','backbone','renderer_sha','map_version','n_kf','mapping_seconds','n_pose_expected','n_pose_valid','n_render_expected','n_render_valid','ate_m','psnr_db','psnr_perfect','ssim','lpips'}
    if not isinstance(m,dict) or not required<=set(m):return False
    if m.get('ate_alignment')!='single_global_sim3':return False
    if not isinstance(m.get('timing_scope'),str) or not m['timing_scope'].strip():return False
    if not sha(m['split_sha']) or not sha(m['renderer_sha']) or m['backbone'] not in ('pi3','vggt'):return False
    if not integer(m['map_version'],1) or not integer(m['n_kf'],4) or m['n_kf']>96:return False
    for key in ('input_ids','holdout_ids'):
        if not isinstance(m[key],(tuple,list)) or not m[key] or not all(isinstance(x,str) and x for x in m[key]) or len(set(m[key]))!=len(m[key]):return False
    if m['n_kf']>len(m['input_ids']):return False
    for key,n in [('n_pose_expected',len(m['input_ids'])),('n_pose_valid',len(m['input_ids'])),('n_render_expected',len(m['holdout_ids'])),('n_render_valid',len(m['holdout_ids']))]:
        if not integer(m[key]) or m[key]!=n:return False
    if set(m['input_ids'])&set(m['holdout_ids']):return False
    if not all(real(m[k]) for k in ('mapping_seconds','ate_m','ssim','lpips')):return False
    if m['mapping_seconds']<=0 or m['ate_m']<0 or m['lpips']<0 or not -1<=m['ssim']<=1:return False
    if type(m['psnr_perfect']) is not bool:return False
    return m['psnr_db'] is None if m['psnr_perfect'] else real(m['psnr_db'])

def quality_gate(reference,candidate,tolerance=None):
    if tolerance is not None and not isinstance(tolerance,dict):raise ValueError('tolerances must be a dictionary')
    tol=dict(TOLERANCES if tolerance is None else tolerance)
    if set(tol)!=set(TOLERANCES) or not all(real(v) and v>=0 for v in tol.values()):raise ValueError('invalid tolerances')
    out={'quality_status':'INCOMPLETE','efficiency_status':'UNAVAILABLE','numeric_success':False,'provenance_verified':False,'research_certified':False}
    if not _measurement_valid(reference) or not _measurement_valid(candidate):return out
    if reference['n_kf']!=len(reference['input_ids']):return out
    for k in ('split_sha','input_ids','holdout_ids','backbone','renderer_sha','ate_alignment','timing_scope'):
        if not _same(reference[k],candidate[k]):return out
    rp=math.inf if reference['psnr_perfect'] else reference['psnr_db']
    cp=math.inf if candidate['psnr_perfect'] else candidate['psnr_db']
    checks={'ate':candidate['ate_m']<=reference['ate_m']+max(tol['ate_abs_m'],tol['ate_rel']*reference['ate_m']),
            'psnr':cp>=rp-tol['psnr_drop'],'ssim':candidate['ssim']>=reference['ssim']-tol['ssim_drop'],
            'lpips':candidate['lpips']<=reference['lpips']+tol['lpips_rise']}
    fewer=candidate['n_kf']<reference['n_kf'];faster=candidate['mapping_seconds']<reference['mapping_seconds']
    passed=all(checks.values())
    out.update(quality_status='PASS' if passed else 'FAIL',efficiency_status='PASS' if fewer and faster else 'FAIL',
               numeric_success=bool(passed and fewer and faster),checks=checks,fewer_kfs=fewer,faster_mapping=faster)
    return out

def quality_gate_f20(reference,candidate,tolerance=None):
    """Strict 96 input / 12 held-out protocol entry; still no provenance certification."""
    result=quality_gate(reference,candidate,tolerance)
    if result['quality_status']!='INCOMPLETE' and (len(reference['input_ids'])!=96 or len(reference['holdout_ids'])!=12):
        return dict(quality_status='INCOMPLETE',efficiency_status='UNAVAILABLE',numeric_success=False,provenance_verified=False,research_certified=False)
    return result
