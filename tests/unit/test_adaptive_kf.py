import json
from dataclasses import replace, asdict
from pathlib import Path
import numpy as np
import pytest
from src.adaptive_kf.policy import Profile, PolicyConfig, State, Evidence, observe, summarize, consensus, PRIORITY
from src.adaptive_kf.protocol import make_split, uniform_ids
from src.adaptive_kf.audit import quality_gate, TOLERANCES

SHA='a'*64
def profile(backbone='pi3_l31',grid=(2,2)):
    return Profile(backbone=backbone,layer=31 if backbone=='pi3_l31' else 22,rope='post',grid=grid,low=.2,high=.8,preprocess_sha=SHA,checkpoint_sha=SHA,calibration_sha=SHA,frame_sha=SHA)

def boot(config=None):
    state=State()
    for i in range(4):
        state,d=observe(state,str(i),i,None,config or PolicyConfig())
        assert d.action=='BOOTSTRAP'
    return state

def ev(state,i,scores=(.9,.9,.1,.1),p=None):
    return Evidence(str(i),i,state.version,state.selected_ids,p or profile(),tuple(scores))

def measurement(**kw):
    d=dict(split_sha=SHA,input_ids=[str(i) for i in range(96)],holdout_ids=[f'q{i}' for i in range(12)],backbone='pi3',renderer_sha=SHA,map_version=1,n_kf=96,mapping_seconds=10.,n_pose_expected=96,n_pose_valid=96,n_render_expected=12,n_render_valid=12,ate_m=.1,psnr_db=25.,psnr_perfect=False,ssim=.8,lpips=.2)
    d.update(ate_alignment='single_global_sim3',timing_scope='backbone_forward_cuda_synchronized');d.update(kw);return d

def test_partition_boundaries_nonfinite_and_grid():
    p=profile(grid=(2,3));part=summarize((.2,.8,.5,np.nan,np.inf,-np.inf),p)
    assert part.labels==(0,1,-1,-1,-1,-1)
    assert part.rates['new_candidate']==pytest.approx(1/6)
    assert sum(part.rates.values())==pytest.approx(1.)
    with pytest.raises(ValueError):summarize((.1,),p)

@pytest.mark.parametrize('kw',[{'min_new':np.nan},{'min_gap':True},{'max_kf':3},{'min_supported':1.1},{'max_uncertain':-.1},{'min_gap':0},{'calibration_status':'CALIBRATED'}])
def test_config_validation(kw):
    with pytest.raises(ValueError):PolicyConfig(**kw)

def test_profile_validation():
    for kw in ({'low':.9},{'layer':22},{'grid':(0,2)},{'checkpoint_sha':'bad'},{'rope':'bad'}):
        with pytest.raises(ValueError):replace(profile(),**kw)

def test_one_pass_history_and_gap():
    s=boot();s,d=observe(s,'4',4,ev(s,4),PolicyConfig())
    assert d.action=='SKIP_GAP' and s.last_selected_ordinal==3 and s.last_processed_ordinal==4
    with pytest.raises(ValueError):observe(s,'4',5,ev(s,5),PolicyConfig())
    s,d=observe(s,'5',5,ev(s,5),PolicyConfig())
    assert d.action=='ADD' and s.selected_ids==('0','1','2','3','5') and s.version==5

@pytest.mark.parametrize('scores,action',[( (.9,)*4,'SKIP_REDUNDANT'),((.5,)*4,'SKIP_UNCERTAIN'),((.1,)*4,'SKIP_DISCONNECTED')])
def test_decision_priority(scores,action):
    s=boot();after,d=observe(s,'5',5,ev(s,5,scores),PolicyConfig())
    assert d.action==action and after.selected_ids==s.selected_ids
    assert after.last_processed_ordinal==5

def test_budget_and_nondefault_policy():
    s=boot(PolicyConfig(max_kf=4));_,d=observe(s,'4',4,ev(s,4),PolicyConfig(max_kf=4))
    assert d.action=='BUDGET'
    s=boot();_,d=observe(s,'4',4,ev(s,4),PolicyConfig(min_gap=1,min_new=.6))
    assert d.action=='SKIP_REDUNDANT'

@pytest.mark.parametrize('changes',[{'map_version':0},{'map_ids':('3','2','1','0')},{'ordinal':99},{'frame_id':'other'}])
def test_stale_or_mismatched_evidence(changes):
    s=boot();e=replace(ev(s,5),**changes)
    with pytest.raises(ValueError):observe(s,'5',5,e,PolicyConfig())
    assert s.version==4

def test_consensus_disagreement_and_metadata():
    s=boot();a=ev(s,5,(.9,.1,.5,.9));b=ev(s,5,(.9,.1,.1,.1),profile('vggt_l22'))
    part=consensus(a,b)
    assert part.labels==(1,0,-1,-1)
    with pytest.raises(ValueError):consensus(a,replace(b,map_version=9))
    with pytest.raises(ValueError):consensus(a,replace(b,profile=replace(b.profile,frame_sha='b'*64)))
    assert consensus(a,replace(b,profile=replace(b.profile,preprocess_sha='b'*64)))==part
    with pytest.raises(ValueError):consensus(a,a)

def test_calibration_binding_and_consensus_add():
    s=boot();a=ev(s,5);b=ev(s,5,p=profile('vggt_l22'))
    assert observe(s,'5',5,(a,b),PolicyConfig())[1].action=='ADD'
    assert observe(s,'5',5,a,PolicyConfig(calibration_status='CALIBRATED',calibration_sha=SHA))[1].action=='ADD'
    with pytest.raises(ValueError):PolicyConfig(calibration_sha=SHA)
    with pytest.raises(ValueError):observe(s,'5',5,a,PolicyConfig(calibration_status='CALIBRATED',calibration_sha='b'*64))

def test_variable_measurement_size_and_scope():
    m=measurement(input_ids=[str(i) for i in range(20)],holdout_ids=['q'],n_pose_expected=20,n_pose_valid=20,n_render_expected=1,n_render_valid=1,n_kf=20)
    assert quality_gate(m,m)['quality_status']=='PASS'
    assert quality_gate(m,{**m,'timing_scope':'other'})['quality_status']=='INCOMPLETE'
    assert quality_gate(m,{**m,'ate_alignment':'per_submap'})['quality_status']=='INCOMPLETE'

def test_measurement_error_state_table_and_efficiency():
    ref=measurement()
    bads=[None,{},measurement(holdout_ids=[],n_render_expected=0,n_render_valid=0),measurement(n_pose_valid=0),measurement(mapping_seconds='bad')]
    for bad in bads:
        result=quality_gate(ref,bad)
        assert result==dict(quality_status='INCOMPLETE',efficiency_status='UNAVAILABLE',numeric_success=False,provenance_verified=False,research_certified=False)
    result=quality_gate(ref,ref)
    assert result['quality_status']=='PASS' and result['efficiency_status']=='FAIL' and not result['numeric_success']
    for tol in ({},[],{'ate_abs_m':True}):
        with pytest.raises(ValueError):quality_gate(ref,ref,tol)

def test_noncontiguous_id_mapping():
    split=make_split(1362)
    ids=[f'frame:{i}' for i in split['input_ids']]
    assert [ids[j] for j in uniform_ids(96,6)][-1]==ids[-1]
    assert ids[-1]!='95'

def test_protocol_split_and_uniform_edges():
    split=make_split(1362)
    for n in (108,1362):
        actual=make_split(n)
        assert actual['holdout_ids']==[j*(n-1)//107 for j in range(8,108,9)]
        assert actual['input_ids']==[j*(n-1)//107 for j in range(108) if j%9!=8]
    assert len(split['input_ids'])==96 and len(split['holdout_ids'])==12
    assert not set(split['input_ids'])&set(split['holdout_ids'])
    assert uniform_ids(96,4)==[0,1,2,3]
    assert uniform_ids(96,5)==[0,1,2,3,4]
    assert uniform_ids(96,6)==[0,1,2,3,4,95]
    assert uniform_ids(96,96)==list(range(96))
    with pytest.raises(ValueError):make_split(107)

def test_quality_complete_does_not_certify_provenance():
    r=quality_gate(measurement(),measurement(n_kf=16,mapping_seconds=2.))
    assert r['quality_status']=='PASS' and r['numeric_success']
    assert not r['provenance_verified'] and not r['research_certified']
    assert quality_gate(measurement(),measurement(ate_m=.2))['quality_status']=='FAIL'

@pytest.mark.parametrize('kw',[{'split_sha':'b'*64},{'holdout_ids':['different']*12},{'n_pose_valid':95},{'lpips':None},{'mapping_seconds':np.nan},{'backbone':'vggt'}])
def test_missing_or_incomparable_is_incomplete(kw):
    assert quality_gate(measurement(),measurement(**kw))['quality_status']=='INCOMPLETE'

def test_ate_boundary_and_perfect_psnr():
    for ref in [0.,.1,1.]:
        threshold=ref+max(.01,.1*ref)
        assert quality_gate(measurement(ate_m=ref),measurement(ate_m=threshold))['quality_status']=='PASS'
        assert quality_gate(measurement(ate_m=ref),measurement(ate_m=threshold+1e-8))['quality_status']=='FAIL'
    perfect=measurement(psnr_db=None,psnr_perfect=True)
    assert quality_gate(perfect,perfect)['quality_status']=='PASS'
    assert quality_gate(perfect,measurement())['quality_status']=='FAIL'
    assert quality_gate(measurement(),perfect)['quality_status']=='PASS'

def test_documented_contract_matches_constants():
    from src.adaptive_kf.policy import ACTIONS, BOOTSTRAP_N
    root=Path(__file__).resolve().parents[2]
    c=json.loads((root/'docs/adaptive_kf/CONTRACT.json').read_text())
    assert c['priority']==list(PRIORITY) and c['tolerances']==TOLERANCES
    assert c['policy_defaults']==asdict(PolicyConfig())
    assert c['actions']==list(ACTIONS) and c['bootstrap_n']==BOOTSTRAP_N
    assert c['f18_interface']['backbones']=={'pi3_l31':31,'vggt_l22':22}
    assert c['f18_interface']['topk']==3
    assert (root/'docs/adaptive_kf/README.md').is_file()

def test_state_ordinal_history_and_rejection_immutability():
    s=boot();before=asdict(s)
    for changes in ({'seen_ordinals':(0,1,2,2)},{'last_selected_ordinal':2},{'last_processed_ordinal':4},{'selected_ids':('0','1','2'),'version':3}):
        with pytest.raises(ValueError):replace(s,**changes)
    for fid,i in [('0',5),('new',3),('new',2)]:
        with pytest.raises(ValueError):observe(s,fid,i,None,PolicyConfig())
    assert asdict(s)==before
    s,_=observe(s,'5',5,ev(s,5),PolicyConfig())
    s,_=observe(s,'7',7,ev(s,7),PolicyConfig())
    with pytest.raises(ValueError):replace(s,selected_ids=('0','1','2','3','7','5'))

def test_perfect_psnr_contradiction_rejected():
    assert quality_gate(measurement(),measurement(psnr_perfect=True,psnr_db=25.))['quality_status']=='INCOMPLETE'
    assert quality_gate(measurement(),measurement(psnr_perfect=False,psnr_db=None))['quality_status']=='INCOMPLETE'

def test_partial_reference_cannot_claim_success():
    assert quality_gate(measurement(n_kf=10),measurement(n_kf=5,mapping_seconds=1.))['quality_status']=='INCOMPLETE'
    from src.adaptive_kf.audit import quality_gate_f20
    small=measurement(input_ids=[str(i) for i in range(20)],n_pose_expected=20,n_pose_valid=20,n_kf=20)
    assert quality_gate(small,small)['quality_status']=='PASS'
    assert quality_gate_f20(small,small)['quality_status']=='INCOMPLETE'
    assert quality_gate_f20(measurement(),measurement(n_kf=5,mapping_seconds=1.))['numeric_success']

@pytest.mark.parametrize('scores',[(2.,0.,0.,0.),('bad',0,0,0),(True,False,True,False),(True,.1,.2,.3)])
def test_invalid_score_types_and_range(scores):
    with pytest.raises(ValueError):ev(boot(),5,scores)
