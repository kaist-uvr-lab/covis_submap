"""Synthetic policy stream only; no real GPU/measurement integration claim."""
from copy import deepcopy
import numpy as np
from dataclasses import asdict, replace
import pytest
from src.adaptive_kf.policy import PolicyConfig, State, observe
from src.adaptive_kf.audit import replay, evidence_digest
from test_adaptive_kf import ev

def test_consensus_replay_rejects_each_source_tamper():
    from test_adaptive_kf import profile
    rows=[];ds=[];s=State();cfg=PolicyConfig()
    for i in range(7):
        evidence=None if i<4 else (ev(s,i),ev(s,i,p=profile('vggt_l22')))
        rows.append(dict(frame_id=str(i),ordinal=i,evidence=evidence))
        s,d=observe(s,str(i),i,evidence,cfg);ds.append(asdict(d))
    ids=[str(i) for i in range(7)]
    digest=evidence_digest(rows)
    assert replay(rows,cfg,ds,s.selected_ids,ids,['held'],expected_evidence_sha=digest)['decisions_verified']
    swapped=deepcopy(rows)
    swapped[5]['evidence']=tuple(reversed(swapped[5]['evidence']))
    assert evidence_digest(swapped)!=digest
    with pytest.raises(ValueError):replay(swapped,cfg,ds,s.selected_ids,ids,['held'],expected_evidence_sha=digest)
    for source in (0,1):
        changed=deepcopy(rows);pair=list(changed[5]['evidence'])
        pair[source]=replace(pair[source],scores=(.9,)*4)
        changed[5]['evidence']=tuple(pair)
        with pytest.raises(ValueError):replay(changed,cfg,ds,s.selected_ids,ids,['held'],expected_evidence_sha=digest)
    changed=deepcopy(rows);changed[5]['evidence']=changed[5]['evidence'][0]
    with pytest.raises(ValueError):replay(changed,cfg,ds,s.selected_ids,ids,['held'],expected_evidence_sha=evidence_digest(changed))

def stream():
    rows=[];decisions=[];s=State();cfg=PolicyConfig()
    for i in range(8):
        evidence=None if i<4 else ev(s,i,(.9,)*4 if i in (4,6,7) else (.9,.9,.1,.1))
        rows.append({'frame_id':str(i),'ordinal':i,'evidence':evidence})
        s,d=observe(s,str(i),i,evidence,cfg);decisions.append(asdict(d))
    return rows,decisions,list(s.selected_ids)

def test_stream_replay_and_prefix_invariance():
    rows,decisions,kfs=stream()
    assert kfs==['0','1','2','3','5']
    r=replay(rows,PolicyConfig(),decisions,kfs,[str(i) for i in range(8)],['heldout'],expected_evidence_sha=evidence_digest(rows))
    assert r['selected_ids']==kfs and not r['provenance_verified']
    r=replay(rows[:6],PolicyConfig(),decisions[:6],kfs,[str(i) for i in range(6)],['heldout'],expected_evidence_sha=evidence_digest(rows[:6]))
    assert r['selected_ids']==kfs

@pytest.mark.parametrize('tamper',['decision','final_ids','heldout','missing','reorder'])
def test_replay_rejects_tamper(tamper):
    rows,ds,kfs=stream();held=['heldout'];ids=[str(i) for i in range(8)]
    if tamper=='decision':ds[5]['action']='SKIP_REDUNDANT'
    if tamper=='final_ids':kfs.append('7')
    if tamper=='heldout':held=['5']
    if tamper=='missing':rows.pop()
    if tamper=='reorder':rows[-2:]=list(reversed(rows[-2:]))
    with pytest.raises(ValueError):replay(rows,PolicyConfig(),ds,kfs,ids,held,expected_evidence_sha=evidence_digest(rows))

def test_unchanged_decision_metadata_tamper():
    rows,ds,kfs=stream();digest=evidence_digest(rows)
    e=rows[5]['evidence'];rows[5]['evidence']=replace(e,profile=replace(e.profile,checkpoint_sha='b'*64))
    args=(rows,PolicyConfig(),ds,kfs,[str(i) for i in range(8)],['heldout'])
    with pytest.raises(ValueError):replay(*args,expected_evidence_sha=digest)
    with pytest.raises(ValueError):replay(*args,expected_evidence_sha=evidence_digest(rows))

def test_replay_rejects_noncontiguous_policy_ordinal():
    rows,ds,kfs=stream();rows[4]['ordinal']=40
    with pytest.raises(ValueError):replay(rows,PolicyConfig(),ds,kfs,[str(i) for i in range(8)],['held'],expected_evidence_sha=evidence_digest(rows))

def test_numpy_evidence_full_stream_digest_and_replay():
    rows=[];ds=[];s=State();cfg=PolicyConfig()
    for i in range(8):
        e=None if i<4 else ev(s,np.int64(i),tuple(np.array([.9,.9,.1,.1],dtype=np.float32)))
        if e is not None:e=replace(e,map_version=np.int64(e.map_version),profile=replace(e.profile,layer=np.int64(31),grid=(np.int64(2),np.int64(2))))
        rows.append(dict(frame_id=str(i),ordinal=np.int64(i),evidence=e))
        s,d=observe(s,str(i),np.int64(i),e,cfg);ds.append(asdict(d))
    assert replay(rows,cfg,ds,s.selected_ids,[str(i) for i in range(8)],['held'],expected_evidence_sha=evidence_digest(rows))['decisions_verified']
