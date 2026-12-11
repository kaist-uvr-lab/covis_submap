"""One-pass causal keyframe selection from unverified patch evidence."""
from dataclasses import dataclass, replace
import math
import re
import numbers
import numpy as np

PRIORITY=('BUDGET','SKIP_UNCERTAIN','SKIP_DISCONNECTED','SKIP_GAP','ADD','SKIP_REDUNDANT')
BOOTSTRAP_N=4
ACTIONS=('BOOTSTRAP',)+PRIORITY

def integer(value,minimum=0):
    return isinstance(value,numbers.Integral) and not isinstance(value,(bool,np.bool_)) and value>=minimum

def real(value):
    return isinstance(value,numbers.Real) and not isinstance(value,(bool,np.bool_)) and math.isfinite(value)

def sha(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None

@dataclass(frozen=True)
class PolicyConfig:
    min_new: float=.1
    min_supported: float=.15
    max_uncertain: float=.5
    min_gap: int=2
    max_kf: int=96
    calibration_status: str='UNVALIDATED_DEFAULT'
    calibration_sha: str|None=None

    def __post_init__(self):
        for v in (self.min_new,self.min_supported,self.max_uncertain):
            if not real(v) or not 0<=v<=1:raise ValueError('rate outside [0,1]')
        if not integer(self.min_gap,1) or not integer(self.max_kf,4) or self.max_kf>96:raise ValueError('invalid gap/budget')
        if self.calibration_status not in ('UNVALIDATED_DEFAULT','CALIBRATED'):raise ValueError('unknown calibration status')
        if self.calibration_status=='CALIBRATED' and not sha(self.calibration_sha):raise ValueError('calibration SHA required')
        if self.calibration_status=='UNVALIDATED_DEFAULT' and self.calibration_sha is not None:raise ValueError('unvalidated configuration cannot carry calibration SHA')
        if self.calibration_sha is not None and not sha(self.calibration_sha):raise ValueError('invalid calibration SHA')

@dataclass(frozen=True)
class Profile:
    backbone: str
    layer: int
    rope: str
    grid: tuple[int,int]
    low: float
    high: float
    preprocess_sha: str
    checkpoint_sha: str
    calibration_sha: str
    frame_sha: str
    schema: int=1

    def __post_init__(self):
        if self.schema!=1 or isinstance(self.schema,bool):raise ValueError('profile version')
        if not integer(self.layer) or self.backbone not in ('pi3_l31','vggt_l22') or self.layer!=dict(pi3_l31=31,vggt_l22=22)[self.backbone]:raise ValueError('backbone/layer mismatch')
        if self.rope not in ('pre','post'):raise ValueError('invalid RoPE profile')
        if not isinstance(self.grid,tuple) or len(self.grid)!=2 or not all(integer(x,1) for x in self.grid):raise ValueError('invalid grid')
        if not real(self.low) or not real(self.high) or not -1<=self.low<self.high<=1:raise ValueError('invalid thresholds')
        if not all(sha(x) for x in (self.preprocess_sha,self.checkpoint_sha,self.calibration_sha,self.frame_sha)):raise ValueError('invalid profile SHA')

@dataclass(frozen=True)
class Partition:
    labels: tuple[int,...]

    @property
    def rates(self):
        a=np.asarray(self.labels)
        return {'supported':float(np.mean(a==1)),'new_candidate':float(np.mean(a==0)),'uncertain':float(np.mean(a==-1))}

def summarize(scores,profile):
    if not isinstance(profile,Profile):raise ValueError('Profile required')
    if not isinstance(scores,(tuple,list,np.ndarray)) or (isinstance(scores,np.ndarray) and scores.ndim!=1):raise ValueError('score vector required')
    if any(not isinstance(x,numbers.Real) or isinstance(x,(bool,np.bool_)) for x in scores):raise ValueError('numeric nonboolean scores required')
    raw=np.asarray(scores)
    if raw.dtype.kind not in 'fiu' or raw.ndim!=1 or len(raw)!=math.prod(profile.grid):raise ValueError('invalid score vector/grid')
    a=raw.astype(float)
    if np.any(np.isfinite(a)&((a<-1)|(a>1))):raise ValueError('score outside cosine range')
    out=np.full(a.shape,-1,dtype=np.int8);finite=np.isfinite(a)
    out[finite&(a<=profile.low)]=0;out[finite&(a>=profile.high)]=1
    return Partition(tuple(int(v) for v in out))

@dataclass(frozen=True)
class Evidence:
    frame_id: str
    ordinal: int
    map_version: int
    map_ids: tuple[str,...]
    profile: Profile
    scores: tuple[float,...]

    def __post_init__(self):
        if not isinstance(self.frame_id,str) or not self.frame_id or not integer(self.ordinal) or not integer(self.map_version):raise ValueError('invalid evidence identity')
        if not isinstance(self.map_ids,tuple) or not all(isinstance(x,str) and x for x in self.map_ids) or len(set(self.map_ids))!=len(self.map_ids):raise ValueError('invalid map IDs')
        if self.frame_id in self.map_ids:raise ValueError('query included in map')
        if not isinstance(self.scores,tuple):raise ValueError('immutable scores required')
        summarize(self.scores,self.profile)

def consensus(a,b):
    if not isinstance(a,Evidence) or not isinstance(b,Evidence):raise ValueError('two Evidence objects required')
    if {a.profile.backbone,b.profile.backbone}!={'pi3_l31','vggt_l22'}:raise ValueError('consensus requires different backbones')
    if (a.frame_id,a.ordinal,a.map_version,a.map_ids,a.profile.grid,a.profile.frame_sha)!=(b.frame_id,b.ordinal,b.map_version,b.map_ids,b.profile.grid,b.profile.frame_sha):raise ValueError('consensus metadata mismatch')
    left=np.array(summarize(a.scores,a.profile).labels);right=np.array(summarize(b.scores,b.profile).labels)
    out=np.full(left.shape,-1);out[(left==1)&(right==1)]=1;out[(left==0)&(right==0)]=0
    return Partition(tuple(int(x) for x in out))

@dataclass(frozen=True)
class State:
    selected_ids: tuple[str,...]=()
    version: int=0
    last_selected_ordinal: int=-1
    last_processed_ordinal: int=-1
    seen_ids: tuple[str,...]=()
    seen_ordinals: tuple[int,...]=()

    def __post_init__(self):
        if not isinstance(self.selected_ids,tuple) or not isinstance(self.seen_ids,tuple):raise ValueError('immutable state IDs required')
        if not all(isinstance(x,str) and x for x in self.seen_ids):raise ValueError('invalid seen IDs')
        if len(set(self.seen_ids))!=len(self.seen_ids) or len(set(self.selected_ids))!=len(self.selected_ids):raise ValueError('duplicate state IDs')
        if not integer(self.version) or self.version!=len(self.selected_ids) or self.version>96:raise ValueError('invalid state version')
        if any(x not in self.seen_ids for x in self.selected_ids):raise ValueError('selected ID never seen')
        positions=[self.seen_ids.index(x) for x in self.selected_ids]
        if positions!=sorted(positions):raise ValueError('selected IDs out of order')
        if not isinstance(self.seen_ordinals,tuple) or len(self.seen_ordinals)!=len(self.seen_ids) or not all(integer(x) for x in self.seen_ordinals) or any(a>=b for a,b in zip(self.seen_ordinals,self.seen_ordinals[1:])):raise ValueError('invalid ordinal history')
        if self.seen_ids and (self.last_processed_ordinal!=self.seen_ordinals[-1] or not positions or self.last_selected_ordinal!=self.seen_ordinals[positions[-1]]):raise ValueError('ordinal history mismatch')
        if not self.seen_ids:
            if self.last_selected_ordinal!=-1 or self.last_processed_ordinal!=-1:raise ValueError('empty state ordinals')
        elif not integer(self.last_selected_ordinal) or not integer(self.last_processed_ordinal) or self.last_selected_ordinal>self.last_processed_ordinal:raise ValueError('state ordinals')
        if self.selected_ids[:BOOTSTRAP_N]!=self.seen_ids[:BOOTSTRAP_N]:raise ValueError('incomplete bootstrap')

@dataclass(frozen=True)
class Decision:
    action: str
    frame_id: str
    ordinal: int
    map_version_before: int
    map_version_after: int
    map_ids_before: tuple[str,...]
    map_ids_after: tuple[str,...]
    rates: dict|None

def observe(state,frame_id,ordinal,evidence,config):
    if not isinstance(state,State) or not isinstance(config,PolicyConfig):raise ValueError('typed state/config required')
    if not isinstance(frame_id,str) or not frame_id or frame_id in state.seen_ids or not integer(ordinal) or ordinal<=state.last_processed_ordinal:raise ValueError('duplicate or nonmonotonic query')
    if len(state.selected_ids)>config.max_kf:raise ValueError('state exceeds budget')
    rates=None
    if len(state.seen_ids)<BOOTSTRAP_N:
        if evidence is not None:raise ValueError('bootstrap must not use future-conditioned evidence')
        action='BOOTSTRAP'
    else:
        sources=evidence if isinstance(evidence,tuple) else (evidence,)
        if len(sources) not in (1,2):raise ValueError('invalid evidence count')
        for e in sources:
            if not isinstance(e,Evidence) or (e.frame_id,e.ordinal,e.map_version,e.map_ids)!=(frame_id,ordinal,state.version,state.selected_ids):raise ValueError('stale or mismatched map evidence')
            if config.calibration_status=='CALIBRATED' and config.calibration_sha!=e.profile.calibration_sha:raise ValueError('policy/profile calibration mismatch')
        part=consensus(*sources) if len(sources)==2 else summarize(sources[0].scores,sources[0].profile)
        rates=part.rates
        if len(state.selected_ids)>=config.max_kf:action='BUDGET'
        elif rates['uncertain']>config.max_uncertain:action='SKIP_UNCERTAIN'
        elif rates['supported']<config.min_supported:action='SKIP_DISCONNECTED'
        elif ordinal-state.last_selected_ordinal<config.min_gap:action='SKIP_GAP'
        elif rates['new_candidate']>=config.min_new:action='ADD'
        else:action='SKIP_REDUNDANT'
    add=action in ('BOOTSTRAP','ADD')
    after=State(state.selected_ids+(frame_id,) if add else state.selected_ids,state.version+int(add),ordinal if add else state.last_selected_ordinal,ordinal,state.seen_ids+(frame_id,),state.seen_ordinals+(ordinal,))
    return after,Decision(action,frame_id,ordinal,state.version,after.version,state.selected_ids,after.selected_ids,rates)
