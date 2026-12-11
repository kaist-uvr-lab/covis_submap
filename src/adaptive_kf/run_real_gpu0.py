"""Offline GPU0 runner. RGB-only inputs; no ground truth is accessible here."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import argparse,json,time,gc
import hashlib
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
import torch
from src.adaptive_kf.policy import Profile,PolicyConfig,State,Evidence,observe
from src.adaptive_kf.protocol import uniform_ids
from src.adaptive_kf.audit import evidence_digest
from src.adaptive_kf.real_core import file_sha,save_json,fit_sim3,transform_poses,check_cell,camera_points_to_map
from src.map_support.core import patch_support

BINDING={}

def derive_native_key(blk,z,pos):
    attn=blk.attn;b,l,dim=z.shape;h=attn.num_heads
    qkv=attn.qkv(blk.norm1(z)).reshape(b,l,3,h,dim//h).transpose(1,3)
    k=qkv[:,:,1]
    if getattr(attn,'k_norm',None) is not None:k=attn.k_norm(k).to(qkv.dtype)
    return attn.rope(k,pos) if attn.rope is not None and pos is not None else k

def make_joint_vggt(model_class):
    model=model_class(enable_camera=True,enable_depth=True,enable_point=False,enable_track=False,merging=None)
    if model.aggregator.global_merging or model.aggregator.merging is not None:raise ValueError('joint VGGT must disable token merging')
    return model

def tree_hashes(root):
    root=Path(root)
    return {str(p.relative_to(root)):file_sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py','.json','.safetensors','.pt','.bin')}

def validate_forward_output(poses,points,n):
    if np.shape(poses)!=(n,4,4) or not np.isfinite(poses).all():raise ValueError('invalid forward poses')
    if not np.allclose(poses[:,3,:],[0,0,0,1],atol=1e-5,rtol=0):raise ValueError('invalid forward pose row')
    r=poses[:,:3,:3]
    if not np.allclose(np.swapaxes(r,1,2)@r,np.eye(3),atol=1e-3,rtol=0) or not np.allclose(np.linalg.det(r),1,atol=1e-3,rtol=0):raise ValueError('invalid forward rotation')
    if points is not None and (np.shape(points)!=(n,252,336,3) or not np.isfinite(points).all()):raise ValueError('invalid forward pointmap')

def finite_error(a,b):
    if np.shape(a)!=np.shape(b) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid comparison evidence')
    diff=float(np.max(np.abs(a-b)))
    if not np.isfinite(diff):raise ValueError('invalid comparison error')
    return diff

class Pi3Adapter:
    def __init__(self,model):self.model=model;self.proof=[]

    def run(self,x,cam=True,store=False,use=False,capture=False):
        model=self.model;n=x.shape[1];col={};handles=[];active=[False];native=[]
        if store:model.cache={}
        blk=model.decoder[31];attn=blk.attn
        def shaped(k):
            b,h,l,d=k.shape;t=l//n
            v=k[0].float().reshape(h,n,t,d)[:,:,model.patch_start_idx:,:].permute(1,0,2,3)
            return torch.nn.functional.normalize(v,dim=-1).cpu().numpy()
        def pre(m,args,kwargs):
            z=args[0];pos=kwargs.get('xpos',args[1] if len(args)>1 else None)
            k=derive_native_key(blk,z,pos)
            col['derived']=shaped(k);active[0]=True
        def rope_hook(m,args,out):
            if active[0]:native.append(out.detach())
        def post(m,args,out):active[0]=False
        if capture:
            handles=[blk.register_forward_pre_hook(pre,with_kwargs=True),blk.register_forward_hook(post),attn.rope.register_forward_hook(rope_hook)]
        torch.cuda.synchronize();start=time.perf_counter()
        try:
            with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16):
                out=model(x,cam_only=cam,store_cache=store,use_cache=use)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            if capture:
                if len(native)!=2:raise ValueError(f'expected native Q/K RoPE calls, got {len(native)}')
                col['native']=shaped(native[-1]);diff=finite_error(col['native'],col['derived'])
                if diff>1e-6:raise ValueError('native key mismatch')
                col['key_diff']=diff
                if store:
                    col['cache']=shaped(model.cache[31]['k']);cd=finite_error(col['cache'],col['native'])
                    if cd>1e-6:raise ValueError('cache key mismatch')
                    col['cache_diff']=cd
            poses=out['camera_poses'][0].float().cpu().numpy()
            points=None if cam else out['points'][0].float().cpu().numpy()
            validate_forward_output(poses,points,n)
            if not np.isfinite(seconds) or seconds<=0:raise ValueError('invalid forward duration')
            del out
            return poses,points,seconds,col
        finally:
            for h in handles:h.remove()

def graph_connected(keys,edges):
    adjacency={i:set() for i in range(len(keys))}
    for a,b in edges:adjacency[a].add(b);adjacency[b].add(a)
    seen={0};pending=[0]
    while pending:
        for j in adjacency[pending.pop()]-seen:seen.add(j);pending.append(j)
    return len(seen)==len(keys)

def select(adapter,x,ids,profile,root,scene,frame_hashes):
    target=root/f'{scene}_trace';target.mkdir(exist_ok=True);s=State();cfg=PolicyConfig();rows=[];decisions=[];records=[];calls=[];bank=None;bank_path=None;edges=[]
    started=time.perf_counter();score_seconds=0.
    for i,fid in enumerate(ids):
        evidence=None
        if i>=4:
            _,_,sec,capture=adapter.run(x[:,i:i+1],use=True,capture=True)
            query=capture['native'][0];qfile=target/f'q{i:03}.npz'
            np.savez_compressed(qfile,keys=query,derived=capture['derived'][0],attempt_id=os.environ['F20_ATTEMPT'],ordinal=i,**BINDING)
            t=time.perf_counter();support=patch_support(query,bank,topk=3);score_seconds+=time.perf_counter()-t
            evidence=Evidence(fid,i,s.version,s.selected_ids,replace(profile,frame_sha=frame_hashes[i]),tuple(float(v) for v in support['topk']))
            records.append(dict(ordinal=i,query=qfile.name,bank=bank_path.name,map_ids=list(s.selected_ids),map_version=s.version,query_sha=file_sha(qfile),bank_sha=file_sha(bank_path),scores=list(evidence.scores),frame_sha=frame_hashes[i]))
            calls.append(dict(role='selector_query',ordinal=i,seconds=sec,input_ids=[fid],map_ids=list(s.selected_ids)))
        before=s;s,d=observe(s,fid,i,evidence,cfg)
        rows.append(dict(frame_id=fid,ordinal=i,evidence=evidence));decisions.append(asdict(d))
        if d.action=='ADD':
            supported=np.asarray(evidence.scores)>=profile.high
            for j in range(len(before.selected_ids)):
                if np.mean(supported&(support['best_frame']==j))>=cfg.min_supported:edges.append((j,len(s.selected_ids)-1))
        if i==3 or d.action=='ADD':
            indices=[ids.index(v) for v in s.selected_ids]
            _,_,sec,capture=adapter.run(x[:,indices],store=True,capture=True)
            bank=capture['native'];bank_path=target/f'bank_v{s.version:03}.npz'
            np.savez_compressed(bank_path,keys=bank,derived=capture['derived'],cache=capture['cache'],ids=np.array(s.selected_ids),attempt_id=os.environ['F20_ATTEMPT'],map_version=s.version,**BINDING)
            calls.append(dict(role='selector_rebuild',seconds=sec,input_ids=list(s.selected_ids),map_version=s.version))
            if i==3:
                score_start=time.perf_counter()
                for a in range(4):
                    for b in range(a):
                        score=patch_support(bank[a],bank[b:b+1],topk=3)['topk']
                        if np.mean(score>=profile.high)>=cfg.min_supported:edges.append((a,b))
                score_seconds+=time.perf_counter()-score_start
        print(scene,i,d.action,len(s.selected_ids),flush=True)
    payload=dict(scene=scene,profile=asdict(profile),config=asdict(cfg),decisions=decisions,records=records,selected_ids=list(s.selected_ids),selected_indices=[ids.index(v) for v in s.selected_ids],input_ids=ids,evidence_sha=evidence_digest(rows),calls=calls,score_seconds=score_seconds,wall_seconds=time.perf_counter()-started,edges=edges,graph_connected=graph_connected(s.selected_ids,edges),nondegenerate=4<len(s.selected_ids)<96)
    payload['final_bank']=dict(path=bank_path.name,sha=file_sha(bank_path))
    payload.update(schema_version=1,attempt_id=os.environ['F20_ATTEMPT'],**BINDING);save_json(target/'trace.json',payload);return payload

def vggt_forward(model,x):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16):out=model(x)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    extr,k=pose_encoding_to_extri_intri(out['pose_enc'].float(),image_size_hw=x.shape[-2:])
    e=np.repeat(np.eye(4)[None],x.shape[1],axis=0);e[:,:3]=extr[0].float().cpu().numpy();poses=np.linalg.inv(e)
    depth=out['depth'][0].float().cpu().numpy()[...,0];intr=k[0].float().cpu().numpy()
    yy,xx=np.indices(depth.shape[1:]);local=np.stack([(xx[None]-intr[:,None,None,0,2])*depth/intr[:,None,None,0,0],(yy[None]-intr[:,None,None,1,2])*depth/intr[:,None,None,1,1],depth],-1)
    points=camera_points_to_map(local,poses)
    validate_forward_output(poses,points,x.shape[1])
    if not np.isfinite(intr).all() or np.any(intr[:,0,0]<=0) or np.any(intr[:,1,1]<=0) or not np.isfinite(seconds) or seconds<=0:raise ValueError('invalid VGGT calibration/duration')
    del out
    return poses,points,seconds,intr

def probe_query_order(adapter,x,indices,allposes,check_cache=None):
    probe=[i for i in range(96) if i not in indices];order_diff=0.
    for i in list(reversed(probe[:2]+probe[-2:])):
        q,_,_,_=adapter.run(x[:,i:i+1],use=True)
        if check_cache is not None:check_cache()
        if np.shape(q)!=(1,4,4) or not np.isfinite(q).all() or not np.isfinite(allposes[i]).all():raise ValueError('nonfinite/invalid reordered query pose')
        error=finite_error(q[0],allposes[i])
        if not np.isfinite(error):raise ValueError('nonfinite reordered query error')
        order_diff=max(order_diff,error)
    if order_diff>1e-6:raise ValueError('query order affects poses')
    return order_diff

def mapping(adapter,x,indices,mapper,root,name,ids):
    if mapper=='pi3':adapter.run(x[:,indices],cam=False,store=True)
    else:vggt_forward(adapter,x[:,indices])
    poses=None;points=None;times=[];calls=[];alignment_diagnostics=[];torch.cuda.reset_peak_memory_stats()
    for repeat in range(3):
        if mapper=='pi3':poses,points,sec,_=adapter.run(x[:,indices],cam=False,store=True)
        else:poses,points,sec,intrinsics=vggt_forward(adapter,x[:,indices])
        times.append(sec);calls.append(dict(role='mapping',repeat=repeat,input_ids=[ids[i] for i in indices],seconds=sec))
    allposes=np.zeros((96,4,4));allposes[indices]=poses
    def cache_state():
        # Inference-mode tensors intentionally do not expose a version counter.
        def version(t):
            try:return t._version
            except RuntimeError:return None
        return [(layer,key,t.data_ptr(),version(t),tuple(t.shape)) for layer,item in sorted(adapter.model.cache.items()) for key,t in sorted(item.items())]
    def cache_sha():
        h=hashlib.sha256()
        for layer,item in sorted(adapter.model.cache.items()):
            for key,t in sorted(item.items()):h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return h.hexdigest()
    signature=cache_state() if mapper=='pi3' else None
    before_sha=cache_sha() if mapper=='pi3' else None
    for i in range(96):
        if i in indices:continue
        if mapper=='pi3':q,_,sec,_=adapter.run(x[:,i:i+1],use=True);allposes[i]=q[0]
        else:
            joint,_,sec,_=vggt_forward(adapter,x[:,indices+[i]])
            fit=fit_sim3(joint[:-1,:3,3],poses[:,:3,3]);allposes[i]=transform_poses(joint[-1:],fit)[0];alignment_diagnostics.append(dict(query=i,**fit))
        calls.append(dict(role='tracking',input_ids=[ids[j] for j in (indices+[i] if mapper=='vggt' else [i])],query=i,seconds=sec))
        if mapper=='pi3' and cache_state()!=signature:raise ValueError('query mutated KF cache')
    after_sha=cache_sha() if mapper=='pi3' else None
    if before_sha!=after_sha:raise ValueError('cache bytes changed')
    def check_reordered_cache():
        if cache_state()!=signature:raise ValueError('reordered query mutated KF cache')
    order_diff=probe_query_order(adapter,x,indices,allposes,check_reordered_cache) if mapper=='pi3' else 0.
    if mapper=='pi3':
        after_sha=cache_sha()
        if after_sha!=before_sha:raise ValueError('reordered query changed cache bytes')
    cell=dict(poses=allposes,points=points.astype(np.float32),kf_indices=np.array(indices),mapping_seconds=np.array(times))
    cell.update(attempt_id=os.environ['F20_ATTEMPT'],mapper=mapper,method=name.split('_',1)[1],repeat=2,**BINDING)
    if mapper=='vggt':cell['intrinsics']=intrinsics
    check_cell(cell);np.savez_compressed(root/f'{name}.npz',**cell)
    meta=dict(mapper=mapper,method=name.split('_',1)[1],path=f'{name}.npz',sha=file_sha(root/f'{name}.npz'),calls=calls,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,tracking_seconds=sum(c['seconds'] for c in calls if c['role']=='tracking'),cache_before_sha=before_sha,cache_after_sha=after_sha,cache_ids=[ids[i] for i in indices],query_order_max_diff=order_diff)
    meta['alignment_diagnostics']=alignment_diagnostics
    meta.update(cache_signature_before=signature,cache_signature_after=cache_state() if mapper=='pi3' else None,cache_query_checks=96-len(indices) if mapper=='pi3' else 0)
    meta.update(attempt_id=os.environ['F20_ATTEMPT'],schema_version=1,**BINDING);save_json(root/f'{name}.json',meta);print('CELL',name,'K',len(indices),'mapping',times,flush=True);return meta

def main():
    import sys
    sys.path.insert(0,'/pi3');sys.path.insert(0,'/vggt')
    from pi3.models.pi3 import Pi3
    p=argparse.ArgumentParser();p.add_argument('--inputs',default='/inputs');p.add_argument('--out',default='/outputs');args=p.parse_args()
    inp=Path(args.inputs);root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(0);torch.set_num_threads(4)
    provenance=dict(phase='real',device=torch.cuda.get_device_name(),torch=torch.__version__,pi3_source=tree_hashes('/pi3/pi3'),vggt_source=tree_hashes('/vggt/vggt'),code=tree_hashes('/code/src'),pi3_weights=tree_hashes('/weights/kv_tracker/pi3'),vggt_weights=file_sha('/weights/vggt_slam2/model.pt'),inputs={p.name:file_sha(p) for p in inp.iterdir() if p.is_file()},cells=[])
    sealed=json.loads((inp/'attempt_manifest.json').read_text())
    for key,value in sealed['models'].items():
        if provenance[key]!=value:raise ValueError('model changed since preflight')
    if provenance['code']!=sealed['code']:raise ValueError('source changed since seal')
    BINDING['attempt_manifest_sha']=file_sha(inp/'attempt_manifest.json')
    provenance['attempt_manifest_sha']=BINDING['attempt_manifest_sha']
    provenance.update(gpu_start_epoch=time.time(),schema_version=1,attempt_id=os.environ['F20_ATTEMPT']);save_json(root/'run.json',provenance)
    model=Pi3.from_pretrained('/weights/kv_tracker/pi3').cuda().eval();adapter=Pi3Adapter(model)
    profile_data=json.loads((inp/'profile.json').read_text());thresholds=profile_data['thresholds']
    for scene in ('room','desk'):
        transfer_start=time.perf_counter()
        data=np.load(inp/f'{scene}_input.npz');ids=data['ids'].tolist();x=torch.from_numpy(data['rgb'].copy()).permute(0,3,1,2)[None].float().cuda()/255
        torch.cuda.synchronize();provenance.setdefault('input_prepare_transfer_seconds',{})[scene]=time.perf_counter()-transfer_start
        BINDING.update(scene_id=scene,input_manifest_sha=file_sha(inp/f'{scene}_input.npz'))
        checkpoint_sha=next(v for k,v in provenance['pi3_weights'].items() if k.endswith(('.safetensors','.bin','.pt')))
        profile=Profile('pi3_l31',31,'post',(18,24),thresholds['low'],thresholds['high'],hashlib.sha256(b'RGB-bicubic-336x252-float32-div255-native-encoder').hexdigest(),checkpoint_sha,file_sha(inp/'profile.json'),file_sha(inp/f'{scene}_input.npz'))
        plain,_,_,_=adapter.run(x[:,:4]);hooked,_,_,proof=adapter.run(x[:,:4],store=True,capture=True)
        diff=finite_error(plain,hooked)
        if diff>1e-6:raise ValueError('hook changes poses')
        np.savez_compressed(root/f'{scene}_hook.npz',plain=plain,hooked=hooked,native=proof['native'],derived=proof['derived'],cache=proof['cache'],attempt_id=os.environ['F20_ATTEMPT'],**BINDING)
        trace=select(adapter,x,ids,profile,root,scene,[hashlib.sha256(v.tobytes()).hexdigest() for v in data['rgb']])
        if scene=='room':del x;continue
        selected=trace['selected_indices'];sets={'full96':list(range(96)),'adaptive':selected,'uniform':uniform_ids(96,len(selected))}
        for method,indices in sets.items():provenance['cells'].append(mapping(adapter,x,indices,'pi3',root,'pi3_'+method,ids));save_json(root/'run.json',provenance)
    model.cache={};del model,adapter;gc.collect();torch.cuda.empty_cache()
    from vggt.models.vggt import VGGT
    import vggt.models.vggt as vmodule
    vmodule.TIMING_ENABLED=False
    model=make_joint_vggt(VGGT).cuda().eval()
    ck=torch.load('/weights/vggt_slam2/model.pt',map_location='cpu');state=ck.get('model',ck)
    state={k.removeprefix('module.'):v for k,v in state.items()};missing=model.load_state_dict(state,strict=False)
    if any(k.startswith(('aggregator.','camera_head.','depth_head.')) for k in missing.missing_keys):raise ValueError('missing VGGT weights')
    del ck,state;vggt_forward(model,x[:,:4])
    for method,indices in sets.items():provenance['cells'].append(mapping(model,x,indices,'vggt',root,'vggt_'+method,ids));save_json(root/'run.json',provenance)
    provenance['gpu_end_epoch']=time.time();provenance['complete']=True;save_json(root/'run.json',provenance)

if __name__=='__main__':main()
