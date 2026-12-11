"""Read-only Pi3 source, GPU0 offline inference; loads RGB packets only."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/model-src/Pi3')
from pi3.models.pi3 import Pi3
root=Path('/experiment');manifest=json.loads((root/'manifest.json').read_text())
torch.manual_seed(0);model=Pi3.from_pretrained('/weights/pi3').cuda().eval()

def run(x,store=False,use=False,hooked=True):
    n=x.shape[1];capture={};blk=model.decoder[31];attn=blk.attn
    def hook(_m,args,kwargs):
        z=args[0];pos=kwargs.get('xpos',args[1] if len(args)>1 else None);batch,l,dim=z.shape;heads=attn.num_heads;t=l//n
        qkv=attn.qkv(blk.norm1(z)).reshape(batch,l,3,heads,dim//heads).transpose(1,3);k=qkv[:,:,1]
        if getattr(attn,'k_norm',None) is not None:k=attn.k_norm(k)
        def save(v,name):
            v=v[0].float().reshape(heads,n,t,dim//heads)[:,:,model.patch_start_idx:,:].permute(1,0,2,3)
            capture[name]=torch.nn.functional.normalize(v,dim=-1).cpu().numpy().astype(np.float16)
        save(k,'pre')
        if attn.rope is not None and pos is not None:k=attn.rope(k,pos)
        save(k,'post')
    handle=blk.register_forward_pre_hook(hook,with_kwargs=True) if hooked else None
    try:
        with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16):out=model(x,cam_only=True,store_cache=store,use_cache=use)
        capture['poses']=out['camera_poses'][0].float().cpu().numpy();return capture
    finally:
        if handle is not None:handle.remove()

for row in manifest['scenes']:
    name=row['scene'];a=np.load(root/f'{name}_rgb.npz');x=torch.from_numpy(a['rgb'].copy()).permute(0,3,1,2).float()[None].cuda()/255
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();unc={p:[] for p in ['pre','post']}
    for i in range(10,34):
        o=run(x[:,i:i+1])
        for p in unc:unc[p].append(o[p])
    plain=run(x[:,:10],hooked=False);mp=run(x[:,:10],store=True);diff=float(np.max(np.abs(plain['poses']-mp['poses'])));assert diff<=1e-6
    out={k:[v] for k,v in mp.items()}
    for i in range(10,34):
        q=run(x[:,i:i+1],use=True)
        for k,v in q.items():out[k].append(v)
    elapsed=time.perf_counter()-start
    np.savez_compressed(root/f'{name}_keys.npz',**{k:np.concatenate(v) for k,v in out.items()},**{f'nocache_{k}':np.concatenate(v) for k,v in unc.items()})
    (root/f'{name}_run.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,seconds_inference_and_capture=elapsed,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,hook_pose_max_abs_diff=diff,query_conditioning=['fixed10KV','independent_single_frame'],source_hash=hashlib.sha256(Path('/model-src/Pi3/pi3/models/pi3.py').read_bytes()).hexdigest()),indent=2))
    print(name,'complete',round(elapsed,2),'seconds',flush=True)
    del x;torch.cuda.empty_cache()
