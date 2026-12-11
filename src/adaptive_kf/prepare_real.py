"""Freeze RGB-only inference packets; all GT remains in local evaluation packets."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from src.adaptive_kf.protocol import make_split
from src.adaptive_kf.real_core import file_sha,save_json
from src.real_scenes.tum_io import _read_tum_list,associate_timestamps,tum_pose_to_c2w,TUM_INTRINSICS
from src.map_support.core import fit_thresholds

DATASET_ROOT=Path('Z:/dataset/tum')
CALIBRATION_ROOT=Path('D:/AI_Workspace/paper2_f18_results')

def seal(root):
    root=Path(root);code_root=Path(__file__).resolve().parents[1]
    files=['inputs.json','profile.json','calibration.npz','room_input.npz','room_eval.npz','desk_input.npz','desk_eval.npz','model_preflight.json']
    manifest=dict(schema_version=1,files={name:file_sha(root/name) for name in files},code={str(p.relative_to(code_root)).replace('\\','/'):file_sha(p) for p in sorted(code_root.rglob('*.py'))},models=json.loads((root/'model_preflight.json').read_text()))
    save_json(root/'attempt_manifest.json',manifest)
    print('sealed',file_sha(root/'attempt_manifest.json'),flush=True)

def prepare(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    f18=CALIBRATION_ROOT
    scores=np.load(f18/'tum_cabinet_scores.npz')['cache_post_topk']
    labels=np.load(f18/'tum_cabinet_labels.npz')['labels'].reshape(24,432)
    if scores.shape!=labels.shape:raise ValueError('calibration shape mismatch')
    thresholds=fit_thresholds(scores.ravel(),labels.ravel())
    np.savez_compressed(root/'calibration.npz',scores=scores,labels=labels)
    save_json(root/'profile.json',dict(thresholds=thresholds,calibration_scene='tum_cabinet',score='cache_post_topk',calibration_sha=file_sha(root/'calibration.npz'),origin={n:file_sha(f18/n) for n in ('tum_cabinet_scores.npz','tum_cabinet_labels.npz','tum_cabinet_run.json','manifest.json')}))
    scenes={}
    for name,folder,cam in [('room','rgbd_dataset_freiburg1_room','fr1'),('desk','rgbd_dataset_freiburg2_desk','fr2')]:
        seq=DATASET_ROOT/folder
        rt,rr=_read_tum_list(seq/'rgb.txt');dt,dr=_read_tum_list(seq/'depth.txt');pt,pr=_read_tum_list(seq/'groundtruth.txt')
        rd=dict(associate_timestamps(rt,dt));rp=dict(associate_timestamps(rt,pt))
        good=[i for i in range(len(rt)) if i in rd and i in rp]
        split=make_split(len(good));inputs=[good[j] for j in split['input_ids']];held=[good[j] for j in split['holdout_ids']]
        allids=inputs+held;rgb=[];poses=[];original_hashes=[]
        for i in allids:
            path=seq/rr[i][0]
            rgb.append(np.array(Image.open(path).convert('RGB').resize((336,252),Image.Resampling.BICUBIC)))
            poses.append(tum_pose_to_c2w(*map(float,pr[rp[i]][:7])))
            original_hashes.append(file_sha(path))
        ids=[f'{folder}/{rt[i]:.6f}' for i in allids]
        if len(set(ids))!=108 or set(original_hashes[:96])&set(original_hashes[96:]):raise ValueError('input/heldout identities or RGB overlap')
        np.savez_compressed(root/f'{name}_input.npz',rgb=np.array(rgb[:96]),ids=np.array(ids[:96]))
        k0=TUM_INTRINSICS[cam];sx=336/k0.width;sy=252/k0.height
        k=np.array([[k0.fx*sx,0,(k0.cx+.5)*sx-.5],[0,k0.fy*sy,(k0.cy+.5)*sy-.5],[0,0,1]])
        np.savez_compressed(root/f'{name}_eval.npz',poses=np.array(poses[:96]),heldout_poses=np.array(poses[96:]),heldout_rgb=np.array(rgb[96:]),intrinsics=k,heldout_ids=np.array(ids[96:]))
        scenes[name]=dict(folder=folder,input_ids=ids[:96],heldout_ids=ids[96:],source_indices=allids,source_rgb_sha=original_hashes,input_sha=file_sha(root/f'{name}_input.npz'),eval_sha=file_sha(root/f'{name}_eval.npz'),max_pose_error=max(abs(rt[i]-pt[rp[i]]) for i in allids),max_depth_error=max(abs(rt[i]-dt[rd[i]]) for i in allids))
    import json
    cal_manifest=json.loads((f18/'manifest.json').read_text())
    cabinet=next(x for x in cal_manifest['scenes'] if x['scene']=='tum_cabinet')
    if cabinet['role']!='calibration':raise ValueError('calibration role mismatch')
    cal_hashes=set(cabinet['source_rgb_sha256'])
    if any(cal_hashes&set(x['source_rgb_sha']) for x in scenes.values()):raise ValueError('calibration/evaluation overlap')
    save_json(root/'inputs.json',dict(scenes=scenes,profile_sha=file_sha(root/'profile.json'),protocol='96 input / 12 heldout; GT not uploaded'))
    print({n:len(v['input_ids']) for n,v in scenes.items()},thresholds,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--seal',action='store_true');args=p.parse_args()
    seal(args.root) if args.seal else prepare(args.root)
