"""Freeze RGB inputs and a SEPARATE evaluation-only GT packet for four scenes."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image
sys.path.insert(0,'D:/AI_Workspace/paper2_covis_submap')
from src.real_scenes.tum_io import _read_tum_list,associate_timestamps,tum_pose_to_c2w
from src.covis_gt.replica_io import load_apart1_96_spec,load_apart1_96_gt_poses,load_replica_traj
from src.generalization.scene_specs import load_scene_96_spec
OUT=Path('D:/AI_Workspace/paper2_f18_results');OUT.mkdir(parents=True,exist_ok=True)
PICK=np.r_[np.arange(10),np.linspace(10,95,24).round().astype(int)]

def save(name,role,paths,depths,poses,k,scale,size,metadata):
    rgb=[];dep=[];hashes=[]
    for i in PICK:
        rgb.append(np.array(Image.open(paths[i]).convert('RGB').resize(size,Image.Resampling.BICUBIC)))
        dep.append(np.array(Image.open(depths[i]).resize(size,Image.Resampling.NEAREST),dtype=np.float32)/scale)
        hashes.append(hashlib.sha256(Path(paths[i]).read_bytes()).hexdigest())
    # PIL center-based resize: original center (u+.5)*scale-.5.
    orig=Image.open(paths[0]).size;sx,sy=size[0]/orig[0],size[1]/orig[1]
    kk=np.array(k,float);kk[0,0]*=sx;kk[1,1]*=sy;kk[0,2]=(kk[0,2]+.5)*sx-.5;kk[1,2]=(kk[1,2]+.5)*sy-.5
    np.savez_compressed(OUT/f'{name}_rgb.npz',rgb=np.array(rgb),frame_ids=PICK)
    np.savez_compressed(OUT/f'{name}_gt.npz',depth=np.array(dep),poses=np.asarray(poses)[PICK],intrinsics=kk)
    row=dict(scene=name,role=role,n_map=10,n_query=24,resolution=list(size),canonical_ids=PICK.tolist(),source_rgb_paths=[str(paths[i]) for i in PICK],source_rgb_sha256=hashes,metadata=metadata)
    print(name,'prepared',flush=True);return row

rows=[]
for scene,folder,role in [('tum_cabinet','rgbd_dataset_freiburg3_cabinet','calibration'),('tum_longoffice','rgbd_dataset_freiburg3_long_office_household','evaluation')]:
    root=Path('Z:/dataset/tum')/folder
    rt,rr=_read_tum_list(root/'rgb.txt');dt,dr=_read_tum_list(root/'depth.txt');pt,pr=_read_tum_list(root/'groundtruth.txt')
    rd=dict(associate_timestamps(rt,dt));rp=dict(associate_timestamps(rt,pt));good=[i for i in range(len(rt)) if i in rd and i in rp]
    ids=np.array(good)[np.linspace(0,len(good)-1,96).round().astype(int)]
    paths=[root/rr[i][0] for i in ids];depths=[root/dr[rd[i]][0] for i in ids];poses=[tum_pose_to_c2w(*map(float,pr[rp[i]][:7])) for i in ids]
    rows.append(save(scene,role,paths,depths,poses,[[535.4,0,320.1],[0,539.2,247.6],[0,0,1]],5000.,(336,252),dict(camera='fr3, pre-undistorted',association_max_seconds=.02,actual_rgb_timestamps=[rt[i] for i in ids],rgb_depth_max_error=max(abs(rt[i]-dt[rd[i]]) for i in ids),rgb_pose_max_error=max(abs(rt[i]-pt[rp[i]]) for i in ids),calibration_source='https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats')))
for scene,role in [('office0','calibration'),('apart1','evaluation')]:
    if scene=='apart1':spec=load_apart1_96_spec();poses=load_apart1_96_gt_poses(spec)
    else:
        spec,base,prefix=load_scene_96_spec(scene);tr={a:load_replica_traj(base/f'{prefix}{a}/'/'traj.txt') for a in (1,2)};poses=np.array([tr[s.agent][s.frame_id] for s in spec])
    rows.append(save('replica_'+scene,role,[s.rgb_path for s in spec],[s.depth_path for s in spec],poses,[[600,0,599.5],[0,600,339.5],[0,0,1]],6553.5,(336,196),dict(dataset='MultiReplica, existing Paper2 canonical 96-frame protocol',keys=[s.key for s in spec])))
(OUT/'manifest.json').write_text(json.dumps(dict(scenes=rows,protocol='fixed first10 map / 24 held-out canonical queries; calibration scenes only threshold fitting'),indent=2))
