"""Append evaluation-only fr2_desk, ADT kitchen and MultiReplica Apart-2."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image
sys.path.insert(0,'D:/AI_Workspace/paper2_covis_submap')
from src.real_scenes.tum_io import _read_tum_list,associate_timestamps,tum_pose_to_c2w
from src.covis_gt.replica_io import load_replica_traj
from src.generalization.scene_specs import load_scene_96_spec
OUT=Path('D:/AI_Workspace/paper2_f18_results')
PICK=np.r_[np.arange(10),np.linspace(10,95,24).round().astype(int)]

def save(name,paths,depths,poses,k,scale,size,metadata,instances=None,static_ids=None):
    rgb=[];dep=[];hashes=[];valid_static=[]
    for i in PICK:
        rgb.append(np.array(Image.open(paths[i]).convert('RGB').resize(size,Image.Resampling.BICUBIC)))
        dep.append(np.array(Image.open(depths[i]).resize(size,Image.Resampling.NEAREST),dtype=np.float32)/scale)
        hashes.append(hashlib.sha256(Path(paths[i]).read_bytes()).hexdigest())
        if instances is not None:
            ids=np.array(Image.open(instances[i]).resize(size,Image.Resampling.NEAREST))
            valid_static.append(np.isin(ids,static_ids))
    ow,oh=Image.open(paths[0]).size;sx,sy=size[0]/ow,size[1]/oh;kk=np.array(k,float)
    kk[0,0]*=sx;kk[1,1]*=sy;kk[0,2]=(kk[0,2]+.5)*sx-.5;kk[1,2]=(kk[1,2]+.5)*sy-.5
    np.savez_compressed(OUT/f'{name}_rgb.npz',rgb=np.array(rgb),frame_ids=PICK)
    extra={'static_valid':np.array(valid_static)} if valid_static else {}
    np.savez_compressed(OUT/f'{name}_gt.npz',depth=np.array(dep),poses=np.asarray(poses)[PICK],intrinsics=kk,**extra)
    row=dict(scene=name,role='evaluation',n_map=10,n_query=24,resolution=list(size),canonical_ids=PICK.tolist(),source_rgb_paths=[str(paths[i]) for i in PICK],source_rgb_sha256=hashes,metadata=metadata)
    print(name,'prepared',flush=True);return row

def main():
    root=Path('Z:/dataset/tum/rgbd_dataset_freiburg2_desk')
    rt,rr=_read_tum_list(root/'rgb.txt');dt,dr=_read_tum_list(root/'depth.txt');pt,pr=_read_tum_list(root/'groundtruth.txt')
    rd=dict(associate_timestamps(rt,dt));rp=dict(associate_timestamps(rt,pt));good=[i for i in range(len(rt)) if i in rd and i in rp]
    ids=np.array(good)[np.linspace(0,len(good)-1,96).round().astype(int)];paths=[root/rr[i][0] for i in ids];depths=[root/dr[rd[i]][0] for i in ids];poses=[tum_pose_to_c2w(*map(float,pr[rp[i]][:7])) for i in ids]
    rows=[save('tum_fr2_desk',paths,depths,poses,[[525,0,319.5],[0,525,239.5],[0,0,1]],5000.,(336,252),dict(camera='TUM recommended ROS default pinhole for pre-registered depth; no extra undistortion',association_max_seconds=.02,rgb_depth_max_error=max(abs(rt[i]-dt[rd[i]]) for i in ids),rgb_pose_max_error=max(abs(rt[i]-pt[rp[i]]) for i in ids),calibration_source='https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats',evaluation_scope='approximate static-surface visibility'))]
    name='Apartment_release_multiskeleton_party_seq102_M1292';base=Path('Z:/dataset/ADT_converted')/name;raw=Path('Z:/dataset/Aria_Digitial_Twin')/name
    objects=json.loads((raw/'instances.json').read_text());mapping=json.loads((base.parent/'instance_id_map.json').read_text())['id2compact']
    static_ids=[mapping[k] for k,v in objects.items() if v.get('motion_type')=='static' and k in mapping]
    all_rgb=sorted((base/'rgb').glob('*.png'))
    if not all_rgb:all_rgb=sorted((base/'rgb').glob('*.jpg'))
    physical=np.linspace(0,len(all_rgb)-1,96).round().astype(int);paths=[all_rgb[i] for i in physical];depths=[base/'depth'/f'{p.stem}.png' for p in paths];instances=[base/'instance'/f'{p.stem}.png' for p in paths];poses=[np.loadtxt(base/'pose'/f'{p.stem}.txt') for p in paths]
    rows.append(save('adt_party_kitchen',paths,depths,poses,np.loadtxt(base/'intrinsic.txt'),1000.,(336,336),dict(dataset=name,actual_frame_ids=physical[PICK].tolist(),evaluation_scope='STATIC annotated instances only; dynamic, unannotated and background ID0 excluded from GT, never from model input',static_compact_ids=static_ids,instance_metadata_sha256=hashlib.sha256((raw/'instances.json').read_bytes()).hexdigest(),id_map_sha256=hashlib.sha256((base.parent/'instance_id_map.json').read_bytes()).hexdigest(),existing_rotation='CW90 already applied; not applied again'),instances,static_ids))
    spec,base,prefix=load_scene_96_spec('apart2');tr={a:load_replica_traj(base/f'{prefix}{a}'/'traj.txt') for a in (1,2)};poses=np.array([tr[s.agent][s.frame_id] for s in spec])
    rows.append(save('replica_apart2',[s.rgb_path for s in spec],[s.depth_path for s in spec],poses,[[600,0,599.5],[0,600,339.5],[0,0,1]],6553.5,(336,196),dict(dataset='MultiReplica Apart-2, canonical two-agent96-frame protocol',keys=[s.key for s in spec],evaluation_scope='static-surface visibility')))
    for row in rows:
        if row['scene']=='adt_party_kitchen':
            row['metadata']['quantitative_status']='proxy_only'
            row['metadata']['evaluation_scope']='Digital-twin static-instance proxy only: converted GT omits human silhouettes and can label surfaces behind people. Not valid RGB-visible-surface GT; exclude from quantitative efficacy evidence.'
            row['metadata']['human_instances_missing_from_compact_mapping']=[k for k,v in objects.items() if v.get('instance_type')=='human' and k not in mapping]
    current=json.loads((OUT/'manifest.json').read_text());names={r['scene'] for r in rows};current['scenes']=[r for r in current['scenes'] if r['scene'] not in names]+rows
    current['extension']='evaluation only; original calibration frozen';(OUT/'manifest.json').write_text(json.dumps(current,indent=2));(OUT/'additional_manifest.json').write_text(json.dumps(dict(scenes=rows),indent=2))

if __name__=='__main__':main()
