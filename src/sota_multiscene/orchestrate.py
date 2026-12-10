"""Remote stdlib-only sequential launcher. Dedicated shadow outputs; no live mutations."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASE = Path('/home/jeonjw/paper2_covis_submap_shadow/f17_20261211')
BASELINES = Path('/home/jeonjw/inference_hub_components/submap-baselines')
from src.sota_multiscene.safety import GPU0_UUID as UUID, validate_launch
from src.sota_multiscene.lifecycle import prepare_output, record_output, hash_source_tree, require_scenes
IMAGE = 'inference-hub/submap-baselines:0.1.0'


def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def make_manifest(folder):
    paths=sorted(p for p in folder.iterdir() if p.suffix.lower() in ['.jpg','.png'])
    ids=[p.stem for p in paths]
    if len(ids)!=96 or len(set(ids))!=96: raise ValueError('Expected 96 unique RGB frames')
    return dict(ids=ids,files=[dict(name=p.name,sha256=digest(p)) for p in paths])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--methods',nargs='+',choices=['vggt','pi3','svggt','merg3r'],default=['vggt','pi3','svggt','merg3r'])
    selected_methods=parser.parse_args().methods
    (BASE/'results').mkdir(parents=True,exist_ok=True)
    (BASE/'cache').mkdir(exist_ok=True)
    # Copy only model code into dedicated shadow storage; never edit or mount live KV source.
    source=Path('/home/jeonjw/inference_hub/thirdparty/kv_tracker/thirdparty/Pi3')
    if not (BASE/'pi3').exists():
        shutil.copytree(source,BASE/'pi3',ignore=shutil.ignore_patterns('.git','__pycache__','*.pyc'))
    if not (BASE/'cache/torch').exists():
        shutil.copytree(BASELINES/'cache/torch',BASE/'cache/torch')
    for scene,src in [('apart2',BASELINES/'data/apart2/combined/images'),
                      ('tum_longoffice',Path('/home/jeonjw/paper2_covis_submap_shadow/data/tum_longoffice'))]:
        dst=BASE/'data'/scene
        if not dst.exists(): shutil.copytree(src,dst,symlinks=False)
    # ScanNet frozen sampler is executed separately before this launcher.
    scenes=['apart2','tum_longoffice','scannet_scene0025_00']
    require_scenes(BASE/'data')
    frozen_manifests={scene:make_manifest(BASE/'data'/scene) for scene in scenes}
    checkpoints=['vggt_slam2/model.pt','kv_tracker/pi3/model.safetensors','dinov3/dinov3_vitb16_timm_meta.pth']
    provenance=dict(gpu_uuid=UUID,image=IMAGE,image_id=subprocess.check_output(['docker','image','inspect',IMAGE,'--format','{{.Id}}'],text=True).strip(),
        checkpoints={p:digest(Path('/home/jeonjw/inference_hub/weights')/p) for p in checkpoints},
        source_hashes={str(p.relative_to(BASE/'src')):digest(p) for p in sorted((BASE/'src').rglob('*.py'))},
        source_commits={p:subprocess.check_output(['git','-C',str(BASELINES/p),'rev-parse','HEAD'],text=True).strip() for p in ['S-VGGT','MERG3R']})
    provenance['model_source_hashes']={str(p):digest(p) for root in [BASE/'pi3',Path('/home/jeonjw/inference_hub/thirdparty/VGGT-SLAM/third_party/vggt/vggt')] for p in sorted(root.rglob('*.py'))}
    provenance['mounted_baseline_contents']={str(root):hash_source_tree(root) for root in [BASELINES/'S-VGGT',BASELINES/'MERG3R',BASELINES/'dinov3',BASELINES/'dino_backbone_hub']}
    registry=BASE/'results/provenance_runs';registry.mkdir(exist_ok=True)
    previous=BASE/'results/provenance.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        old_id=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
        (registry/(old_id+'.json')).write_text(json.dumps(old,indent=2))
    fingerprint=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    (registry/(fingerprint+'.json')).write_text(json.dumps(provenance,indent=2))
    (BASE/'results/provenance.json').write_text(json.dumps(provenance,indent=2))
    summary=[json.loads(p.read_text()) for scene in scenes for method in ['vggt','pi3','svggt','merg3r']
             if method not in selected_methods for p in [BASE/'results'/scene/method/'job.json'] if p.exists()]
    for scene in scenes:
        images=BASE/'data'/scene
        manifest=frozen_manifests[scene]
        scene_out=BASE/'results'/scene;scene_out.mkdir(exist_ok=True)
        (scene_out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        for method in selected_methods:
            out=scene_out/method
            required={'vggt':['vggt_joint','ours_vggt'],'pi3':['pi3_joint','ours_pi3'],
                      'svggt':['svggt'],'merg3r':['merg3r_colmap']}[method]
            context,resumed=prepare_output(out,fingerprint,digest(scene_out/'manifest.json'),required_outputs=required)
            status_file=out/'job.json'
            if resumed is not None:
                summary.append(resumed);continue
            if make_manifest(images)!=manifest: raise RuntimeError('Input changed after scene freeze')
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
            # Never displace other work: abort rather than kill a GPU0 process.
            processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            if UUID in processes: raise RuntimeError('GPU0 acquired by another job; refusing to interfere')
            mounts=[(str(BASE),'/probe-src','ro'),(str(images),'/images','ro'),
                (str(out),'/out','rw'),(str(BASE/'cache'),'/cache','rw'),
                (str(BASE/'pi3'),'/pi3-src','ro'),(str(BASELINES/'S-VGGT'),'/code/S-VGGT','ro'),
                (str(BASELINES/'MERG3R'),'/code/MERG3R','ro'),(str(BASELINES/'dino_backbone_hub'),'/dino','ro'),(str(BASELINES/'dinov3'),'/dinov3','ro'),
                ('/home/jeonjw/inference_hub/thirdparty/VGGT-SLAM/third_party/vggt','/vggt-src','ro'),
                ('/home/jeonjw/inference_hub/weights','/weights','ro')]
            # Only code is exposed at /probe-src; no sibling GT or output folders.
            mounts[0]=(str(BASE/'src'),'/probe-src/src','ro')
            validate_launch(UUID, mounts)
            for source_path,_,_ in mounts:
                if not Path(source_path).exists(): raise FileNotFoundError(source_path)
            cmd=['docker','run','--rm','--name',f'paper2-f17-{scene}-{method}',
                 '--gpus','device='+UUID,'--cpus','8','--memory','48g','--shm-size','4g',
                 '--network','none','--read-only','--tmpfs','/tmp:rw,size=2g',
                 '--user',f'{os.getuid()}:{os.getgid()}','-w','/probe-src']
            for env in ['HOME=/tmp','PYTHONDONTWRITEBYTECODE=1','PYTHONPATH=/probe-src','TORCH_HOME=/cache/torch',
                        'HF_HOME=/cache/hf','HF_HUB_OFFLINE=1','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4',
                        'MPLCONFIGDIR=/tmp/matplotlib','MERG3R_DINOV3_REPO_DIR=/dino',
                        'MERG3R_DINOV3_WEIGHTS_URL=/weights/dinov3/dinov3_vitb16_timm_meta.pth']:
                cmd += ['-e',env]
            for src,dst,mode in mounts: cmd += ['-v',f'{src}:{dst}:{mode}']
            cmd += [IMAGE,'python']
            if method=='merg3r':
                cmd += ['/probe-src/src/sota_multiscene/run_merg3r.py','--dataset','/images','--output_dir','/out/native',
                        '--model','pi3','--sequence_type','shortest_path','--subset_size','32','--overlap','5',
                        '--subsample','1','--splitting_type','interleave','--alignment_type','weighted_iterative',
                        '--format','txt','--stride','10','--global_ba','--lr','0.003','--epoch','300','--max_reproj','8.0','--tracking_type','graph']
            else:
                w,h=(448,336) if scene=='tum_longoffice' else (518,294)
                cmd += ['-m','src.sota_multiscene.run_backbones','--method',method,'--images','/images','--out','/out','--width',str(w),'--height',str(h)]
            job=dict(context,scene=scene,method=method,command=cmd,started_unix=time.time())
            print('START',scene,method,flush=True)
            with (out/'stdout.log').open('w') as log:
                try:
                    r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=2400)
                    job['exit_code']=r.returncode
                except subprocess.TimeoutExpired:
                    subprocess.run(['docker','stop','-t','15',f'paper2-f17-{scene}-{method}'],stdout=log,stderr=subprocess.STDOUT)
                    job['exit_code']=124
            if job['exit_code']==0 and method=='merg3r':
                record_output(out,'merg3r_colmap',out/'native/colmap/images.txt')
            job['wall_seconds']=time.time()-job['started_unix']
            if make_manifest(images)!=manifest: raise RuntimeError('Input changed during inference')
            status_file.write_text(json.dumps(job,indent=2));summary.append(job)
            (BASE/'results/jobs.json').write_text(json.dumps(summary,indent=2))
            print('END',scene,method,job['exit_code'],round(job['wall_seconds'],1),flush=True)


if __name__=='__main__': main()
