"""CPU post-hoc evaluation; GT is never provided to inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from src.sota_multiscene.lifecycle import require_scenes,verify_output,read_json,performance_values
from src.sota_multiscene.protocol import evaluate_full96,parse_colmap_images,assert_result,room_auxiliary


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',required=True);ap.add_argument('--gt',required=True)
    a=ap.parse_args();root=Path(a.results);gtdir=Path(a.gt)
    require_scenes(root)
    rows=[]
    for scene in ['apart2','tum_longoffice','scannet_scene0025_00']:
        folder=root/scene
        manifest=folder/'manifest.json'; ids=json.loads(manifest.read_text())['ids']
        with np.load(gtdir/(scene+'.npz'),allow_pickle=False) as z:
            gt_ids=z['keys'].tolist();gt=z['c2w_poses']
            rooms=z['owned_rooms'].tolist() if 'owned_rooms' in z else None
        for method,names in [('vggt',['vggt_joint','ours_vggt']),('pi3',['pi3_joint','ours_pi3']),('svggt',['svggt']),('merg3r',['merg3r_pi3'])]:
            run=folder/method
            for name in names:
                row=dict(scene=scene,method=name,manifest_sha256=sha(manifest),gt_sha256=sha(gtdir/(scene+'.npz')),job_exit_code=None,evaluation_source_sha256=sha(__file__))
                base_row=dict(row)
                try:
                    job=read_json(run/'job.json')
                    row['job_exit_code']=base_row['job_exit_code']=job.get('exit_code')
                    if json.loads((run/'manifest.json').read_text())!=json.loads(manifest.read_text()):
                        raise ValueError('Inference inputs differ from frozen scene manifest')
                    context=read_json(run/'run.json')
                    run_fingerprint=context['provenance_fingerprint']
                    registry=root/'provenance_runs'/(run_fingerprint+'.json')
                    recorded=read_json(registry) if registry.exists() else read_json(root/'provenance.json')
                    expected_fingerprint=hashlib.sha256(json.dumps(recorded,sort_keys=True).encode()).hexdigest()
                    if job.get('run_id')!=context['run_id'] or context['manifest_sha256']!=sha(manifest) or run_fingerprint!=expected_fingerprint:
                        raise ValueError('Job/run/provenance mismatch')
                    row.update(run_id=context['run_id'],provenance_fingerprint=run_fingerprint)
                    prediction=run/(name+'.npz')
                    if method=='merg3r':
                        colmap=run/'native/colmap/images.txt'
                        if job.get('exit_code')!=0:raise ValueError('MERG3R did not finish successfully')
                        verify_output(run,'merg3r_colmap',colmap)
                        pred_ids,poses=parse_colmap_images(colmap,ids)
                        np.savez_compressed(prediction,ids=np.array(pred_ids),c2w=poses)
                    if method!='merg3r':verify_output(run,name,prediction)
                    with np.load(prediction,allow_pickle=False) as p:
                        pred_ids=p['ids'].tolist();poses=p['c2w']
                    if pred_ids!=ids:raise ValueError('Prediction manifest mismatch')
                    metadata={}
                    meta=run/'inference.json'
                    if meta.exists():
                        document=json.loads(meta.read_text())
                        if not isinstance(document,dict) or not isinstance(document.get(name,{}),dict):
                            raise ValueError('Invalid inference metadata object')
                        metadata=document.get(name,{})
                    metrics=evaluate_full96(pred_ids,poses,gt_ids,gt)
                    auxiliary=room_auxiliary(poses,gt,rooms,metrics)
                    seconds,peak=performance_values(metadata)
                    scope=metadata.get('scope','Model forward plus probe/stitch for Ours; excludes loading/export; PyTorch peak allocated CUDA memory')
                    performance=dict(seconds=seconds,peak_vram_mib=peak,scope=scope,container_wall_seconds=job.get('wall_seconds'))
                    row.update(metrics,room_auxiliary=auxiliary,performance=performance,status='measured',prediction_sha256=sha(prediction),
                               prediction=str(prediction),inference=metadata)
                except (ValueError,FileNotFoundError,KeyError,TypeError) as exc:
                    row=dict(base_row,status='failed',reason=str(exc))
                assert_result(row);rows.append(row)
                print(scene,name,row['status'],row.get('ate_rmse_cm',row.get('reason')))
    (root/'f17_results.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()
