"""Evaluation-only GT labels, frozen calibration, held-out metrics and visual packets."""
from pathlib import Path
import json,time
import numpy as np
from scipy.stats import rankdata
from core import patch_support,visibility_labels,patch_labels,fit_thresholds,classify
ROOT=Path('D:/AI_Workspace/paper2_f18_results')

def require_original_scenes(rows):
    original={'tum_cabinet','tum_longoffice','replica_office0','replica_apart1'}
    if any(row['scene'] not in original for row in rows):
        raise ValueError('Expanded manifest requires extension.py; original evaluator must not overwrite static-mask labels or refit frozen calibration')

def auc(s,y):
    n=int(y.sum());m=len(y)-n
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else None

def ap(s,y):
    if not y.any():return None
    order=np.argsort(-s,kind='stable');s=s[order];y=y[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1];tp=np.cumsum(y)[ends];fp=(ends+1)-tp
    recall=tp/y.sum();precision=tp/(tp+fp)
    return float(np.sum(np.diff(np.r_[0,recall])*precision))

def metrics(s,y,p):
    valid=y>=0;score=s[valid];known=y[valid]==1;pred=p[valid];decided=pred>=0;finite=np.isfinite(score)
    if not len(score):
        return dict(n_valid=0,n_score_valid=0,label_coverage=0.,known_fraction=None,
                    auc=None,unseen_ap=None,decision_coverage=None,selective_error=None,
                    known_iou=None,unseen_iou=None,false_unseen_on_known=None,false_known_on_unseen=None)
    iou=lambda label:float(np.sum((pred==label)&(known==label))/max(np.sum((pred==label)|(known==label)),1))
    return dict(n_valid=int(valid.sum()),label_coverage=float(valid.mean()),known_fraction=float(known.mean()),n_score_valid=int(finite.sum()),auc=auc(score[finite],known[finite]),unseen_ap=ap(-score[finite],~known[finite]),decision_coverage=float(decided.mean()),selective_error=float(np.mean(pred[decided]!=known[decided])) if decided.any() else None,known_iou=iou(1),unseen_iou=iou(0),false_unseen_on_known=float(np.mean(pred[known]==0)) if known.any() else None,false_known_on_unseen=float(np.mean(pred[~known]==1)) if (~known).any() else None)

def build_labels():
    scenes=json.loads((ROOT/'manifest.json').read_text())['scenes'];require_original_scenes(scenes)
    for scene in scenes:
        name=scene['scene'];a=np.load(ROOT/f'{name}_gt.npz');labels=[]
        for i in range(10,34):
            pixel=visibility_labels(a['depth'][i],a['poses'][i],a['depth'][:10],a['poses'][:10],a['intrinsics'],abs_tol=.08 if name.startswith('tum') else .03,rel_tol=.05 if name.startswith('tum') else .02)
            labels.append(patch_labels(pixel))
        np.savez_compressed(ROOT/f'{name}_labels.npz',labels=np.array(labels))
        print(name,'GT labels',dict(zip(*np.unique(labels,return_counts=True))),flush=True)

def main():
    manifest=json.loads((ROOT/'manifest.json').read_text());all_scores={};all_labels={}
    require_original_scenes(manifest['scenes'])
    for row in manifest['scenes']:
        name=row['scene'];keys=np.load(ROOT/f'{name}_keys.npz');all_labels[name]=np.load(ROOT/f'{name}_labels.npz')['labels'].reshape(24,-1)
        scores={};start=time.perf_counter()
        for profile in ('post','pre'):
            bank=keys[profile][:10]
            for condition in ('cache','nocache'):
                q=keys[profile][10:] if condition=='cache' else keys[f'nocache_{profile}']
                results=[patch_support(x,bank) for x in q]
                for field in ('max','topk','frame','best_frame','best_patch','mutual'):scores[f'{condition}_{profile}_{field}']=np.stack([r[field] for r in results])
        np.savez_compressed(ROOT/f'{name}_scores.npz',**scores)
        all_scores[name]=scores
        print(name,'scored',round(time.perf_counter()-start,1),'seconds',flush=True)
    thresholds={};cal=[r['scene'] for r in manifest['scenes'] if r['role']=='calibration'];evaluations={};frames=[]
    for condition in ('cache','nocache'):
        for profile in ('post','pre'):
            for method in ('max','topk','frame'):
                key=f'{condition}_{profile}_{method}'
                thresholds[key]=fit_thresholds(np.concatenate([all_scores[n][key].ravel() for n in cal]),np.concatenate([all_labels[n].ravel() for n in cal]))
    (ROOT/'calibration.json').write_text(json.dumps(dict(calibration_scenes=cal,thresholds=thresholds),indent=2))
    for row in manifest['scenes']:
        name=row['scene'];labels=all_labels[name];states={};report={}
        for key,thr in thresholds.items():
            score=all_scores[name][key];pred=classify(score,thr);states[key]=pred
            report[key]=metrics(score.ravel(),labels.ravel(),pred.ravel())
            per=[metrics(score[qi],labels[qi],pred[qi]) for qi in range(24)]
            mixed=[x['auc'] for x in per if x['auc'] is not None]
            report[key]['mixed_frame_macro_auc']=float(np.mean(mixed)) if mixed else None
            report[key]['mixed_frame_count']=len(mixed)
            substantial=[per[i]['auc'] for i in range(24) if per[i]['auc'] is not None and (labels[i]==1).sum()>=20 and (labels[i]==0).sum()>=20]
            report[key]['mixed_frame_min20_macro_auc']=float(np.mean(substantial)) if substantial else None
            report[key]['mixed_frame_min20_count']=len(substantial)
            for qi in range(24):frames.append(dict(scene=name,role=row['role'],query_index=qi,canonical_frame=row['canonical_ids'][10+qi],method=key,**per[qi]))
        np.savez_compressed(ROOT/f'{name}_states.npz',**states)
        evaluations[name]=dict(role=row['role'],methods=report)
    (ROOT/'metrics.json').write_text(json.dumps(evaluations,indent=2,allow_nan=False))
    (ROOT/'per_frame.json').write_text(json.dumps(frames,indent=2,allow_nan=False))
    print(json.dumps({n:r['methods']['cache_post_topk'] for n,r in evaluations.items() if r['role']=='evaluation'},indent=2))

if __name__=='__main__':
    import sys
    build_labels() if '--labels-only' in sys.argv else main()
