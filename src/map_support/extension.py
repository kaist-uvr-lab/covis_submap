"""Frozen-calibration additional-scene evaluation; never refits thresholds."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0,'D:/AI_Workspace/paper2_covis_submap/src/map_support')
from core import patch_support,visibility_labels,patch_labels,classify
from evaluate import metrics
ROOT=Path('D:/AI_Workspace/paper2_f18_results')
FROZEN_HASH='fc7eed47d4cc9ba6643af85338b4b6913e0e3d8347fad474ad12e2c6aaead138'

def evaluation_depth(packet):
    d=np.array(packet['depth'],copy=True)
    if 'static_valid' in packet:
        mask=np.asarray(packet['static_valid'])
        if mask.shape!=d.shape or mask.dtype!=np.bool_:raise ValueError('static mask must match depths and be boolean')
        d[~mask]=0
    return d

def parse_frozen_calibration(payload,expected_hash):
    if hashlib.sha256(payload).hexdigest()!=expected_hash:raise ValueError('frozen calibration hash mismatch')
    return json.loads(payload)

def coarse_summary(scores,labels):
    scores=np.asarray(scores);labels=np.asarray(labels)
    keep=(np.mean(labels>=0,axis=1)>=.5)&np.isfinite(scores).all(axis=1)
    x=np.mean(scores,axis=1)[keep]
    y=np.array([np.mean(row[row>=0]==1) for row in labels[keep]])
    rho=float(spearmanr(x,y).statistic) if len(x)>=3 and np.ptp(x)>0 and np.ptp(y)>0 else None
    return dict(n_frames=len(x),min_gt_label_coverage=.5,spearman_mean_support_vs_observed_fraction=rho,interpretation='Exploratory frame-level rank association; not calibrated area accuracy or dynamic-object recognition')

def main(labels_only=False):
    added=json.loads((ROOT/'additional_manifest.json').read_text())['scenes']
    cal=parse_frozen_calibration((ROOT/'calibration.json').read_bytes(),FROZEN_HASH)
    if labels_only:
        for row in added:
            n=row['scene'];a=np.load(ROOT/f'{n}_gt.npz');d=evaluation_depth(a);ys=[]
            for i in range(10,34):
                pixel=visibility_labels(d[i],a['poses'][i],d[:10],a['poses'][:10],a['intrinsics'],abs_tol=.08 if n.startswith('tum') else .03,rel_tol=.05 if n.startswith('tum') else .02)
                ys.append(patch_labels(pixel))
            np.savez_compressed(ROOT/f'{n}_labels.npz',labels=np.array(ys))
            print(n,'label coverage',float(np.mean(np.array(ys)>=0)),flush=True)
        return
    report=json.loads((ROOT/'metrics.json').read_text());old_frames=json.loads((ROOT/'per_frame.json').read_text());names={r['scene'] for r in added};frames=[r for r in old_frames if r['scene'] not in names]
    for row in added:
        n=row['scene'];keys=np.load(ROOT/f'{n}_keys.npz');y=np.load(ROOT/f'{n}_labels.npz')['labels'].reshape(24,-1);scores={};states={};results={}
        for profile in ('post','pre'):
            bank=keys[profile][:10]
            for condition in ('cache','nocache'):
                qs=keys[profile][10:] if condition=='cache' else keys[f'nocache_{profile}']
                rr=[patch_support(q,bank) for q in qs]
                for field in ('max','topk','frame','best_frame','best_patch','mutual'):scores[f'{condition}_{profile}_{field}']=np.stack([r[field] for r in rr])
                for method in ('max','topk','frame'):
                    k=f'{condition}_{profile}_{method}';s=scores[k];p=classify(s,cal['thresholds'][k]);states[k]=p;r=metrics(s.ravel(),y.ravel(),p.ravel())
                    per=[metrics(s[i],y[i],p[i]) for i in range(24)];mixed=[x['auc'] for x in per if x['auc'] is not None];sub=[per[i]['auc'] for i in range(24) if per[i]['auc'] is not None and (y[i]==1).sum()>=20 and (y[i]==0).sum()>=20]
                    r.update(mixed_frame_macro_auc=float(np.mean(mixed)) if mixed else None,mixed_frame_count=len(mixed),mixed_frame_min20_macro_auc=float(np.mean(sub)) if sub else None,mixed_frame_min20_count=len(sub),coarse_frame=coarse_summary(s,y))
                    results[k]=r
                    frames.extend(dict(scene=n,role='evaluation',query_index=i,canonical_frame=row['canonical_ids'][10+i],method=k,**per[i]) for i in range(24))
        np.savez_compressed(ROOT/f'{n}_scores.npz',**scores);np.savez_compressed(ROOT/f'{n}_states.npz',**states)
        report[n]=dict(role='evaluation',methods=results,evaluation_scope=row['metadata']['evaluation_scope'],quantitative_status=row['metadata'].get('quantitative_status','approximate_geometry'),frozen_calibration_sha256=FROZEN_HASH)
        print(n,results['cache_post_topk'],flush=True)
    # Add the same secondary coarse statistic to original scenes without changing their scores/gates.
    for row in json.loads((ROOT/'manifest.json').read_text())['scenes']:
        n=row['scene'];s=np.load(ROOT/f'{n}_scores.npz');y=np.load(ROOT/f'{n}_labels.npz')['labels'].reshape(24,-1)
        for k,r in report[n]['methods'].items():r['coarse_frame']=coarse_summary(s[k],y)
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False));(ROOT/'per_frame.json').write_text(json.dumps(frames,indent=2,allow_nan=False))
    assert hashlib.sha256((ROOT/'calibration.json').read_bytes()).hexdigest()==FROZEN_HASH

if __name__=='__main__':main('--labels-only' in sys.argv)
