from pathlib import Path
import json,numpy as np
ROOT=Path('D:/AI_Workspace/paper2_f18_results')
manifest=json.loads((ROOT/'manifest.json').read_text());cal=json.loads((ROOT/'calibration.json').read_text())
assert set(cal['calibration_scenes'])=={'tum_cabinet','replica_office0'}
for row in manifest['scenes']:
    n=row['scene'];a=np.load(ROOT/f'{n}_rgb.npz');g=np.load(ROOT/f'{n}_gt.npz');k=np.load(ROOT/f'{n}_keys.npz');s=np.load(ROOT/f'{n}_scores.npz');y=np.load(ROOT/f'{n}_labels.npz')['labels'];r=json.loads((ROOT/f'{n}_run.json').read_text())
    assert len(np.unique(a['frame_ids']))==34 and not set(a['frame_ids'][:10])&set(a['frame_ids'][10:])
    assert r['hook_pose_max_abs_diff']<=1e-6
    assert np.isfinite(k['pre']).all() and np.isfinite(k['post']).all()
    assert y.shape[0]==24 and y.shape[1]*y.shape[2]==s['cache_post_topk'].shape[1]
    for field in ['cache_post_max','cache_post_topk','nocache_post_topk']:assert np.isfinite(s[field]).all() and np.all(np.abs(s[field])<=1.00001)
    assert np.all(s['cache_post_topk']<=s['cache_post_max']+1e-6)
    assert np.all((s['cache_post_best_frame']>=0)&(s['cache_post_best_frame']<10))
    assert np.all((s['cache_post_best_patch']>=0)&(s['cache_post_best_patch']<y.shape[1]*y.shape[2]))
    assert np.allclose(np.linalg.det(g['poses'][:,:3,:3]),1,atol=1e-5)
print('PASS:',len(manifest['scenes']),'scenes; splits, hooks, real keys/scores, dimensions, ordering, indices, rotations')
