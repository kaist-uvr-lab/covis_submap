"""Byte-exact calibration and auditable query-conditioned key banks."""
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from .core import patch_support
except ImportError:
    from core import patch_support


def write_json_hashed(path, payload):
    data = json.dumps(payload, indent=2, allow_nan=False).encode('utf-8')
    Path(path).write_bytes(data)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_joint_key_archive(path, banks, queries, map_ids, query_ids, **extra):
    map_ids=np.asarray(map_ids);query_ids=np.asarray(query_ids)
    if len(set(map_ids.tolist()))!=len(map_ids) or len(set(query_ids.tolist()))!=len(query_ids):
        raise ValueError('duplicate identities')
    if set(map_ids.tolist()) & set(query_ids.tolist()):raise ValueError('map/query overlap')
    if not banks or set(banks)!=set(queries):raise ValueError('profile mismatch')
    out=dict(extra,map_frame_ids=map_ids,query_frame_ids=query_ids,archive_version=np.array(1))
    for p,b in banks.items():
        b=np.asarray(b);q=np.asarray(queries[p])
        if b.ndim!=5 or q.ndim!=4 or b.shape[:2]!=(len(query_ids),len(map_ids)) or b.shape[2:]!=q.shape[1:] or len(q)!=len(query_ids):
            raise ValueError('joint bank/query shape mismatch')
        if not np.isfinite(b).all() or not np.isfinite(q).all():raise ValueError('nonfinite keys')
        out[f'joint_map_{p}']=b;out[f'joint_query_{p}']=q
    np.savez_compressed(path,**out)


def verify_joint_key_archive(path, scores, topk=3):
    with np.load(path,allow_pickle=False) as a:
        required={'archive_version','map_frame_ids','query_frame_ids'}
        if not required.issubset(a.files) or a['archive_version'].shape!=() or int(a['archive_version'])!=1:
            raise ValueError('missing/invalid archive version or identities')
        mids=a['map_frame_ids'];qids=a['query_frame_ids']
        if mids.ndim!=1 or qids.ndim!=1 or not len(mids) or not len(qids):raise ValueError('empty/invalid identities')
        if len(set(mids.tolist()))!=len(mids) or len(set(qids.tolist()))!=len(qids) or set(mids.tolist())&set(qids.tolist()):raise ValueError('duplicate/overlapping identities')
        profiles=[p for p in ('pre','post') if f'joint_map_{p}' in a]
        if not profiles:raise ValueError('legacy archive lacks joint map provenance')
        if {p for p in ('pre','post') if f'joint_query_{p}' in a}!=set(profiles):raise ValueError('profile mismatch')
        score_profiles={p for p in ('pre','post') if any(k.startswith(f'cache_{p}_') for k in scores)}
        if score_profiles!=set(profiles):raise ValueError('score profile mismatch')
        for p in profiles:
            queries=a[f'joint_query_{p}'];banks=a[f'joint_map_{p}']
            if banks.ndim!=5 or queries.ndim!=4 or min(banks.shape)==0 or banks.shape[:2]!=(len(qids),len(mids)) or queries.shape!=(len(qids),*banks.shape[2:]):raise ValueError('joint bank/query shape mismatch')
            for field in ('max','topk','best_frame','best_patch','mutual'):
                key=f'cache_{p}_{field}'
                if key not in scores or np.asarray(scores[key]).shape!=(len(qids),queries.shape[2]):raise ValueError('score count/shape mismatch')
            for i,(q,b) in enumerate(zip(queries,banks)):
                row=patch_support(q,b,topk=topk)
                for field in ('max','topk','best_frame','best_patch','mutual'):
                    expected=np.asarray(scores[f'cache_{p}_{field}'])[i]
                    same=np.allclose(row[field],expected,atol=1e-6,rtol=1e-6) if field in ('max','topk') else np.array_equal(row[field],expected)
                    if not same:raise ValueError(f'joint replay mismatch: {p}/{i}/{field}')
    return True


def pack_scores(scores,states):
    def finite_list(values):
        a=np.round(np.asarray(values),5).astype(object)
        a[~np.isfinite(np.asarray(values))]=None
        return a.tolist()
    return dict(scores={k:finite_list(scores[k]) for k in scores if k.endswith(('_max','_topk','_frame')) and not k.endswith('best_frame')},
                states={k:states[k].tolist() for k in states},
                best={k:scores[k].tolist() for k in scores if k.endswith(('best_frame','best_patch','mutual'))})
