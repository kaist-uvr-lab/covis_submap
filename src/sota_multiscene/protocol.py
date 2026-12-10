"""Full-96 global Sim(3) and isolated GPU launch contracts."""
from pathlib import Path
import numpy as np
from src.eval.sim3_eval import align_sim3_umeyama

from src.sota_multiscene.safety import GPU0_UUID, validate_launch


def validate_ids(ids):
    if len(ids) != 96 or len(set(ids)) != 96 or not all(isinstance(x, str) and x for x in ids):
        raise ValueError('Exactly 96 unique nonempty frame IDs required')


def validate_poses(poses, n):
    p = np.asarray(poses, dtype=np.float64)
    if p.shape != (n, 4, 4) or not np.isfinite(p).all():
        raise ValueError('Invalid/missing/nonfinite poses')
    if not np.allclose(p[:, 3, :], [0, 0, 0, 1], atol=1e-5):
        raise ValueError('Invalid homogeneous row')
    r = p[:, :3, :3]
    if not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=2e-3) or not np.allclose(np.linalg.det(r), 1, atol=2e-3):
        raise ValueError('Invalid pose rotation')
    return p


def evaluate_full96(ids, pred_c2w, gt_ids, gt_c2w):
    validate_ids(ids); validate_ids(gt_ids)
    if list(ids) != list(gt_ids):
        raise ValueError('Frame order mismatch; reconcile by explicit ID before evaluation')
    pred = validate_poses(pred_c2w, 96)
    gt = validate_poses(gt_c2w, 96)
    fit = align_sim3_umeyama(pred[:, :3, 3], gt[:, :3, 3])
    return dict(n_frames=96, alignment='single_global_sim3', ate_rmse_m=fit.rmse_m,
                ate_rmse_cm=fit.rmse_m * 100, median_cm=fit.median_m * 100,
                scale=fit.scale, rotation=fit.rotation.tolist(), translation=fit.translation.tolist())


def w2c_to_c2w(extrinsics):
    e = np.asarray(extrinsics, dtype=float)
    if e.ndim != 3 or e.shape[1:] not in [(3, 4), (4, 4)] or not np.isfinite(e).all():
        raise ValueError('Invalid extrinsics')
    p = np.repeat(np.eye(4)[None], len(e), axis=0)
    p[:, :3, :3] = e[:, :3, :3].transpose(0, 2, 1)
    p[:, :3, 3] = -np.einsum('nij,nj->ni', p[:, :3, :3], e[:, :3, 3])
    return validate_poses(p, len(e))


def parse_colmap_images(path, expected_ids):
    from scipy.spatial.transform import Rotation
    found = {}
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if not f or f[0].startswith('#') or len(f) < 10: continue
        if Path(f[9]).suffix.lower() not in ['.png', '.jpg', '.jpeg']: continue
        key = Path(f[9]).stem
        if key in found: raise ValueError('Duplicate COLMAP image')
        q = np.array(f[1:5], float)
        if not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1, atol=1e-3):
            raise ValueError('Invalid COLMAP quaternion')
        e = np.zeros((3, 4)); e[:, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        e[:, 3] = np.array(f[5:8], float)
        found[key] = e
    if set(found) != set(expected_ids) or len(found) != len(expected_ids):
        raise ValueError('COLMAP missing/extra frames')
    return list(expected_ids), w2c_to_c2w(np.stack([found[x] for x in expected_ids]))



def assert_result(record):
    if record.get('status') not in ['measured', 'failed', 'unavailable']:
        raise ValueError('Unknown measurement state')
    if record['status'] == 'measured':
        if not record.get('prediction_sha256') or not record.get('manifest_sha256'):
            raise ValueError('Missing measured provenance')
        if not np.isfinite(record.get('ate_rmse_cm', np.nan)) or record.get('n_frames') != 96:
            raise ValueError('Invalid measured metric')
    elif 'ate_rmse_cm' in record:
        raise ValueError('Failed/unavailable result cannot have an ATE')


def room_auxiliary(pred, gt, labels, global_metrics):
    if labels is None:
        return dict(status='not_applicable',reason='GT has no owned_rooms labels')
    labels=np.asarray(labels)
    if labels.shape!=(96,):raise ValueError('Invalid owned_rooms shape')
    rooms=sorted(set(labels.tolist()))
    if len(rooms)!=2 or any(np.sum(labels==r)<3 for r in rooms):
        return dict(status='not_applicable',reason='Requires exactly two rooms with >=3 frames each')
    from src.eval.sim3_eval import compute_inter_room_error
    transformed=global_metrics['scale']*(pred[:,:3,3]@np.asarray(global_metrics['rotation']).T)+global_metrics['translation']
    errors=np.linalg.norm(transformed-gt[:,:3,3],axis=1)
    per_room={r:dict(n=int(np.sum(labels==r)),rmse_m=float(np.sqrt(np.mean(errors[labels==r]**2)))) for r in rooms}
    a,b=('living','dining') if set(rooms)=={'living','dining'} else rooms
    status='measured'
    try:
        relative=compute_inter_room_error(pred[:,:3,3],gt[:,:3,3],labels,a,b)
    except (ValueError,np.linalg.LinAlgError) as exc:
        status='partial'
        relative=dict(status='unavailable',reason=str(exc))
    return dict(status=status,per_room_under_global_sim3=per_room,inter_room_relative_error=relative,
                note='Primary ATE uses one global Sim3; independent room fits are diagnostic only, never substituted for primary ATE.')
