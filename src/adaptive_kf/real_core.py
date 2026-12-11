"""Geometry/evidence primitives for the fixed-policy real mapping pilot."""
from pathlib import Path
import hashlib
import json
import numpy as np

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def fit_sim3(source,target):
    a=np.asarray(source,dtype=np.float64);b=np.asarray(target,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid alignment points')
    ac=a-a.mean(0);bc=b-b.mean(0)
    for centered in (ac,bc):
        singular=np.linalg.svd(centered,compute_uv=False)
        if singular[0]<=1e-12 or singular[1]/singular[0]<=1e-6:raise ValueError('degenerate alignment')
    u,d,vt=np.linalg.svd(bc.T@ac/len(a));sign=np.ones(3);sign[-1]=np.sign(np.linalg.det(u@vt))
    rotation=u@np.diag(sign)@vt;scale=float(np.dot(d,sign)/np.mean(np.sum(ac*ac,axis=1)))
    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid scale')
    translation=b.mean(0)-scale*(rotation@a.mean(0))
    residual=scale*(ac@rotation.T)-bc
    return dict(scale=scale,rotation=rotation.tolist(),translation=translation.tolist(),source_singular=np.linalg.svd(ac,compute_uv=False).tolist(),target_singular=np.linalg.svd(bc,compute_uv=False).tolist(),normalized_residual=float(np.linalg.norm(residual)/np.linalg.norm(bc)))

def transform_points(points,fit):
    return fit['scale']*(np.asarray(points)@np.asarray(fit['rotation']).T)+fit['translation']

def transform_poses(poses,fit):
    out=np.array(poses,dtype=float,copy=True)
    out[...,:3,:3]=np.asarray(fit['rotation'])@out[...,:3,:3]
    out[...,:3,3]=transform_points(out[...,:3,3],fit)
    return out

def camera_points_to_map(local,poses):
    return np.einsum('nij,nhwj->nhwi',poses[:,:3,:3],local)+poses[:,None,None,:3,3]

def render_points(points,colors,pose,k,height,width,radius=1,return_mask=False):
    p=np.asarray(points).reshape(-1,3);c=np.asarray(colors).reshape(-1,3)
    if len(p)!=len(c):raise ValueError('point/color mismatch')
    camera=(p-np.asarray(pose)[:3,3])@np.asarray(pose)[:3,:3]
    valid=np.isfinite(camera).all(1)&np.isfinite(c).all(1)&(camera[:,2]>1e-6)
    source=np.flatnonzero(valid);v=camera[valid]
    x=np.floor(k[0,0]*v[:,0]/v[:,2]+k[0,2]+.5).astype(np.int64)
    y=np.floor(k[1,1]*v[:,1]/v[:,2]+k[1,2]+.5).astype(np.int64)
    near=(x>=-radius)&(x<width+radius)&(y>=-radius)&(y<height+radius)
    x=x[near];y=y[near];z=v[near,2];source=source[near]
    depth=np.full(height*width,np.inf);winner=np.full(height*width,len(p),dtype=np.int64)
    offsets=[(dy,dx) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1)]
    for dy,dx in offsets:
        xx=x+dx;yy=y+dy;ok=(xx>=0)&(xx<width)&(yy>=0)&(yy<height)
        np.minimum.at(depth,yy[ok]*width+xx[ok],z[ok])
    for dy,dx in offsets:
        xx=x+dx;yy=y+dy;ok=(xx>=0)&(xx<width)&(yy>=0)&(yy<height)
        pix=yy[ok]*width+xx[ok];same=z[ok]==depth[pix]
        np.minimum.at(winner,pix[same],source[ok][same])
    seen=winner<len(p);out=np.zeros((height*width,3),np.float32);out[seen]=c[winner[seen]]
    result=(out.reshape(height,width,3),float(seen.mean()))
    return (*result,seen.reshape(height,width)) if return_mask else result

def check_cell(cell):
    poses=np.asarray(cell['poses']);points=np.asarray(cell['points']);ids=np.asarray(cell['kf_indices']);times=np.asarray(cell['mapping_seconds'])
    if poses.shape!=(96,4,4) or not np.isfinite(poses).all():raise ValueError('all96 poses required')
    r=poses[:,:3,:3]
    if not np.allclose(poses[:,3],[0,0,0,1],rtol=0,atol=1e-5) or not np.allclose(r.transpose(0,2,1)@r,np.eye(3),rtol=0,atol=1e-3) or not np.allclose(np.linalg.det(r),1,rtol=0,atol=1e-3):raise ValueError('poses are not SE3')
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)<4 or len(set(ids.tolist()))!=len(ids) or np.any(ids<0) or np.any(ids>=96) or np.any(np.diff(ids)<=0):raise ValueError('invalid KF identities')
    if points.ndim!=4 or points.shape[0]!=len(ids) or points.shape[-1]!=3 or not np.isfinite(points).all():raise ValueError('invalid pointmap')
    if times.shape!=(3,) or not np.isfinite(times).all() or np.any(times<=0):raise ValueError('three positive mapping times required')
    if 'intrinsics' in cell:
        k=np.asarray(cell['intrinsics'])
        if k.shape!=(len(ids),3,3) or not np.isfinite(k).all() or np.any(k[:,0,0]<=0) or np.any(k[:,1,1]<=0) or not np.allclose(k[:,2],[0,0,1],rtol=0,atol=1e-5):raise ValueError('invalid predicted intrinsics')
