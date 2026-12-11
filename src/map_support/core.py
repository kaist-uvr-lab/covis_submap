"""Dense map-support readout. GT geometry is a separate evaluation-only API."""
import numpy as np

def _normalize(x):
    x=np.array(x,dtype=np.float32,copy=True)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<1e-8):raise ValueError('nonfinite/zero key')
    return x/n

def patch_support(query,bank,topk=3):
    q=_normalize(query);b=_normalize(bank)
    if q.ndim!=3 or b.ndim!=4 or b.shape[1]!=q.shape[0] or b.shape[3]!=q.shape[2] or min(b.shape)==0:raise ValueError('expected H,Q,D and F,H,P,D')
    if topk<1:raise ValueError('topk must be positive')
    sims=np.stack([np.einsum('hqd,hpd->qp',q,x,optimize=True)/q.shape[0] for x in b])
    sims=np.clip(sims,-1,1);per=sims.max(2);best_f=per.argmax(0);qi=np.arange(q.shape[1]);best_p=sims[best_f,qi].argmax(1)
    mutual=np.array([sims[f,:,p].argmax()==i for i,(f,p) in enumerate(zip(best_f,best_p))])
    pooled_q=q.mean(1);pooled_b=b.mean(2)
    nq=np.linalg.norm(pooled_q,axis=-1,keepdims=True)
    nb=np.linalg.norm(pooled_b,axis=-1,keepdims=True)
    valid_frames=(nb[...,0]>=1e-8).all(axis=1) & bool((nq>=1e-8).all())
    frame=float('nan')
    if valid_frames.any():
        fq=pooled_q/np.maximum(nq,1e-8)
        fb=pooled_b[valid_frames]/nb[valid_frames]
        frame=float(np.clip(np.einsum('hd,fhd->f',fq,fb).max()/q.shape[0],-1,1))
    return dict(max=per.max(0),topk=np.sort(per,axis=0)[-min(topk,len(b)):].mean(0),frame=np.full(q.shape[1],frame),frame_valid=np.full(q.shape[1],valid_frames.any()),best_frame=best_f,best_patch=best_p,mutual=mutual)

def visibility_labels(query_depth,query_pose,map_depths,map_poses,k,abs_tol=.03,rel_tol=.02):
    d=np.asarray(query_depth,float);h,w=d.shape;y,x=np.indices((h,w));z=d.ravel()
    valid=np.isfinite(z)&(z>.1)&(z<10)
    xyz=np.stack([(x.ravel()-k[0,2])*z/k[0,0],(y.ravel()-k[1,2])*z/k[1,1],z],1)
    world=xyz@query_pose[:3,:3].T+query_pose[:3,3]
    hit=np.zeros(len(z),bool);unknown=np.zeros(len(z),bool)
    for md,mp in zip(map_depths,map_poses):
        cam=(world-mp[:3,3])@mp[:3,:3];zz=cam[:,2]
        safe=np.where(zz>1e-6,zz,1.)
        u=np.rint(k[0,0]*cam[:,0]/safe+k[0,2]);v=np.rint(k[1,1]*cam[:,1]/safe+k[1,2])
        inside=valid&(zz>1e-6)&(u>=0)&(u<w)&(v>=0)&(v<h)
        ids=np.flatnonzero(inside)
        obs=md[v[ids].astype(int),u[ids].astype(int)]
        good=np.isfinite(obs)&(obs>.1)&(obs<10);tol=np.maximum(abs_tol,rel_tol*zz[ids]);delta=obs-zz[ids]
        hit[ids]|=good&(np.abs(delta)<=tol)
        # Missing map depth or query point in front of recorded surface: geometry inconclusive.
        unknown[ids]|=(~good)|(good&(delta>tol))
    labels=np.zeros(len(z),np.int8);labels[unknown|~valid]=-1;labels[hit&valid]=1
    return labels.reshape(h,w)

def patch_labels(labels,patch=14):
    a=np.asarray(labels);h,w=a.shape
    if h%patch or w%patch:raise ValueError('image must divide patch size')
    cells=a.reshape(h//patch,patch,w//patch,patch).transpose(0,2,1,3)
    n=(cells>=0).sum((2,3));positive=(cells==1).sum((2,3));frac=positive/np.maximum(n,1)
    out=np.full(n.shape,-1,np.int8);valid=n>=.8*patch*patch
    out[valid&(frac>=.8)]=1;out[valid&(frac<=.2)]=0
    return out

def fit_thresholds(scores,labels):
    s=np.asarray(scores);y=np.asarray(labels);a=s[(y==1)&np.isfinite(s)];b=s[(y==0)&np.isfinite(s)]
    if len(a)<20 or len(b)<20:raise ValueError('insufficient calibration classes')
    low=float(np.quantile(a,.1));high=float(np.quantile(b,.9));crossed=low>=high
    if crossed:
        center=(low+high)/2;low=center-.02;high=center+.02
    return dict(low=low,high=high,rule='positive_q10 / negative_q90; crossing center +/- .02',crossed=crossed,n_positive=len(a),n_negative=len(b))

def classify(scores,thresholds):
    s=np.asarray(scores);out=np.full(s.shape,-1,np.int8)
    out[np.isfinite(s)&(s<=thresholds['low'])]=0
    out[np.isfinite(s)&(s>=thresholds['high'])]=1
    return out
