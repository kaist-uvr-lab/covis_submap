"""Local full-sequence geometry and held-out colored pointmap evaluation."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import lpips
import skimage
from skimage.metrics import structural_similarity
from src.adaptive_kf.real_core import fit_sim3,transform_points,render_points,check_cell,file_sha,save_json
from src.adaptive_kf.audit import quality_gate_f20

def metric_model():
    torch.set_num_threads(4)
    return lpips.LPIPS(net='alex').cpu().eval()

def image_metrics(pred,truth,model):
    p=np.asarray(pred,dtype=np.float32);t=np.asarray(truth,dtype=np.float32)
    mse=float(np.mean((p.astype(float)-t)**2));perfect=mse==0
    psnr=None if perfect else float(10*np.log10(1/mse))
    ssim=float(structural_similarity(t,p,data_range=1.,channel_axis=-1,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
    with torch.inference_mode():
        distance=float(model(torch.from_numpy(p.transpose(2,0,1).copy())[None]*2-1,torch.from_numpy(t.transpose(2,0,1).copy())[None]*2-1).item())
    return dict(psnr_db=psnr,psnr_perfect=perfect,mse=mse,ssim=ssim,lpips=distance)

def aggregate_psnr(views):
    mse=float(np.mean([v['mse'] for v in views]))
    return (None,True) if mse==0 else (float(10*np.log10(1/mse)),False)

def evaluate_cell(root,meta,model,save=True,return_masks=False):
    root=Path(root);raw=np.load(root/'gpu'/meta['path']);check_cell(raw)
    rgb=np.load(root/'desk_input.npz')['rgb'];gt=np.load(root/'desk_eval.npz');poses=raw['poses']
    fit=fit_sim3(poses[:,:3,3],gt['poses'][:,:3,3]);aligned=transform_points(poses[:,:3,3],fit)
    ate=float(np.sqrt(np.mean(np.sum((aligned-gt['poses'][:,:3,3])**2,axis=1))))
    points=transform_points(raw['points'].reshape(-1,3),fit).astype(np.float32)
    colors=rgb[raw['kf_indices']].reshape(-1,3).astype(np.float32)/255
    views=[];renders=[];masks=[]
    for i,(camera,truth) in enumerate(zip(gt['heldout_poses'],gt['heldout_rgb'])):
        rendered,coverage,mask=render_points(points,colors,camera,gt['intrinsics'],252,336,return_mask=True)
        metrics=image_metrics(rendered,truth.astype(np.float32)/255,model);metrics['coverage']=coverage
        views.append(metrics);renders.append(rendered);masks.append(mask)
    aggregate,perfect=aggregate_psnr(views)
    result=dict(ate_m=ate,psnr_db=aggregate,psnr_perfect=perfect,ssim=float(np.mean([v['ssim'] for v in views])),lpips=float(np.mean([v['lpips'] for v in views])),coverage=float(np.mean([v['coverage'] for v in views])),per_view=views,alignment=fit,n_kf=len(raw['kf_indices']),mapping_seconds=float(np.median(raw['mapping_seconds'])),mapping_repeats=raw['mapping_seconds'].tolist(),tracking_seconds=meta['tracking_seconds'])
    if save:
        key=meta['mapper']+'_'+meta['method'];np.savez_compressed(root/f'{key}_renders.npz',rgb=np.array(renders),mask=np.array(masks));save_json(root/f'{key}_metrics.json',result)
    return (result,np.array(renders),np.array(masks)) if return_masks else (result,np.array(renders))

def evaluate(root):
    root=Path(root);run=json.loads((root/'gpu/run.json').read_text());inputs=json.loads((root/'inputs.json').read_text());model=metric_model();metrics={}
    trace=json.loads((root/'gpu/desk_trace/trace.json').read_text())
    for meta in run['cells']:
        key=meta['mapper']+'_'+meta['method'];metrics[key],_=evaluate_cell(root,meta,model)
        print(key,{k:metrics[key][k] for k in ('n_kf','ate_m','psnr_db','ssim','lpips','mapping_seconds')},flush=True)
    comparisons=compare_all(root,metrics,inputs,trace)
    report=dict(metrics=metrics,comparisons=comparisons,overall_research_success=comparisons['pi3_adaptive']['research_success'])
    report.update(report_diagnostics(root,run,trace))
    report['common_coverage_diagnostic']=common_coverage(root)
    save_json(root/'results.json',report)

def report_diagnostics(root,run,trace):
    root=Path(root)
    report=dict(selector=dict(n_kf=len(trace['selected_ids']),wall_seconds=trace['wall_seconds'],score_seconds=trace['score_seconds'],graph_connected=trace['graph_connected'],nondegenerate=trace['nondegenerate']),metric_environment=dict(torch=str(torch.__version__),skimage=skimage.__version__,device='cpu',dtype='float32',alexnet_sha=file_sha('D:/AI_Workspace/cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth'),linear_sha=file_sha(Path(lpips.__file__).parent/'weights/v0.1/alex.pth')))
    report['cost_breakdown']={}
    for meta in run['cells']:
        key=meta['mapper']+'_'+meta['method'];adaptive=meta['method']=='adaptive'
        selector=sum(c['seconds'] for c in trace['calls']) if adaptive else 0.
        score=trace['score_seconds'] if adaptive else 0.
        mapping=next(c['seconds'] for c in meta['calls'] if c['role']=='mapping' and c['repeat']==2)
        tracking=meta['tracking_seconds'];transfer=run['input_prepare_transfer_seconds']['desk']
        report['cost_breakdown'][key]=dict(selector_forward_capture_seconds=selector,selector_cpu_score_seconds=score,mapping_repeat2_seconds=mapping,mapping_forward_median3_seconds=float(np.median(np.load(root/'gpu'/meta['path'])['mapping_seconds'])),tracking_forward_seconds=tracking,input_prepare_transfer_seconds=transfer,logical_sum_seconds=selector+score+mapping+tracking+transfer,not_end_to_end=True)
    report['bank_size_diagnostic']=[dict(ordinal=r['ordinal'],bank_size=len(r['map_ids']),score_mean=float(np.mean(r['scores'])),known_rate=float(np.mean(np.array(r['scores'])>=trace['profile']['high'])),novel_rate=float(np.mean(np.array(r['scores'])<=trace['profile']['low']))) for r in trace['records']]
    from src.map_support import core
    report['replay_module']=dict(path='src/map_support/core.py',sha=file_sha(core.__file__),claim='integrity and determinism, not independent implementation')
    return report

def common_coverage(root):
    root=Path(root);truth=np.load(root/'desk_eval.npz')['heldout_rgb'].astype(np.float32)/255
    result={}
    for backbone in ('pi3','vggt'):
        arrays={m:np.load(root/f'{backbone}_{m}_renders.npz') for m in ('full96','adaptive','uniform')}
        common=np.logical_and.reduce([a['mask'] for a in arrays.values()])
        rows=[]
        for i,mask in enumerate(common):
            row=dict(coverage=float(mask.mean()),n_pixels=int(mask.sum()))
            for method,a in arrays.items():
                mse=float(np.mean((a['rgb'][i][mask].astype(float)-truth[i][mask])**2)) if mask.any() else None
                row[method]=dict(psnr_db=None if mse is None or mse==0 else float(10*np.log10(1/mse)),perfect=mse==0,valid=mse is not None)
            rows.append(row)
        result[backbone]=rows
    return result

def compare_all(root,metrics,inputs,trace):
    root=Path(root)
    def envelope(key):
        b=key.split('_')[0];m=metrics[key]
        return {**{k:m[k] for k in ('ate_m','psnr_db','psnr_perfect','ssim','lpips','n_kf','mapping_seconds')},'split_sha':file_sha(root/'inputs.json'),'input_ids':inputs['scenes']['desk']['input_ids'],'holdout_ids':inputs['scenes']['desk']['heldout_ids'],'backbone':b,'renderer_sha':file_sha(Path(__file__).with_name('real_core.py')),'map_version':1,'n_pose_expected':96,'n_pose_valid':96,'n_render_expected':12,'n_render_valid':12,'ate_alignment':'single_global_sim3','timing_scope':'cuda_synchronized_backbone_forward_median3'}
    comparisons={}
    for b in ('pi3','vggt'):
        for method in ('adaptive','uniform'):
            result=quality_gate_f20(envelope(b+'_full96'),envelope(b+'_'+method))
            result['mapping_forward_speed_pass']=metrics[b+'_'+method]['mapping_seconds']<metrics[b+'_full96']['mapping_seconds']
            result['research_success']=bool(result['numeric_success'] and trace['graph_connected'] and trace['nondegenerate']) if method=='adaptive' else False
            comparisons[b+'_'+method]=result
    return comparisons

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);evaluate(p.parse_args().root)
