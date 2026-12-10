"""GT-free inference; evaluation runs in a separate process without a GPU."""
import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from src.sota_multiscene.lifecycle import record_output, read_json, digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['vggt', 'pi3', 'svggt'], required=True)
    ap.add_argument('--images', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--width', type=int, default=518); ap.add_argument('--height', type=int, default=294)
    a = ap.parse_args()
    from src.sota_multiscene.protocol import validate_ids, w2c_to_c2w
    paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in ['.jpg', '.png'])
    ids = [p.stem for p in paths]; validate_ids(ids)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    manifest = dict(ids=ids, files=[dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])
    context=read_json(out/'run.json')
    if read_json(out/'manifest.json')!=manifest or digest(out/'manifest.json')!=context['manifest_sha256']:
        raise ValueError('Input manifest differs from run context')
    torch.manual_seed(33); np.random.seed(33)
    if torch.cuda.device_count() != 1: raise RuntimeError('Expected exactly one exposed GPU')
    device = torch.device('cuda:0')
    records = {}

    def save(name, poses, meta):
        np.savez_compressed(out / (name + '.npz'), ids=np.array(ids), c2w=poses)
        record_output(out,name,out/(name+'.npz'))
        records[name] = dict(meta, seed=33, resolution=[a.width, a.height])
        (out / 'inference.json').write_text(json.dumps(records, indent=2))

    if a.method == 'svggt':
        sys.path.insert(0, '/code/S-VGGT')
        from PIL import Image
        from vggt.models.vggt import VGGT
        from vggt.utils.eval_utils import get_vgg_input_imgs
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        model = VGGT(merging=None).eval()
        inc = model.load_state_dict(torch.load('/weights/vggt_slam2/model.pt', map_location='cpu'), strict=False)
        if inc.missing_keys or any(not x.startswith(('point_head.', 'track_head.')) for x in inc.unexpected_keys):
            raise RuntimeError(str(inc))
        model = model.to(device=device, dtype=torch.bfloat16)
        imgs, w, h = get_vgg_input_imgs([np.asarray(Image.open(p).convert('RGB')) for p in paths])
        model.update_patch_dimensions(w, h)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(imgs.to(device, dtype=torch.bfloat16), image_paths=[str(p) for p in paths], num_groups=-1)
        torch.cuda.synchronize(); elapsed = time.perf_counter() - t
        e, _ = pose_encoding_to_extri_intri(pred['pose_enc'].float(), imgs.shape[-2:])
        save('svggt', w2c_to_c2w(e[0].float().cpu().numpy()), dict(seconds=elapsed,
             peak_vram_mib=torch.cuda.max_memory_allocated()/2**20, groups=pred.get('num_groups_auto'),
             native_resolution=list(imgs.shape[-2:]), checkpoint_caveat='Official VGGT weights; equivalence to model_tracker_fixed_e20.pt unverified'))
        return

    from src.backbone_vggt.run_vggt_c4_gpu0 import _load_images_tensor
    from src.eval.sim3_eval import align_sim3_umeyama
    from src.interventions.auto_partition import partition_from_similarity_matrix
    from src.backbone_vggt.wide_margin_gate import evaluate_wide_margin_gate, WideMarginGateConfig
    if a.method == 'vggt':
        sys.path.insert(0, '/vggt-src')
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        from src.backbone_vggt.run_vggt_c4_gpu0 import (load_vggt_c4_checkpoint_checked,
            _run_vggt_forward, _probe_vggt_layer_k_only, run_vggt_gated_c4)
        model = VGGT()
        ckpt = torch.load('/weights/vggt_slam2/model.pt', map_location='cpu')
        load_vggt_c4_checkpoint_checked(model, ckpt); del ckpt
        model = model.to(device).eval()
        def forward(indices):
            imgs = _load_images_tensor([paths[i] for i in indices], a.width, a.height, device)
            r = _run_vggt_forward(model, imgs, pose_encoding_to_extri_intri, device)
            del imgs; gc.collect(); torch.cuda.empty_cache()
            return r
        joint = forward(list(range(96)))
        save('vggt_joint', joint['c2w'], dict(seconds=joint['elapsed_sec'], peak_vram_mib=joint['peak_vram_mib']))
        # Retain only poses and scalar metrics, avoiding a full joint dense map during C4.
        joint.pop('pts', None); joint.pop('conf', None)
        imgs = _load_images_tensor(paths, a.width, a.height, device)
        probe = _probe_vggt_layer_k_only(model, imgs, 22, device)
        del imgs; gc.collect(); torch.cuda.empty_cache()
        cfg = WideMarginGateConfig(min_k_contrast=.25, max_attn_cross_ratio=1.)
        summary, poses = run_vggt_gated_c4(96, probe['k_cos'], probe['k_cos'], probe['elapsed_sec'],
            probe['peak_vram_mib'], [a.width,a.height], [a.width,a.height],
            lambda k,b: evaluate_wide_margin_gate(k,b,cfg=cfg), partition_from_similarity_matrix,
            forward, align_sim3_umeyama, joint['c2w'], joint['elapsed_sec'], joint['peak_vram_mib'])
        save('ours_vggt', poses, summary)
    else:
        sys.path.insert(0, '/pi3-src')
        from pi3.models.pi3 import Pi3
        from src.benchmark_rigor.run_f10_rigor_gpu0 import _run_pi3_lowres_l31_probe
        from src.backbone_vggt.run_pi3_fast_pass_gpu0 import execute_gated_pass2
        from src.interventions.run_c4_auto_stitch_gpu0 import _align_submap_b_to_a_via_bridges
        model = Pi3.from_pretrained('/weights/kv_tracker/pi3').to(device).eval()
        imgs = _load_images_tensor(paths, a.width, a.height, device)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): r = model(imgs, cam_only=False)
        torch.cuda.synchronize()
        save('pi3_joint', r['camera_poses'][0].float().cpu().numpy(), dict(seconds=time.perf_counter()-t,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20))
        del r; gc.collect(); torch.cuda.empty_cache()
        low = _load_images_tensor(paths, 252, 140, device)
        probe = _run_pi3_lowres_l31_probe(model, low, device)
        del low; gc.collect(); torch.cuda.empty_cache()
        gate = evaluate_wide_margin_gate(probe['k_cos'], probe['attn_patch'])
        part = partition_from_similarity_matrix(probe['k_cos'],num_bridge=8,bridge_score_mat=probe['attn_patch'],bridge_topk=4) if gate['should_split'] else None
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter()
        name, poses = execute_gated_pass2(model,imgs,gate,part,align_sim3_umeyama,_align_submap_b_to_a_via_bridges)
        torch.cuda.synchronize()
        save('ours_pi3', poses, dict(branch=name, gate=gate, seconds=probe['elapsed_sec']+time.perf_counter()-t,
             peak_vram_mib=max(probe['peak_vram_mib'],torch.cuda.max_memory_allocated()/2**20), probe_resolution=[252,140],variant='two_way_fast_gate'))


if __name__ == '__main__': main()
