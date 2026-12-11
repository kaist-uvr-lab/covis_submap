"""Read-only VGGT source, GPU0 offline inference for L22 (global_blocks[22]); loads RGB packets only."""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
import sys
import json
import time
import hashlib
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/vggt-src')
sys.path.insert(0, '/map-support-src')

from vggt.models.vggt import VGGT
from core import patch_support
from provenance import save_joint_key_archive, verify_joint_key_archive

ROOT = Path('/experiment')
WEIGHTS = Path('/weights/vggt_slam2/model.pt')
LAYER_IDX = 22


def load_vggt_checkpoint_checked(model, raw_ckpt):
    state = raw_ckpt['model'] if isinstance(raw_ckpt, dict) and 'model' in raw_ckpt else raw_ckpt
    if not isinstance(state, dict) or not state:
        raise ValueError('Checkpoint state_dict is empty or invalid.')
    if all(isinstance(k, str) and k.startswith('module.') for k in state.keys()):
        state = {k[len('module.'):]: v for k, v in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    missing_agg = [k for k in incompatible.missing_keys if k.startswith('aggregator.') or k.startswith('camera_head.')]
    if missing_agg:
        raise RuntimeError(f'VGGT checkpoint missing required keys: {missing_agg[:5]}')


def run_vggt(model, x, hooked=True):
    """Run VGGT on x (1, N, 3, H, W) and capture L22 pre/post-RoPE normalized patch keys (N, H, P, D)."""
    _, n_frames, _, h_img, w_img = x.shape
    patch_start_idx = int(model.aggregator.patch_start_idx)
    tpf = patch_start_idx + (h_img // 14) * (w_img // 14)
    attn_mod = model.aggregator.global_blocks[LAYER_IDX].attn
    capture = {}

    def pre_hook(_m, args, kwargs):
        inp = args[0]
        pos = kwargs.get('pos', args[1] if len(args) > 1 else None)
        bsz, seq_len, dim = inp.shape
        if bsz != 1 or seq_len != n_frames * tpf:
            return
        heads = attn_mod.num_heads
        head_dim = dim // heads
        qkv = attn_mod.qkv(inp).reshape(bsz, seq_len, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
        _, k, _ = qkv.unbind(0)
        if getattr(attn_mod, 'k_norm', None) is not None:
            k = attn_mod.k_norm(k)

        def save(v, name):
            v = v[0].float().reshape(heads, n_frames, tpf, head_dim)[:, :, patch_start_idx:, :].permute(1, 0, 2, 3)
            capture[name] = torch.nn.functional.normalize(v, dim=-1, eps=1e-8).cpu().numpy().astype(np.float16)

        save(k, 'pre')
        if attn_mod.rope is not None and pos is not None:
            k = attn_mod.rope(k, pos)
        save(k, 'post')

    handle = attn_mod.register_forward_pre_hook(pre_hook, with_kwargs=True) if hooked else None
    try:
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = model(x)
        capture['pose_enc'] = out['pose_enc'][0].float().cpu().numpy()
        return capture
    finally:
        if handle is not None:
            handle.remove()


def main():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    torch.manual_seed(0)
    model = VGGT(enable_camera=True, enable_point=False, enable_depth=False, enable_track=False)
    ckpt = torch.load(WEIGHTS, map_location='cpu')
    load_vggt_checkpoint_checked(model, ckpt)
    model = model.cuda().eval()

    vggt_src_hash = hashlib.sha256(Path('/vggt-src/vggt/models/vggt.py').read_bytes()).hexdigest()
    agg_src_hash = hashlib.sha256(Path('/vggt-src/vggt/models/aggregator.py').read_bytes()).hexdigest()
    weights_hash = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()

    for row in manifest['scenes']:
        name = row['scene']
        a = np.load(ROOT / f'{name}_rgb.npz')
        x = torch.from_numpy(a['rgb'].copy()).permute(0, 3, 1, 2).float()[None].cuda() / 255.0
        n_map = int(row.get('n_map', 10))
        n_query = int(row.get('n_query', 24))
        assert x.shape[1] == n_map + n_query

        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        # 1. Hook equivalence check on fixed 10-frame map
        plain = run_vggt(model, x[:, :n_map], hooked=False)
        map_only = run_vggt(model, x[:, :n_map], hooked=True)
        diff = float(np.max(np.abs(plain['pose_enc'] - map_only['pose_enc'])))
        assert diff <= 1e-6, f'Hook equivalence failed: {diff}'

        # 2. Independent single-frame query keys (nocache baseline)
        nocache_keys = {p: [] for p in ('pre', 'post')}
        for i in range(n_map, n_map + n_query):
            o = run_vggt(model, x[:, i:i + 1], hooked=True)
            for p in ('pre', 'post'):
                nocache_keys[p].append(o[p])
        nocache_keys = {p: np.concatenate(v, axis=0) for p, v in nocache_keys.items()}

        # 3. Map-conditioned joint inference: [map_0..9, query_i] (N=11, leak-free per query)
        joint_q = {p: [] for p in ('pre', 'post')}
        joint_banks = {p: [] for p in ('pre', 'post')}
        joint_scores_list = {p: [] for p in ('pre', 'post')}
        for i in range(n_map, n_map + n_query):
            win = torch.cat([x[:, :n_map], x[:, i:i + 1]], dim=1)
            o = run_vggt(model, win, hooked=True)
            for p in ('pre', 'post'):
                bank_i = o[p][:n_map]  # (10, H, P, D)
                q_i = o[p][n_map]      # (H, P, D)
                joint_q[p].append(q_i[None])
                joint_banks[p].append(bank_i)
                joint_scores_list[p].append(patch_support(q_i, bank_i, topk=3))
        joint_q = {p: np.concatenate(v, axis=0) for p, v in joint_q.items()}

        # 4. Score nocache queries against map_only bank using identical patch_support()
        scores = {}
        for p in ('pre', 'post'):
            for field in ('max', 'topk', 'frame', 'best_frame', 'best_patch', 'mutual'):
                scores[f'cache_{p}_{field}'] = np.stack([r[field] for r in joint_scores_list[p]])
            nc_res = [patch_support(nocache_keys[p][qi], map_only[p], topk=3) for qi in range(n_query)]
            for field in ('max', 'topk', 'frame', 'best_frame', 'best_patch', 'mutual'):
                scores[f'nocache_{p}_{field}'] = np.stack([r[field] for r in nc_res])

        elapsed = time.perf_counter() - start
        save_joint_key_archive(
            ROOT / f'{name}_vggt_l22_keys.npz',
            {p:np.stack(v) for p,v in joint_banks.items()}, joint_q,
            map_ids=a['frame_ids'][:n_map], query_ids=a['frame_ids'][n_map:],
            map_pre=map_only['pre'],
            map_post=map_only['post'],
            nocache_pre=nocache_keys['pre'],
            nocache_post=nocache_keys['post'],
        )
        np.savez_compressed(ROOT / f'{name}_vggt_l22_scores.npz', **scores)
        verify_joint_key_archive(ROOT / f'{name}_vggt_l22_keys.npz', scores)
        (ROOT / f'{name}_vggt_l22_run.json').write_text(json.dumps(dict(
            backbone='VGGT',
            layer='global_blocks[22]',
            layer_index=LAYER_IDX,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            seconds_inference_and_capture=elapsed,
            peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
            hook_pose_max_abs_diff=diff,
            query_conditioning=['joint_map10_plus_query1', 'independent_single_frame'],
            vggt_source_hash=vggt_src_hash,
            aggregator_source_hash=agg_src_hash,
            weights_sha256=weights_hash,
        ), indent=2))
        print(f'{name} VGGT L22 complete in {elapsed:.2f}s (diff={diff:.2e})', flush=True)
        del x
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
