"""Container-side GPU0 runner for Pi3 96-frame baseline (E1) & 18-layer probe.

Intended to run inside docker image 2bf5675ba5c8 on physical GPU 0 with READ-ONLY
mounts for /model-src/kv_tracker, /weights, and /data/apart1.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_resized_images(image_dir: Path, width: int, height: int) -> tuple[list[str], torch.Tensor]:
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((width, height), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        imgs.append(arr)
    tensor = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).unsqueeze(0)  # (1, N, 3, H, W)
    return keys, tensor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1")
    parser.add_argument("--weights-dir", default="/weights/pi3")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--height", type=int, default=294)
    parser.add_argument("--q-chunk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument(
        "--pi3-path",
        default=os.environ.get("PI3_SRC_PATH", "/model-src/kv_tracker/thirdparty/Pi3"),
    )
    parser.add_argument(
        "--probe-path",
        default=os.environ.get("PROBE_SRC_PATH", "/probe-src"),
    )
    args = parser.parse_args()

    sys.path.insert(0, args.pi3_path)
    sys.path.insert(0, args.probe_path)
    from pi3.models.pi3 import Pi3  # type: ignore
    from src.pi3_probe.probe_core import Pi3ProbeCollector, attach_pi3_global_probes

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")

    t0 = time.perf_counter()
    model = Pi3.from_pretrained(args.weights_dir).to(device).eval()
    dec_depth = len(model.decoder)
    patch_start_idx = model.patch_start_idx
    patch_h, patch_w = args.height // 14, args.width // 14
    tokens_per_frame = patch_start_idx + patch_h * patch_w

    keys, imgs_cpu = load_resized_images(Path(args.images_dir), args.width, args.height)
    n_frames = len(keys)
    imgs_gpu = imgs_cpu.to(device)

    # 1. Numerical equivalence check on 16 frames (hook OFF vs hook ON)
    sub_n = min(16, n_frames)
    sub_imgs = imgs_gpu[:, :sub_n]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_plain = model(sub_imgs, cam_only=True)["camera_poses"].float().cpu().numpy()

    eq_collector = Pi3ProbeCollector(
        num_frames=sub_n,
        tokens_per_frame=tokens_per_frame,
        patch_start_idx=patch_start_idx,
        q_chunk_size=args.q_chunk,
    )
    eq_handles = attach_pi3_global_probes(model, eq_collector)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_probed = model(sub_imgs, cam_only=True)["camera_poses"].float().cpu().numpy()
    for h in eq_handles:
        h.remove()

    eq_max_abs_diff = float(np.max(np.abs(out_plain - out_probed)))
    assert eq_max_abs_diff <= 1e-6, f"Equivalence check failed: max_abs_diff={eq_max_abs_diff}"

    # 2. Full 96-frame joint baseline (E1) + 18-layer attention mass & K-summary probe
    torch.cuda.reset_peak_memory_stats(device)
    t_inf0 = time.perf_counter()
    collector = Pi3ProbeCollector(
        num_frames=n_frames,
        tokens_per_frame=tokens_per_frame,
        patch_start_idx=patch_start_idx,
        q_chunk_size=args.q_chunk,
    )
    handles = attach_pi3_global_probes(model, collector)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res = model(imgs_gpu, cam_only=True)
    for h in handles:
        h.remove()
    torch.cuda.synchronize(device)
    inf_sec = time.perf_counter() - t_inf0
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))

    poses = res["camera_poses"][0].float().cpu().numpy()  # (N, 4, 4)
    stacked = collector.stacked_arrays()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "pi3_apart1_96_e1_probe.npz"
    np.savez_compressed(
        npz_path,
        keys=np.array(keys),
        camera_poses=poses,
        layer_indices=stacked["layer_indices"],
        attn_mass_all=stacked["attn_mass_all"],
        attn_mass_patch=stacked["attn_mass_patch"],
        k_cosine_patch=stacked["k_cosine_patch"],
    )

    meta = {
        "n_frames": n_frames,
        "resolution": [args.width, args.height],
        "tokens_per_frame": tokens_per_frame,
        "total_tokens": n_frames * tokens_per_frame,
        "decoder_depth": dec_depth,
        "num_global_layers": int(len(stacked["layer_indices"])),
        "global_layer_indices": stacked["layer_indices"].tolist(),
        "seed": args.seed,
        "equivalence_16f_max_abs_diff": eq_max_abs_diff,
        "inference_with_probe_sec": round(inf_sec, 3),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
        "npz_path": str(npz_path),
    }
    meta_path = out_dir / "pi3_apart1_96_e1_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
