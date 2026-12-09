"""GPU0 extractor for DINOv2-SALAD global descriptor cosine similarity."""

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
from torchvision import transforms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1/combined/images")
    parser.add_argument("--salad-path", default=os.environ.get("SALAD_SRC_PATH", "/opt/repos/salad"))
    parser.add_argument("--ckpt", default="/weights/torch/hub/checkpoints/dino_salad.ckpt")
    parser.add_argument("--torch-home", default="/weights/torch")
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--img-size", type=int, default=322)
    args = parser.parse_args()

    os.environ["TORCH_HOME"] = args.torch_home
    sys.path.insert(0, args.salad_path)
    from vpr_model import VPRModel  # type: ignore

    t0 = time.perf_counter()
    device = torch.device("cuda:0")

    model = VPRModel(
        backbone_arch="dinov2_vitb14",
        backbone_config={
            "num_trainable_blocks": 4,
            "return_token": True,
            "norm_layer": True,
        },
        agg_arch="SALAD",
        agg_config={
            "num_channels": 768,
            "num_clusters": 64,
            "cluster_dim": 128,
            "token_dim": 256,
        },
    )
    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model = model.to(device).eval()

    tf = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    t_inf0 = time.perf_counter()
    descs = []
    with torch.no_grad():
        for p in paths:
            im = Image.open(p).convert("RGB")
            x = tf(im).unsqueeze(0).to(device)
            d = model(x)
            d = torch.nn.functional.normalize(d.float(), dim=-1)
            descs.append(d.cpu().numpy()[0])
    torch.cuda.synchronize(device)
    inf_sec = time.perf_counter() - t_inf0

    desc_mat = np.stack(descs, axis=0).astype(np.float32)  # (N, D)
    sim = (desc_mat @ desc_mat.T).astype(np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "apart1_96_salad_baseline.npz"
    np.savez_compressed(npz_path, keys=np.array(keys), salad_cosine=sim, descriptors=desc_mat)

    meta = {
        "n_frames": len(keys),
        "descriptor_dim": int(desc_mat.shape[1]),
        "img_size": args.img_size,
        "inference_sec": round(inf_sec, 3),
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
        "npz_path": str(npz_path),
    }
    (out_dir / "apart1_96_salad_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
