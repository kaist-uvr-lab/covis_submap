"""GPU0 extractor for XFeat pairwise MNN matches and RANSAC Fundamental-matrix inliers."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="/data/apart1/combined/images")
    parser.add_argument("--weights", default="/xfeat-weights/xfeat.pt")
    parser.add_argument("--xfeat-path", default=os.environ.get("XFEAT_SRC_PATH", "/model-src/xfeat"))
    parser.add_argument("--out-dir", default="/out")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--top-k", type=int, default=2048)
    parser.add_argument("--min-cossim", type=float, default=0.82)
    args = parser.parse_args()

    sys.path.insert(0, args.xfeat_path)
    from modules.xfeat import XFeat  # type: ignore

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    xfeat = XFeat(weights=args.weights, top_k=args.top_k).to(device).eval()

    paths = sorted(p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    keys = [p.stem for p in paths]
    n = len(keys)

    feats = []
    t_feat0 = time.perf_counter()
    with torch.no_grad():
        for p in paths:
            im = Image.open(p).convert("RGB").resize((args.width, args.height), Image.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
            out = xfeat.detectAndCompute(ten, top_k=args.top_k)[0]
            feats.append(
                {
                    "kpts": out["keypoints"].detach().cpu().numpy().astype(np.float32),
                    "desc": out["descriptors"].detach(),  # keep on GPU for fast MNN
                }
            )
    torch.cuda.synchronize(device)
    feat_sec = time.perf_counter() - t_feat0

    mnn_counts = np.zeros((n, n), dtype=np.float32)
    inlier_counts = np.zeros((n, n), dtype=np.float32)

    t_match0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n):
            mnn_counts[i, i] = float(feats[i]["kpts"].shape[0])
            inlier_counts[i, i] = float(feats[i]["kpts"].shape[0])
            d_i = feats[i]["desc"]
            k_i = feats[i]["kpts"]
            for j in range(i + 1, n):
                d_j = feats[j]["desc"]
                idx0, idx1 = xfeat.match(d_i, d_j, min_cossim=args.min_cossim)
                n_mnn = int(idx0.numel())
                mnn_counts[i, j] = mnn_counts[j, i] = float(n_mnn)
                if n_mnn >= 8:
                    pts0 = k_i[idx0.cpu().numpy()]
                    pts1 = feats[j]["kpts"][idx1.cpu().numpy()]
                    _, mask = cv2.findFundamentalMat(
                        pts0, pts1, cv2.USAC_MAGSAC, ransacReprojThreshold=3.0, confidence=0.99, maxIters=1000
                    )
                    n_inl = int(mask.sum()) if mask is not None else 0
                else:
                    n_inl = 0
                inlier_counts[i, j] = inlier_counts[j, i] = float(n_inl)
    match_sec = time.perf_counter() - t_match0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "apart1_96_xfeat_baseline.npz"
    np.savez_compressed(
        npz_path,
        keys=np.array(keys),
        mnn_counts=mnn_counts,
        inlier_counts=inlier_counts,
    )
    meta = {
        "n_frames": n,
        "resolution": [args.width, args.height],
        "top_k": args.top_k,
        "min_cossim": args.min_cossim,
        "feature_extract_sec": round(feat_sec, 3),
        "pairwise_match_ransac_sec": round(match_sec, 3),
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
        "npz_path": str(npz_path),
    }
    (out_dir / "apart1_96_xfeat_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
