"""Lazy, configurable-root Oxford Collaborative SLAM Dataset (CSD) loader."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

def get_default_csd_root() -> Path | None:
    env_val = os.environ.get("CSD_DATASET_ROOT")
    return Path(env_val) if env_val else None

_DQ_RE = re.compile(
    r"(\S+)\s+\[\(([^,]+),([^)]+)\),\(([^,]+),([^)]+)\),\(([^,]+),([^)]+)\),\(([^,]+),([^)]+)\)\]"
)


def parse_dual_quat_line(line: str) -> Tuple[str, np.ndarray]:
    """Parse one SemanticPaint global_poses.txt dual-quaternion line into (name, 4x4 SE3)."""
    m = _DQ_RE.match(line.strip())
    if not m:
        raise ValueError(f"Cannot parse dual-quaternion line: {line!r}")
    name = m.group(1)
    vals = [float(m.group(i)) for i in range(2, 10)]
    qr = np.array([vals[0], vals[2], vals[4], vals[6]], dtype=np.float64)
    qd = np.array([vals[1], vals[3], vals[5], vals[7]], dtype=np.float64)
    norm = float(np.linalg.norm(qr))
    if norm < 1e-12:
        raise ValueError(f"Zero-norm real quaternion for {name}")
    qr = qr / norm
    qd = qd / norm

    w, x, y, z = qr
    rot = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    dw, dx, dy, dz = qd
    cw, cx, cy, cz = w, -x, -y, -z
    tx = 2.0 * (dw * cx + dx * cw + dy * cz - dz * cy)
    ty = 2.0 * (dw * cy - dx * cz + dy * cw + dz * cx)
    tz = 2.0 * (dw * cz + dx * cy - dy * cx + dz * cw)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = [tx, ty, tz]
    return name, mat


def load_csd_global_transforms(subset_dir: Path) -> Dict[str, np.ndarray]:
    """Load local->global SE(3) transforms using inv(T_global) verified against CSD PLY meshes."""
    gp_file = subset_dir / "global_poses.txt"
    if not gp_file.exists():
        raise FileNotFoundError(f"Missing global_poses.txt in {subset_dir}")
    out: Dict[str, np.ndarray] = {}
    for line in gp_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            name, t_raw = parse_dual_quat_line(line)
            out[name] = np.linalg.inv(t_raw)
    return out


def load_csd_sampled_scene(
    subset: str,
    seq_list: Sequence[str],
    total_frames: int = 96,
    width: int = 448,
    height: int = 252,
    csd_root: Path | str | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[int]]:
    """Lazily sample `total_frames` across `seq_list` BEFORE reading only sampled RGB/pose files."""
    root = Path(csd_root) if csd_root is not None else get_default_csd_root()
    if root is None:
        raise ValueError("CSD dataset root not provided; pass csd_root or set CSD_DATASET_ROOT.")
    sub_dir = root / subset
    if not sub_dir.exists():
        raise FileNotFoundError(f"CSD subset directory not found: {sub_dir}")

    global_t = load_csd_global_transforms(sub_dir) if len(seq_list) > 1 else {}
    per_seq = total_frames // len(seq_list)

    imgs: List[np.ndarray] = []
    poses_gt: List[np.ndarray] = []
    labels: List[str] = []
    fids: List[int] = []

    for sname in seq_list:
        rgb_dir = sub_dir / "frames_resized" / sname / "rgb"
        pose_files = sorted(rgb_dir.glob("frame-*.pose.txt"))
        if len(pose_files) < per_seq:
            raise ValueError(f"Sequence {subset}/{sname} has only {len(pose_files)} poses, need {per_seq}")

        # Sample candidate indices FIRST so we only read ~per_seq files instead of thousands
        tg = global_t.get(sname, np.eye(4, dtype=np.float64))
        cand_idxs = np.rint(np.linspace(0, len(pose_files) - 1, per_seq)).astype(int)
        for idx in cand_idxs:
            # Walk forward locally if an occasional pose file is invalid/NaN
            chosen_pf = None
            chosen_arr = None
            for offset in range(0, min(20, len(pose_files) - int(idx))):
                pf = pose_files[int(idx) + offset]
                arr = np.loadtxt(pf)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                    chosen_pf = pf
                    chosen_arr = arr
                    break
            if chosen_pf is None or chosen_arr is None:
                raise RuntimeError(f"No valid pose near index {idx} in {rgb_dir}")
            cf = chosen_pf.with_name(chosen_pf.name.replace(".pose.txt", ".color.png"))
            im = Image.open(cf).convert("RGB").resize((width, height), Image.BICUBIC)
            imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
            poses_gt.append(tg @ chosen_arr)
            labels.append(sname)
            fids.append(int(chosen_pf.stem.split("-")[1].split(".")[0]))

    return np.stack(imgs, axis=0), np.stack(poses_gt, axis=0), labels, fids
