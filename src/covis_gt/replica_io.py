"""MultiReplica Apart-1 GT pose, depth, and room-label metadata loader.

Convention empirically verified on Apart-1 (median reprojection error 1.2 mm):
- traj.txt: 4x4 OpenCV camera-to-world (c2w) matrices (+X right, +Y down, +Z forward)
- depth*.png: uint16 depth in meters = raw / 6553.5
- intrinsics: W=1200, H=680, fx=600.0, fy=600.0, cx=599.5, cy=339.5
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int = 1200
    height: int = 680
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 599.5
    cy: float = 339.5
    depth_scale: float = 6553.5


@dataclass(frozen=True)
class FrameSpec:
    index: int
    key: str
    agent: int
    frame_id: int
    rgb_path: Path
    depth_path: Path
    owned_room: str  # "living" or "dining" (mutually exclusive)
    is_bridge: bool  # doorway shared transition frames from 2026-11-26 selection


# Doorway shared frames from 2026-11-26 manual RGB doorway inspection (pre-inference).
APART1_BRIDGE_FRAMES: Dict[int, Tuple[int, ...]] = {
    1: (1550, 1600, 1650, 1700),
    2: (1450, 1500, 1550, 1600),
}

# Exclusive owned room split:
# Agent 1: living <= 1600 (33 frames), dining >= 1650 (15 frames)
# Agent 2: dining <= 1500 (31 frames), living >= 1550 (17 frames)
# Total: living = 50, dining = 46 (matches apart1-covisibility-diagnostic.json exactly)
def apart1_owned_room(agent: int, frame_id: int) -> str:
    if agent == 1:
        return "living" if frame_id <= 1600 else "dining"
    if agent == 2:
        return "dining" if frame_id <= 1500 else "living"
    raise ValueError(f"Unsupported Apart-1 agent id: {agent}")


def load_apart1_96_spec(
    dataset_root: Path | str = Path("F:/SLAM_DATASET/MultiReplica/Apart-1"),
    stride: int = 50,
    max_frame_id: int = 2350,
) -> List[FrameSpec]:
    """Build the canonical 96-frame Apart-1 specification (48 frames/agent)."""
    root = Path(dataset_root)
    frame_ids = list(range(0, max_frame_id + 1, stride))
    specs: List[FrameSpec] = []
    idx = 0
    for agent in (1, 2):
        seq_dir = root / f"apart_1_part{agent}"
        results_dir = seq_dir / "results"
        bridge_set = set(APART1_BRIDGE_FRAMES[agent])
        for fid in frame_ids:
            rgb_path = results_dir / f"frame{fid:06d}.jpg"
            if not rgb_path.exists():
                rgb_path = seq_dir / f"frame{fid:06d}.jpg"
            depth_path = results_dir / f"depth{fid:06d}.png"
            specs.append(
                FrameSpec(
                    index=idx,
                    key=f"agent{agent}_frame{fid:06d}",
                    agent=agent,
                    frame_id=fid,
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    owned_room=apart1_owned_room(agent, fid),
                    is_bridge=(fid in bridge_set),
                )
            )
            idx += 1
    return specs


def load_replica_traj(traj_path: Path | str) -> np.ndarray:
    """Load Replica traj.txt as (N, 4, 4) float64 c2w matrices."""
    arr = np.loadtxt(Path(traj_path), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] != 16:
        raise ValueError(f"Expected 16 values per row in {traj_path}, got {arr.shape}")
    return arr.reshape(-1, 4, 4)


def load_apart1_96_gt_poses(
    specs: Sequence[FrameSpec],
    dataset_root: Path | str = Path("F:/SLAM_DATASET/MultiReplica/Apart-1"),
) -> np.ndarray:
    """Load (N, 4, 4) GT c2w poses aligned with `specs`."""
    root = Path(dataset_root)
    trajs = {
        1: load_replica_traj(root / "apart_1_part1" / "traj.txt"),
        2: load_replica_traj(root / "apart_1_part2" / "traj.txt"),
    }
    poses = np.zeros((len(specs), 4, 4), dtype=np.float64)
    for i, sp in enumerate(specs):
        poses[i] = trajs[sp.agent][sp.frame_id]
    return poses


def load_depth_meters(depth_path: Path | str, depth_scale: float = 6553.5) -> np.ndarray:
    """Load a uint16 PNG depth image as float32 meters."""
    raw = np.asarray(Image.open(Path(depth_path)), dtype=np.float32)
    return raw / np.float32(depth_scale)
