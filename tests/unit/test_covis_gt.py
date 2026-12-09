"""Unit tests for GT z-buffer covisibility matrix computation."""

from __future__ import annotations

import numpy as np
import pytest

from src.covis_gt.covisibility import CovisibilityConfig, compute_covisibility_matrix
from src.covis_gt.replica_io import CameraIntrinsics, apart1_owned_room, load_apart1_96_spec


def _make_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(width=64, height=48, fx=50.0, fy=50.0, cx=31.5, cy=23.5)


def test_identical_view_has_unit_covisibility() -> None:
    intr = _make_intrinsics()
    cfg = CovisibilityConfig(sample_stride=2, z_abs_tol_m=0.02, z_rel_tol=0.01)
    d = np.full((intr.height, intr.width), 3.0, dtype=np.float32)
    poses = np.stack([np.eye(4), np.eye(4)], axis=0)

    mats = compute_covisibility_matrix([d, d], poses, intrinsics=intr, cfg=cfg)
    assert mats["directed"][0, 1] == pytest.approx(1.0, abs=1e-6)
    assert mats["sym_min"][0, 1] == pytest.approx(1.0, abs=1e-6)
    assert mats["sym_mean"][0, 1] == pytest.approx(1.0, abs=1e-6)


def test_opposite_facing_cameras_have_zero_covisibility() -> None:
    intr = _make_intrinsics()
    cfg = CovisibilityConfig(sample_stride=2)
    d = np.full((intr.height, intr.width), 2.5, dtype=np.float32)
    c2w_0 = np.eye(4)
    c2w_1 = np.eye(4)
    # Rotate 180 deg around Y axis (+Z -> -Z)
    c2w_1[0, 0] = -1.0
    c2w_1[2, 2] = -1.0
    poses = np.stack([c2w_0, c2w_1], axis=0)

    mats = compute_covisibility_matrix([d, d], poses, intrinsics=intr, cfg=cfg)
    assert mats["directed"][0, 1] == 0.0
    assert mats["directed"][1, 0] == 0.0
    assert mats["sym_max"][0, 1] == 0.0


def test_z_buffer_rejects_wall_occluded_room() -> None:
    """Two cameras looking in the same +Z direction separated by an opaque wall.

    Camera 0 at z=0 sees a wall at z=2.0 (depth=2.0).
    Camera 1 at z=3.0 sees the back wall of Room B at z=6.0 (depth=3.0).
    Without z-buffer check, points from Camera 0/1 could project into frustums;
    with z-buffer check, Room B points at z=6.0 project to Camera 0 with z_proj=6.0
    while Camera 0 sees the wall at depth=2.0 -> MUST be rejected (covis = 0.0).
    """
    intr = _make_intrinsics()
    cfg = CovisibilityConfig(sample_stride=2, z_abs_tol_m=0.05, z_rel_tol=0.02)

    d_room_a = np.full((intr.height, intr.width), 2.0, dtype=np.float32)
    d_room_b = np.full((intr.height, intr.width), 3.0, dtype=np.float32)

    c2w_a = np.eye(4)
    c2w_b = np.eye(4)
    c2w_b[2, 3] = 3.0  # Camera B is behind the wall at z=3.0
    poses = np.stack([c2w_a, c2w_b], axis=0)

    mats = compute_covisibility_matrix([d_room_a, d_room_b], poses, intrinsics=intr, cfg=cfg)
    # A's points at z=2.0 are behind Camera B (z_proj = -1.0 < 0) -> 0.0
    assert mats["directed"][0, 1] == 0.0
    # B's points at z=6.0 are in front of Camera A (z_proj = 6.0),
    # inside A's image bounds, but occluded by A's wall at z=2.0 -> MUST be 0.0
    assert mats["directed"][1, 0] == 0.0
    assert mats["sym_mean"][0, 1] == 0.0


def test_apart1_96_spec_counts_match_baseline_protocol() -> None:
    specs = load_apart1_96_spec()
    assert len(specs) == 96
    living = [s for s in specs if s.owned_room == "living"]
    dining = [s for s in specs if s.owned_room == "dining"]
    bridges = [s for s in specs if s.is_bridge]
    assert len(living) == 50
    assert len(dining) == 46
    assert len(bridges) == 8
    assert apart1_owned_room(1, 1600) == "living"
    assert apart1_owned_room(1, 1650) == "dining"
    assert apart1_owned_room(2, 1500) == "dining"
    assert apart1_owned_room(2, 1550) == "living"
