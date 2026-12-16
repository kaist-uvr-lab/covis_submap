"""Contract test verifying F-22 multiway_spectral_partition -> read-only F-09A stitch_kway_mst_sim3."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.sim3_eval import align_sim3_umeyama
from src.kway_submap.recursive_kway import stitch_kway_mst_sim3
from src.multiway_spectral.partitioner import MultiWaySpectralConfig, multiway_spectral_partition


def _rot_z(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@pytest.mark.parametrize("k_rooms", [3, 4])
def test_multiway_partition_stitches_exact_sim3_via_f09a(k_rooms: int) -> None:
    rng = np.random.default_rng(123 + k_rooms)
    per_room = 20
    n = k_rooms * per_room

    # Build chain of k_rooms with strong intra-room similarity and doorway bridges
    s_k = np.full((n, n), 0.20, dtype=np.float64)
    s_a = np.full((n, n), 0.001, dtype=np.float64)
    for u in range(k_rooms):
        a, b = u * per_room, (u + 1) * per_room
        s_k[a:b, a:b] = 0.88
        s_a[a:b, a:b] = 0.04
        if u + 1 < k_rooms:
            s_a[b - 3 : b, b : b + 3] = 0.02
            s_a[b : b + 3, b - 3 : b] = 0.02
    np.fill_diagonal(s_k, 1.0)
    np.fill_diagonal(s_a, 0.06)

    plan = multiway_spectral_partition(s_k, s_a, MultiWaySpectralConfig(n_min=16, k_max=4))
    assert plan["num_clusters"] == k_rooms
    assert len(plan["mst_edges"]) == k_rooms - 1

    # Ground-truth global poses & 3D pointmaps (N, 8, 8, 3)
    gt_poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
    gt_poses[:, :3, 3] = rng.uniform(-5.0, 5.0, size=(n, 3))
    gt_pts = rng.uniform(-3.0, 3.0, size=(n, 8, 8, 3))
    gt_conf = np.ones((n, 8, 8, 1), dtype=np.float32)

    # Apply distinct random Sim(3) gauge to each submap u != root
    root = max(range(k_rooms), key=lambda u: (len(plan["core_clusters"][u]), -u))
    sub_outputs = {}
    for u, flist in enumerate(plan["submap_frame_lists"]):
        if u == root:
            s_g, r_g, t_g = 1.0, np.eye(3), np.zeros(3)
        else:
            s_g = 0.6 + 0.35 * u
            r_g = _rot_z(25.0 * u)
            t_g = np.array([1.2 * u, -0.7 * u, 0.4 * u], dtype=np.float64)
        # Transform global -> local gauge of submap u
        p_loc = gt_poses[flist].copy()
        p_loc[:, :3, :3] = np.einsum("ij,njk->nik", r_g, p_loc[:, :3, :3])
        p_loc[:, :3, 3] = (s_g * (r_g @ p_loc[:, :3, 3].T)).T + t_g
        pts_loc = (s_g * np.einsum("ij,nhwj->nhwi", r_g, gt_pts[flist])) + t_g
        sub_outputs[u] = {
            "frame_ids": flist,
            "poses": p_loc,
            "pts": pts_loc,
            "conf": gt_conf[flist],
        }

    stitched = stitch_kway_mst_sim3(
        n_frames=n,
        core_clusters=plan["core_clusters"],
        mst_edges=plan["mst_edges"],
        submap_outputs=sub_outputs,
        align_sim3_fn=align_sim3_umeyama,
        stride=1,
        conf_percentile=0.0,
    )
    err = np.max(np.abs(stitched["global_poses"][:, :3, 3] - gt_poses[:, :3, 3]))
    assert err < 1e-5, f"Stitched Sim(3) max translation error too large: {err}"
