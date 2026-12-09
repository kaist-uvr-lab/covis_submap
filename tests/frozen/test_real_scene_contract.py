"""Frozen acceptance contract tests for F-06 (Real-Scene TUM Loader & Generalization).

DO NOT MODIFY during scoped sessions. Enforces SPEC.md invariants:
1. TUM quaternion-to-rotation MUST produce valid SO(3) (R^T R = I, det = +1).
2. Timestamp association MUST strictly respect max_diff and preserve deterministic order.
"""

from __future__ import annotations

import numpy as np

from src.real_scenes.tum_io import associate_timestamps, tum_pose_to_c2w


def test_contract_tum_pose_so3() -> None:
    c2w = tum_pose_to_c2w(1.2, -0.5, 0.8, 0.1, -0.2, 0.3, 0.92736185)
    assert c2w.shape == (4, 4)
    rot = c2w[:3, :3]
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
    assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-6
    assert np.allclose(c2w[:3, 3], [1.2, -0.5, 0.8], atol=1e-6)


def test_contract_timestamp_association_respects_max_diff() -> None:
    src = [1.00, 2.00, 3.00]
    tgt = [1.01, 2.50, 2.99]
    pairs = associate_timestamps(src, tgt, max_diff=0.02)
    assert pairs == [(0, 0), (2, 2)]


if __name__ == "__main__":
    test_contract_tum_pose_so3()
    test_contract_timestamp_association_respects_max_diff()
    print("test_real_scene_contract (frozen): 2/2 PASSED")
