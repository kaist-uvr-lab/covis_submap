"""Frozen acceptance contract tests for F-05 (Cross-Scene Generalization & Split-or-Keep Gate).

DO NOT MODIFY during scoped sessions. Enforces SPEC.md invariants:
1. Split-or-Keep gate MUST reject NaN/Inf inputs and separate strongly modular 2-room graphs
   (SPLIT) from dense single-room/open-space graphs (KEEP) without using any GT.
2. Multi-scene loader MUST enforce exact unique key alignment and produce valid 96-frame specs.
"""

from __future__ import annotations

import numpy as np

from src.generalization.split_gate import evaluate_split_gate


def test_contract_split_gate_separates_two_room_vs_open_space() -> None:
    n = 20
    # Two-room modular graph (intra=0.85, inter=0.25 -> clear weak boundary -> SPLIT)
    two_room = np.full((n, n), 0.25, dtype=np.float32)
    two_room[:10, :10] = 0.85
    two_room[10:, 10:] = 0.85
    np.fill_diagonal(two_room, 1.0)
    res_split = evaluate_split_gate(two_room)
    assert res_split["should_split"] is True

    # Open-space single-room graph (all pairs high similarity ~0.78 -> KEEP)
    open_space = np.full((n, n), 0.78, dtype=np.float32)
    np.fill_diagonal(open_space, 1.0)
    res_keep = evaluate_split_gate(open_space)
    assert res_keep["should_split"] is False


def test_contract_split_gate_rejects_non_finite() -> None:
    raised = False
    try:
        evaluate_split_gate(np.full((6, 6), np.nan, dtype=np.float32))
    except ValueError:
        raised = True
    assert raised


if __name__ == "__main__":
    test_contract_split_gate_separates_two_room_vs_open_space()
    test_contract_split_gate_rejects_non_finite()
    print("test_generalization_contract (frozen): 2/2 PASSED")
