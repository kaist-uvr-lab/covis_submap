"""Frozen acceptance contract tests for F-07 (Wide-Margin Gate & VGGT Probe).

DO NOT MODIFY during scoped sessions. Enforces SPEC.md invariants:
1. Wide-margin gate MUST reject NaN/Inf/shape mismatches and cleanly separate modular
   2-room graphs (SPLIT) from dense open-space graphs (KEEP).
"""

from __future__ import annotations

import numpy as np

from src.backbone_vggt.wide_margin_gate import evaluate_wide_margin_gate


def test_contract_wide_margin_gate_split_and_keep() -> None:
    n = 20
    k_two = np.full((n, n), 0.30, dtype=np.float32)
    k_two[:10, :10] = 0.85
    k_two[10:, 10:] = 0.85
    np.fill_diagonal(k_two, 1.0)
    a_two = np.full((n, n), 0.005, dtype=np.float32)
    a_two[:10, :10] = 0.015
    a_two[10:, 10:] = 0.015

    r_split = evaluate_wide_margin_gate(k_two, a_two)
    assert r_split["should_split"] is True
    assert r_split["attn_cross_ratio"] < 0.45

    k_open = np.full((n, n), 0.72, dtype=np.float32)
    np.fill_diagonal(k_open, 1.0)
    a_open = np.full((n, n), 0.010, dtype=np.float32)
    r_keep = evaluate_wide_margin_gate(k_open, a_open)
    assert r_keep["should_split"] is False


def test_contract_wide_margin_gate_rejects_bad_inputs() -> None:
    for k_bad, a_bad in [
        (np.full((6, 6), np.nan), np.ones((6, 6))),
        (np.ones((6, 6)), np.full((6, 6), np.inf)),
        (np.ones((6, 6)), np.ones((4, 4))),
    ]:
        raised = False
        try:
            evaluate_wide_margin_gate(k_bad, a_bad)
        except ValueError:
            raised = True
        assert raised


if __name__ == "__main__":
    test_contract_wide_margin_gate_split_and_keep()
    test_contract_wide_margin_gate_rejects_bad_inputs()
    print("test_vggt_and_fast_gate_contract (frozen): 2/2 PASSED")
