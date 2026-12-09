"""VGGT backbone generalization probe, Pi3 low-res fast 1st-pass, and wide-margin split gate."""

from .wide_margin_gate import WideMarginGateConfig, evaluate_wide_margin_gate

__all__ = ["WideMarginGateConfig", "evaluate_wide_margin_gate"]
