"""Cross-scene generalization (Apart-2, Office-0) and zero-GT split-or-keep gate."""

from .scene_specs import build_scene_gt_covisibility, load_scene_96_spec
from .split_gate import SplitGateConfig, evaluate_split_gate

__all__ = [
    "SplitGateConfig",
    "build_scene_gt_covisibility",
    "evaluate_split_gate",
    "load_scene_96_spec",
]
