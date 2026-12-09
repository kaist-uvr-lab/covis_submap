"""Layer-wise Pi3 covisibility analysis and external baseline comparison (XFeat, SALAD)."""

from .compare_baselines import compare_score_matrix_against_gt, run_full_comparison

__all__ = ["compare_score_matrix_against_gt", "run_full_comparison"]
