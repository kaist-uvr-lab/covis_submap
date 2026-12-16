"""Causal online KF addition selector using full-map KV L31 patch heatmap & 3x3 coverage."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import numpy as np

from .heatmap import HeatmapStats, summarize_heatmap


def _is_int(value: object) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def _is_real(value: object) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class HeatmapKFConfig:
    tau_support: float = 0.80
    cell_min_frac: float = 0.20
    min_novel_ratio: float = 0.30
    min_grid3x3_cov: float = 7.0 / 9.0
    enable_grid_trigger: bool = True
    enable_anchor_gate: bool = True
    min_anchor_support: float = 0.15
    min_anchor_mean: float = 0.70
    min_frame_gap: int = 5
    max_kf_budget: int | None = None

    def __post_init__(self) -> None:
        if not _is_real(self.tau_support) or not (-1.0 <= float(self.tau_support) <= 1.0):
            raise ValueError("tau_support must be in [-1, 1]")
        if not _is_real(self.cell_min_frac) or not (0.0 < float(self.cell_min_frac) <= 1.0):
            raise ValueError("cell_min_frac must be in (0, 1]")
        if not _is_real(self.min_novel_ratio) or not (0.0 <= float(self.min_novel_ratio) <= 1.0):
            raise ValueError("min_novel_ratio must be in [0, 1]")
        if not _is_real(self.min_grid3x3_cov) or not (0.0 <= float(self.min_grid3x3_cov) <= 1.0):
            raise ValueError("min_grid3x3_cov must be in [0, 1]")
        if not isinstance(self.enable_grid_trigger, bool):
            raise ValueError("enable_grid_trigger must be bool")
        if not isinstance(self.enable_anchor_gate, bool):
            raise ValueError("enable_anchor_gate must be bool")
        if not _is_real(self.min_anchor_support) or not (0.0 <= float(self.min_anchor_support) <= 1.0):
            raise ValueError("min_anchor_support must be in [0, 1]")
        if not _is_real(self.min_anchor_mean) or not (-1.0 <= float(self.min_anchor_mean) <= 1.0):
            raise ValueError("min_anchor_mean must be in [-1, 1]")
        if not _is_int(self.min_frame_gap) or int(self.min_frame_gap) < 1:
            raise ValueError("min_frame_gap must be int >= 1")
        if self.max_kf_budget is not None:
            if not _is_int(self.max_kf_budget) or int(self.max_kf_budget) < 1:
                raise ValueError("max_kf_budget must be None or int >= 1")


@dataclass(frozen=True)
class HeatmapKFDecision:
    frame_idx: int
    action: str
    reason_code: str
    kv_revision: int
    stats: HeatmapStats | None


class HeatmapKFSelector:
    """One-pass causal KF selector backed by full-map KV L31 patch heatmaps."""

    def __init__(self, config: HeatmapKFConfig, initial_kf_idx: int = 0) -> None:
        if not isinstance(config, HeatmapKFConfig):
            raise ValueError("config must be HeatmapKFConfig")
        if not _is_int(initial_kf_idx) or int(initial_kf_idx) < 0:
            raise ValueError("initial_kf_idx must be non-negative int")
        self.config = config
        self._selected_kf_indices: list[int] = [int(initial_kf_idx)]
        self._last_seen_frame_idx: int = int(initial_kf_idx)
        self._last_added_frame_idx: int = int(initial_kf_idx)
        self._kv_revision: int = 0
        self._pending_add: tuple[int, int] | None = None
        self._status: str = "ACTIVE"

    @property
    def selected_kf_indices(self) -> tuple[int, ...]:
        return tuple(self._selected_kf_indices)

    @property
    def kv_revision(self) -> int:
        return self._kv_revision

    @property
    def last_seen_frame_idx(self) -> int:
        return self._last_seen_frame_idx

    @property
    def last_added_frame_idx(self) -> int:
        return self._last_added_frame_idx

    @property
    def pending_add(self) -> tuple[int, int] | None:
        return self._pending_add

    @property
    def status(self) -> str:
        return self._status

    def evaluate(
        self,
        frame_idx: int,
        used_kv_revision: int,
        hm_2d: np.ndarray,
    ) -> HeatmapKFDecision:
        """Evaluate a candidate query frame against the current map KV heatmap."""
        if (
            self._status != "ACTIVE"
            or self._pending_add is not None
            or not _is_int(frame_idx)
            or int(frame_idx) <= self._last_seen_frame_idx
            or not _is_int(used_kv_revision)
            or int(used_kv_revision) != self._kv_revision
        ):
            return HeatmapKFDecision(
                frame_idx=int(frame_idx) if _is_int(frame_idx) else -1,
                action="REJECT_INVALID",
                reason_code="INVALID_STATE_OR_ORDER",
                kv_revision=self._kv_revision,
                stats=None,
            )

        try:
            stats = summarize_heatmap(
                hm_2d,
                tau_support=self.config.tau_support,
                cell_min_frac=self.config.cell_min_frac,
            )
        except ValueError:
            return HeatmapKFDecision(
                frame_idx=int(frame_idx),
                action="REJECT_INVALID",
                reason_code="INVALID_HEATMAP",
                kv_revision=self._kv_revision,
                stats=None,
            )

        fidx = int(frame_idx)
        cfg = self.config

        # 1. Budget cap
        if cfg.max_kf_budget is not None and len(self._selected_kf_indices) >= int(cfg.max_kf_budget):
            self._last_seen_frame_idx = fidx
            return HeatmapKFDecision(fidx, "SKIP", "SKIP_BUDGET_FULL", self._kv_revision, stats)

        # 2. Cooldown gap
        if (fidx - self._last_added_frame_idx) < int(cfg.min_frame_gap):
            self._last_seen_frame_idx = fidx
            return HeatmapKFDecision(fidx, "SKIP", "SKIP_COOLDOWN", self._kv_revision, stats)

        # 3. Anchor safety gate (avoid adding drifted / disconnected frames)
        if cfg.enable_anchor_gate and (
            stats.supported_ratio < float(cfg.min_anchor_support)
            or stats.hm_mean < float(cfg.min_anchor_mean)
        ):
            self._last_seen_frame_idx = fidx
            return HeatmapKFDecision(fidx, "SKIP", "SKIP_DISCONNECTED", self._kv_revision, stats)

        # 4. Golden-time trigger: sufficient novel region OR 3x3 spatial coverage drop
        novel_trig = stats.novel_ratio >= float(cfg.min_novel_ratio)
        grid_trig = cfg.enable_grid_trigger and (stats.grid3x3_cov + 1e-12 < float(cfg.min_grid3x3_cov))
        if novel_trig or grid_trig:
            reason = "ADD_NOVEL_AND_GRID" if (novel_trig and grid_trig) else (
                "ADD_NOVEL_REGION" if novel_trig else "ADD_GRID_COVERAGE_DROP"
            )
            self._pending_add = (fidx, self._kv_revision)
            return HeatmapKFDecision(fidx, "ADD_KF", reason, self._kv_revision, stats)

        # 5. Otherwise already well-covered by existing map KV
        self._last_seen_frame_idx = fidx
        return HeatmapKFDecision(fidx, "SKIP", "SKIP_SUFFICIENT_COVERAGE", self._kv_revision, stats)

    def commit_kv_rebuild(self, frame_idx: int, base_kv_revision: int) -> None:
        if (
            self._status != "ACTIVE"
            or not _is_int(frame_idx)
            or not _is_int(base_kv_revision)
            or self._pending_add != (int(frame_idx), int(base_kv_revision))
        ):
            raise ValueError("commit_kv_rebuild does not match pending_add")
        fidx = int(frame_idx)
        self._selected_kf_indices.append(fidx)
        self._kv_revision += 1
        self._last_seen_frame_idx = fidx
        self._last_added_frame_idx = fidx
        self._pending_add = None

    def abort_rebuild(self, frame_idx: int, base_kv_revision: int) -> None:
        if (
            self._status != "ACTIVE"
            or not _is_int(frame_idx)
            or not _is_int(base_kv_revision)
            or self._pending_add != (int(frame_idx), int(base_kv_revision))
        ):
            raise ValueError("abort_rebuild does not match pending_add")
        self._status = "REBUILD_FAILED"
        self._pending_add = None

