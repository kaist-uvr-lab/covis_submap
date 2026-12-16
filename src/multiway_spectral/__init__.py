"""F-22: Multi-Way Spectral K Weak-Boundary Partitioning & Real Multi-Room CSD Evaluation."""

from src.multiway_spectral.partitioner import (
    MultiWaySpectralConfig,
    compute_multiway_contrast,
    multiway_spectral_partition,
    spectral_kway_clusters,
)

__all__ = [
    "MultiWaySpectralConfig",
    "compute_multiway_contrast",
    "multiway_spectral_partition",
    "spectral_kway_clusters",
]
