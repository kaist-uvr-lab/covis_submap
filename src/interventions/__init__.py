"""Training-free interventions (Candidate 1 masking, Candidate 2 Bridge KV) and auto partitioning."""

from .auto_partition import partition_from_similarity_matrix

__all__ = ["partition_from_similarity_matrix"]
