"""Non-invasive Pi3 global-layer attention mass and K-summary probe."""

from .probe_core import (
    Pi3ProbeCollector,
    attach_pi3_global_probes,
    compute_frame_attention_mass_chunked,
    compute_frame_k_cosine,
)

__all__ = [
    "Pi3ProbeCollector",
    "attach_pi3_global_probes",
    "compute_frame_attention_mass_chunked",
    "compute_frame_k_cosine",
]
