"""core.artifacts: the artifact contract -- content-hash identity, a memory/disk store with
pinning and retention, window selection, and the latents and rollouts producers (design
"Contracts"; ADR-0012). See docs/ARCHITECTURE.md.
"""

from worldmodel_dx.core.artifacts.identity import artifact_id, dataset_identity_of
from worldmodel_dx.core.artifacts.latents import (
    LATENTS_REQUIRES,
    compute_latents,
    produce_latents,
)
from worldmodel_dx.core.artifacts.rollouts import (
    ROLLOUTS_REQUIRES,
    produce_rollouts,
    rollout_latents,
)
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.windows import select_windows, subsample, window_loader

__all__ = [
    "artifact_id",
    "dataset_identity_of",
    "ArtifactStore",
    "Artifact",
    "subsample",
    "select_windows",
    "window_loader",
    "LATENTS_REQUIRES",
    "compute_latents",
    "produce_latents",
    "ROLLOUTS_REQUIRES",
    "rollout_latents",
    "produce_rollouts",
]
