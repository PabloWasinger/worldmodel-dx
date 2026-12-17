"""core.data: the data contract -- dataset identity and its derived split, composition of
sources, window and split indices, action statistics, and collection born with a manifest
(design "Contracts"). See docs/ARCHITECTURE.md.
"""

from worldmodel_dx.core.data.collect import (
    RolloutSpec,
    build_output_path,
    collect_rollouts,
)
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    composition_records,
    load_composition,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import (
    DatasetManifest,
    assign_episode_splits,
    build_manifest,
    compute_content_hash,
    find_manifest,
    load_manifest,
    save_manifest,
    verify_manifest,
)
from worldmodel_dx.core.data.windows import (
    ActionTransformDataset,
    action_stats,
    clip_episode_ids,
    collate_sequence_batch,
    column_stats,
    composition_split_indices,
    episode_split_indices,
)

__all__ = [
    "DatasetManifest",
    "assign_episode_splits",
    "compute_content_hash",
    "build_manifest",
    "save_manifest",
    "load_manifest",
    "find_manifest",
    "verify_manifest",
    "SourceSpec",
    "CompositionSpec",
    "LoadedSource",
    "CombinedDataset",
    "parse_selection",
    "load_composition",
    "composition_records",
    "clip_episode_ids",
    "episode_split_indices",
    "composition_split_indices",
    "collate_sequence_batch",
    "ActionTransformDataset",
    "column_stats",
    "action_stats",
    "RolloutSpec",
    "build_output_path",
    "collect_rollouts",
]
