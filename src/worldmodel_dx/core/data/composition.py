"""Composition of dataset sources (design "Contracts": composition.py; decisions 2, 3, 4).

`SourceSpec` names one dataset in a composition and how to select its episodes (all, a
slice, an explicit list, or split counts); its `kind` is `collected` today and `logs`,
declared but refused at load until a change implements it (decision 2). `CompositionSpec`
groups sources under one load shape (`format`, `num_steps`, `frameskip`, `keys_to_load`,
`action_transform`). `parse_selection` resolves a `SourceSpec.episodes` selector against a
manifest; `load_composition` loads every source and wraps them in a `CombinedDataset`, the
seam that lets a swm dataset and `adapters.synthetic.SyntheticSource` be composed the same
way (decision 3) -- each source keeps its own canonical split. `composition_records`
produces source records, including each manifest's complete split rule, that downstream
dataset/artifact identity builders hash into a composition identity (decision 4).

Ported from `$WMDX_LEGACY_REPO/src/jepa_interp/training/data.py`'s composition half
(`SourceSpec`, `CompositionSpec`, `LoadedSource`, `CombinedDataset`, `parse_selection`,
`load_composition`, `composition_records`), with two deliberate departures: `kind` is new
(decision 2) and `load_composition`'s single-dataset path (the origin's `DatasetSpec`) is
inlined here rather than kept as its own public class, since nothing outside this module
names it. `CombinedDataset` does not unwrap an `ActionTransformDataset` the way the origin's
`_inner_dataset` did: that wrapper now lives in `windows.py`, which already imports from this
module, so nothing here imports back from `windows.py` to avoid a cycle -- a source that
needs the NaN-zeroing transform is wrapped by its caller before it reaches a composition.
`action_transform` is carried on `CompositionSpec` for that same future caller; loading a
`collected` source here never applies it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.data.manifest import (
    SPLIT_NAMES,
    DatasetManifest,
    compute_content_hash,
    episode_uid,
    find_manifest,
)

# The change that will implement `kind="logs"` sources (decision 2). No such change exists yet:
# the transition plan's Section 7 defers "the logs mode" past every change currently proposed
# (`docs/design/2026-09-07-transition-plan.md`). This is the id both `load_composition`'s error
# and that future proposal should use.
LOGS_SOURCE_CHANGE = "add-logs-source"

_VALID_KINDS = ("collected", "logs")


@dataclass(frozen=True)
class SourceSpec:
    """One dataset in a composition: a path, an episode selection, and its kind.

    `episodes` selects by *local* index and is orthogonal to the split: `"all"` | `"0:100"`
    (a `start:stop` slice) | an explicit `[0, 5, 7]`. For few-shot experiments, it can also be
    a split-count mapping such as `{"train": 20, "val": 5}`, which selects the first N
    episodes from each canonical manifest split and never touches test episodes unless
    explicitly requested.

    `kind` is `"collected"` (a dataset on disk, the only kind `load_composition` loads today)
    or `"logs"`, declared so the schema does not change when a future change implements it
    (decision 2) -- `load_composition` refuses it, naming `LOGS_SOURCE_CHANGE`.
    """

    name: str
    episodes: str | Sequence[int] | Mapping[str, int | str] = "all"
    kind: str = "collected"

    def __post_init__(self) -> None:
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {self.kind!r}")


@dataclass(frozen=True)
class CompositionSpec:
    """The sources of a composition plus their shared load shape."""

    sources: Sequence[SourceSpec]
    format: str | None = "lance"
    num_steps: int = 4
    frameskip: int = 1
    keys_to_load: Sequence[str] = ("pixels", "action", "state", "proprio")
    action_transform: str = "identity"

    def __post_init__(self) -> None:
        # Hydra (`_convert_: all`) hands us plain dicts for the sources.
        coerced = tuple(
            s if isinstance(s, SourceSpec) else SourceSpec(**dict(s)) for s in self.sources
        )
        if not coerced:
            raise ValueError("A CompositionSpec needs at least one source")
        object.__setattr__(self, "sources", coerced)


@dataclass(frozen=True)
class LoadedSource:
    """One loaded source: its dataset (any object presenting `clip_indices`, `lengths`,
    `get_col_data` and `__getitem__` -- decision 3), manifest and resolved local episode
    selection."""

    dataset: Any
    manifest: DatasetManifest
    selection: frozenset[int]


class CombinedDataset:
    """A union of one or more loaded sources that presents a unified, swm-like interface
    (`clip_indices`, `lengths`, `get_col_data`) in a *combined* episode-index space, while
    remembering each window's stable `episode_uid` so the split derives per source
    (decision 3: each source keeps the partition it would have standalone)."""

    def __init__(self, sources: Sequence[LoadedSource]) -> None:
        sources = list(sources)
        if not sources:
            raise ValueError("CombinedDataset needs at least one source")
        for source in sources:
            if not source.selection:
                raise ValueError(
                    f"Composition source {source.manifest.dataset_id!r} has an empty "
                    "episode selection"
                )
        # All sources must agree on the complete split rule, else "A's test set" is ambiguous
        # once mixed. Version is part of the rule because v2 and v3 derive different memberships
        # even when their salt and ratios match.
        split_rules = {
            (
                source.manifest.version,
                source.manifest.split_salt,
                tuple(sorted(source.manifest.split_ratios.items())),
            )
            for source in sources
        }
        if len(split_rules) > 1:
            raise ValueError(
                "Cannot combine sources with different split rule "
                "(different split salt/ratios/version): "
                f"{sorted(split_rules, key=repr)!r}"
            )
        _validate_source_schemas(sources)
        self.sources = sources
        self._windows: list[tuple[int, int]] = []  # (source_idx, local_window_idx)
        self._clip_indices: list[tuple[int, int]] = []  # (combined_episode, start)
        self._lengths: list[int] = []
        self._episode_uid: list[str] = []  # combined_episode -> episode_uid
        self._row_slices: list[tuple[int, int, int]] = []  # combined_ep -> (src, start, stop)

        for src_idx, src in enumerate(sources):
            lengths = [int(x) for x in src.dataset.lengths]
            row_starts = np.concatenate([[0], np.cumsum(lengths)]).astype(int)
            local_to_combined: dict[int, int] = {}
            for ep in sorted(e for e in src.selection if 0 <= e < len(lengths)):
                local_to_combined[ep] = len(self._lengths)
                self._lengths.append(lengths[ep])
                self._episode_uid.append(episode_uid(src.manifest.dataset_uid, ep))
                self._row_slices.append((src_idx, int(row_starts[ep]), int(row_starts[ep + 1])))
            for local_w, (ep, start) in enumerate(src.dataset.clip_indices):
                combined_ep = local_to_combined.get(ep)
                if combined_ep is not None:
                    self._windows.append((src_idx, local_w))
                    self._clip_indices.append((combined_ep, start))

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        src_idx, local_w = self._windows[index]
        return self.sources[src_idx].dataset[local_w]

    @property
    def clip_indices(self) -> list[tuple[int, int]]:
        return self._clip_indices

    @property
    def lengths(self) -> list[int]:
        return self._lengths

    def window_episode_uids(self) -> list[str]:
        return [self._episode_uid[ep] for ep, _start in self._clip_indices]

    def split_labels(self) -> dict[str, str]:
        """Map every included `episode_uid` to its split, derived per source (so each keeps
        the partition it would have standalone)."""
        labels: dict[str, str] = {}
        for src in self.sources:
            manifest = src.manifest
            for name, eps in manifest.split_assignment().items():
                for ep in eps:
                    labels[episode_uid(manifest.dataset_uid, ep)] = name
        return labels

    def episode_uids(self) -> list[str]:
        """Per *combined* episode, its stable episode_uid (`lengths`/`get_col_data` order)."""
        return list(self._episode_uid)

    def split_episode_indices(self, split: str) -> list[int]:
        """Combined episode indices in `split` (for per-episode statistics like action
        normalization over train episodes only)."""
        labels = self.split_labels()
        return [i for i, uid in enumerate(self._episode_uid) if labels[uid] == split]

    def get_col_data(self, column: str) -> np.ndarray:
        """Rows of `column` across the *included* episodes, in combined order."""
        cache: dict[int, np.ndarray] = {}
        parts = []
        for src_idx, start, stop in self._row_slices:
            if src_idx not in cache:
                cache[src_idx] = np.asarray(self.sources[src_idx].dataset.get_col_data(column))
            parts.append(cache[src_idx][start:stop])
        return np.concatenate(parts, axis=0)


def parse_selection(
    episodes: str | Sequence[int] | Mapping[str, int | str],
    n_episodes: int,
    *,
    manifest: DatasetManifest | None = None,
) -> frozenset[int]:
    """Resolve a `SourceSpec.episodes` selector to local episode indices; a split-count
    mapping never selects beyond the manifest's split sizes."""
    if isinstance(episodes, str):
        if episodes == "all":
            return frozenset(range(n_episodes))
        if ":" in episodes:
            start_s, stop_s = episodes.split(":", 1)
            start = int(start_s) if start_s else 0
            stop = int(stop_s) if stop_s else n_episodes
            return frozenset(range(max(0, start), min(stop, n_episodes)))
        raise ValueError(f"Unrecognized episode selector {episodes!r} (expected 'all' or 'a:b')")
    if isinstance(episodes, Mapping):
        if manifest is None:
            raise ValueError("Split-count episode selectors require a dataset manifest")
        unknown = set(episodes) - set(SPLIT_NAMES)
        if unknown:
            raise ValueError(
                f"Unknown split selector(s) {sorted(unknown)}; expected keys from {SPLIT_NAMES}"
            )
        selected: set[int] = set()
        for split, count in episodes.items():
            split_episodes = sorted(manifest.episodes(split))
            if count == "all":
                selected.update(split_episodes)
                continue
            n = int(count)
            if n < 0:
                raise ValueError(f"Split selector for {split!r} must be non-negative, got {n}")
            if n > len(split_episodes):
                raise ValueError(
                    f"Requested {n} {split!r} episode(s), but manifest has {len(split_episodes)}"
                )
            selected.update(split_episodes[:n])
        return frozenset(selected)
    selected = frozenset(int(e) for e in episodes)
    out_of_range = {e for e in selected if not 0 <= e < n_episodes}
    if out_of_range:
        raise ValueError(
            f"Episode selection {sorted(out_of_range)} out of range 0..{n_episodes - 1}"
        )
    return selected


def _resolved_source_path(name: str) -> str:
    """A source's `name`, resolved to an absolute path when it names an existing local
    dataset; otherwise returned unchanged (a hub identifier swm resolves itself)."""
    path = Path(name).expanduser()
    return str(path.resolve()) if path.exists() else name


#: `CompositionSpec.keys_to_load`'s own dataclass default (module docstring; PushT and the
#: synthetic fixture emit all four).
DEFAULT_COMPOSITION_KEYS: tuple[str, ...] = ("pixels", "action", "state", "proprio")


def default_keys_to_load(ref: str, *, format: str = "lance") -> tuple[str, ...]:
    """`DEFAULT_COMPOSITION_KEYS`, trimmed to the columns `ref`'s collected dataset actually
    stores (`add-env-capabilities` task 5.1).

    `resolve_data`'s no-`spec` default composition (`core/runner/resolve.py`) calls this
    instead of using the fixed tuple directly: `proprio` is PushT's own swm observation
    (`stable_worldmodel.envs.pusht.env`), not part of the core adapter contract
    (`core/env/protocol.py::EnvAdapter`) or of `specs/data-contract/spec.md`'s canonical
    `state` column, so a world whose swm wrapper emits no `proprio` (every DMControl world;
    `specs/dmcontrol-worlds/spec.md`) must not be refused a key nothing asked for by name. A
    caller that builds its own explicit `CompositionSpec` (e.g. `tests/core/
    test_data_reference.py`) is unaffected: `CompositionSpec.keys_to_load`'s own dataclass
    default, above, is unchanged, and this function is never on that path.

    Best-effort: any error opening `ref` (a hub identifier not yet cached, an unreadable
    path) falls back to every default key, unconditionally -- the behavior before this
    function existed.
    """
    try:
        from stable_worldmodel.data.utils import load_dataset

        reader = load_dataset(_resolved_source_path(ref), format=format, num_steps=1)
        available = set(reader.column_names)
    except Exception:
        return DEFAULT_COMPOSITION_KEYS
    return tuple(key for key in DEFAULT_COMPOSITION_KEYS if key in available)


def _load_collected_dataset(
    source: SourceSpec,
    spec: CompositionSpec,
    *,
    load_dataset_fn: Callable[..., Any] | None,
) -> Any:
    """Load one `kind="collected"` source through swm's dataset loader (or `load_dataset_fn`
    for tests). The import is lazy: `stable_worldmodel` is not a dependency of this change
    (proposal.md "No new dependency"), so this path must not run at module import time."""
    if load_dataset_fn is None:
        from stable_worldmodel.data.utils import load_dataset as load_dataset_fn
    kwargs: dict[str, Any] = {
        "format": spec.format,
        "num_steps": spec.num_steps,
        "frameskip": spec.frameskip,
        "keys_to_load": list(spec.keys_to_load),
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    return load_dataset_fn(_resolved_source_path(source.name), **kwargs)


def load_composition(
    spec: CompositionSpec,
    *,
    load_dataset_fn: Callable[..., Any] | None = None,
    verify_manifest_integrity: bool = False,
) -> CombinedDataset:
    """Load every source of `spec` and wrap them in a `CombinedDataset`; a `logs` source
    raises `NotImplementedError` naming the change that will implement it (decision 2).

    Each `collected` source must have a manifest beside it (the split derives from its
    `dataset_uid`); a missing manifest is a hard error -- without it the partition is
    undefined.
    """
    loaded: list[LoadedSource] = []
    for source in spec.sources:
        if source.kind == "logs":
            raise NotImplementedError(
                f"SourceSpec(kind='logs') sources are declared but not implemented yet; "
                f"the change {LOGS_SOURCE_CHANGE!r} will implement them."
            )
        dataset = _load_collected_dataset(source, spec, load_dataset_fn=load_dataset_fn)
        resolved_name = _resolved_source_path(source.name)
        manifest = find_manifest(resolved_name)
        if manifest is None:
            raise FileNotFoundError(
                f"No manifest next to {resolved_name}: a composition source needs one "
                "(the split is derived from its dataset_uid)."
            )
        if verify_manifest_integrity:
            _verify_loaded_dataset_integrity(resolved_name, dataset, manifest)
        selection = parse_selection(source.episodes, manifest.n_episodes, manifest=manifest)
        loaded.append(LoadedSource(dataset, manifest, selection))
    return CombinedDataset(loaded)


def _verify_loaded_dataset_integrity(
    dataset_path: str | Path,
    dataset: Any,
    manifest: DatasetManifest,
) -> None:
    """Fail if the loaded dataset no longer matches its manifest."""
    actual_hash = compute_content_hash(dataset_path)
    if actual_hash != manifest.content_hash:
        raise ValueError(
            "Dataset content does not match its manifest: "
            f"{dataset_path} manifest={manifest.content_hash} actual={actual_hash}. "
            "Regenerate the manifest only if this is an intentional new dataset."
        )
    lengths = getattr(dataset, "lengths", None)
    if lengths is None:
        raise TypeError(
            "Cannot verify dataset episode count: loaded dataset does not expose lengths"
        )
    actual_episodes = len(lengths)
    if actual_episodes != manifest.n_episodes:
        raise ValueError(
            "Dataset episode count does not match its manifest: "
            f"{dataset_path} manifest={manifest.n_episodes} actual={actual_episodes}."
        )


def _validate_source_schemas(sources: Sequence[LoadedSource]) -> None:
    """Composition is intentionally same-schema: all tensor keys/shapes/dtypes match."""
    reference_schema: dict[str, tuple[tuple[int, ...], torch.dtype]] | None = None
    reference_id = ""
    for source in sources:
        if len(source.dataset) == 0:
            raise ValueError(f"Composition source {source.manifest.dataset_id!r} has no windows")
        sample = source.dataset[0]
        schema = {
            key: (tuple(value.shape), value.dtype)
            for key, value in sample.items()
            if torch.is_tensor(value)
        }
        if reference_schema is None:
            reference_schema = schema
            reference_id = source.manifest.dataset_id
            continue
        if schema != reference_schema:
            raise ValueError(
                "Composition sources must share the same tensor schema. "
                f"Reference {reference_id!r} has {reference_schema}; "
                f"source {source.manifest.dataset_id!r} has {schema}."
            )


def composition_records(dataset: CombinedDataset, spec: CompositionSpec) -> list[dict[str, Any]]:
    """Per-source provenance of a loaded composition, including split-rule identity and the
    selected episodes, consumed by downstream dataset/artifact identity builders (decision 4)."""
    records = []
    for source_spec, loaded in zip(spec.sources, dataset.sources, strict=True):
        manifest = loaded.manifest
        records.append(
            {
                "dataset_id": manifest.dataset_id,
                "dataset_uid": manifest.dataset_uid,
                "content_hash": manifest.content_hash,
                "selection": str(source_spec.episodes),
                "n_episodes": manifest.n_episodes,
                "n_selected_episodes": len(loaded.selection),
                "split_sizes": manifest.split_sizes(),
                "split_rule": {
                    "version": manifest.version,
                    "salt": manifest.split_salt,
                    "ratios": dict(manifest.split_ratios),
                },
            }
        )
    return records
