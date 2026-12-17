"""Tests for dataset composition (design "Contracts": composition.py; spec.md "Composition of
sources" requirement; decisions 2, 3, 4).

Ports the nine origin tests of `tests/test_composition.py` at `2e5abcb` that do not touch
`JEPADataModule` (`port-train` owns the Lightning data module; `CombinedDataset` is composed
directly here, the way the eval suite and the probing scripts already consume it). The origin's
bespoke `ToyDataset` is replaced by `SyntheticSource` over the `synthetic_dataset` fixture (task
3.1: "over `SyntheticSource` built from `synthetic_dataset`") -- its 64 fixed episodes stand in
for the toy's per-test episode counts, sliced by `episodes=` selectors where a test needs fewer.
Two additions beyond the nine:

- `test_logs_source_is_refused_naming_the_implementing_change`: `kind="logs"` is declared but
  refused at load (decision 2); no change implementing it exists yet in this plan (the transition
  plan's Section 7 explicitly defers "the logs mode" past every change currently proposed,
  `docs/design/2026-09-07-transition-plan.md`), so `LOGS_SOURCE_CHANGE` below names the id task
  3.2's `load_composition` must cite, and the one a future proposal for logs sources should claim.
- `test_composition_records_and_id_are_order_independent` now imports `composition_id_of` from
  the ported `worldmodel_dx.core.runs.records` (decision 4) instead of the origin's `jepa_interp
  .runs`, from the submodule directly (as `tests/core/test_runs.py` already does) since
  `core.runs`'s `__init__` does not re-export it.

Every source and composition type here (`SourceSpec`, `CompositionSpec`, `LoadedSource`) is still
the task-1.1 skeleton (zero fields, bodies raising `NotImplementedError`): every test below fails
until task 3.2 implements `composition.py` and `adapters/synthetic.py` -- task 3.1's red state.
"""

from __future__ import annotations

import pytest
import torch

from worldmodel_dx.core.artifacts.identity import artifact_id, dataset_identity_of
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    composition_records,
    load_composition,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.data.windows import composition_split_indices
from worldmodel_dx.core.runs.records import composition_id_of
from worldmodel_dx.synthetic.data import SyntheticDataset

# design.md's Contracts fix `SyntheticSource`'s constructor to `(dataset, *, dataset_uid, name)`
# -- no num_steps/frameskip parameter -- so it must present windows at some fixed shape of its
# own; these are the values it is expected to use, matching `CompositionSpec`'s own defaults, so
# a plain composition of sources needs no extra load-shape configuration.
_NUM_STEPS = 4
_FRAMESKIP = 1

# The id of the change that will implement `kind="logs"` sources. No such change exists yet (see
# the module docstring); this is a placeholder task 3.2 and that future proposal should both use,
# not a citation of an existing artifact.
LOGS_SOURCE_CHANGE = "add-logs-source"

# `n_episodes` of the shared `synthetic_dataset` fixture (tests/conftest.py); used instead of a
# magic number so a future change to that fixture's episode count does not silently desync this
# file's manifests from the dataset they describe.
_FIXTURE_N_EPISODES = 64


def _manifest(uid: str, n_episodes: int, *, salt: str = "test-composition-salt") -> DatasetManifest:
    """A manifest naming `uid` as both `dataset_id` and `dataset_uid`, mirroring the origin
    test file's own `manifest(uid, n)` helper."""
    return DatasetManifest(
        dataset_id=uid,
        content_hash="sha256:0",
        dataset_uid=uid,
        n_episodes=n_episodes,
        split_salt=salt,
        created="2026-06-10T00:00:00+00:00",
    )


def _source(
    dataset: SyntheticDataset,
    uid: str,
    *,
    selection: str | list[int] | dict[str, int] = "all",
    salt: str = "test-composition-salt",
) -> LoadedSource:
    """One `LoadedSource` presenting `dataset` as `SyntheticSource` under `uid`, over
    `_FIXTURE_N_EPISODES` episodes -- the shape a swm dataset's manifest and selection would
    give a composition, without a stored Lance file (decision 3)."""
    manifest = _manifest(uid, _FIXTURE_N_EPISODES, salt=salt)
    source = SyntheticSource(dataset, dataset_uid=uid, name=uid)
    selected = parse_selection(selection, _FIXTURE_N_EPISODES, manifest=manifest)
    return LoadedSource(source, manifest, selected)


class DifferentActionSource:
    """Wraps a `SyntheticSource` but returns a differently-shaped `action`, to exercise
    `CombinedDataset`'s tensor-schema check (mirrors the origin's `DifferentActionDataset`,
    which subclassed `ToyDataset` for the same purpose)."""

    def __init__(self, inner: SyntheticSource) -> None:
        self._inner = inner
        self.clip_indices = inner.clip_indices
        self.lengths = inner.lengths

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = dict(self._inner[index])
        sample["action"] = torch.zeros(sample["action"].shape[0], 99)
        return sample

    def get_col_data(self, column: str):
        return self._inner.get_col_data(column)


def test_union_keeps_each_source_canonical_split(synthetic_dataset: SyntheticDataset) -> None:
    """A's split must be identical whether A is alone or mixed with B."""
    a_alone = CombinedDataset([_source(synthetic_dataset, "A")])
    mixed = CombinedDataset([_source(synthetic_dataset, "A"), _source(synthetic_dataset, "B")])

    a_alone_labels = a_alone.split_labels()
    a_mixed_labels = {
        uid: split for uid, split in mixed.split_labels().items() if uid.startswith("A:")
    }
    assert a_mixed_labels == a_alone_labels


def test_union_does_not_collide_across_namespaces(synthetic_dataset: SyntheticDataset) -> None:
    mixed = CombinedDataset([_source(synthetic_dataset, "A"), _source(synthetic_dataset, "B")])
    uids = set(mixed.window_episode_uids())
    assert any(uid.startswith("A:") for uid in uids)
    assert any(uid.startswith("B:") for uid in uids)
    # Two full 64-episode sources -> 128 distinct episode namespaces, none shared.
    assert len(set(mixed.split_labels())) == 2 * _FIXTURE_N_EPISODES


def test_selection_includes_only_chosen_episodes(synthetic_dataset: SyntheticDataset) -> None:
    combined = CombinedDataset([_source(synthetic_dataset, "A", selection="0:3")])
    episodes = {ep for ep, _start in combined.clip_indices}
    assert episodes == {0, 1, 2}
    max_steps = synthetic_dataset.config.max_steps
    # 3 episodes of the fixture's own row width -> that many rows only.
    assert combined.get_col_data("state").shape == (3 * max_steps, 4)


@pytest.mark.parametrize(
    "selection",
    ["0:0", [], {"train": 0, "val": 0}],
    ids=["empty-slice", "empty-list", "zero-split-counts"],
)
def test_combined_rejects_empty_episode_selection(
    synthetic_dataset: SyntheticDataset,
    selection: str | list[int] | dict[str, int],
) -> None:
    source = _source(synthetic_dataset, "A", selection=selection)

    with pytest.raises(ValueError, match="empty episode selection"):
        CombinedDataset([source])


def test_selection_can_take_split_counts_without_touching_test() -> None:
    manifest = _manifest("A", 40)

    selected = parse_selection({"train": 3, "val": 2}, manifest.n_episodes, manifest=manifest)

    assert len(selected) == 5
    assert selected <= (set(manifest.episodes("train")) | set(manifest.episodes("val")))
    assert selected.isdisjoint(manifest.episodes("test"))
    assert selected == frozenset(sorted(manifest.episodes("train"))[:3]) | frozenset(
        sorted(manifest.episodes("val"))[:2]
    )


def test_combined_getitem_delegates_to_source(synthetic_dataset: SyntheticDataset) -> None:
    mixed = CombinedDataset(
        [
            _source(synthetic_dataset, "A", selection="0:3"),
            _source(synthetic_dataset, "B", selection="0:3"),
        ]
    )
    max_steps = synthetic_dataset.config.max_steps
    windows_per_episode = max_steps - _NUM_STEPS + 1
    assert len(mixed) == 2 * 3 * windows_per_episode
    canvas = synthetic_dataset.config.canvas_size
    assert mixed[0]["pixels"].shape == (_NUM_STEPS, 3, canvas, canvas)


def test_combine_rejects_mismatched_split_rule(synthetic_dataset: SyntheticDataset) -> None:
    a = _source(synthetic_dataset, "A", salt="salt-one")
    b = _source(synthetic_dataset, "B", salt="salt-two")
    with pytest.raises(ValueError, match="different split salt"):
        CombinedDataset([a, b])


def test_combine_rejects_mismatched_tensor_schema(synthetic_dataset: SyntheticDataset) -> None:
    a = _source(synthetic_dataset, "A")
    b_manifest = _manifest("B", _FIXTURE_N_EPISODES)
    b_inner = SyntheticSource(synthetic_dataset, dataset_uid="B", name="B")
    b = LoadedSource(
        DifferentActionSource(b_inner),
        b_manifest,
        parse_selection("all", _FIXTURE_N_EPISODES, manifest=b_manifest),
    )
    with pytest.raises(ValueError, match="same tensor schema"):
        CombinedDataset([a, b])


def test_composition_split_indices_partition_all_windows(
    synthetic_dataset: SyntheticDataset,
) -> None:
    combined = CombinedDataset([_source(synthetic_dataset, "A"), _source(synthetic_dataset, "B")])
    train = composition_split_indices(combined, "train")
    val = composition_split_indices(combined, "val")
    test = composition_split_indices(combined, "test")
    assert set(train).isdisjoint(test)
    assert set(train).isdisjoint(val)
    assert len(train) + len(val) + len(test) == len(combined)


def test_composition_records_and_id_are_order_independent(
    synthetic_dataset: SyntheticDataset,
) -> None:
    combined = CombinedDataset([_source(synthetic_dataset, "A"), _source(synthetic_dataset, "B")])
    spec = CompositionSpec(sources=[SourceSpec("A", "all"), SourceSpec("B", "all")])

    records = composition_records(combined, spec)
    assert [r["dataset_id"] for r in records] == ["A", "B"]
    assert all({"content_hash", "dataset_uid", "selection"} <= set(r) for r in records)

    cid = composition_id_of([(r["dataset_uid"], r["selection"]) for r in records])
    reversed_cid = composition_id_of([(r["dataset_uid"], r["selection"]) for r in records[::-1]])
    assert cid.startswith("comp:")
    assert cid == reversed_cid  # same mix -> same id regardless of source order


def test_split_rule_enters_composition_and_artifact_identity(
    synthetic_dataset: SyntheticDataset,
) -> None:
    source_v2 = _source(synthetic_dataset, "A")
    source_v3_manifest = DatasetManifest(
        dataset_id=source_v2.manifest.dataset_id,
        content_hash=source_v2.manifest.content_hash,
        dataset_uid=source_v2.manifest.dataset_uid,
        n_episodes=source_v2.manifest.n_episodes,
        split_salt=source_v2.manifest.split_salt,
        split_ratios=dict(source_v2.manifest.split_ratios),
        created=source_v2.manifest.created,
        version=3,
    )
    source_v3 = LoadedSource(
        source_v2.dataset,
        source_v3_manifest,
        source_v2.selection,
    )
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    identity_v2 = dataset_identity_of(CombinedDataset([source_v2]), spec)
    identity_v3 = dataset_identity_of(CombinedDataset([source_v3]), spec)

    assert identity_v2["sources"][0]["split_rule"] == {
        "version": 2,
        "salt": source_v2.manifest.split_salt,
        "ratios": source_v2.manifest.split_ratios,
    }
    assert identity_v3["sources"][0]["split_rule"]["version"] == 3
    assert source_v2.manifest.split_assignment() != source_v3_manifest.split_assignment()
    assert artifact_id("probe", 1, identity_v2) != artifact_id("probe", 1, identity_v3)


def test_combine_rejects_mixed_manifest_split_versions(
    synthetic_dataset: SyntheticDataset,
) -> None:
    source_v2 = _source(synthetic_dataset, "A")
    source_v3_manifest = DatasetManifest(
        dataset_id=source_v2.manifest.dataset_id,
        content_hash=source_v2.manifest.content_hash,
        dataset_uid="B",
        n_episodes=source_v2.manifest.n_episodes,
        split_salt=source_v2.manifest.split_salt,
        split_ratios=dict(source_v2.manifest.split_ratios),
        created=source_v2.manifest.created,
        version=3,
    )
    source_v3 = LoadedSource(
        source_v2.dataset,
        source_v3_manifest,
        source_v2.selection,
    )

    with pytest.raises(ValueError, match="different split rule"):
        CombinedDataset([source_v2, source_v3])


def test_combine_accepts_matching_v3_manifest_split_versions(
    synthetic_dataset: SyntheticDataset,
) -> None:
    sources = []
    for uid in ("A", "B"):
        legacy = _source(synthetic_dataset, uid)
        manifest = DatasetManifest(
            dataset_id=legacy.manifest.dataset_id,
            content_hash=legacy.manifest.content_hash,
            dataset_uid=legacy.manifest.dataset_uid,
            n_episodes=legacy.manifest.n_episodes,
            split_salt=legacy.manifest.split_salt,
            split_ratios=dict(legacy.manifest.split_ratios),
            created=legacy.manifest.created,
            version=3,
        )
        sources.append(LoadedSource(legacy.dataset, manifest, legacy.selection))

    combined = CombinedDataset(sources)

    assert len(combined) > 0


def test_logs_source_is_refused_naming_the_implementing_change() -> None:
    spec = CompositionSpec(sources=[SourceSpec("whatever", "all", kind="logs")])
    with pytest.raises(NotImplementedError, match=LOGS_SOURCE_CHANGE):
        load_composition(spec)
