"""Tests for the derived episode split and dataset manifest (design "Contracts": manifest.py;
spec.md "Derived episode split" and "Manifest identity" requirements; decision 1).

Ports the seventeen tests of `tests/test_manifest.py` at `2e5abcb` in the origin repository
(`jepa_interp.data.manifest`) to the new API:

- `build_manifest` now requires `dataset_id`, `env_id`, `collection_config` and `ratios`
  explicitly (design "Contracts": manifest.py lists them with no default), so every call below
  names them, passing `None` where the origin relied on a default.
- `verify_manifest(path, manifest, n_episodes)` takes the manifest and the actual episode count
  directly instead of loading a dataset through a `load_dataset_fn`. The
  "missing manifest" scenario it used to report is now `load_manifest`'s: `find_manifest`
  already covers the non-raising path (`test_find_manifest_returns_none_when_missing`), so
  `test_load_manifest_raises_when_missing` takes its place.
- There is no CLI in this data layer, so the two `make_manifest --force` tests become direct
  tests of `build_manifest(..., dataset_uid=...)`, the operation the CLI wrapped: supplying a
  dataset's own `dataset_uid` reproduces its split, and an explicit override still wins while
  `dataset_uid` is preserved regardless.

Importing `SPLIT_NAMES` fails until task 2.2 adds it to `manifest.py` -- task 2.1's red state.
"""

from __future__ import annotations

import json

import pytest

from worldmodel_dx.core.data.manifest import (
    MANIFEST_VERSION,
    SPLIT_NAMES,
    DatasetManifest,
    assign_episode_splits,
    build_manifest,
    compute_content_hash,
    find_manifest,
    load_manifest,
    save_manifest,
    verify_manifest,
)


def test_assign_episode_splits_is_deterministic() -> None:
    first = assign_episode_splits(500, dataset_uid="d")
    second = assign_episode_splits(500, dataset_uid="d")
    assert first == second


def test_assign_episode_splits_partitions_all_episodes() -> None:
    splits = assign_episode_splits(200, dataset_uid="d")
    all_episodes = sorted(ep for episodes in splits.values() for ep in episodes)
    assert all_episodes == list(range(200))


def test_assign_episode_splits_respects_ratios_approximately() -> None:
    splits = assign_episode_splits(2000, dataset_uid="d")
    assert len(splits["train"]) == pytest.approx(1600, abs=120)
    assert len(splits["val"]) == pytest.approx(200, abs=60)
    assert len(splits["test"]) == pytest.approx(200, abs=60)


def test_assign_episode_splits_stable_under_dataset_growth() -> None:
    """Appending episodes must not reassign pre-existing ones (same uid)."""
    small = assign_episode_splits(100, dataset_uid="d")
    large = assign_episode_splits(1000, dataset_uid="d")
    membership_small = {ep: name for name in SPLIT_NAMES for ep in small[name]}
    membership_large = {ep: name for name in SPLIT_NAMES for ep in large[name]}
    for episode, split in membership_small.items():
        assert membership_large[episode] == split


def test_assign_episode_splits_different_uid_does_not_collide() -> None:
    """Two datasets must not share an assignment for the same local index: that collision is
    exactly what dataset_uid keying fixes."""
    a = assign_episode_splits(300, dataset_uid="dataset-a")
    b = assign_episode_splits(300, dataset_uid="dataset-b")
    assert a != b


def test_assign_episode_splits_populates_all_splits_for_tiny_datasets() -> None:
    for n_episodes in (3, 4, 6, 10):
        splits = assign_episode_splits(n_episodes, dataset_uid="d")
        assert all(len(splits[name]) >= 1 for name in SPLIT_NAMES), n_episodes
        covered = sorted(ep for eps in splits.values() for ep in eps)
        assert covered == list(range(n_episodes))


def test_version_3_anchors_are_a_deterministic_permutation() -> None:
    first = assign_episode_splits(3, dataset_uid="tiny", version=3)
    second = assign_episode_splits(3, dataset_uid="tiny", version=3)

    assert first == second
    assert sorted(ep for episodes in first.values() for ep in episodes) == [0, 1, 2]
    assert all(len(first[name]) == 1 for name in SPLIT_NAMES)


def test_version_3_split_membership_is_stable_for_tiny_growth() -> None:
    assignments = [assign_episode_splits(n, dataset_uid="tiny", version=3) for n in range(3, 31)]

    for smaller, larger in zip(assignments, assignments[1:], strict=False):
        smaller_membership = {
            episode: split for split, episodes in smaller.items() for episode in episodes
        }
        larger_membership = {
            episode: split for split, episodes in larger.items() for episode in episodes
        }
        assert all(
            larger_membership[episode] == split for episode, split in smaller_membership.items()
        )


def test_version_2_manifest_retains_legacy_split_derivation() -> None:
    manifest = DatasetManifest(
        dataset_id="d",
        content_hash="sha256:0",
        dataset_uid="d",
        n_episodes=6,
        split_salt="jepa-interp-splits-v1",
        created="2026-06-10T00:00:00+00:00",
        version=2,
    )

    assert manifest.split_assignment() == {
        "train": [2, 4, 5],
        "val": [1, 3],
        "test": [0],
    }


def test_version_2_manifest_file_round_trip_retains_legacy_split_derivation(tmp_path) -> None:
    dataset = tmp_path / "legacy.lance"
    dataset.mkdir()
    (dataset / "data.bin").write_bytes(b"legacy")
    manifest = DatasetManifest(
        dataset_id="d",
        content_hash="sha256:0",
        dataset_uid="d",
        n_episodes=6,
        split_salt="jepa-interp-splits-v1",
        created="2026-06-10T00:00:00+00:00",
        version=2,
    )
    save_manifest(manifest, dataset)

    loaded = load_manifest(dataset)

    assert loaded.version == 2
    assert (
        loaded.split_assignment()
        == manifest.split_assignment()
        == {
            "train": [2, 4, 5],
            "val": [1, 3],
            "test": [0],
        }
    )


def test_manifest_split_cache_is_versioned() -> None:
    common = {
        "dataset_id": "d",
        "content_hash": "sha256:0",
        "dataset_uid": "d",
        "n_episodes": 6,
        "split_salt": "jepa-interp-splits-v1",
        "created": "2026-06-10T00:00:00+00:00",
    }

    legacy = DatasetManifest(**common, version=2)
    current = DatasetManifest(**common, version=3)

    assert legacy.split_assignment() != current.split_assignment()


def test_manifest_rejects_unknown_versions() -> None:
    with pytest.raises(ValueError, match="Unsupported manifest version"):
        DatasetManifest(
            dataset_id="d",
            content_hash="sha256:0",
            dataset_uid="d",
            n_episodes=3,
            split_salt="s",
            created="2026-06-10T00:00:00+00:00",
            version=99,
        )


def test_manifest_version_round_trip_and_unknown_file_version_rejection(tmp_path) -> None:
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    (dataset / "data.bin").write_bytes(b"payload")
    manifest = build_manifest(
        dataset,
        dataset_id="toy",
        n_episodes=3,
        env_id=None,
        collection_config=None,
        ratios=None,
    )
    assert manifest.version == MANIFEST_VERSION == 3
    save_manifest(manifest, dataset)
    assert load_manifest(dataset) == manifest

    manifest_path = dataset.with_name(dataset.name + ".manifest.json")
    payload = json.loads(manifest_path.read_text())
    payload["version"] = 99
    manifest_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Unsupported manifest version"):
        load_manifest(dataset)


@pytest.mark.parametrize(
    "bad_version",
    [None, 1, 3.0, "3", True, 99],
    ids=["missing", "pre-v2", "float", "string", "bool", "unknown"],
)
def test_manifest_file_rejects_missing_and_non_integer_versions(tmp_path, bad_version) -> None:
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    (dataset / "data.bin").write_bytes(b"payload")
    manifest = build_manifest(
        dataset,
        dataset_id="toy",
        n_episodes=3,
        env_id=None,
        collection_config=None,
        ratios=None,
    )
    save_manifest(manifest, dataset)

    manifest_path = dataset.with_name(dataset.name + ".manifest.json")
    payload = json.loads(manifest_path.read_text())
    if bad_version is None:
        payload.pop("version")
    else:
        payload["version"] = bad_version
    manifest_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="Unsupported manifest version"):
        load_manifest(dataset)


@pytest.mark.parametrize("payload", [[1], "manifest", 3, None])
def test_manifest_file_rejects_non_object_json_root(tmp_path, payload) -> None:
    dataset = tmp_path / "invalid.lance"
    dataset.mkdir()
    manifest_path = dataset.with_name(dataset.name + ".manifest.json")
    manifest_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="Manifest JSON root must be an object"):
        load_manifest(dataset)


def test_assign_episode_splits_changes_with_salt() -> None:
    default = assign_episode_splits(300, dataset_uid="d")
    salted = assign_episode_splits(300, dataset_uid="d", salt="other-salt")
    assert default != salted


def test_assign_episode_splits_rejects_bad_ratios() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        assign_episode_splits(100, dataset_uid="d", ratios={"train": 0.5, "val": 0.1, "test": 0.1})
    with pytest.raises(ValueError, match="exactly the keys"):
        assign_episode_splits(100, dataset_uid="d", ratios={"train": 0.9, "holdout": 0.1})


def test_manifest_rejects_too_few_episodes() -> None:
    with pytest.raises(ValueError, match="at least"):
        DatasetManifest(
            dataset_id="d",
            content_hash="sha256:0",
            dataset_uid="u",
            n_episodes=2,
            split_salt="s",
            created="2026-06-10T00:00:00+00:00",
        )


def test_build_save_load_roundtrip(tmp_path) -> None:
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    (dataset / "data.bin").write_bytes(b"payload")
    manifest = build_manifest(
        dataset,
        dataset_id="toy",
        n_episodes=50,
        env_id="swm/TwoRoom-v1",
        collection_config=None,
        ratios=None,
    )
    path = save_manifest(manifest, dataset)
    loaded = load_manifest(dataset)
    assert loaded == manifest
    assert path.name == "toy.lance.manifest.json"


def test_find_manifest_returns_none_when_missing(tmp_path) -> None:
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    assert find_manifest(dataset) is None


def test_content_hash_changes_when_data_changes(tmp_path) -> None:
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    payload = dataset / "data.bin"
    payload.write_bytes(b"payload")
    before = compute_content_hash(dataset)
    payload.write_bytes(b"payload-changed")
    assert compute_content_hash(dataset) != before


def test_manifest_json_is_readable(tmp_path) -> None:
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    (dataset / "data.bin").write_bytes(b"payload")
    manifest = build_manifest(
        dataset,
        dataset_id="toy",
        n_episodes=50,
        env_id=None,
        collection_config=None,
        ratios=None,
    )
    path = save_manifest(manifest, dataset)
    payload = json.loads(path.read_text())
    assert payload["n_episodes"] == 50
    assert set(payload["split_sizes"]) == set(SPLIT_NAMES)


def test_verify_manifest_detects_mutation_and_growth(tmp_path) -> None:
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    (dataset / "data.bin").write_bytes(b"payload")
    manifest = build_manifest(
        dataset,
        dataset_id="toy",
        n_episodes=50,
        env_id=None,
        collection_config=None,
        ratios=None,
    )
    save_manifest(manifest, dataset)

    assert verify_manifest(dataset, manifest, 50) == []

    # Silent mutation (lance appends in place) must be detected; the caller passes the actual
    # episode count it observed, so a stale manifest reports both problems at once.
    (dataset / "data.bin").write_bytes(b"payload-grew")
    problems = verify_manifest(dataset, manifest, 62)
    assert len(problems) == 2
    assert any("content_hash" in p for p in problems)
    assert any("episode count" in p for p in problems)


def test_load_manifest_raises_when_missing(tmp_path) -> None:
    """`verify_manifest` no longer locates the manifest itself (it takes one directly);
    `load_manifest` is what a caller uses to notice a dataset was never given one."""
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    with pytest.raises(FileNotFoundError):
        load_manifest(dataset)


def _written_dataset(tmp_path, n_episodes, *, ratios, salt):
    """A dataset on disk plus a saved manifest built with the given params."""
    dataset = tmp_path / "toy.lance"
    dataset.mkdir()
    (dataset / "data.bin").write_bytes(b"payload")
    original = build_manifest(
        dataset,
        dataset_id="stable-dataset-id",
        n_episodes=n_episodes,
        env_id=None,
        collection_config=None,
        ratios=ratios,
        salt=salt,
    )
    save_manifest(original, dataset)
    return dataset, original


def test_build_manifest_with_dataset_uid_preserves_split_params(tmp_path) -> None:
    """Rebuilding with the dataset's own `dataset_uid` (what `make_manifest --force` did in the
    origin) must reproduce the SAME partition: dataset_uid, split_ratios and split_salt all feed
    the split hash, so silently resetting any of them would reshuffle the splits and break
    immutability (the bug this guards against)."""
    custom_ratios = {"train": 0.6, "val": 0.2, "test": 0.2}
    dataset, original = _written_dataset(tmp_path, 50, ratios=custom_ratios, salt="custom-salt")

    rebuilt = build_manifest(
        dataset,
        dataset_id=original.dataset_id,
        n_episodes=50,
        env_id=None,
        collection_config=None,
        ratios=original.split_ratios,
        salt=original.split_salt,
        dataset_uid=original.dataset_uid,
    )

    assert rebuilt.split_ratios == custom_ratios
    assert rebuilt.split_salt == "custom-salt"
    assert rebuilt.dataset_id == original.dataset_id
    assert rebuilt.dataset_uid == original.dataset_uid
    for split in SPLIT_NAMES:
        assert rebuilt.episodes(split) == original.episodes(split)


def test_build_manifest_with_dataset_uid_honors_explicit_overrides(tmp_path) -> None:
    """An explicit new `ratios` still wins over the original, but `dataset_uid` is preserved
    regardless -- passing it is what keeps identity across a rebuild."""
    dataset, original = _written_dataset(
        tmp_path, 50, ratios={"train": 0.6, "val": 0.2, "test": 0.2}, salt="custom-salt"
    )
    new_ratios = {"train": 0.8, "val": 0.1, "test": 0.1}

    rebuilt = build_manifest(
        dataset,
        dataset_id=original.dataset_id,
        n_episodes=50,
        env_id=None,
        collection_config=None,
        ratios=new_ratios,
        salt=original.split_salt,
        dataset_uid=original.dataset_uid,
    )

    assert rebuilt.split_ratios == new_ratios
    assert rebuilt.dataset_uid == original.dataset_uid
