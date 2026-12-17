"""Tests for the benchmark manifest (design decision 2; spec.md "Benchmark manifest identity").

Covers task 1.1's four failure modes plus order-independence:
- the manifest drops or reorders a field on round trip;
- a removed, added or resized file passes verification;
- a same-size edit passes `verify(full=True)`;
- a missing, boolean, float or string `version` is accepted;
- `content_hash` depends on file enumeration order.

Task 1.2 adds the "Clip of the wrong size" scenario and the synthetic-writer assertions to this
file once the protocol, registry and synthetic benchmark exist.

Task 1.2's own failure modes:
- a registered name collides silently;
- `get` on an unknown name does not list the available names;
- the synthetic writer leaks a group across splits;
- the `above` label is unbalanced;
- a `direction` clip and its time reversal land in different groups, or share a label;
- a clip's readout window is missing from the index, or `min_readout_length` disagrees with the
  shortest one;
- a clip's size differs from `frame_size` without an error naming the clip.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from worldmodel_dx.benchmarks.synthetic import SyntheticBenchmarkAdapter, write_synthetic_benchmark
from worldmodel_dx.core.benchmarks.manifest import (
    MANIFEST_VERSION,
    BenchmarkManifest,
    build_manifest,
    load_manifest,
    verify,
)
from worldmodel_dx.core.benchmarks.registry import available, get, register


def _write_clip(root, relative_path: str, content: bytes) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _build(root, **overrides):
    fields = {
        "name": "synthetic",
        "frame_size": (32, 32),
        "min_readout_length": 4,
        "splits": {"train": 7, "test": 3},
        "label": {"kind": "classification", "n_classes": 2, "names": ["below", "above"]},
    }
    fields.update(overrides)
    return build_manifest(root, **fields)


def test_round_trip_and_verification(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    _write_clip(tmp_path, "clips/b.npy", b"bbbbbb")
    written = _build(tmp_path)

    loaded = load_manifest(tmp_path)

    assert loaded == written
    assert verify(tmp_path, loaded) == []
    assert verify(tmp_path, loaded, full=True) == []


def test_round_trip_preserves_every_field(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    written = _build(tmp_path)

    loaded = load_manifest(tmp_path)

    written_payload = json.loads(json.dumps(written.__dict__, default=list))
    loaded_payload = json.loads(json.dumps(loaded.__dict__, default=list))
    assert loaded_payload == written_payload


def test_removed_file_fails_verification(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    _write_clip(tmp_path, "clips/b.npy", b"bbbbbb")
    manifest = _build(tmp_path)

    (tmp_path / "clips" / "b.npy").unlink()

    problems = verify(tmp_path, manifest)
    assert problems
    assert any("clips/b.npy" in problem for problem in problems)


def test_added_file_fails_verification(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    manifest = _build(tmp_path)

    _write_clip(tmp_path, "clips/new.npy", b"cccc")

    problems = verify(tmp_path, manifest)
    assert problems
    assert any("clips/new.npy" in problem for problem in problems)


def test_resized_file_fails_cheap_verification(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    manifest = _build(tmp_path)

    (tmp_path / "clips" / "a.npy").write_bytes(b"aaaaaaaa")

    problems = verify(tmp_path, manifest)
    assert problems
    assert any("clips/a.npy" in problem for problem in problems)


def test_same_size_edit_passes_cheap_but_not_full_verification(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    manifest = _build(tmp_path)

    (tmp_path / "clips" / "a.npy").write_bytes(b"zzzz")

    assert verify(tmp_path, manifest) == []
    problems = verify(tmp_path, manifest, full=True)
    assert problems
    assert any("clips/a.npy" in problem for problem in problems)


def test_missing_version_is_rejected(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    _build(tmp_path)
    manifest_path = tmp_path / "benchmark.json"
    payload = json.loads(manifest_path.read_text())
    del payload["version"]
    manifest_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="version"):
        load_manifest(tmp_path)


@pytest.mark.parametrize("bad_version", [True, 1.0, "1"])
def test_non_integer_version_is_rejected(tmp_path, bad_version) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    _build(tmp_path)
    manifest_path = tmp_path / "benchmark.json"
    payload = json.loads(manifest_path.read_text())
    payload["version"] = bad_version
    manifest_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="version"):
        load_manifest(tmp_path)


def test_unsupported_version_is_rejected(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    _build(tmp_path)
    manifest_path = tmp_path / "benchmark.json"
    payload = json.loads(manifest_path.read_text())
    payload["version"] = MANIFEST_VERSION + 1
    manifest_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="version"):
        load_manifest(tmp_path)


def test_content_hash_is_independent_of_enumeration_order(tmp_path) -> None:
    first_root = tmp_path / "first"
    _write_clip(first_root, "clips/a.npy", b"aaaa")
    _write_clip(first_root, "clips/b.npy", b"bbbbbb")
    _write_clip(first_root, "clips/c.npy", b"cc")
    first = _build(first_root)

    second_root = tmp_path / "second"
    _write_clip(second_root, "clips/c.npy", b"cc")
    _write_clip(second_root, "clips/a.npy", b"aaaa")
    _write_clip(second_root, "clips/b.npy", b"bbbbbb")
    second = _build(second_root)

    assert first.content_hash == second.content_hash


def test_build_manifest_rejects_missing_split(tmp_path) -> None:
    _write_clip(tmp_path, "clips/a.npy", b"aaaa")
    with pytest.raises(ValueError, match="train|test"):
        _build(tmp_path, splits={"train": 7})


def test_manifest_is_a_frozen_dataclass_type() -> None:
    assert BenchmarkManifest.__dataclass_params__.frozen is True


# --- task 1.2: registry -------------------------------------------------------------


def test_registering_a_name_twice_raises() -> None:
    def factory(root):
        raise AssertionError("factory should not be called")

    register("__test_collision__", factory)
    with pytest.raises(ValueError, match="__test_collision__"):
        register("__test_collision__", factory)


def test_get_unknown_name_lists_the_available_names() -> None:
    assert "synthetic" in available()

    with pytest.raises(KeyError, match="synthetic"):
        get("__unknown_benchmark__", root="/nonexistent")


def test_synthetic_adapter_is_registered_and_resolves(tmp_path) -> None:
    write_synthetic_benchmark(
        tmp_path, label="state", n_groups=4, clips_per_group=2, clip_lengths=(4,), seed=6
    )

    adapter = get("synthetic", tmp_path)

    assert isinstance(adapter, SyntheticBenchmarkAdapter)
    assert adapter.clip_ids("train")


# --- task 1.2: the synthetic benchmark writer ---------------------------------------


def _write_benchmark(tmp_path, **overrides):
    fields = {
        "label": "above",
        "n_groups": 8,
        "clips_per_group": 3,
        "clip_lengths": (4, 6, 8),
        "seed": 0,
    }
    fields.update(overrides)
    return write_synthetic_benchmark(tmp_path, **fields)


def _read_index(root) -> list[dict]:
    return json.loads((root / "index.json").read_text())["clips"]


def test_synthetic_writer_keeps_a_group_within_one_split(tmp_path) -> None:
    manifest = _write_benchmark(tmp_path, seed=1)

    groups_by_split: dict[str, set[int]] = {"train": set(), "test": set()}
    for entry in _read_index(tmp_path):
        groups_by_split[entry["split"]].add(entry["group"])

    assert groups_by_split["train"].isdisjoint(groups_by_split["test"])
    assert manifest.splits["train"] > 0
    assert manifest.splits["test"] > 0


def test_synthetic_writer_above_label_is_balanced(tmp_path) -> None:
    _write_benchmark(tmp_path, label="above", seed=2)

    labels = [entry["label"] for entry in _read_index(tmp_path)]

    assert sum(1 for value in labels if value == 0) == sum(1 for value in labels if value == 1)


def test_synthetic_writer_direction_pairs_share_group_with_opposite_labels(tmp_path) -> None:
    _write_benchmark(tmp_path, label="direction", clip_lengths=(6, 8, 10), seed=3)

    index = _read_index(tmp_path)
    assert index
    assert len(index) % 2 == 0
    for forward, backward in zip(index[0::2], index[1::2], strict=True):
        assert forward["group"] == backward["group"]
        assert forward["label"] != backward["label"]


def test_synthetic_writer_min_readout_length_matches_the_shortest_window(tmp_path) -> None:
    manifest = _write_benchmark(tmp_path, label="state", clip_lengths=(3, 5, 9), seed=4)

    window_lengths = [
        end - start for start, end in (entry["readout_window"] for entry in _read_index(tmp_path))
    ]

    assert manifest.min_readout_length == min((3, 5, 9))
    assert manifest.min_readout_length == min(window_lengths)


def test_synthetic_benchmark_clip_of_wrong_size_fails_loading(tmp_path) -> None:
    write_synthetic_benchmark(
        tmp_path, label="above", n_groups=4, clips_per_group=2, clip_lengths=(4, 6), seed=5
    )
    adapter = SyntheticBenchmarkAdapter(tmp_path)
    clip_id = adapter.clip_ids("train")[0]
    clip_path = tmp_path / "clips" / f"{clip_id}.npy"
    resized = np.load(clip_path)[:, :-1, :, :]
    np.save(clip_path, resized)

    start, end = adapter.readout_window(clip_id)

    with pytest.raises(ValueError, match=clip_id):
        adapter.load([clip_id], [list(range(start, end))])


def test_synthetic_adapter_names_every_group_in_the_index(tmp_path) -> None:
    """`group_names()` covers every group code the index declares, stable across loads."""
    _write_benchmark(tmp_path, n_groups=6, clips_per_group=2, seed=7)
    adapter = SyntheticBenchmarkAdapter(tmp_path)

    expected_groups = {entry["group"] for entry in _read_index(tmp_path)}
    names = adapter.group_names()

    assert set(names) == expected_groups
    for group, name in names.items():
        assert name == f"rollout-{group}"

    # Stable across a second load of the same benchmark.
    assert SyntheticBenchmarkAdapter(tmp_path).group_names() == names
