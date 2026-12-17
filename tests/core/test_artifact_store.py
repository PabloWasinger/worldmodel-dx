"""Tests for the artifact identity hash and the memory/disk artifact store (design "Contracts":
identity.py, store.py of the change `add-artifacts-latents-rollouts`; decisions 1, 2, 3, 7).

Covers spec.md's "Hash identity" (same inputs share one hash and path, a second
`get_or_produce` does not call the producer, a changed parameter changes the hash), "Reuse
from memory and disk, bitwise" (a production, a memory hit, a disk hit from a fresh
`ArtifactStore` on the same root, and a fresh production elsewhere are all bitwise equal),
"Explicit copies" (mutating an input array after `put` or a returned array after `get`
never reaches the stored artifact), and "Pinning and retention" (`prune` under a budget
keeps a pinned artifact and the most recently used unpinned one, deleting the rest). All
arrays are small and deterministic (`_toy_arrays`): a given `n` always yields the same
bytes, so a "fresh" production compares bitwise to an earlier one without needing to share
state with it. `tmp_path` stands in for the outputs root throughout.

The task 1.1 contract adds an atomic publication boundary and separates operational state
from immutable semantic metadata. The process protocol test uses a named spawn worker so
that lock behavior is exercised across processes without an unbounded or stdin-launched
child.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import worldmodel_dx.core.artifacts.store as artifact_store_module
from worldmodel_dx.core.artifacts.identity import artifact_id
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore


def _toy_arrays(n: int) -> dict[str, np.ndarray]:
    """Small, deterministic arrays for a toy artifact: a given `n` always produces the same
    bytes (same shapes and dtypes across every `n`, so artifacts built from different `n`
    are the same size), and every value is non-negative so tests can mutate an array with a
    negative fill and tell the mutation apart from the original.
    """
    return {
        "x": (np.arange(6, dtype=np.float32) + n).reshape(2, 3),
        "y": np.array([n, n + 1, n + 2], dtype=np.int64),
    }


def _toy_bytes() -> int:
    """Total array bytes of one `_toy_arrays` artifact (shape/dtype is the same for every
    `n`), for budgeting `prune` in the tests below."""
    return sum(arr.nbytes for arr in _toy_arrays(0).values())


# ---------------------------------------------------------------------------
# Hash identity (spec.md "Hash identity")
# ---------------------------------------------------------------------------


def test_same_inputs_give_the_same_hash_and_path_and_reuse_skips_the_producer(
    tmp_path: Path,
) -> None:
    # Two equal-but-distinct dicts: the hash must depend on content, not identity.
    hash_a = artifact_id("toy", 1, {"n": 3})
    hash_b = artifact_id("toy", 1, {"n": 3})
    assert hash_a == hash_b

    store = ArtifactStore(tmp_path)
    calls = 0

    def produce() -> tuple[dict[str, np.ndarray], dict[str, object]]:
        nonlocal calls
        calls += 1
        return _toy_arrays(3), {"inputs": {"n": 3}}

    first = store.get_or_produce(hash_a, produce)
    second = store.get_or_produce(hash_b, produce)

    assert calls == 1, "a second get_or_produce on the same hash must not call the producer"
    assert first.hash == second.hash == hash_a
    assert first.path == second.path == store.path(hash_a)


def test_cache_outcome_reports_concurrent_publish_as_reuse(tmp_path: Path) -> None:
    artifact_hash = artifact_id("toy", 1, {"n": 17})
    store = ArtifactStore(tmp_path)
    concurrent = ArtifactStore(tmp_path)
    metadata = {"inputs": {"n": 17}}

    def produce_after_other_publisher() -> tuple[dict[str, np.ndarray], dict[str, object]]:
        published = concurrent.put(artifact_hash, _toy_arrays(17), metadata)
        assert published.cache_status == "computed"
        return _toy_arrays(17), metadata

    raced = store.get_or_produce(artifact_hash, produce_after_other_publisher)
    assert raced.cache_status == "reused"
    assert store.get(artifact_hash).cache_status == "reused"


def test_a_changed_parameter_changes_the_hash() -> None:
    base = artifact_id("toy", 1, {"n": 3})
    changed_param = artifact_id("toy", 1, {"n": 4})
    changed_version = artifact_id("toy", 2, {"n": 3})
    changed_producer = artifact_id("other", 1, {"n": 3})

    assert len({base, changed_param, changed_version, changed_producer}) == 4


# ---------------------------------------------------------------------------
# Reuse from memory and disk, bitwise (spec.md "Reuse from memory and disk, bitwise")
# ---------------------------------------------------------------------------


def test_memory_disk_and_fresh_production_are_bitwise_identical(tmp_path: Path) -> None:
    inputs = {"n": 4}
    artifact_hash = artifact_id("toy", 1, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, object]]:
        return _toy_arrays(4), {"inputs": inputs}

    store_a = ArtifactStore(tmp_path / "root_a")
    produced = store_a.get_or_produce(artifact_hash, produce)
    # Same store instance, same hash: a memory hit.
    from_memory = store_a.get_or_produce(artifact_hash, produce)

    # A new instance on the same root, no memory of its own: a disk hit.
    store_b = ArtifactStore(tmp_path / "root_a")
    from_disk = store_b.get(artifact_hash)
    assert from_disk is not None

    # A different root: nothing stored yet, so this calls `produce` again.
    store_c = ArtifactStore(tmp_path / "root_c")
    fresh = store_c.get_or_produce(artifact_hash, produce)

    reference = _toy_arrays(4)
    for source in (produced, from_memory, from_disk, fresh):
        assert source.arrays.keys() == reference.keys()
        for key, expected in reference.items():
            actual = source.arrays[key]
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


# ---------------------------------------------------------------------------
# Explicit copies (spec.md "Explicit copies")
# ---------------------------------------------------------------------------


def test_mutating_an_input_array_after_put_leaves_the_stored_artifact_unchanged(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 1, {"n": 2})
    original = _toy_arrays(2)
    reference = {key: arr.copy() for key, arr in original.items()}

    stored = store.put(artifact_hash, original, {"inputs": {"n": 2}})

    for arr in original.values():
        arr += 1000  # mutate the caller's array in place, after put returned

    for key, expected in reference.items():
        np.testing.assert_array_equal(stored.arrays[key], expected)


def test_mutating_a_returned_array_after_get_leaves_the_stored_artifact_unchanged(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 1, {"n": 2})
    reference = {key: arr.copy() for key, arr in _toy_arrays(2).items()}
    store.put(artifact_hash, _toy_arrays(2), {"inputs": {"n": 2}})

    first_read = store.get(artifact_hash)
    assert first_read is not None
    for arr in first_read.arrays.values():
        arr += 2000  # mutate what `get` handed back

    second_read = store.get(artifact_hash)
    assert second_read is not None
    for key, expected in reference.items():
        np.testing.assert_array_equal(second_read.arrays[key], expected)

    for arr in second_read.arrays.values():
        arr += 3000  # mutate the second read too, to rule out returning the first's copy

    third_read = store.get(artifact_hash)
    assert third_read is not None
    for key, expected in reference.items():
        np.testing.assert_array_equal(third_read.arrays[key], expected)


# ---------------------------------------------------------------------------
# meta.json (proposal.md "What Changes": inputs, shapes, dtypes, bytes, pinned, last_used)
# ---------------------------------------------------------------------------


def test_meta_json_carries_inputs_shapes_dtypes_bytes_pinned_and_last_used(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 1, {"n": 5})
    arrays = _toy_arrays(5)
    caller_inputs = {"n": 5}

    store.put(artifact_hash, arrays, {"inputs": caller_inputs})

    meta_path = store.path(artifact_hash) / "meta.json"
    assert meta_path.is_file()
    on_disk = json.loads(meta_path.read_text())

    assert on_disk["inputs"] == caller_inputs
    assert "pinned" not in on_disk
    assert "last_used" not in on_disk

    for key, arr in arrays.items():
        assert list(on_disk["shapes"][key]) == list(arr.shape)
        assert np.dtype(on_disk["dtypes"][key]) == arr.dtype

    assert on_disk["bytes"] == sum(arr.nbytes for arr in arrays.values())

    # The in-memory Artifact `get` hands back carries the same fields as the file.
    reloaded = store.get(artifact_hash)
    assert reloaded is not None
    assert reloaded.meta["inputs"] == caller_inputs
    assert reloaded.meta["bytes"] == on_disk["bytes"]
    assert reloaded.meta["pinned"] is False
    assert isinstance(reloaded.meta["last_used"], str) and reloaded.meta["last_used"]


# ---------------------------------------------------------------------------
# Pinning and retention (spec.md "Pinning and retention")
# ---------------------------------------------------------------------------


def test_prune_under_budget_keeps_the_pinned_artifact_and_the_most_recently_used_unpinned_one(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    hash_pinned = artifact_id("toy", 1, {"n": 10})
    hash_stale = artifact_id("toy", 1, {"n": 11})  # unpinned, never touched again
    hash_fresh = artifact_id("toy", 1, {"n": 12})  # unpinned, touched again below

    for h, n in ((hash_pinned, 10), (hash_stale, 11), (hash_fresh, 12)):
        store.put(h, _toy_arrays(n), {"inputs": {"n": n}})
    store.pin(hash_pinned)

    # `last_used` is set at write time; sleep past a whole second so a `get` below is
    # unambiguously later than the writes above, even at whole-second timestamp resolution.
    time.sleep(1.05)
    store.get(hash_fresh)

    # The budget holds the pinned artifact plus exactly one more: only `hash_stale`, the
    # least recently used unpinned one, has to go.
    deleted = store.prune(budget_bytes=2 * _toy_bytes())

    assert set(deleted) == {hash_stale}
    assert store.get(hash_pinned) is not None
    assert store.get(hash_fresh) is not None
    assert store.get(hash_stale) is None
    assert not store.path(hash_stale).exists()


# ---------------------------------------------------------------------------
# Task 1.1: immutable publication, integrity and operational markers
# ---------------------------------------------------------------------------


def _protocol_worker(root: str, artifact_hash: str, operation: str) -> None:
    """Run one bounded store operation in a separate process for the lock test."""
    store = ArtifactStore(root)
    if operation == "read":
        for _ in range(12):
            artifact = store.get(artifact_hash)
            if artifact is not None:
                return
            time.sleep(0.01)
        return
    if operation == "write":
        store.put(artifact_hash, _toy_arrays(21), {"inputs": {"n": 21}})
        return
    if operation == "pin":
        store.pin(artifact_hash)
        return
    if operation == "prune":
        store.prune(2 * _toy_bytes())
        return
    raise AssertionError(f"unknown protocol operation: {operation}")


def _assert_complete_toy_artifact(artifact: Artifact | None, artifact_hash: str) -> None:
    assert artifact is not None
    assert artifact.hash == artifact_hash
    expected = _toy_arrays(31)
    for name, array in expected.items():
        np.testing.assert_array_equal(artifact.arrays[name], array)
    assert artifact.meta["inputs"] == {"n": 31}
    assert artifact.meta["shapes"] == {"x": [2, 3], "y": [3]}
    assert artifact.meta["dtypes"] == {"x": "float32", "y": "int64"}
    assert artifact.meta["bytes"] == _toy_bytes()


def _probe_store_flock_overlap(ack: str, outcomes: Any) -> None:
    """Acknowledge from ArtifactStore's real flock call only while another process owns it."""
    flock_module = artifact_store_module.fcntl
    assert flock_module is not None, "the artifact store locking test requires POSIX fcntl"
    original_flock = flock_module.flock
    probed = False

    def probe_then_lock(fd: int, operation: int) -> None:
        nonlocal probed
        if not probed and operation == flock_module.LOCK_EX:
            probed = True
            try:
                original_flock(fd, operation | flock_module.LOCK_NB)
            except BlockingIOError:
                outcomes.put(ack)
            else:
                original_flock(fd, flock_module.LOCK_UN)
                outcomes.put(f"not-blocked:{ack}")
                raise AssertionError("store lock acquisition did not overlap the first writer")
        original_flock(fd, operation)

    flock_module.flock = probe_then_lock


def _same_key_reader_worker(
    root: str,
    artifact_hash: str,
    start: Any,
    outcomes: Any,
) -> None:
    store = ArtifactStore(root)
    assert store.get(artifact_hash) is None
    outcomes.put("absent")
    assert start.wait(timeout=10), "reader did not receive the overlap start signal"

    _probe_store_flock_overlap("reader-blocked", outcomes)

    # This blocks on the writer's flock until the complete temp directory is renamed.
    _assert_complete_toy_artifact(store.get(artifact_hash), artifact_hash)
    outcomes.put("complete")


def _same_key_first_writer_worker(
    root: str,
    artifact_hash: str,
    start: Any,
    staged: Any,
    release_rename: Any,
) -> None:
    assert start.wait(timeout=10), "first writer did not receive the start signal"
    original_rename = Path.rename
    final_path = ArtifactStore(root).path(artifact_hash)

    def pause_final_rename(path: Path, target: str | Path) -> Path:
        if Path(target) == final_path:
            staged.set()
            assert release_rename.wait(timeout=10), "writer rename was not released"
        return original_rename(path, target)

    Path.rename = pause_final_rename
    ArtifactStore(root).put(artifact_hash, _toy_arrays(31), {"inputs": {"n": 31}})


def _same_key_second_writer_worker(
    root: str,
    artifact_hash: str,
    start: Any,
    outcomes: Any,
) -> None:
    assert start.wait(timeout=10), "second writer did not receive the start signal"
    _probe_store_flock_overlap("writer-blocked", outcomes)
    ArtifactStore(root).put(artifact_hash, _toy_arrays(31), {"inputs": {"n": 31}})


def test_interrupted_publication_leaves_no_visible_partial_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 20})
    original_savez = np.savez

    def interrupted_savez(*args: object, **kwargs: object) -> None:
        original_savez(*args, **kwargs)
        raise OSError("simulated publication interruption")

    monkeypatch.setattr(np, "savez", interrupted_savez)
    with pytest.raises(OSError, match="interruption"):
        store.put(artifact_hash, _toy_arrays(20), {"inputs": {"n": 20}})

    assert not store.path(artifact_hash).exists()
    assert not list(store.path(artifact_hash).parent.glob(f".{artifact_hash}.*.tmp"))


def test_bounded_concurrent_reader_writer_pin_and_prune_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    store = ArtifactStore(tmp_path)
    existing_hash = artifact_id("toy", 2, {"n": 21})
    concurrent_hash = artifact_id("toy", 2, {"n": 22})
    store.put(existing_hash, _toy_arrays(21), {"inputs": {"n": 21}})

    context = multiprocessing.get_context("spawn")
    operations = ("read", "write", "pin", "prune")
    processes = [
        context.Process(
            target=_protocol_worker,
            args=(str(tmp_path), existing_hash if op != "write" else concurrent_hash, op),
        )
        for op in operations
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=10)
        assert not process.is_alive(), "concurrent protocol worker exceeded its bound"
        assert process.exitcode == 0

    assert store.get(existing_hash) is not None
    assert store.get(concurrent_hash) is not None


def test_same_key_readers_observe_absence_or_complete_atomic_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    artifact_hash = artifact_id("toy", 2, {"n": 31})
    context = multiprocessing.get_context("spawn")
    reader_start = context.Event()
    first_writer_start = context.Event()
    second_writer_start = context.Event()
    staged = context.Event()
    release_rename = context.Event()
    outcomes = context.Queue()
    readers = [
        context.Process(
            target=_same_key_reader_worker,
            args=(str(tmp_path), artifact_hash, reader_start, outcomes),
        )
        for _ in range(3)
    ]
    first_writer = context.Process(
        target=_same_key_first_writer_worker,
        args=(str(tmp_path), artifact_hash, first_writer_start, staged, release_rename),
    )
    second_writer = context.Process(
        target=_same_key_second_writer_worker,
        args=(str(tmp_path), artifact_hash, second_writer_start, outcomes),
    )
    for process in (*readers, first_writer, second_writer):
        process.start()

    for _ in readers:
        assert outcomes.get(timeout=10) == "absent"
    first_writer_start.set()
    assert staged.wait(timeout=10), "writer did not pause before atomic publication"

    # Each acknowledgement comes from the real get/put flock call: its nonblocking
    # probe sees the paused writer's lock, then the original call blocks until release.
    reader_start.set()
    second_writer_start.set()
    overlap_acks = [outcomes.get(timeout=10) for _ in range(len(readers) + 1)]
    assert sorted(overlap_acks) == sorted(["reader-blocked"] * len(readers) + ["writer-blocked"])
    release_rename.set()

    for process in (first_writer, second_writer):
        process.join(timeout=10)
        assert not process.is_alive(), "same-key writer exceeded its bound"
        assert process.exitcode == 0
    for process in readers:
        process.join(timeout=10)
        assert not process.is_alive(), "same-key reader exceeded its bound"
        assert process.exitcode == 0

    reader_results = [outcomes.get(timeout=10) for _ in readers]
    assert reader_results == ["complete"] * len(readers)
    _assert_complete_toy_artifact(ArtifactStore(tmp_path).get(artifact_hash), artifact_hash)


def test_read_and_operational_markers_do_not_modify_semantic_metadata(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 23})
    store.put(artifact_hash, _toy_arrays(23), {"inputs": {"n": 23}})
    meta_path = store.path(artifact_hash) / "meta.json"
    before = meta_path.read_bytes()

    assert store.get(artifact_hash) is not None
    store.pin(artifact_hash)
    store.unpin(artifact_hash)

    assert meta_path.read_bytes() == before


def test_conflicting_same_address_publication_fails_and_preserves_original(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 24})
    store.put(artifact_hash, _toy_arrays(24), {"inputs": {"n": 24}})

    with pytest.raises(ValueError, match="conflict"):
        store.put(artifact_hash, _toy_arrays(25), {"inputs": {"n": 24}})
    with pytest.raises(ValueError, match="conflict"):
        store.put(artifact_hash, _toy_arrays(24), {"inputs": {"n": 25}})

    stored = store.get(artifact_hash)
    assert stored is not None
    np.testing.assert_array_equal(stored.arrays["x"], _toy_arrays(24)["x"])


def test_fresh_disk_reader_rejects_a_valid_npz_with_a_different_checksum(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 26})
    store.put(artifact_hash, _toy_arrays(26), {"inputs": {"n": 26}})
    np.savez(store.path(artifact_hash) / "arrays.npz", **_toy_arrays(27))

    with pytest.raises(ValueError, match="checksum"):
        ArtifactStore(tmp_path, memory=False).get(artifact_hash)


def test_fresh_disk_reader_rejects_shape_metadata_that_does_not_match_payload(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 27})
    store.put(artifact_hash, _toy_arrays(27), {"inputs": {"n": 27}})
    meta_path = store.path(artifact_hash) / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["shapes"]["x"] = [99, 99]
    meta_path.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="shape"):
        ArtifactStore(tmp_path, memory=False).get(artifact_hash)


def test_memory_hit_does_not_survive_deletion_and_recreation_at_same_address(
    tmp_path: Path,
) -> None:
    import shutil

    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 28})
    store.put(artifact_hash, _toy_arrays(28), {"inputs": {"n": 28}})
    assert store.get(artifact_hash) is not None

    shutil.rmtree(store.path(artifact_hash))
    ArtifactStore(tmp_path).put(artifact_hash, _toy_arrays(29), {"inputs": {"n": 29}})

    recreated = store.get(artifact_hash)
    assert recreated is not None
    np.testing.assert_array_equal(recreated.arrays["x"], _toy_arrays(29)["x"])
    assert recreated.meta["inputs"] == {"n": 29}


def test_old_format_direct_read_fails_with_migration_message(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 30})
    directory = store.path(artifact_hash)
    directory.mkdir(parents=True)
    np.savez(directory / "arrays.npz", **_toy_arrays(30))
    (directory / "meta.json").write_text(json.dumps({"bytes": _toy_bytes()}))

    with pytest.raises(ValueError, match="format|reproduce|migrat"):
        ArtifactStore(tmp_path, memory=False).get(artifact_hash)


def test_reserved_keys_and_non_finite_json_fail_before_any_write(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reserved"):
        artifact_id("toy", 2, {"schema": 999})
    with pytest.raises(ValueError, match="finite|JSON"):
        artifact_id("toy", 2, {"nested": {"value": float("nan")}})

    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 31})
    with pytest.raises(ValueError, match="reserved"):
        store.put(artifact_hash, _toy_arrays(31), {"bytes": 0})
    with pytest.raises(ValueError, match="finite|JSON"):
        store.put(artifact_hash, _toy_arrays(31), {"bad": float("inf")})
    assert not store.path(artifact_hash).exists()


@pytest.mark.parametrize(
    "nested",
    [
        {"nested": {1: "value"}},
        {"nested": [{"deep": {1: "value"}}]},
        {"nested": ({"deep": {1: "value"}},)},
    ],
    ids=["direct", "list", "tuple"],
)
def test_identity_rejects_non_string_keys_at_every_nested_sequence_depth(
    nested: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="object keys must be strings"):
        artifact_id("probe", 1, nested)


def test_nested_tuple_key_cannot_collide_with_string_key_identity() -> None:
    valid = {"nested": ({"deep": {"1": "value"}},)}
    invalid = {"nested": ({"deep": {1: "value"}},)}

    expected = artifact_id("probe", 1, valid)
    assert len(expected) == 64
    with pytest.raises(ValueError, match="object keys must be strings"):
        artifact_id("probe", 1, invalid)


@pytest.mark.parametrize(
    "nested",
    [
        {"nested": {1: "value"}},
        {"nested": [{"deep": {1: "value"}}]},
        {"nested": ({"deep": {1: "value"}},)},
    ],
    ids=["direct", "list", "tuple"],
)
def test_store_rejects_non_string_metadata_keys_at_every_nested_sequence_depth(
    tmp_path: Path, nested: dict[str, object]
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash = artifact_id("toy", 2, {"n": 34})

    with pytest.raises(ValueError, match="metadata keys must be strings"):
        store.put(artifact_hash, _toy_arrays(34), nested)
    assert not store.path(artifact_hash).exists()


def test_pinned_prune_uses_separate_marker_and_keeps_pinned_entry(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    pinned_hash = artifact_id("toy", 2, {"n": 32})
    removable_hash = artifact_id("toy", 2, {"n": 33})
    store.put(pinned_hash, _toy_arrays(32), {"inputs": {"n": 32}})
    store.put(removable_hash, _toy_arrays(33), {"inputs": {"n": 33}})
    store.pin(pinned_hash)

    deleted = store.prune(0)

    assert deleted == [removable_hash]
    assert store.path(pinned_hash).exists()
    assert not store.path(removable_hash).exists()
    assert store.get(pinned_hash) is not None
    semantic_meta = json.loads((store.path(pinned_hash) / "meta.json").read_text())
    assert "pinned" not in semantic_meta
    assert "last_used" not in semantic_meta
