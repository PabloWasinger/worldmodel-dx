"""Tests for the run contract's records, index and provenance (design "Contracts": records.py,
index.py, provenance.py of the change `add-run-contract`).

Ports the eleven tests of `tests/test_runs.py` at `2e5abcb` in the origin repository
(`jepa_interp.runs`) to the new API: `outputs_root` explicit on every call (design decision 5),
a `RunRecord` built whole by the caller and handed to `append_to_index` instead of assembled
from keyword tags (design "Contracts": index.py), and tags accepting any key instead of a fixed
whitelist (design decision 3). Adds the behaviors task 2.1 names beyond the port: an unknown
kind rejected, `why` carried through the index line and the record, free tag keys with `None`
values dropped, query by kind/model/env/`inputs_contain`, and an `artifact` run's round trip
over `synthetic_dataset` (`tests/conftest.py`).

`RunSpec` (the resolved-YAML envelope, spec.py, task 3.1) is covered below: a valid resolved
YAML round trip with `params` kept verbatim, a missing or empty `why` rejected, an unknown
`kind` rejected, and `write_resolved_config` round-tripping through `load_run_spec`.

Legacy import (`import_legacy_run`, legacy.py, task 4.1) closes the file: a fabricated legacy
run directory imports with identity, `kind` `train`, `source` `legacy`, `legacy_dir`, commit,
seed, dataset fields and tags; a second import appends nothing; and one `slow` test imports the
real run `tp_pusht_4090_converge_20260616-221527` from `WMDX_LEGACY_OUTPUTS`, skipped when that
variable is unset.
"""

from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier

import pytest

import worldmodel_dx.core.runs.index as runs_index
from worldmodel_dx.core.runs.index import (
    append_to_index,
    find_run,
    iter_index,
    make_run_dir,
    query_runs,
    reindex,
)
from worldmodel_dx.core.runs.legacy import import_legacy_run
from worldmodel_dx.core.runs.provenance import collect_provenance, write_provenance
from worldmodel_dx.core.runs.records import RunKind, RunRecord, record_to_json
from worldmodel_dx.core.runs.spec import RunSpec, load_run_spec, write_resolved_config
from worldmodel_dx.synthetic.data import SyntheticDataset

RUN_RECORD_FILENAME = "run_record.json"  # proposal.md "Layout": runs/<run_id>/run_record.json


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _record(
    *,
    run_id: str,
    run_dir: Path,
    kind: RunKind = RunKind.ARTIFACT,
    why: str = "test fixture",
    seed: int | None = None,
    model: str | None = None,
    env: str | None = None,
    dataset_id: str | None = None,
    dataset_content_hash: str | None = None,
    inputs: tuple[str, ...] = (),
    tags: dict[str, str | None] | None = None,
    source: str = "native",
    commit: str | None = None,
    legacy_dir: str | None = None,
) -> RunRecord:
    """Build a `RunRecord` with every field of design decision 3, defaulting the ones a given
    test does not vary. `kind=RunKind.ARTIFACT` above is evaluated once, when this module is
    imported: a `RunKind` with no `ARTIFACT` member fails collection there, which is the "fails
    on import" task 2.1 asks the file to do before `records.py` exists.
    """
    return RunRecord(
        run_id=run_id,
        kind=kind,
        run_dir=str(run_dir),
        created=_now(),
        why=why,
        seed=seed,
        model=model,
        env=env,
        dataset_id=dataset_id,
        dataset_content_hash=dataset_content_hash,
        inputs=inputs,
        tags=tags or {},
        source=source,
        commit=commit,
        legacy_dir=legacy_dir,
    )


def _index_path(outputs_root: Path) -> Path:
    """Locate the on-disk `index.jsonl`. Not hardcoded to proposal.md's `runs/index.jsonl`
    layout path, so these tests probe the observable contract (append/iter/reindex agree on
    where the index lives) rather than pin an internal directory this task does not own."""
    candidates = list(outputs_root.rglob("index.jsonl"))
    assert len(candidates) == 1, (
        f"expected exactly one index.jsonl under {outputs_root}: {candidates}"
    )
    return candidates[0]


# ---------------------------------------------------------------------------
# Ported from tests/test_runs.py at 2e5abcb
# ---------------------------------------------------------------------------


def test_make_run_dir_never_reuses_a_directory(tmp_path: Path) -> None:
    run_id_a, dir_a = make_run_dir(tmp_path, "twin")
    run_id_b, dir_b = make_run_dir(tmp_path, "twin")

    assert dir_a.exists() and dir_b.exists()
    assert dir_a != dir_b
    assert run_id_a != run_id_b
    assert run_id_a.startswith("twin_")


def test_make_run_dir_supports_nested_suite_and_study_names(tmp_path: Path) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "interp/equivariance_so2")

    assert run_id.startswith("interp/equivariance_so2_")
    assert run_dir == tmp_path / "runs" / run_id
    assert run_dir.is_dir()


def test_make_run_dir_retries_collisions_inside_nested_name_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: object = None) -> FixedDateTime:
            return cls(2026, 9, 20, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(runs_index, "datetime", FixedDateTime)

    first_id, first_dir = make_run_dir(tmp_path, "eval/dummy_pair")
    second_id, second_dir = make_run_dir(tmp_path, "eval/dummy_pair")

    assert first_id != second_id
    assert first_dir != second_dir
    assert first_dir.parent == second_dir.parent == tmp_path / "runs" / "eval"
    assert first_dir.is_dir() and second_dir.is_dir()


def test_make_run_dir_keeps_same_leaf_names_distinct_across_nested_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: object = None) -> FixedDateTime:
            return cls(2026, 9, 20, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(runs_index, "datetime", FixedDateTime)

    eval_id, eval_dir = make_run_dir(tmp_path, "eval/foo")
    interp_id, interp_dir = make_run_dir(tmp_path, "interp/foo")

    assert eval_id == "eval/foo_20260920-120000"
    assert interp_id == "interp/foo_20260920-120000"
    assert eval_id != interp_id
    assert eval_dir == tmp_path / "runs" / eval_id
    assert interp_dir == tmp_path / "runs" / interp_id


def test_make_run_dir_handles_concurrent_same_name_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: object = None) -> FixedDateTime:
            return cls(2026, 9, 20, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(runs_index, "datetime", FixedDateTime)
    base_path = tmp_path / "runs" / "collision_20260920-120000"
    mkdir_barrier = Barrier(2)
    original_mkdir = Path.mkdir

    def synchronized_mkdir(path: Path, *args: object, **kwargs: object) -> None:
        if path == base_path:
            mkdir_barrier.wait(timeout=5)
        original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", synchronized_mkdir)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(make_run_dir, tmp_path, "collision") for _ in range(2)]
        results = [future.result(timeout=5) for future in futures]

    run_ids = {run_id for run_id, _run_dir in results}
    run_dirs = {run_dir for _run_id, run_dir in results}
    assert len(run_ids) == 2
    assert len(run_dirs) == 2
    assert all(run_dir.is_dir() for run_dir in run_dirs)


def test_collect_provenance_records_environment_and_command() -> None:
    payload = collect_provenance(
        seed=7,
        dataset_id="toy_v1",
        dataset_content_hash="sha256:abc",
        command="train.py --seed 7",
    )

    assert payload["seed"] == 7
    assert payload["dataset_id"] == "toy_v1"
    assert payload["dataset_content_hash"] == "sha256:abc"
    assert payload["command"] == "train.py --seed 7"
    assert "cuda" in payload  # torch.version.cuda, None on CPU builds, as the origin records
    assert payload["dataset_path"] is None  # optional, kept from the origin
    assert payload["python"]
    assert payload["torch"]
    assert payload["hostname"]
    assert payload["created"]
    assert payload["commit_hash"] is None or len(payload["commit_hash"]) == 40


@pytest.mark.parametrize(
    "canonical_key",
    (
        "commit_hash",
        "git_dirty",
        "seed",
        "dataset_path",
        "dataset_id",
        "dataset_content_hash",
        "command",
        "python",
        "torch",
        "cuda",
        "hostname",
        "created",
    ),
)
def test_collect_provenance_rejects_extra_collisions_for_every_canonical_field(
    canonical_key: str,
) -> None:
    with pytest.raises(ValueError, match=canonical_key):
        collect_provenance(
            seed=7,
            dataset_id="toy_v1",
            dataset_content_hash="sha256:abc",
            command="train.py --seed 7",
            extra={canonical_key: "caller override"},
        )


def test_collect_provenance_preserves_runtime_fields_and_merges_extensions() -> None:
    payload = collect_provenance(
        seed=7,
        dataset_id="toy_v1",
        dataset_content_hash="sha256:abc",
        command="train.py --seed 7",
        extra={"experiment": "baseline", "metadata": {"source": "test"}},
    )

    assert payload["seed"] == 7
    assert payload["dataset_id"] == "toy_v1"
    assert payload["dataset_content_hash"] == "sha256:abc"
    assert payload["command"] == "train.py --seed 7"
    assert payload["experiment"] == "baseline"
    assert payload["metadata"] == {"source": "test"}


def test_write_provenance_is_valid_json(tmp_path: Path) -> None:
    path = write_provenance(tmp_path, {"seed": 0})
    assert json.loads(path.read_text()) == {"seed": 0}


def test_index_roundtrip_and_query(tmp_path: Path) -> None:
    for seed in (0, 1):
        run_id, run_dir = make_run_dir(tmp_path, f"tworoom_s{seed}")
        append_to_index(
            tmp_path,
            _record(
                run_id=run_id,
                run_dir=run_dir,
                kind=RunKind.TRAIN,
                env="tworoom",
                seed=seed,
                dataset_id="toy_v1",
                tags={"hypothesis": "h1"},
            ),
        )
    run_id, run_dir = make_run_dir(tmp_path, "pusht_s0")
    append_to_index(
        tmp_path,
        _record(
            run_id=run_id,
            run_dir=run_dir,
            kind=RunKind.TRAIN,
            env="pusht",
            seed=0,
            dataset_id="pusht_v1",
            tags={"hypothesis": "h1"},
        ),
    )

    assert len(list(iter_index(tmp_path))) == 3
    assert len(query_runs(tmp_path, env="tworoom")) == 2
    assert len(query_runs(tmp_path, env="tworoom", seed=0)) == 1
    assert len(query_runs(tmp_path, hypothesis="h1")) == 3
    assert query_runs(tmp_path, env="pusht")[0].dataset_id == "pusht_v1"


def test_iter_index_empty_when_missing(tmp_path: Path) -> None:
    assert list(iter_index(tmp_path)) == []


def test_reindex_recovers_a_run_dir_pulled_from_shared_storage(tmp_path: Path) -> None:
    """A `run_record.json` lands inside a run dir with no matching `index.jsonl` line -- the
    situation a run directory copied in from shared storage is in, since the local index is
    never synced alongside it."""
    run_id, run_dir = make_run_dir(tmp_path, "pulled")
    record = _record(run_id=run_id, run_dir=run_dir, kind=RunKind.TRAIN, tags={"world": "pusht"})
    append_to_index(tmp_path, record)
    _index_path(tmp_path).unlink()

    assert (run_dir / RUN_RECORD_FILENAME).exists()
    assert find_run(tmp_path, run_id) is None

    added = reindex(tmp_path)

    assert added == [run_id]
    recovered = find_run(tmp_path, run_id)
    assert recovered is not None
    assert recovered.run_dir == record.run_dir
    assert recovered.tags == {"world": "pusht"}
    assert recovered.why == record.why


def test_reindex_recovers_a_nested_run_after_index_loss(tmp_path: Path) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "interp/equivariance_so2")
    append_to_index(tmp_path, _record(run_id=run_id, run_dir=run_dir))
    _index_path(tmp_path).unlink()

    assert reindex(tmp_path) == [run_id]
    recovered = find_run(tmp_path, run_id)
    assert recovered is not None
    assert recovered.run_dir == str(run_dir)
    assert reindex(tmp_path) == []


def test_reindex_is_idempotent_and_skips_already_indexed_runs(tmp_path: Path) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "already")
    append_to_index(tmp_path, _record(run_id=run_id, run_dir=run_dir))

    assert reindex(tmp_path) == []
    assert len(list(iter_index(tmp_path))) == 1


def test_append_to_index_leaves_self_contained_record_in_run_dir(tmp_path: Path) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "unit")
    record = _record(run_id=run_id, run_dir=run_dir, seed=3, tags={"world": "tworoom"})
    append_to_index(tmp_path, record)

    payload = json.loads((run_dir / RUN_RECORD_FILENAME).read_text())
    assert payload["run_id"] == record.run_id
    assert payload["tags"] == {"world": "tworoom"}
    assert payload["seed"] == 3
    assert payload["why"] == record.why


# ---------------------------------------------------------------------------
# Recoverable publication and reindexing (task 5.1)
# ---------------------------------------------------------------------------


def test_append_writes_the_run_record_before_publishing_an_index_line(tmp_path: Path) -> None:
    """A record whose run directory cannot receive its self-contained file must not leave an
    index line behind. This exercises the record-first failure boundary rather than merely the
    successful two-file round trip above."""
    missing_run_dir = tmp_path / "runs" / "missing"
    record = _record(run_id="missing", run_dir=missing_run_dir)

    with pytest.raises(FileNotFoundError):
        append_to_index(tmp_path, record)

    assert not (tmp_path / "runs" / "index.jsonl").exists()


def test_iter_index_ignores_an_invalid_unterminated_tail_and_next_append_repairs_it(
    tmp_path: Path,
) -> None:
    first_id, first_dir = make_run_dir(tmp_path, "first")
    append_to_index(tmp_path, _record(run_id=first_id, run_dir=first_dir))
    index_path = _index_path(tmp_path)
    with index_path.open("ab") as handle:
        handle.write(b'{"run_id": "interrupted"')

    assert [record.run_id for record in iter_index(tmp_path)] == [first_id]

    second_id, second_dir = make_run_dir(tmp_path, "second")
    append_to_index(tmp_path, _record(run_id=second_id, run_dir=second_dir))

    assert [record.run_id for record in iter_index(tmp_path)] == [first_id, second_id]
    assert b"interrupted" not in index_path.read_bytes()


def test_append_completes_a_valid_unterminated_final_record_before_adding_another(
    tmp_path: Path,
) -> None:
    first_id, first_dir = make_run_dir(tmp_path, "first")
    append_to_index(tmp_path, _record(run_id=first_id, run_dir=first_dir))
    index_path = _index_path(tmp_path)
    index_path.write_bytes(index_path.read_bytes().rstrip(b"\n"))

    second_id, second_dir = make_run_dir(tmp_path, "second")
    append_to_index(tmp_path, _record(run_id=second_id, run_dir=second_dir))

    assert [record.run_id for record in iter_index(tmp_path)] == [first_id, second_id]
    assert index_path.read_bytes().endswith(b"\n")


def test_iter_index_rejects_a_complete_corrupted_middle_line(tmp_path: Path) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "valid")
    append_to_index(tmp_path, _record(run_id=run_id, run_dir=run_dir))
    index_path = _index_path(tmp_path)
    with index_path.open("ab") as handle:
        handle.write(b"this is a complete corrupt line\n")
        handle.write(json.dumps({"not": "a run record"}).encode() + b"\n")

    with pytest.raises((json.JSONDecodeError, KeyError, TypeError, ValueError)):
        list(iter_index(tmp_path))


def test_reindex_rewrites_a_moved_run_record_with_its_destination_path(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    run_id, source_run_dir = make_run_dir(source_root, "moved")
    append_to_index(source_root, _record(run_id=run_id, run_dir=source_run_dir))

    destination_root = tmp_path / "destination"
    destination_run_dir = destination_root / "runs" / run_id
    destination_run_dir.parent.mkdir(parents=True)
    shutil.copytree(source_run_dir, destination_run_dir)

    assert reindex(destination_root) == [run_id]
    recovered = find_run(destination_root, run_id)
    assert recovered is not None
    assert recovered.run_dir == str(destination_run_dir)
    assert json.loads((destination_run_dir / RUN_RECORD_FILENAME).read_text())["run_dir"] == str(
        destination_run_dir
    )
    assert reindex(destination_root) == []


def test_reindex_repairs_a_stale_index_copied_with_the_entire_runs_tree(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    run_id, source_run_dir = make_run_dir(source_root, "moved")
    append_to_index(source_root, _record(run_id=run_id, run_dir=source_run_dir))

    destination_root = tmp_path / "destination"
    shutil.copytree(source_root / "runs", destination_root / "runs")
    destination_run_dir = destination_root / "runs" / run_id

    assert reindex(destination_root) == []
    recovered = find_run(destination_root, run_id)
    assert recovered is not None
    assert recovered.run_dir == str(destination_run_dir)
    assert json.loads((destination_run_dir / RUN_RECORD_FILENAME).read_text())["run_dir"] == str(
        destination_run_dir
    )


def test_reindex_repairs_a_stale_index_for_a_copied_nested_runs_tree(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    run_id, source_run_dir = make_run_dir(source_root, "interp/equivariance_so2")
    append_to_index(source_root, _record(run_id=run_id, run_dir=source_run_dir))

    destination_root = tmp_path / "destination"
    shutil.copytree(source_root / "runs", destination_root / "runs")
    destination_run_dir = destination_root / "runs" / run_id

    assert reindex(destination_root) == []
    recovered = find_run(destination_root, run_id)
    assert recovered is not None
    assert recovered.run_dir == str(destination_run_dir)
    assert json.loads((destination_run_dir / RUN_RECORD_FILENAME).read_text())["run_dir"] == str(
        destination_run_dir
    )


def test_reindex_rejects_duplicate_historical_nested_run_ids(tmp_path: Path) -> None:
    duplicate_id = "foo_20260920-120000"
    first_dir = tmp_path / "runs" / "eval" / duplicate_id
    second_dir = tmp_path / "runs" / "interp" / duplicate_id
    first_dir.mkdir(parents=True)
    second_dir.mkdir(parents=True)
    first_record = _record(run_id=duplicate_id, run_dir=first_dir)
    second_record = _record(run_id=duplicate_id, run_dir=second_dir)
    (first_dir / RUN_RECORD_FILENAME).write_text(
        json.dumps(record_to_json(first_record), sort_keys=True) + "\n"
    )
    (second_dir / RUN_RECORD_FILENAME).write_text(
        json.dumps(record_to_json(second_record), sort_keys=True) + "\n"
    )

    with pytest.raises(ValueError, match="duplicate run id"):
        reindex(tmp_path)


def test_append_rejects_conflicting_duplicate_before_changing_either_record(
    tmp_path: Path,
) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "duplicate")
    first = _record(run_id=run_id, run_dir=run_dir, why="first publication")
    conflicting = _record(run_id=run_id, run_dir=run_dir, why="conflicting publication")
    append_to_index(tmp_path, first)

    with pytest.raises(ValueError, match="different payload"):
        append_to_index(tmp_path, conflicting)

    recovered = find_run(tmp_path, run_id)
    assert recovered is not None
    assert recovered.why == first.why
    assert json.loads((run_dir / RUN_RECORD_FILENAME).read_text())["why"] == first.why
    assert [record.run_id for record in iter_index(tmp_path)] == [run_id]


def test_repeating_an_identical_run_id_is_a_no_op(tmp_path: Path) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "retry")
    record = _record(run_id=run_id, run_dir=run_dir)
    append_to_index(tmp_path, record)
    before = _index_path(tmp_path).read_bytes()

    append_to_index(tmp_path, record)

    assert _index_path(tmp_path).read_bytes() == before
    assert [record.run_id for record in iter_index(tmp_path)] == [run_id]


def test_concurrent_conflicting_duplicate_publications_leave_one_matching_record(
    tmp_path: Path,
) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "duplicate")
    records = [
        _record(run_id=run_id, run_dir=run_dir, why="first contender"),
        _record(run_id=run_id, run_dir=run_dir, why="second contender"),
    ]
    start = Barrier(len(records))

    def append_after_barrier(record: RunRecord) -> RunRecord | ValueError:
        start.wait(timeout=5)
        try:
            append_to_index(tmp_path, record)
        except ValueError as error:
            return error
        return record

    with ThreadPoolExecutor(max_workers=len(records)) as pool:
        outcomes = [
            future.result(timeout=5)
            for future in [pool.submit(append_after_barrier, record) for record in records]
        ]

    published = [outcome for outcome in outcomes if isinstance(outcome, RunRecord)]
    conflicts = [outcome for outcome in outcomes if isinstance(outcome, ValueError)]
    assert len(published) == 1
    assert len(conflicts) == 1
    assert "different payload" in str(conflicts[0])
    recovered = find_run(tmp_path, run_id)
    assert recovered is not None
    assert recovered.why == published[0].why
    assert json.loads((run_dir / RUN_RECORD_FILENAME).read_text())["why"] == published[0].why
    assert [record.run_id for record in iter_index(tmp_path)] == [run_id]


def test_concurrent_appenders_repair_one_tail_without_losing_or_duplicating_records(
    tmp_path: Path,
) -> None:
    first_id, first_dir = make_run_dir(tmp_path, "first")
    append_to_index(tmp_path, _record(run_id=first_id, run_dir=first_dir))
    with _index_path(tmp_path).open("ab") as handle:
        handle.write(b'{"run_id": "interrupted"')

    records = []
    for number in range(2):
        run_id, run_dir = make_run_dir(tmp_path, f"concurrent_{number}")
        records.append(_record(run_id=run_id, run_dir=run_dir))
    start = Barrier(len(records))

    def append_after_barrier(record: RunRecord) -> None:
        start.wait(timeout=5)
        append_to_index(tmp_path, record)

    with ThreadPoolExecutor(max_workers=len(records)) as pool:
        futures = [pool.submit(append_after_barrier, record) for record in records]
        for future in futures:
            future.result(timeout=5)

    run_ids = [record.run_id for record in iter_index(tmp_path)]
    assert set(run_ids) == {first_id, *(record.run_id for record in records)}
    assert len(run_ids) == len(set(run_ids))
    assert all((Path(record.run_dir) / RUN_RECORD_FILENAME).is_file() for record in records)


# ---------------------------------------------------------------------------
# New for this contract (task 2.1, beyond the port)
# ---------------------------------------------------------------------------


def test_unknown_kind_is_rejected() -> None:
    """Spec "Run kinds" / scenario "Unknown kind": a kind outside the five is rejected before
    anything is written. At the record level a bad kind can never reach `append_to_index` in
    the first place, since converting it to a `RunKind` fails first."""
    with pytest.raises(ValueError):
        RunKind("bogus")


def test_why_is_stored_in_the_index_line_and_the_record(tmp_path: Path) -> None:
    run_id, run_dir = make_run_dir(tmp_path, "why")
    append_to_index(
        tmp_path, _record(run_id=run_id, run_dir=run_dir, why="because the sweep needs it")
    )

    recovered = find_run(tmp_path, run_id)
    assert recovered is not None
    assert recovered.why == "because the sweep needs it"

    lines = _index_path(tmp_path).read_text().splitlines()
    assert json.loads(lines[-1])["why"] == "because the sweep needs it"


def test_free_tag_keys_are_accepted_and_none_values_are_dropped(tmp_path: Path) -> None:
    """Origin's `normalize_tags` rejected any key outside its six-key whitelist (design
    decision 3's "alternative rejected"); the new contract accepts any tag key and keeps only
    `normalize_tags`'s string coercion and its drop of `None` values (design decision 7). Uses
    `flavour`, a key the origin whitelist explicitly rejected, to make the contrast concrete."""
    run_id, run_dir = make_run_dir(tmp_path, "tags")
    append_to_index(
        tmp_path,
        _record(run_id=run_id, run_dir=run_dir, tags={"flavour": "salty", "owner": None}),
    )

    recovered = find_run(tmp_path, run_id)
    assert recovered is not None
    assert recovered.tags == {"flavour": "salty"}


def test_query_by_kind_model_env_and_inputs_contain(tmp_path: Path) -> None:
    run_id_a, dir_a = make_run_dir(tmp_path, "artifact_run")
    append_to_index(
        tmp_path,
        _record(
            run_id=run_id_a,
            run_dir=dir_a,
            kind=RunKind.ARTIFACT,
            model="resnet",
            env="pusht",
            inputs=("artifact:sha256:aaa",),
        ),
    )
    run_id_b, dir_b = make_run_dir(tmp_path, "train_run")
    append_to_index(
        tmp_path,
        _record(
            run_id=run_id_b,
            run_dir=dir_b,
            kind=RunKind.TRAIN,
            model="unet",
            env="tworoom",
            inputs=(f"run:{run_id_a}",),
        ),
    )

    assert [r.run_id for r in query_runs(tmp_path, kind=RunKind.ARTIFACT)] == [run_id_a]
    assert [r.run_id for r in query_runs(tmp_path, model="resnet")] == [run_id_a]
    assert [r.run_id for r in query_runs(tmp_path, env="tworoom")] == [run_id_b]
    assert [r.run_id for r in query_runs(tmp_path, inputs_contain="artifact:sha256:aaa")] == [
        run_id_a
    ]
    assert [r.run_id for r in query_runs(tmp_path, inputs_contain=f"run:{run_id_a}")] == [run_id_b]
    assert {r.run_id for r in query_runs(tmp_path)} == {run_id_a, run_id_b}


def test_index_round_trip_for_an_artifact_run_over_the_synthetic_dataset(
    tmp_path: Path, synthetic_dataset: SyntheticDataset
) -> None:
    """The round trip task 2.1 names explicitly: an `artifact` run over `synthetic_dataset`
    (`tests/conftest.py`), written and read back through the index and a query, gives back an
    identical record (proposal.md "Verification": "Round trip on the fixture")."""
    dataset_id = (
        f"synthetic:{synthetic_dataset.metadata['policy']}"
        f":seed{synthetic_dataset.metadata['seed']}"
        f":n{synthetic_dataset.metadata['n_episodes']}"
    )
    dataset_content_hash = f"sha256:{synthetic_dataset.pixels.nbytes:x}"

    run_id, run_dir = make_run_dir(tmp_path, "synthetic_artifact")
    record = _record(
        run_id=run_id,
        run_dir=run_dir,
        kind=RunKind.ARTIFACT,
        why="encode the synthetic pixels for the probing suite",
        dataset_id=dataset_id,
        dataset_content_hash=dataset_content_hash,
        inputs=(f"artifact:{dataset_content_hash}",),
        tags={"world": "pusht"},
    )
    append_to_index(tmp_path, record)

    recovered = find_run(tmp_path, run_id)
    assert recovered is not None
    assert recovered.run_id == run_id
    assert recovered.kind == RunKind.ARTIFACT
    assert recovered.why == record.why
    assert recovered.dataset_id == dataset_id
    assert recovered.dataset_content_hash == dataset_content_hash
    assert list(recovered.inputs) == list(record.inputs)
    assert recovered.tags == {"world": "pusht"}

    queried = query_runs(tmp_path, kind=RunKind.ARTIFACT, dataset_id=dataset_id)
    assert [r.run_id for r in queried] == [run_id]


# ---------------------------------------------------------------------------
# RunSpec: the resolved-YAML envelope (spec.py, task 3.1)
# ---------------------------------------------------------------------------

_VALID_PARAMS = {
    "lr": 0.001,
    "batch_size": 32,
    "layers": [64, 128, 256],
    "augment": True,
    "notes": None,
}

# A canonical valid `RunSpec`, reused by the round-trip tests below. Built at module import
# time, like `_record`'s `kind=RunKind.ARTIFACT` default above: `RunSpec` is a bare class with
# no fields until task 3.2, so passing it keyword arguments fails right now with a `TypeError`
# raised at collection -- the "fails on import" task 3.1 asks this file to do before `spec.py`
# is implemented.
_VALID_SPEC = RunSpec(
    kind=RunKind.ARTIFACT,
    name="probe_resnet",
    why="because the sweep needs it",
    seed=0,
    model="resnet",
    env="pusht",
    dataset="pusht_v1",
    tags={"hypothesis": "h1"},
    params=_VALID_PARAMS,
)


def _resolved_yaml(
    *, kind: str = "artifact", why: str | None = "because the sweep needs it"
) -> str:
    """A hand-authored resolved YAML envelope (spec "Resolved YAML envelope"), matching
    `_VALID_SPEC` field for field. `kind` and `why` are overridable so the rejection tests vary
    exactly the field under test; `why=None` omits the key entirely (the "missing why"
    scenario)."""
    lines = [f"kind: {kind}", "name: probe_resnet"]
    if why is not None:
        lines.append(f'why: "{why}"')
    lines += [
        "seed: 0",
        "model: resnet",
        "env: pusht",
        "dataset: pusht_v1",
        "tags:",
        "  hypothesis: h1",
        "params:",
        "  lr: 0.001",
        "  batch_size: 32",
        "  layers: [64, 128, 256]",
        "  augment: true",
        "  notes: null",
    ]
    return "\n".join(lines) + "\n"


def _write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "resolved.yaml"
    path.write_text(text)
    return path


def test_valid_yaml_round_trip_keeps_params_verbatim(tmp_path: Path) -> None:
    """Spec "Resolved YAML envelope" / scenario "Round trip of the envelope": a valid resolved
    YAML loads into a `RunSpec` equal to the one it was hand-authored to describe, and `params`
    -- ints, a list, a bool and a `null` -- comes back verbatim rather than normalized."""
    spec = load_run_spec(_write_yaml(tmp_path, _resolved_yaml()))

    assert spec == _VALID_SPEC
    assert spec.params == _VALID_PARAMS


def test_missing_why_is_rejected(tmp_path: Path) -> None:
    """Spec "Every run declares why" / scenario "Missing why in the resolved YAML": no `why`
    key at all fails validation."""
    with pytest.raises(ValueError):
        load_run_spec(_write_yaml(tmp_path, _resolved_yaml(why=None)))


def test_empty_why_is_rejected(tmp_path: Path) -> None:
    """Same scenario, the other half: `why: ""` is present but empty, and is rejected too."""
    with pytest.raises(ValueError):
        load_run_spec(_write_yaml(tmp_path, _resolved_yaml(why="")))


def test_unknown_kind_in_the_envelope_is_rejected(tmp_path: Path) -> None:
    """Spec "Run kinds" / scenario "Unknown kind", at the envelope level: a resolved YAML
    naming a kind outside the five is rejected before anything is written (the `RunKind` half
    of this scenario is `test_unknown_kind_is_rejected` above)."""
    with pytest.raises(ValueError):
        load_run_spec(_write_yaml(tmp_path, _resolved_yaml(kind="bogus")))


def test_write_resolved_config_round_trips_through_load_run_spec(tmp_path: Path) -> None:
    """Spec "Resolved YAML envelope": the runner-side writer stores the spec as `config.yaml`
    in the run directory, and `load_run_spec` reads it back equal."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    written = write_resolved_config(run_dir, _VALID_SPEC)

    assert written == run_dir / "config.yaml"
    assert load_run_spec(written) == _VALID_SPEC


# ---------------------------------------------------------------------------
# Legacy import: import_legacy_run (legacy.py, task 4.1)
# ---------------------------------------------------------------------------


def _write_legacy_run(
    base_dir: Path,
    run_id: str,
    *,
    seed: int = 3,
    dataset_id: str = "toy_dataset_v1",
    dataset_content_hash: str = "sha256:deadbeef",
    commit: str = "deadbeefcafebabe0000000000000000000000",
    tags: dict[str, str] | None = None,
) -> Path:
    """Fabricate a legacy run directory holding the three files `import_legacy_run` reads,
    with the origin repository's own field names (`jepa_interp.runs.RunRecord` and
    `collect_provenance`, `interpretability-JEPA` at `2e5abcb`): `run_record.json`'s
    `dataset_id`/`dataset_content_hash`/`seed`/`tags`, `provenance.json`'s `commit_hash`, and a
    resolved `config.yaml` with a `tags:` block. Small stand-ins for the 45 GB real tree
    (design.md "Risks": the legacy test reads three small files)."""
    tags = tags if tags is not None else {"deliverable": "tp", "hypothesis": "h1", "world": "toy"}
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True)

    run_record = {
        "run_id": run_id,
        "run_dir": f"outputs/train/{run_id}",
        "created": "2026-01-01T00:00:00+00:00",
        "tags": tags,
        "dataset_id": dataset_id,
        "dataset_content_hash": dataset_content_hash,
        "seed": seed,
        "composition_id": "comp:0000000000000000",
        "source_dataset_ids": [dataset_id],
    }
    (run_dir / "run_record.json").write_text(json.dumps(run_record, indent=2, sort_keys=True))

    provenance = {
        "commit_hash": commit,
        "git_dirty": False,
        "seed": seed,
        "dataset_path": f"outputs/data/{dataset_id}.lance",
        "dataset_id": dataset_id,
        "dataset_content_hash": dataset_content_hash,
        "composition": None,
        "command": ["scripts/train_jepa.py", f"+experiment={run_id}", f"seed={seed}"],
        "python": "3.12.0",
        "torch": "2.0.0",
        "cuda": None,
        "hostname": "legacy-fixture-host",
        "created": "2026-01-01T00:00:00+00:00",
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True))

    config_lines = [f"run_name: {run_id}", "output_dir: outputs/train", f"seed: {seed}", "tags:"]
    config_lines += [f"  {key}: {value}" for key, value in tags.items()]
    (run_dir / "config.yaml").write_text("\n".join(config_lines) + "\n")

    return run_dir


def test_import_legacy_run_gives_identity_kind_train_source_legacy(tmp_path: Path) -> None:
    """Spec "Legacy import" / scenario "Import a stored run": importing a fabricated legacy
    run directory gives a record under the legacy run's own id, `kind` `train`, `source`
    `legacy`, `legacy_dir` pointing at the original directory, and the commit, seed, dataset
    fields and tags carried from the legacy `run_record.json` and `provenance.json`."""
    legacy_run_dir = _write_legacy_run(
        tmp_path / "legacy_outputs" / "train", "toy_run_20260101-000000"
    )
    outputs_root = tmp_path / "outputs"

    record = import_legacy_run(legacy_run_dir, outputs_root)

    assert record.run_id == "toy_run_20260101-000000"
    assert record.kind == RunKind.TRAIN
    assert record.source == "legacy"
    assert record.legacy_dir == str(legacy_run_dir)
    assert record.commit == "deadbeefcafebabe0000000000000000000000"
    assert record.seed == 3
    assert record.dataset_id == "toy_dataset_v1"
    assert record.dataset_content_hash == "sha256:deadbeef"
    assert record.tags == {"deliverable": "tp", "hypothesis": "h1", "world": "toy"}

    recovered = find_run(outputs_root, "toy_run_20260101-000000")
    assert recovered == record


def test_import_legacy_run_resolves_a_relative_legacy_run_dir_to_absolute(
    tmp_path: Path,
) -> None:
    """Design decision 6: the stored `legacy_dir` must be absolute. A caller passing a
    relative `legacy_run_dir` still gets an absolute `legacy_dir` in the record and in the
    index, since checkpoints and other artifacts are read through it and never copied -- a
    relative path would go stale the moment a later reader's working directory differs from
    the importer's."""
    legacy_run_dir = _write_legacy_run(
        tmp_path / "legacy_outputs" / "train", "relative_run_20260101-000000"
    )
    outputs_root = tmp_path / "outputs"
    relative_legacy_run_dir = Path(os.path.relpath(legacy_run_dir, start=Path.cwd()))

    record = import_legacy_run(relative_legacy_run_dir, outputs_root)

    assert Path(record.legacy_dir).is_absolute()
    assert record.legacy_dir == str(legacy_run_dir.resolve())

    recovered = find_run(outputs_root, "relative_run_20260101-000000")
    assert recovered is not None
    assert Path(recovered.legacy_dir).is_absolute()
    assert recovered.legacy_dir == str(legacy_run_dir.resolve())


def test_import_legacy_run_twice_appends_nothing(tmp_path: Path) -> None:
    """Spec "Legacy import" / scenario "Import twice": re-importing the same legacy run adds
    no index line and returns the record unchanged (design decision 6)."""
    legacy_run_dir = _write_legacy_run(
        tmp_path / "legacy_outputs" / "train", "twice_run_20260101-000000"
    )
    outputs_root = tmp_path / "outputs"

    first = import_legacy_run(legacy_run_dir, outputs_root)
    second = import_legacy_run(legacy_run_dir, outputs_root)

    assert second == first
    run_ids = [record.run_id for record in iter_index(outputs_root)]
    assert run_ids.count("twice_run_20260101-000000") == 1


@pytest.mark.slow
def test_import_legacy_run_on_the_real_tp_pusht_run(tmp_path: Path) -> None:
    """Proposal.md "Verification": import of `tp_pusht_4090_converge_20260616-221527` from
    `WMDX_LEGACY_OUTPUTS` carries the legacy run id, `kind: train`, `source: legacy`, the
    legacy commit and tags, and points at the legacy directory. project rules: a
    test needing a real dataset carries `slow`. Also skipped outright (`pytest.skip`, not just
    the marker) when `WMDX_LEGACY_OUTPUTS` is unset, so CI -- which never sets it -- never
    touches the 45 GB tree (design.md "Risks")."""
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")

    legacy_run_dir = Path(legacy_outputs) / "train" / "tp_pusht_4090_converge_20260616-221527"
    record = import_legacy_run(legacy_run_dir, tmp_path)

    assert record.run_id == "tp_pusht_4090_converge_20260616-221527"
    assert record.kind == RunKind.TRAIN
    assert record.source == "legacy"
    assert record.legacy_dir == str(legacy_run_dir)
    assert record.commit == "c709e78955a8f0a8d2f2ba1a3e70ad98f0b0785c"
    assert record.seed == 0
    assert record.dataset_id == "pusht_weak_10k_64_swm__PushT-v1"
    assert record.dataset_content_hash == (
        "sha256:7dc60b4a8bc776595316c2b478ecc9a02b720bd74cf08af65aa5a7c2d43dcb00"
    )
    assert record.tags == {
        "ablation": "none",
        "deliverable": "tp",
        "design": "single",
        "hypothesis": "h1",
        "owner": "pablo",
        "world": "pusht",
    }
