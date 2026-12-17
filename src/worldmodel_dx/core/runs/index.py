"""Index contract: a unique run directory per run, and the append-only index over run
records that can be queried by structure and rebuilt from the run directories
(design "Contracts": index.py).

Every function takes `outputs_root` explicitly (design decision 5): no module state, no
environment variable read inside `core/runs`. The layout under `outputs_root` is
`runs/<run_id>/` for run directories and `runs/index.jsonl` for the index (proposal.md
"Layout"; design decision 1: one index per outputs root, every kind in it).
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from worldmodel_dx.core.runs.records import (
    RunKind,
    RunRecord,
    normalize_tags,
    record_from_json,
    record_to_json,
)

RUNS_SUBDIR = "runs"
INDEX_FILENAME = "index.jsonl"
RUN_RECORD_FILENAME = "run_record.json"


def _runs_dir(outputs_root: Path) -> Path:
    return Path(outputs_root) / RUNS_SUBDIR


def _index_path(outputs_root: Path) -> Path:
    return _runs_dir(outputs_root) / INDEX_FILENAME


def _index_lock_path(outputs_root: Path) -> Path:
    """Return the sibling advisory lock for this outputs root's index."""
    index_path = _index_path(outputs_root)
    return index_path.with_name(f"{index_path.name}.lock")


@contextmanager
def _locked_index(outputs_root: Path, operation: int) -> Iterator[Path]:
    """Hold a bounded advisory lock while one index operation takes its snapshot."""
    index_path = _index_path(outputs_root)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with _index_lock_path(outputs_root).open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), operation)
        try:
            yield index_path
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _record_from_line(line: bytes) -> RunRecord:
    """Decode one complete JSONL record, retaining malformed complete lines as errors."""
    payload = json.loads(line.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("index records must be JSON objects")
    return record_from_json(payload)


def _read_index_records(index_path: Path, *, ignore_invalid_final_tail: bool) -> list[RunRecord]:
    """Read complete records, optionally tolerating only an incomplete final write."""
    if not index_path.exists():
        return []

    records: list[RunRecord] = []
    lines = index_path.read_bytes().splitlines(keepends=True)
    for position, raw_line in enumerate(lines):
        is_final_tail = position == len(lines) - 1 and not raw_line.endswith(b"\n")
        line = raw_line.rstrip(b"\r\n")
        if not line.strip():
            continue
        try:
            records.append(_record_from_line(line))
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            if ignore_invalid_final_tail and is_final_tail:
                break
            raise
    return records


def _append_bytes(path: Path, content: bytes) -> None:
    """Append and sync bytes that are already serialized by the caller."""
    with path.open("ab") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _repair_index_tail(index_path: Path) -> None:
    """Complete a valid final record or discard only an invalid unterminated tail."""
    if not index_path.exists():
        return

    content = index_path.read_bytes()
    if not content or content.endswith(b"\n"):
        return

    prefix_end = content.rfind(b"\n") + 1
    tail = content[prefix_end:]
    try:
        _record_from_line(tail)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        with index_path.open("r+b") as handle:
            handle.truncate(prefix_end)
            handle.flush()
            os.fsync(handle.fileno())
    else:
        _append_bytes(index_path, b"\n")


def _fsync_directory(path: Path) -> None:
    """Persist the rename that made a self-contained record visible."""
    directory_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _atomic_write_file(path: Path, content: str) -> None:
    """Replace a file using a flushed temporary file in the same directory."""
    if not path.parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {path.parent}")

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_record(record_path: Path, serialized: str) -> None:
    """Replace a run record using a flushed temporary file in the same directory."""
    _atomic_write_file(record_path, serialized + "\n")


def _atomic_replace_index(index_path: Path, records: list[RunRecord]) -> None:
    """Replace the index after reindexing one or more discovered local records."""
    content = "".join(
        json.dumps(record_to_json(record), sort_keys=True) + "\n" for record in records
    )
    _atomic_write_file(index_path, content)


def make_run_dir(outputs_root: Path, name: str) -> tuple[str, Path]:
    """Create a run directory that is never reused, named `<name>_<UTC timestamp>` (an
    integer suffix appended on collision)."""
    runs_dir = _runs_dir(outputs_root)
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_id = f"{name}_{stamp}"
    candidate = runs_dir / run_id
    suffix = 1
    while True:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        try:
            candidate.mkdir(exist_ok=False)
        except FileExistsError:
            candidate = runs_dir / f"{run_id}-{suffix}"
            suffix += 1
        else:
            return candidate.relative_to(runs_dir).as_posix(), candidate


def append_to_index(outputs_root: Path, record: RunRecord) -> None:
    """Atomically publish one unique run record before adding its index line."""
    normalized = dataclasses.replace(record, tags=normalize_tags(record.tags))
    payload = record_to_json(normalized)
    serialized = json.dumps(payload, sort_keys=True)

    with _locked_index(outputs_root, fcntl.LOCK_EX) as index_path:
        _repair_index_tail(index_path)
        matches = [
            item
            for item in _read_index_records(index_path, ignore_invalid_final_tail=False)
            if item.run_id == normalized.run_id
        ]
        if len(matches) > 1:
            raise ValueError(f"index contains duplicate run id: {normalized.run_id}")
        if matches:
            existing_serialized = json.dumps(record_to_json(matches[0]), sort_keys=True)
            if existing_serialized == serialized:
                return
            raise ValueError(
                f"run id already published with different payload: {normalized.run_id}"
            )

        _atomic_write_record(Path(normalized.run_dir) / RUN_RECORD_FILENAME, serialized)
        _append_bytes(index_path, serialized.encode("utf-8") + b"\n")


def iter_index(outputs_root: Path) -> Iterator[RunRecord]:
    """Yield a shared-lock snapshot, ignoring only an incomplete final index write."""
    index_path = _index_path(outputs_root)
    if not index_path.exists():
        return
    with _locked_index(outputs_root, fcntl.LOCK_SH) as locked_index_path:
        records = _read_index_records(locked_index_path, ignore_invalid_final_tail=True)
    yield from records


def find_run(outputs_root: Path, run_id: str) -> RunRecord | None:
    """Return the `RunRecord` for `run_id`, or `None` if it is not indexed."""
    for record in iter_index(outputs_root):
        if record.run_id == run_id:
            return record
    return None


def query_runs(
    outputs_root: Path,
    *,
    kind: RunKind | None = None,
    seed: int | None = None,
    model: str | None = None,
    env: str | None = None,
    dataset_id: str | None = None,
    inputs_contain: str | None = None,
    **tags: str,
) -> list[RunRecord]:
    """Filter the index by structure; an unset filter matches every run (spec "Requirement:
    Query by structure"; design decision 3: structural fields are first-class, tags stay
    free)."""
    results = []
    for record in iter_index(outputs_root):
        if kind is not None and record.kind != kind:
            continue
        if seed is not None and record.seed != seed:
            continue
        if model is not None and record.model != model:
            continue
        if env is not None and record.env != env:
            continue
        if dataset_id is not None and record.dataset_id != dataset_id:
            continue
        if inputs_contain is not None and inputs_contain not in record.inputs:
            continue
        if any(record.tags.get(key) != value for key, value in tags.items()):
            continue
        results.append(record)
    return results


def reindex(outputs_root: Path) -> list[str]:
    """Repair and rebuild the index from records at their discovered local directories."""
    runs_dir = _runs_dir(outputs_root)
    added: list[str] = []
    with _locked_index(outputs_root, fcntl.LOCK_EX) as index_path:
        _repair_index_tail(index_path)
        indexed_records = _read_index_records(index_path, ignore_invalid_final_tail=False)
        indexed_positions: dict[str, int] = {}
        for position, record in enumerate(indexed_records):
            if record.run_id in indexed_positions:
                raise ValueError(f"index contains duplicate run id: {record.run_id}")
            indexed_positions[record.run_id] = position
        discovered_records: list[tuple[Path, RunRecord]] = []
        discovered_positions: dict[str, Path] = {}
        for record_path in sorted(runs_dir.rglob(RUN_RECORD_FILENAME)):
            payload = json.loads(record_path.read_text())
            if not isinstance(payload, dict):
                raise ValueError(f"run record must be a JSON object: {record_path}")
            record = record_from_json(payload)
            if record.run_id in discovered_positions:
                previous_path = discovered_positions[record.run_id]
                raise ValueError(
                    f"discovered run records have duplicate run id {record.run_id!r}: "
                    f"{previous_path} and {record_path}"
                )
            discovered_positions[record.run_id] = record_path
            discovered_records.append((record_path, record))
        index_changed = False
        for record_path, record in discovered_records:
            normalized = dataclasses.replace(
                record,
                run_dir=str(record_path.parent),
                tags=normalize_tags(record.tags),
            )
            serialized = json.dumps(record_to_json(normalized), sort_keys=True)
            _atomic_write_record(record_path, serialized)
            position = indexed_positions.get(normalized.run_id)
            if position is None:
                indexed_positions[normalized.run_id] = len(indexed_records)
                indexed_records.append(normalized)
                added.append(normalized.run_id)
                index_changed = True
            elif indexed_records[position] != normalized:
                indexed_records[position] = normalized
                index_changed = True
        if index_changed:
            _atomic_replace_index(index_path, indexed_records)
    return added
