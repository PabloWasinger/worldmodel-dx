"""Atomic, immutable artifact storage with explicit memory and disk copies.

An artifact is published as one complete directory containing its arrays, semantic
metadata, format marker, and payload checksum. A short process lock protects the
filesystem operations; producers remain outside that lock. Pin and access state are
operational marker files, so reading an artifact never changes its semantic metadata.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import threading
import uuid
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover - the supported runtime is POSIX.
    fcntl = None  # type: ignore[assignment]


_STORE_FORMAT = "worldmodel_dx.artifact"
_FORMAT_VERSION = 2
_IDENTITY_SCHEMA_VERSION = 2
_LOCK_FILENAME = ".artifact-store.lock"
_ARRAYS_FILENAME = "arrays.npz"
_META_FILENAME = "meta.json"
_FORMAT_FILENAME = "format.json"
_CHECKSUM_FILENAME = "payload.sha256"
_PIN_FILENAME = "pin.json"
_ACCESS_FILENAME = "access.json"

_SEMANTIC_RESERVED_KEYS = frozenset(
    {
        "artifact_hash",
        "bytes",
        "checksum",
        "dtypes",
        "format",
        "format_version",
        "hash",
        "identity_schema",
        "identity_schema_version",
        "last_used",
        "payload_sha256",
        "pinned",
        "producer",
        "schema",
        "schema_version",
        "shapes",
        "store_format",
        "version",
    }
)

_PROCESS_LOCK = threading.RLock()


class ArtifactStoreError(RuntimeError):
    """Base class for storage failures."""


class ArtifactFormatError(ArtifactStoreError, ValueError):
    """An entry is absent the current publication format or is incomplete."""


class ArtifactCorruptionError(ArtifactStoreError, ValueError):
    """A published entry fails its persisted integrity checks."""


class ArtifactConflictError(ArtifactStoreError, ValueError):
    """A different value attempted to occupy an immutable address."""


@dataclass(frozen=True)
class Artifact:
    """A stored artifact with arrays copied away from both callers and disk."""

    hash: str
    arrays: dict[str, np.ndarray]
    meta: dict[str, Any]
    path: Path
    # Operational result of this lookup/publication, never part of semantic metadata.
    cache_status: Literal["computed", "reused"] | None = None


@dataclass
class _MemoryEntry:
    arrays: dict[str, np.ndarray]
    publication_id: str


def _now_iso() -> str:
    """Return a UTC timestamp whose lexical order follows acquisition order."""
    return datetime.now(UTC).isoformat()


def _canonical_json(value: Any, *, label: str) -> str:
    """Serialize strict finite JSON, rejecting unsupported values before writing."""
    try:
        return json.dumps(
            value,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite JSON") from exc


def _validate_json_object(value: Any, *, label: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    _validate_json_value(value, label=label)
    _canonical_json(value, label=label)


def _validate_json_value(value: Any, *, label: str) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{label} keys must be strings")
            _validate_json_value(nested, label=label)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _validate_json_value(nested, label=label)


def _write_bytes_fsync(path: Path, payload: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _write_json_fsync(path: Path, value: dict[str, Any], *, label: str) -> None:
    payload = _canonical_json(value, label=label).encode("utf-8")
    _write_bytes_fsync(path, payload)


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactCorruptionError(f"cannot read {label}: {path}") from exc
    _validate_json_object(value, label=label)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ArtifactCorruptionError(f"cannot read payload: {path}") from exc
    return digest.hexdigest()


def _flush_directory(path: Path) -> None:
    """Flush directory metadata where the host supports opening directories."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _copy_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not isinstance(arrays, dict) or not arrays:
        raise ValueError("arrays must be a non-empty mapping")
    result: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        if not isinstance(name, str) or not name:
            raise ValueError("array names must be non-empty strings")
        try:
            result[name] = np.array(value, order="C", copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"array {name!r} cannot be copied") from exc
        if result[name].dtype.hasobject:
            raise ValueError(f"array {name!r} has unsupported object dtype")
    return result


def _validate_arrays_against_meta(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    shapes = meta.get("shapes")
    dtypes = meta.get("dtypes")
    expected_bytes = meta.get("bytes")
    if not isinstance(shapes, dict) or not isinstance(dtypes, dict):
        raise ArtifactCorruptionError("metadata is missing shape/dtype declarations")
    if set(shapes) != set(arrays) or set(dtypes) != set(arrays):
        raise ArtifactCorruptionError("metadata array names do not match payload")
    if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool):
        raise ArtifactCorruptionError("metadata has an invalid byte count")
    actual_bytes = 0
    for name, array in arrays.items():
        expected_shape = shapes[name]
        if not isinstance(expected_shape, list) or tuple(expected_shape) != array.shape:
            raise ArtifactCorruptionError(f"shape mismatch for array {name!r}")
        try:
            expected_dtype = np.dtype(dtypes[name])
        except (TypeError, ValueError) as exc:
            raise ArtifactCorruptionError(f"invalid dtype for array {name!r}") from exc
        if expected_dtype != array.dtype:
            raise ArtifactCorruptionError(f"dtype mismatch for array {name!r}")
        actual_bytes += array.nbytes
    if expected_bytes != actual_bytes:
        raise ArtifactCorruptionError("metadata byte count does not match payload")


def _arrays_equal(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    if set(left) != set(right):
        return False
    for name, array in left.items():
        other = right[name]
        if (
            array.dtype != other.dtype
            or array.shape != other.shape
            or array.tobytes(order="C") != other.tobytes(order="C")
        ):
            return False
    return True


class ArtifactStore:
    """Memory-first artifact store with atomic immutable disk publication."""

    def __init__(self, outputs_root: str | Path, *, memory: bool = True) -> None:
        self._outputs_root = Path(outputs_root)
        self._artifacts_dir = self._outputs_root / "artifacts"
        self._lock_path = self._outputs_root / _LOCK_FILENAME
        self._memory_enabled = memory
        self._memory: dict[str, _MemoryEntry] = {}

    def path(self, artifact_hash: str) -> Path:
        """Return the final directory for an artifact address."""
        return self._artifacts_dir / artifact_hash

    def _meta_path(self, artifact_hash: str) -> Path:
        return self.path(artifact_hash) / _META_FILENAME

    def _npz_path(self, artifact_hash: str) -> Path:
        return self.path(artifact_hash) / _ARRAYS_FILENAME

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self._outputs_root.mkdir(parents=True, exist_ok=True)
        with _PROCESS_LOCK:
            with self._lock_path.open("a+b") as lock:
                if fcntl is not None:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _semantic_meta(self, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> dict[str, Any]:
        _validate_json_object(meta, label="metadata")
        reserved = sorted(set(meta).intersection(_SEMANTIC_RESERVED_KEYS))
        if reserved:
            raise ValueError(f"reserved metadata keys cannot be supplied: {reserved}")
        semantic = dict(meta)
        semantic["identity_schema_version"] = _IDENTITY_SCHEMA_VERSION
        semantic["shapes"] = {name: list(array.shape) for name, array in arrays.items()}
        semantic["dtypes"] = {name: str(array.dtype) for name, array in arrays.items()}
        semantic["bytes"] = sum(array.nbytes for array in arrays.values())
        _canonical_json(semantic, label="metadata")
        return semantic

    def _read_published(
        self, artifact_hash: str, *, load_arrays: bool
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, Any], dict[str, Any]]:
        directory = self.path(artifact_hash)
        if not directory.exists():
            raise FileNotFoundError(directory)
        if not directory.is_dir():
            raise ArtifactFormatError(f"artifact address is not a directory: {directory}")
        format_path = directory / _FORMAT_FILENAME
        meta_path = directory / _META_FILENAME
        npz_path = directory / _ARRAYS_FILENAME
        checksum_path = directory / _CHECKSUM_FILENAME
        if not all(path.is_file() for path in (format_path, meta_path, npz_path, checksum_path)):
            raise ArtifactFormatError(
                f"unsupported or incomplete artifact format at {directory}; "
                "reproduce the artifact under identity schema 2"
            )

        marker = _read_json(format_path, label="format marker")
        if (
            marker.get("store_format") != _STORE_FORMAT
            or marker.get("format_version") != _FORMAT_VERSION
        ):
            raise ArtifactFormatError(
                f"unsupported artifact format at {directory}; reproduce under format 2"
            )
        publication_id = marker.get("publication_id")
        if not isinstance(publication_id, str) or not publication_id:
            raise ArtifactFormatError("format marker has no publication identity")
        meta = _read_json(meta_path, label="semantic metadata")
        if meta.get("identity_schema_version") != _IDENTITY_SCHEMA_VERSION:
            raise ArtifactFormatError(
                "artifact does not use identity schema 2; reproduce it instead of rewriting history"
            )
        expected_checksum = marker.get("payload_sha256")
        if not isinstance(expected_checksum, str):
            raise ArtifactCorruptionError("format marker has no payload checksum")
        try:
            checksum_file = checksum_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise ArtifactCorruptionError("cannot read payload checksum") from exc
        actual_checksum = _sha256(npz_path)
        if expected_checksum != checksum_file or expected_checksum != actual_checksum:
            raise ArtifactCorruptionError(f"payload checksum mismatch for artifact {artifact_hash}")

        arrays: dict[str, np.ndarray] | None = None
        if load_arrays:
            try:
                with np.load(npz_path, allow_pickle=False) as payload:
                    arrays = {
                        name: np.array(payload[name], order="C", copy=True)
                        for name in payload.files
                    }
            except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                raise ArtifactCorruptionError(
                    f"cannot load payload for artifact {artifact_hash}"
                ) from exc
            _validate_arrays_against_meta(arrays, meta)
        return arrays, meta, marker

    def _operational_state(self, directory: Path) -> tuple[bool, str]:
        pin_path = directory / _PIN_FILENAME
        access_path = directory / _ACCESS_FILENAME
        pinned = False
        last_used = ""
        if pin_path.exists():
            marker = _read_json(pin_path, label="pin marker")
            pinned = marker.get("pinned") is True
        if access_path.exists():
            marker = _read_json(access_path, label="access marker")
            value = marker.get("last_used")
            if not isinstance(value, str):
                raise ArtifactCorruptionError("access marker has an invalid timestamp")
            last_used = value
        return pinned, last_used

    def _write_operational_marker(self, path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            _write_json_fsync(temporary, value, label=path.name)
            os.replace(temporary, path)
            _flush_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    def _touch_access(self, directory: Path) -> str:
        timestamp = _now_iso()
        self._write_operational_marker(directory / _ACCESS_FILENAME, {"last_used": timestamp})
        return timestamp

    def _public_meta(
        self, semantic: dict[str, Any], *, pinned: bool, last_used: str
    ) -> dict[str, Any]:
        result = json.loads(_canonical_json(semantic, label="semantic metadata"))
        result["pinned"] = pinned
        result["last_used"] = last_used
        return result

    def get(self, artifact_hash: str) -> Artifact | None:
        """Load a complete artifact, validating checksum and shape/dtype declarations."""
        with self._locked():
            directory = self.path(artifact_hash)
            if not directory.exists():
                self._memory.pop(artifact_hash, None)
                return None

            memory_entry = self._memory.get(artifact_hash) if self._memory_enabled else None
            disk_arrays, semantic, marker = self._read_published(
                artifact_hash, load_arrays=memory_entry is None
            )
            if memory_entry is not None and memory_entry.publication_id == marker["publication_id"]:
                arrays = {
                    name: np.array(value, copy=True) for name, value in memory_entry.arrays.items()
                }
                _validate_arrays_against_meta(arrays, semantic)
            else:
                if disk_arrays is None:
                    disk_arrays, semantic, marker = self._read_published(
                        artifact_hash, load_arrays=True
                    )
                arrays = disk_arrays
                assert arrays is not None
                if self._memory_enabled:
                    self._memory[artifact_hash] = _MemoryEntry(
                        arrays={name: np.array(value, copy=True) for name, value in arrays.items()},
                        publication_id=marker["publication_id"],
                    )
            last_used = self._touch_access(directory)
            pinned, _ = self._operational_state(directory)
            return Artifact(
                hash=artifact_hash,
                arrays={name: np.array(value, copy=True) for name, value in arrays.items()},
                meta=self._public_meta(semantic, pinned=pinned, last_used=last_used),
                path=directory,
                cache_status="reused",
            )

    def put(
        self, artifact_hash: str, arrays: dict[str, np.ndarray], meta: dict[str, Any]
    ) -> Artifact:
        """Atomically publish arrays and immutable semantic metadata at an address."""
        canonical = _copy_arrays(arrays)
        semantic = self._semantic_meta(canonical, meta)
        directory = self.path(artifact_hash)
        with self._locked():
            self._artifacts_dir.mkdir(parents=True, exist_ok=True)
            if directory.exists():
                existing_arrays, existing_meta, marker = self._read_published(
                    artifact_hash, load_arrays=True
                )
                assert existing_arrays is not None
                if _arrays_equal(canonical, existing_arrays) and _canonical_json(
                    semantic, label="metadata"
                ) == _canonical_json(existing_meta, label="metadata"):
                    last_used = self._touch_access(directory)
                    pinned, _ = self._operational_state(directory)
                    if self._memory_enabled:
                        self._memory[artifact_hash] = _MemoryEntry(
                            arrays={
                                name: np.array(value, copy=True)
                                for name, value in existing_arrays.items()
                            },
                            publication_id=marker["publication_id"],
                        )
                    return Artifact(
                        hash=artifact_hash,
                        arrays={
                            name: np.array(value, copy=True)
                            for name, value in existing_arrays.items()
                        },
                        meta=self._public_meta(existing_meta, pinned=pinned, last_used=last_used),
                        path=directory,
                        cache_status="reused",
                    )
                raise ArtifactConflictError(
                    "conflict: immutable artifact address already contains a different "
                    f"value: {artifact_hash}"
                )

            temporary = self._artifacts_dir / f".{artifact_hash}.{uuid.uuid4().hex}.tmp"
            publication_id = uuid.uuid4().hex
            try:
                temporary.mkdir(parents=False)
                arrays_path = temporary / _ARRAYS_FILENAME
                with arrays_path.open("wb") as handle:
                    np.savez(handle, **canonical)
                    handle.flush()
                    os.fsync(handle.fileno())
                checksum = _sha256(arrays_path)
                _write_json_fsync(
                    temporary / _FORMAT_FILENAME,
                    {
                        "format_version": _FORMAT_VERSION,
                        "payload": _ARRAYS_FILENAME,
                        "payload_sha256": checksum,
                        "publication_id": publication_id,
                        "store_format": _STORE_FORMAT,
                    },
                    label="format marker",
                )
                _write_json_fsync(temporary / _META_FILENAME, semantic, label="semantic metadata")
                _write_bytes_fsync(temporary / _CHECKSUM_FILENAME, f"{checksum}\n".encode("ascii"))
                timestamp = _now_iso()
                _write_json_fsync(temporary / _PIN_FILENAME, {"pinned": False}, label="pin marker")
                _write_json_fsync(
                    temporary / _ACCESS_FILENAME,
                    {"last_used": timestamp},
                    label="access marker",
                )
                _flush_directory(temporary)
                temporary.rename(directory)
                _flush_directory(self._artifacts_dir)
            except Exception:
                shutil.rmtree(temporary, ignore_errors=True)
                raise

            if self._memory_enabled:
                self._memory[artifact_hash] = _MemoryEntry(
                    arrays={name: np.array(value, copy=True) for name, value in canonical.items()},
                    publication_id=publication_id,
                )
            return Artifact(
                hash=artifact_hash,
                arrays={name: np.array(value, copy=True) for name, value in canonical.items()},
                meta=self._public_meta(semantic, pinned=False, last_used=timestamp),
                path=directory,
                cache_status="computed",
            )

    def get_or_produce(
        self,
        artifact_hash: str,
        produce: Callable[[], tuple[dict[str, np.ndarray], dict[str, Any]]],
    ) -> Artifact:
        """Reuse an existing artifact or produce outside the store lock and publish it."""
        existing = self.get(artifact_hash)
        if existing is not None:
            return existing
        arrays, meta = produce()
        return self.put(artifact_hash, arrays, meta)

    def pin(self, artifact_hash: str) -> None:
        """Mark a complete artifact as retained without changing semantic metadata."""
        with self._locked():
            directory = self.path(artifact_hash)
            if not directory.exists():
                raise FileNotFoundError(directory)
            self._read_published(artifact_hash, load_arrays=False)
            self._write_operational_marker(directory / _PIN_FILENAME, {"pinned": True})

    def unpin(self, artifact_hash: str) -> None:
        """Remove the retention marker from a complete artifact."""
        with self._locked():
            directory = self.path(artifact_hash)
            if not directory.exists():
                raise FileNotFoundError(directory)
            self._read_published(artifact_hash, load_arrays=False)
            self._write_operational_marker(directory / _PIN_FILENAME, {"pinned": False})

    def prune(self, budget_bytes: int) -> list[str]:
        """Remove least-recently-used unpinned complete entries until within budget."""
        if not isinstance(budget_bytes, int) or isinstance(budget_bytes, bool) or budget_bytes < 0:
            raise ValueError("budget_bytes must be a non-negative integer")
        with self._locked():
            if not self._artifacts_dir.exists():
                return []
            entries: list[dict[str, Any]] = []
            for child in self._artifacts_dir.iterdir():
                if not child.is_dir() or child.name.startswith("."):
                    continue
                try:
                    _, semantic, _ = self._read_published(child.name, load_arrays=False)
                except FileNotFoundError:
                    continue
                pinned, last_used = self._operational_state(child)
                entries.append(
                    {
                        "hash": child.name,
                        "bytes": int(semantic["bytes"]),
                        "pinned": pinned,
                        "last_used": last_used,
                    }
                )

            total = sum(entry["bytes"] for entry in entries)
            if total <= budget_bytes:
                return []
            candidates = sorted(
                (entry for entry in entries if not entry["pinned"]),
                key=lambda entry: (entry["last_used"], entry["hash"]),
            )
            deleted: list[str] = []
            for entry in candidates:
                if total <= budget_bytes:
                    break
                shutil.rmtree(self.path(entry["hash"]))
                self._memory.pop(entry["hash"], None)
                total -= entry["bytes"]
                deleted.append(entry["hash"])
            _flush_directory(self._artifacts_dir)
            return deleted
