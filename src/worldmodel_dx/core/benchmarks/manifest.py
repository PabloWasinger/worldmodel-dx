"""Benchmark identity (design decision 2; spec.md "Benchmark manifest identity").

`BenchmarkManifest` records a benchmark's identity: `name`, `version`, `frame_size`,
`min_readout_length` (the shortest clip readout window, so preflight can check `frames` without
reading clips), `splits` (clip counts per split, which must include `train` and `test`), `label`
(a classification or regression schema), the sorted `files` triples `(relative_path, size,
sha256)`, and `content_hash`, the sha256 of the canonical JSON of `files`.

`build_manifest(root, **fields)` scans the files under `root`, computes `content_hash`, writes
`root/benchmark.json`, and returns the manifest; adapters call it once, when they write a
benchmark to disk. `load_manifest(root)` reads it back. `verify(root, manifest, full=False)`
checks the manifest against the files currently on disk: the cheap path (the default) compares
the file set and sizes only; `full=True` rehashes every file, which a same-size edit needs to be
caught (the cheap path cannot tell content apart at equal size). Version parsing follows the data
manifest's strict-integer rule (`core/data/manifest.py`): a missing, boolean, float or string
version is rejected before any clip is read.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 1
SUPPORTED_MANIFEST_VERSIONS = frozenset({MANIFEST_VERSION})
MANIFEST_FILENAME = "benchmark.json"
REQUIRED_SPLITS = ("train", "test")


@dataclass(frozen=True)
class BenchmarkManifest:
    """A benchmark's identity, immutable once minted."""

    name: str
    version: int
    frame_size: tuple[int, int]
    min_readout_length: int
    splits: dict[str, int]
    label: dict[str, Any]
    files: tuple[tuple[str, int, str], ...]
    content_hash: str

    def __post_init__(self) -> None:
        _validate_manifest_version(self.version)
        missing = [name for name in REQUIRED_SPLITS if name not in self.splits]
        if missing:
            raise ValueError(f"Benchmark splits must include {REQUIRED_SPLITS}, missing {missing}")


def _scan_files(root: Path) -> tuple[tuple[str, int, str], ...]:
    """Sorted `(relative_path, size, sha256)` for every file under `root`, excluding the
    manifest itself."""
    entries: list[tuple[str, int, str]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root)
        if relative.name == MANIFEST_FILENAME and relative.parent == Path("."):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append((str(relative), path.stat().st_size, f"sha256:{digest}"))
    # `sorted` above already orders by relative path, but state it explicitly: `content_hash`
    # must be independent of the filesystem's own enumeration order.
    entries.sort(key=lambda entry: entry[0])
    return tuple(entries)


def _compute_content_hash(files: tuple[tuple[str, int, str], ...]) -> str:
    canonical = json.dumps([list(entry) for entry in files], sort_keys=False, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"


def build_manifest(
    root: str | Path,
    *,
    name: str,
    frame_size: tuple[int, int],
    min_readout_length: int,
    splits: dict[str, int],
    label: dict[str, Any],
    version: int = MANIFEST_VERSION,
) -> BenchmarkManifest:
    """Build and write the manifest for the benchmark at `root`.

    Scans `root` for its files, computes `content_hash` from them, writes `root/benchmark.json`,
    and returns the manifest. Adapters call this once, when they write a benchmark to disk.
    """
    root_path = Path(root)
    files = _scan_files(root_path)
    manifest = BenchmarkManifest(
        name=name,
        version=version,
        frame_size=(int(frame_size[0]), int(frame_size[1])),
        min_readout_length=min_readout_length,
        splits=dict(splits),
        label=dict(label),
        files=files,
        content_hash=_compute_content_hash(files),
    )
    _manifest_path(root_path).write_text(_to_json(manifest))
    return manifest


def _manifest_path(root: Path) -> Path:
    return root / MANIFEST_FILENAME


def _to_json(manifest: BenchmarkManifest) -> str:
    payload = asdict(manifest)
    payload["frame_size"] = list(manifest.frame_size)
    payload["files"] = [list(entry) for entry in manifest.files]
    return json.dumps(payload, indent=2) + "\n"


def load_manifest(root: str | Path) -> BenchmarkManifest:
    """Read the manifest at `root/benchmark.json`."""
    manifest_path = _manifest_path(Path(root))
    payload = json.loads(manifest_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(
            f"Manifest JSON root must be an object at {manifest_path}, got {type(payload).__name__}"
        )
    # A missing version is never interpreted as version 1: unlike the data manifest, this
    # contract has no pre-versioned history to tolerate.
    if "version" not in payload:
        raise ValueError(f"Manifest at {manifest_path} is missing 'version'")
    _validate_manifest_version(payload["version"], path=manifest_path)
    known = {f.name for f in fields(BenchmarkManifest)}
    kwargs = {key: value for key, value in payload.items() if key in known}
    kwargs["frame_size"] = tuple(kwargs["frame_size"])
    kwargs["files"] = tuple(tuple(entry) for entry in kwargs["files"])
    return BenchmarkManifest(**kwargs)


def verify(root: str | Path, manifest: BenchmarkManifest, *, full: bool = False) -> list[str]:
    """Human-readable mismatches between `manifest` and the files at `root`; empty when they
    still match.

    The cheap path (`full=False`, the default) compares the file set and sizes only. `full=True`
    additionally rehashes every file, which a same-size edit needs to be caught.
    """
    root_path = Path(root)
    problems: list[str] = []
    expected = {entry[0]: (entry[1], entry[2]) for entry in manifest.files}
    actual_paths = {
        str(path.relative_to(root_path))
        for path in root_path.rglob("*")
        if path.is_file() and path.name != MANIFEST_FILENAME
    }

    for relative_path in sorted(set(expected) - actual_paths):
        problems.append(f"missing file: {relative_path}")
    for relative_path in sorted(actual_paths - set(expected)):
        problems.append(f"unexpected file: {relative_path}")

    for relative_path in sorted(set(expected) & actual_paths):
        expected_size, expected_hash = expected[relative_path]
        actual_path = root_path / relative_path
        actual_size = actual_path.stat().st_size
        if actual_size != expected_size:
            problems.append(
                f"size mismatch for {relative_path}: manifest={expected_size} actual={actual_size}"
            )
            continue
        if full:
            actual_hash = f"sha256:{hashlib.sha256(actual_path.read_bytes()).hexdigest()}"
            if actual_hash != expected_hash:
                problems.append(
                    f"content mismatch for {relative_path}: "
                    f"manifest={expected_hash} actual={actual_hash}"
                )

    return problems


def _validate_manifest_version(version: Any, *, path: Path | None = None) -> None:
    if type(version) is not int or version not in SUPPORTED_MANIFEST_VERSIONS:
        location = f" at {path}" if path is not None else ""
        raise ValueError(
            f"Unsupported manifest version{location}: {version!r}; "
            f"expected one of {sorted(SUPPORTED_MANIFEST_VERSIONS)}"
        )
