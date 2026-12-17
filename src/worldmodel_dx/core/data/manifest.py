"""Dataset identity and its derived split (design "Contracts": manifest.py; decision 1).

`DatasetManifest` records a dataset's identity -- `dataset_id`, `content_hash`, a
`dataset_uid` minted once, `n_episodes`, `split_salt`, `split_ratios`, `env_id` and
`collection_config` -- and never stores the split: `episodes(split)` derives it on demand.
`assign_episode_splits` is the pure function of `DEFAULT_SPLIT_SALT` (the public default retains
the version-2 port), `dataset_uid`, episode index and explicit split version that every consumer
re-derives the same partition from. New manifests use version 3, whose deterministic anchors
make tiny datasets append-stable; version-2 manifests retain the ported repair behavior.
`compute_content_hash` hashes a dataset's files; `build_manifest`,
`save_manifest`, `load_manifest`, `find_manifest` and `verify_manifest` round-trip a
manifest beside its dataset and check it against the data.

Version-2 math is ported unchanged from `$WMDX_LEGACY_REPO/src/jepa_interp/data/manifest.py`
(task 2.2): its hash-and-bucket rule, tiny-dataset repair loop, and `compute_content_hash`'s
order-independent SHA-256 remain available for legacy callers and stored manifests. Version 3
adds only the append-stable split derivation described by ADR-0024. Two things differ from the
origin, both already fixed by the task-1.1 skeleton, not by this task:
`build_manifest` requires `dataset_id`, `env_id`, `collection_config` and `ratios` explicitly
(no defaults) instead of the origin's optional keywords with `None` defaults, and
`verify_manifest(path, manifest, n_episodes)` takes the manifest and the actual episode count
directly rather than loading either through a `load_dataset_fn` -- the caller already has both,
keeping this instrument a pure function of its arguments; the origin's
`count_episodes` and its swm-loading branch have no counterpart here.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

LEGACY_MANIFEST_VERSION = 2
MANIFEST_VERSION = 3
SUPPORTED_MANIFEST_VERSIONS = frozenset({LEGACY_MANIFEST_VERSION, MANIFEST_VERSION})
MANIFEST_SUFFIX = ".manifest.json"
SPLIT_NAMES = ("train", "val", "test")
DEFAULT_SPLIT_RATIOS: dict[str, float] = {"train": 0.8, "val": 0.1, "test": 0.1}

# Salt for the split hash. Deliberately NOT derived from the dataset id: a regenerated dataset
# (same episodes plus new ones appended) keeps the split assignment of every pre-existing
# episode index. Kept identical to the origin (decision 1): five stored manifests and every
# reference number of the transition depend on this exact string.
DEFAULT_SPLIT_SALT = "jepa-interp-splits-v1"


@dataclass(frozen=True)
class DatasetManifest:
    """A dataset's identity, immutable once minted."""

    dataset_id: str
    content_hash: str
    # Stable, globally-unique namespace for this physical dataset. Minted once (uuid4) when the
    # manifest is first created and frozen here forever; the split keys on
    # `dataset_uid:episode_index` so two datasets never collide and appending episodes never
    # reshuffles the existing ones. Never regenerate it (see `build_manifest`'s `dataset_uid`
    # parameter, used to rebuild a manifest for a dataset that already has one).
    dataset_uid: str
    n_episodes: int
    split_salt: str
    created: str
    env_id: str | None = None
    collection_config: dict[str, Any] | None = None
    # The split ratios this dataset was born under, recorded so the per-episode split is
    # re-derivable from the manifest alone. Defaulted for back-compat with hand-built manifests
    # in tests.
    split_ratios: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SPLIT_RATIOS))
    # Directly constructed manifests retain the legacy default. `build_manifest` explicitly
    # emits the current version so existing in-memory/reference callers do not silently change
    # their partition.
    version: int = LEGACY_MANIFEST_VERSION

    def __post_init__(self) -> None:
        _validate_manifest_version(self.version)
        if self.n_episodes < len(SPLIT_NAMES):
            raise ValueError(
                f"Need at least {len(SPLIT_NAMES)} episodes to derive all splits, "
                f"got {self.n_episodes}"
            )

    def split_assignment(self) -> dict[str, list[int]]:
        """The full episode->split partition, derived from this manifest.

        The split is never stored: it is recomputed from `dataset_uid` + `split_salt` +
        `split_ratios` + `version` so every consumer agrees by construction. Returns a fresh dict
        (safe to mutate).
        """
        cached = _derive_splits(
            self.dataset_uid,
            self.n_episodes,
            self.split_salt,
            tuple(sorted(self.split_ratios.items())),
            self.version,
        )
        return {name: list(eps) for name, eps in cached.items()}

    def episodes(self, split: str) -> list[int]:
        """Episode indices assigned to `split`, derived from this manifest."""
        if split not in SPLIT_NAMES:
            raise KeyError(f"Unknown split {split!r}; expected one of {SPLIT_NAMES}")
        return sorted(self.split_assignment()[split])

    def split_sizes(self) -> dict[str, int]:
        return {name: len(eps) for name, eps in self.split_assignment().items()}


def episode_uid(dataset_uid: str, index: int) -> str:
    """The globally-unique key of episode `index` within `dataset_uid`.

    This is the string the split hashes over. Scoping the local index by a per-dataset namespace
    is what makes episodes collision-free across datasets (union) while keeping them stable as a
    dataset grows (append).
    """
    return f"{dataset_uid}:{index}"


def assign_episode_splits(
    n_episodes: int,
    *,
    dataset_uid: str,
    ratios: Mapping[str, float] | None = None,
    salt: str = DEFAULT_SPLIT_SALT,
    version: int = LEGACY_MANIFEST_VERSION,
) -> dict[str, list[int]]:
    """Assign episodes using an explicit manifest split version.

    The default remains the legacy version so direct callers and stored reference values are
    unchanged. New manifests select the current version explicitly through ``build_manifest``.
    """
    _validate_manifest_version(version)
    if version == MANIFEST_VERSION:
        return _assign_episode_splits_v3(
            n_episodes, dataset_uid=dataset_uid, ratios=ratios, salt=salt
        )
    return _assign_episode_splits_v2(n_episodes, dataset_uid=dataset_uid, ratios=ratios, salt=salt)


def _assign_episode_splits_v2(
    n_episodes: int,
    *,
    dataset_uid: str,
    ratios: Mapping[str, float] | None = None,
    salt: str = DEFAULT_SPLIT_SALT,
) -> dict[str, list[int]]:
    """Assign every episode index to a split via a deterministic hash of `salt`, `dataset_uid`
    and the episode index.

    The assignment of episode `i` depends only on `(salt, dataset_uid, i)`: it is stable across
    runs, machines, and dataset regeneration with more episodes, and never collides with another
    dataset's episode of the same local index.
    """
    boundaries = _split_boundaries(n_episodes, ratios)

    splits: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    unit = {
        episode: _unit_hash(f"{salt}:{episode_uid(dataset_uid, episode)}")
        for episode in range(n_episodes)
    }
    for episode in range(n_episodes):
        for name, upper in boundaries:
            if unit[episode] < upper or name == SPLIT_NAMES[-1]:
                splits[name].append(episode)
                break

    # Tiny datasets (smoke runs) can leave a split empty; repair deterministically by moving the
    # highest-hash episode from the largest split. Only affects datasets too small for citable
    # results anyway.
    for name in SPLIT_NAMES:
        while not splits[name]:
            donor = max(SPLIT_NAMES, key=lambda s: len(splits[s]))
            if len(splits[donor]) <= 1:
                raise ValueError(f"Cannot populate split {name!r} with n_episodes={n_episodes}")
            moved = max(splits[donor], key=lambda ep: unit[ep])
            splits[donor].remove(moved)
            splits[name].append(moved)
    return splits


def _assign_episode_splits_v3(
    n_episodes: int,
    *,
    dataset_uid: str,
    ratios: Mapping[str, float] | None = None,
    salt: str = DEFAULT_SPLIT_SALT,
) -> dict[str, list[int]]:
    """Assign version-3 splits with fixed anchors and hash-derived remaining labels."""
    boundaries = _split_boundaries(n_episodes, ratios)
    splits: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    anchor_order = sorted(
        SPLIT_NAMES,
        key=lambda name: _unit_hash(f"{salt}:{dataset_uid}:split-anchor:{name}"),
    )
    for episode, name in enumerate(anchor_order):
        splits[name].append(episode)

    for episode in range(len(SPLIT_NAMES), n_episodes):
        unit = _unit_hash(f"{salt}:{episode_uid(dataset_uid, episode)}")
        for name, upper in boundaries:
            if unit < upper or name == SPLIT_NAMES[-1]:
                splits[name].append(episode)
                break
    return splits


def _split_boundaries(
    n_episodes: int, ratios: Mapping[str, float] | None
) -> list[tuple[str, float]]:
    if n_episodes < len(SPLIT_NAMES):
        raise ValueError(
            f"Need at least {len(SPLIT_NAMES)} episodes to populate all splits, got {n_episodes}"
        )
    resolved = dict(DEFAULT_SPLIT_RATIOS if ratios is None else ratios)
    if set(resolved) != set(SPLIT_NAMES):
        raise ValueError(f"ratios must have exactly the keys {SPLIT_NAMES}, got {sorted(resolved)}")
    total = sum(resolved.values())
    if not 0.999 <= total <= 1.001:
        raise ValueError(f"Split ratios must sum to 1, got {total}")
    boundaries: list[tuple[str, float]] = []
    cumulative = 0.0
    for name in SPLIT_NAMES:
        cumulative += resolved[name]
        boundaries.append((name, cumulative))
    return boundaries


@cache
def _derive_splits(
    dataset_uid: str,
    n_episodes: int,
    salt: str,
    ratios_items: tuple[tuple[str, float], ...],
    version: int,
) -> dict[str, list[int]]:
    """Cached split derivation. Keyed on hashable args so repeated `episodes` calls don't
    re-hash. Callers must copy before mutating (the manifest does)."""
    return assign_episode_splits(
        n_episodes,
        dataset_uid=dataset_uid,
        ratios=dict(ratios_items),
        salt=salt,
        version=version,
    )


def compute_content_hash(path: str | Path) -> str:
    """Content hash of the files under `path`, independent of file order."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    digest = hashlib.sha256()
    files = (
        sorted(p for p in dataset_path.rglob("*") if p.is_file())
        if dataset_path.is_dir()
        else [dataset_path]
    )
    base = dataset_path if dataset_path.is_dir() else dataset_path.parent
    for file in files:
        digest.update(str(file.relative_to(base)).encode())
        with open(file, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def build_manifest(
    path: str | Path,
    *,
    dataset_id: str,
    n_episodes: int,
    env_id: str | None,
    collection_config: dict[str, Any] | None,
    ratios: Mapping[str, float] | None,
    salt: str = DEFAULT_SPLIT_SALT,
    dataset_uid: str | None = None,
) -> DatasetManifest:
    """Build a manifest for the dataset at `path`, minting `dataset_uid` unless one is given
    (rebuilding a manifest for a dataset that already has one)."""
    dataset_path = Path(path)
    resolved_ratios = dict(DEFAULT_SPLIT_RATIOS if ratios is None else ratios)
    resolved_uid = dataset_uid or uuid.uuid4().hex
    # Derive once up front to fail fast on a too-small / ill-shaped split.
    assign_episode_splits(
        n_episodes,
        dataset_uid=resolved_uid,
        ratios=resolved_ratios,
        salt=salt,
        version=MANIFEST_VERSION,
    )
    return DatasetManifest(
        dataset_id=dataset_id,
        content_hash=compute_content_hash(dataset_path),
        dataset_uid=resolved_uid,
        n_episodes=n_episodes,
        split_salt=salt,
        split_ratios=resolved_ratios,
        version=MANIFEST_VERSION,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        env_id=env_id,
        collection_config=collection_config,
    )


def _manifest_path_for(path: str | Path) -> Path:
    return Path(f"{path}{MANIFEST_SUFFIX}")


def save_manifest(manifest: DatasetManifest, path: str | Path) -> Path:
    """Write `manifest` beside the dataset at `path`."""
    manifest_path = _manifest_path_for(path)
    payload = asdict(manifest)
    # Persist the derived sizes for human readability only; they are NOT a source of truth
    # (load_manifest ignores them and re-derives).
    payload["split_sizes"] = manifest.split_sizes()
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n")
    return manifest_path


def load_manifest(path: str | Path) -> DatasetManifest:
    """Read the manifest beside the dataset at `path`."""
    manifest_path = _manifest_path_for(path)
    payload = json.loads(manifest_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(
            f"Manifest JSON root must be an object at {manifest_path}, got {type(payload).__name__}"
        )
    # A missing version predates the versioned manifest contract and must not be silently
    # interpreted as v2. Direct DatasetManifest construction retains its v2 default for legacy
    # callers, but files need an explicit version on disk.
    version = payload.get("version", 1)
    _validate_manifest_version(version, path=manifest_path)
    # Keep only recognized fields: tolerates derived extras (`split_sizes`) and fields dropped in
    # the move to derived splits (`splits`, `split_rule`) so manifests written by an earlier v2
    # still load.
    known = {f.name for f in fields(DatasetManifest)}
    return DatasetManifest(**{key: value for key, value in payload.items() if key in known})


def find_manifest(path: str | Path) -> DatasetManifest | None:
    """`load_manifest(path)` if a manifest exists beside the dataset, else `None`."""
    if _manifest_path_for(path).exists():
        return load_manifest(path)
    return None


def verify_manifest(path: str | Path, manifest: DatasetManifest, n_episodes: int) -> list[str]:
    """Human-readable mismatches between `manifest` and the dataset at `path`; empty when the
    data still matches."""
    dataset_path = Path(path)
    problems: list[str] = []
    actual_hash = compute_content_hash(dataset_path)
    if actual_hash != manifest.content_hash:
        problems.append(
            f"content_hash mismatch: manifest={manifest.content_hash} actual={actual_hash}"
        )
    if n_episodes != manifest.n_episodes:
        problems.append(
            f"episode count mismatch: manifest={manifest.n_episodes} actual={n_episodes}"
        )
    return problems


def _unit_hash(key: str) -> float:
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _validate_manifest_version(version: int, *, path: Path | None = None) -> None:
    if type(version) is not int or version not in SUPPORTED_MANIFEST_VERSIONS:
        location = f" at {path}" if path is not None else ""
        raise ValueError(
            f"Unsupported manifest version{location}: {version}; "
            f"expected one of {sorted(SUPPORTED_MANIFEST_VERSIONS)}"
        )
