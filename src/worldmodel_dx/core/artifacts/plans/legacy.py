"""`validate_v3_bundle(dir) -> V3Bundle`, `import_v3_artifact(dir, store) -> Artifact` (design
"Contracts": legacy.py; decision 6).

Ports the origin's v3 bundle validator and its stored-directory format
(`jepa_interp.mpc`, `WMDX_LEGACY_REPO` at `2e5abcb`) unchanged: `validate_v3_bundle` is the
same logic that gate-kept the 128 stored artifacts of
`tp_pusht_4090_converge_20260616-221527` and rejects the origin's own mutation tests (spec
"Import of v3 artifacts"). `import_v3_artifact` builds the identity from a validated bundle's
provenance (`run_id`, checkpoint, contract, mode, selector, seed), stores the same arrays and
`meta.contract`, and records `meta.imported_from` with the origin path -- imported artifacts
are first-class, not a format instruments read directly (decision 6, "Alternative rejected:
reading legacy directories directly from instruments, which duplicates the format in every
consumer").

Implemented by task 5.2, against `tests/core/plans/test_legacy.py` (task 5.1): a port of
`tests/test_validate_mpc_v3.py` and `tests/test_mpc_artifacts.py` mutations over fabricated
bundles; import into a store reads back bitwise with `meta.imported_from`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from worldmodel_dx.core.artifacts.identity import artifact_id
from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore

#: `artifact_id`'s producer version -- the same `"plans"` producer namespace
#: `producer.py::produce_plans` uses (design decision 5, decision 6): both a produced and an
#: imported plans artifact share one identity scheme, distinguished by their own input keys
#: (`model`/`dataset` vs. `run_id`/`checkpoint`), never by version.
_VERSION = 1

#: The origin's own on-disk filenames (module docstring; `jepa_interp.mpc.artifacts` at
#: `2e5abcb`).
SCHEMA_VERSION = 3
METRICS_FILENAME = "metrics.json"
PROVENANCE_FILENAME = "provenance.json"
_EPISODES_FILENAME = "episodes.npz"
_ADAPTIVE_FILENAME = "adaptive_candidates.npz"
_FIXED_POOL_FILENAME = "fixed_pool.npz"

#: Provenance keys `write_evaluation_artifacts` always recorded (origin
#: `_validate_provenance`, ported verbatim).
_REQUIRED_PROVENANCE = frozenset(
    {
        "commit",
        "dirty",
        "command",
        "run_id",
        "checkpoint",
        "dataset_id",
        "dataset_content_hash",
        "seed",
    }
)

#: `episodes.npz`'s own required fields (origin `_validate_episode_arrays`, ported verbatim).
_REQUIRED_EPISODE_FIELDS = frozenset(
    {
        "episode_ids",
        "official_success",
        "final_success",
        "best_criterion_distance",
        "final_criterion_distance",
    }
)

#: Array names `_validate_candidate_arrays` checks are shaped `(episodes, candidates, ...)`
#: (origin `_validate_candidate_arrays`, ported verbatim) -- everything else (`episode_ids`,
#: `replan_indices`, `candidate_ids` itself) is intentionally left unchecked, matching the
#: origin exactly.
_CANDIDATE_FIELDS = frozenset(
    {
        "actions",
        "selector_costs",
        "final_costs",
        "best_costs",
        "official_success",
        "final_success",
        "task_final_costs",
    }
)


@dataclass(frozen=True)
class V3Bundle:
    """One validated, disk-read v3 bundle (design "Contracts": `validate_v3_bundle(dir) ->
    V3Bundle`): the reconstructed contract, provenance, and whichever of the three array
    groups the bundle's own `contract.mode` allows."""

    path: Path
    contract: EvaluationContract
    provenance: dict[str, Any]
    episode_arrays: dict[str, np.ndarray] | None
    adaptive_arrays: dict[str, np.ndarray] | None
    fixed_pool_arrays: dict[str, np.ndarray] | None


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _load_npz(path: Path, *, label: str) -> dict[str, np.ndarray]:
    """Read one `np.savez`-written file, checking its own `schema_version` first (module
    docstring, group 2: `scripts/validate_mpc_v3.py::_validate_npz`'s own per-file check --
    the origin's in-memory `validate_evaluation_bundle` never had to perform this itself)."""
    with np.load(path, allow_pickle=False) as npz:
        version = int(npz["schema_version"])
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"{label} has npz schema version {version}, expected schema version "
                f"{SCHEMA_VERSION}"
            )
        return {name: np.asarray(npz[name]) for name in npz.files if name != "schema_version"}


def _as_arrays(payload: dict[str, np.ndarray], *, label: str) -> dict[str, np.ndarray]:
    """Non-empty, and every `*cost*`-named array fully finite (origin `_as_arrays`, ported
    verbatim)."""
    if not payload:
        raise ValueError(f"{label} payload must not be empty")
    for name, value in payload.items():
        if "cost" in name and not np.isfinite(value).all():
            raise ValueError(f"{label}.{name} contains non-finite defined costs")
    return payload


def _validate_provenance(provenance: dict[str, Any]) -> None:
    """Origin `_validate_provenance`, ported verbatim."""
    missing = sorted(_REQUIRED_PROVENANCE - set(provenance))
    if missing:
        raise ValueError(f"Protocol-v3 provenance is missing: {', '.join(missing)}")
    if not provenance["dataset_content_hash"]:
        raise ValueError("Protocol-v3 provenance requires a dataset content hash")


def _validate_episode_arrays(arrays: dict[str, np.ndarray], *, expected_episodes: int) -> None:
    """Origin `_validate_episode_arrays`, ported verbatim."""
    missing = _REQUIRED_EPISODE_FIELDS - set(arrays)
    if missing:
        raise ValueError(f"episodes payload missing {sorted(missing)}")
    lengths = {len(arrays[name]) for name in _REQUIRED_EPISODE_FIELDS}
    if lengths != {expected_episodes}:
        raise ValueError("episodes arrays must have exactly one row per requested episode")
    if len(np.unique(arrays["episode_ids"])) != expected_episodes:
        raise ValueError("episodes payload requires unique episode IDs")


def _validate_candidate_arrays(
    arrays: dict[str, np.ndarray], *, label: str, expected_episodes: int
) -> None:
    """Origin `_validate_candidate_arrays`, ported verbatim."""
    required = {"episode_ids", "candidate_ids"}
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"{label} payload missing {sorted(missing)}")
    episode_ids = arrays["episode_ids"]
    candidate_ids = arrays["candidate_ids"]
    if len(episode_ids) != expected_episodes or candidate_ids.shape[0] != expected_episodes:
        raise ValueError(f"{label} episode rows do not match the evaluation contract")
    candidate_shape = candidate_ids.shape
    if len(candidate_shape) != 2 or candidate_shape[1] < 1:
        raise ValueError(f"{label}.candidate_ids must be shaped (episodes,candidates)")
    expected_ids = np.arange(candidate_shape[1])
    if not np.all(candidate_ids == expected_ids[None, :]):
        raise ValueError(f"{label} candidate IDs are not aligned")
    for name, value in arrays.items():
        if name in {"episode_ids", "schema_version"}:
            continue
        is_candidate_field = (
            name in _CANDIDATE_FIELDS
            or name.endswith("_predicted_costs")
            or name.endswith("_real_costs")
        )
        if is_candidate_field and (value.ndim < 2 or value.shape[:2] != candidate_shape):
            raise ValueError(f"{label}.{name} is not aligned to candidate IDs")


def _validate_arrays_for_mode(
    mode: str,
    *,
    episode_arrays: dict[str, np.ndarray] | None,
    adaptive_arrays: dict[str, np.ndarray] | None,
    fixed_pool_arrays: dict[str, np.ndarray] | None,
    expected_episodes: int,
) -> None:
    """Origin `validate_evaluation_bundle`'s own mode-exclusive dispatch, ported verbatim
    minus `goal_latent_only` (not one of `contracts.py::EVALUATION_MODES`, design decision 8)."""
    if mode == "closed_loop":
        if episode_arrays is None or adaptive_arrays is None or fixed_pool_arrays is not None:
            raise ValueError("closed_loop requires episodes and adaptive candidates only")
        _validate_episode_arrays(episode_arrays, expected_episodes=expected_episodes)
        _validate_candidate_arrays(
            adaptive_arrays, label="adaptive_candidates", expected_episodes=expected_episodes
        )
    elif mode == "fixed_pool":
        if fixed_pool_arrays is None or episode_arrays is not None or adaptive_arrays is not None:
            raise ValueError("fixed_pool requires exactly one fixed_pool payload")
        _validate_candidate_arrays(
            fixed_pool_arrays, label="fixed_pool", expected_episodes=expected_episodes
        )
    elif mode == "control":
        if episode_arrays is None and adaptive_arrays is None and fixed_pool_arrays is None:
            raise ValueError("control mode requires an applicable raw payload")
        if episode_arrays is not None:
            _validate_episode_arrays(episode_arrays, expected_episodes=expected_episodes)
        if adaptive_arrays is not None:
            _validate_candidate_arrays(
                adaptive_arrays, label="adaptive_candidates", expected_episodes=expected_episodes
            )
        if fixed_pool_arrays is not None:
            _validate_candidate_arrays(
                fixed_pool_arrays, label="fixed_pool", expected_episodes=expected_episodes
            )
    else:
        raise ValueError(f"Unsupported artifact mode: {mode!r}")


def _contract_from_origin_dict(payload: dict[str, Any]) -> EvaluationContract:
    """Reconstruct this repository's `EvaluationContract` from the origin's own
    `asdict(EvaluationContract)` shape (module docstring): `planner.cost = selector` is exact
    (the origin's `EvaluationContract.from_config` always set `selector=str(cfg.planner.cost)`,
    so the two were always the same string), `planner.open_loop = False` a default the origin
    kept off the frozen dataclass entirely and every real produced bundle satisfies (`validate()`
    requires it outside `mode="control"`)."""
    selector = payload["selector"]
    planner = PlannerContract(**payload["planner"], cost=selector, open_loop=False)
    task = TaskContract(**payload["task"])
    return EvaluationContract(
        protocol=payload["protocol"],
        mode=payload["mode"],
        selector=selector,
        seed=payload["seed"],
        planner=planner,
        task=task,
    )


def validate_v3_bundle(directory: str | Path) -> V3Bundle:
    """Validate one stored v3 directory with the origin's own gate-keeping logic, ported onto
    a disk read (module docstring): the `v3-*` namespace requirement, well-formed
    `metrics.json`/`provenance.json`, a `schema_version == 3` npz per array group present, and
    the origin's own mode-exclusive array-shape checks (spec "Import of v3 artifacts")."""
    path = Path(directory)
    if not path.name.startswith("v3-"):
        raise ValueError(f"Protocol-v3 artifacts require a v3-* namespace: {path}")

    metrics = _read_json(path / METRICS_FILENAME)
    provenance = _read_json(path / PROVENANCE_FILENAME)
    _validate_provenance(provenance)

    contract = _contract_from_origin_dict(metrics["contract"])
    contract.validate()

    episode_arrays: dict[str, np.ndarray] | None = None
    adaptive_arrays: dict[str, np.ndarray] | None = None
    fixed_pool_arrays: dict[str, np.ndarray] | None = None

    episodes_path = path / _EPISODES_FILENAME
    adaptive_path = path / _ADAPTIVE_FILENAME
    fixed_pool_path = path / _FIXED_POOL_FILENAME
    if episodes_path.exists():
        episode_arrays = _as_arrays(_load_npz(episodes_path, label="episodes"), label="episodes")
    if adaptive_path.exists():
        adaptive_arrays = _as_arrays(
            _load_npz(adaptive_path, label="adaptive_candidates"), label="adaptive_candidates"
        )
    if fixed_pool_path.exists():
        fixed_pool_arrays = _as_arrays(
            _load_npz(fixed_pool_path, label="fixed_pool"), label="fixed_pool"
        )

    _validate_arrays_for_mode(
        contract.mode,
        episode_arrays=episode_arrays,
        adaptive_arrays=adaptive_arrays,
        fixed_pool_arrays=fixed_pool_arrays,
        expected_episodes=contract.task.episodes,
    )

    return V3Bundle(
        path=path,
        contract=contract,
        provenance=provenance,
        episode_arrays=episode_arrays,
        adaptive_arrays=adaptive_arrays,
        fixed_pool_arrays=fixed_pool_arrays,
    )


def import_v3_artifact(directory: str | Path, store: ArtifactStore) -> Artifact:
    """Validate a stored v3 directory (`validate_v3_bundle`) and store it as a first-class
    `plans` artifact (design decision 6): the bundle's own arrays under `episodes.*`/
    `adaptive.*`/`fixed_pool.*` (one group per mode), `meta.contract`, and `meta.imported_from`
    keeping the origin path. Validates before anything is stored -- an invalid bundle never
    reaches `store` ("Alternative rejected: reading legacy directories directly from
    instruments, which duplicates the format in every consumer").

    Identity is built from the bundle's own provenance (decision 6: "builds the identity from
    its provenance (`run_id`, checkpoint, contract, mode, selector, seed)"), not from a
    `model_identity`/`dataset_identity_of` pair the way `producer.py::produce_plans` does --
    an imported artifact has no live model or dataset object, only what the origin recorded.
    """
    bundle = validate_v3_bundle(directory)

    arrays: dict[str, np.ndarray] = {}
    if bundle.episode_arrays is not None:
        arrays.update({f"episodes.{name}": value for name, value in bundle.episode_arrays.items()})
    if bundle.adaptive_arrays is not None:
        arrays.update({f"adaptive.{name}": value for name, value in bundle.adaptive_arrays.items()})
    if bundle.fixed_pool_arrays is not None:
        arrays.update(
            {f"fixed_pool.{name}": value for name, value in bundle.fixed_pool_arrays.items()}
        )

    inputs: dict[str, Any] = {
        "run_id": bundle.provenance["run_id"],
        "checkpoint": bundle.provenance["checkpoint"],
        "contract": bundle.contract.to_dict(),
        "mode": bundle.contract.mode,
        "selector": bundle.contract.selector,
        "seed": bundle.contract.seed,
    }
    artifact_hash = artifact_id("plans", _VERSION, inputs)

    meta: dict[str, Any] = {
        "contract": bundle.contract.to_dict(),
        "imported_from": str(bundle.path),
        "provenance": bundle.provenance,
    }
    return store.put(artifact_hash, arrays, meta)
