"""Tests for the v3 bundle validator and importer (design "Contracts": legacy.py; decision 6;
spec.md "Import of v3 artifacts"). Task 5.1's own wording: "port of `tests/test_validate_mpc_
v3.py` and `tests/test_mpc_artifacts.py` mutations over fabricated bundles; import into a store
reads back bitwise with `meta.imported_from`".

design.md names only `validate_v3_bundle(dir) -> V3Bundle` and `import_v3_artifact(dir, store)
-> Artifact` -- this file fixes a concrete `V3Bundle` surface and fabricates on-disk v3 bundles
matching the *origin's own* stored format exactly (`jepa_interp.mpc.artifacts.
write_evaluation_artifacts` at `2e5abcb`, read directly during this task's own research, not
guessed): `metrics.json` (`{schema_version, protocol, contract, artifacts, ...}`),
`provenance.json` (`{schema_version, commit, dirty, command, run_id, checkpoint, dataset_id,
dataset_content_hash, seed}`), and up to three `np.savez`-written `*.npz` files each carrying
its own `schema_version` key -- `episodes.npz`, `adaptive_candidates.npz`, `fixed_pool.npz` --
present or absent per `contract.mode` (origin: `validate_evaluation_bundle`'s own mode-exclusive
rule, quoted verbatim below where each mutation test exercises it). The origin's own array field
names are used unchanged (`best_criterion_distance`/`final_criterion_distance` for episodes,
`replan_indices`/`candidate_ids`/`selector_costs`/`final_costs` for adaptive candidates,
`candidate_ids`/`actions`/`task_final_costs`/`<selector>_predicted_costs`/`<selector>_real_
costs` for the fixed pool) -- this is the real, narrower schema the 128 stored artifacts of
`tp_pusht_4090_converge_20260616-221527` actually have on disk, deliberately different from
`producer.py`'s own richer native schema (`test_producer.py`'s own module docstring: full state
vectors, not scalar criterion distances) -- decision 6's "stores the same arrays" means the same
arrays *the bundle itself carried*, not `produce_plans`'s own native shape; nothing is invented
that the origin never persisted.

Two ported pieces, combined into one disk-reading `validate_v3_bundle(dir)` (unlike the origin,
which split this: `jepa_interp.mpc.artifacts.validate_evaluation_bundle` validated an
*in-memory* `EvaluationBundle` a caller had already loaded, while `scripts/validate_mpc_v3.py`'s
own `_validate_npz` did the disk-reading and per-npz `schema_version` check, at the whole-
campaign level `validate_campaign` orchestrates -- out of scope here, proposal.md "Non-goals":
"no campaign construction across cells"):

1. `tests/test_mpc_artifacts.py`'s own mutation set, ported onto fabricated on-disk bundles
   instead of in-memory `EvaluationBundle`s: `missing` (a required npz absent for the mode),
   `misaligned` (a candidate-shaped array's row count no longer matches `candidate_ids`),
   `infinite` (a `*cost*`-named array contains a non-finite value), and a provenance mutation
   (`dataset_content_hash` absent) -- each raising `ValueError` with the origin's own message
   substring, read directly off `jepa_interp.mpc.artifacts` during this task's own research.
2. `tests/test_validate_mpc_v3.py`'s own directory-level checks that survive dropping campaign
   scope: the `v3-*` namespace requirement (origin: `write_evaluation_artifacts`'s own check,
   reused here since a directory `validate_v3_bundle` is asked to import must have come from
   that writer) and a per-npz `schema_version != 3` rejection (origin: `scripts/validate_mpc_
   v3.py::_validate_npz`) -- both genuinely new *reads* this disk-based port needs that the
   origin's in-memory `validate_evaluation_bundle` never had to perform itself.

`import_v3_artifact(dir, store)` calls `validate_v3_bundle(dir)`, reconstructs this repository's
own `contracts.py::EvaluationContract` from the bundle's stored (origin-shaped) contract dict --
`planner.cost = contract.selector` is exact, not a guess (the origin's own `EvaluationContract.
from_config` set `selector=str(cfg.planner.cost)`, so the two were always the same string in
every real produced artifact); `planner.open_loop` has no origin-side record at all (the origin
kept it on the bare Hydra config, outside the frozen dataclass entirely) and defaults to `False`,
which is always the value `EvaluationContract.validate()` requires outside `mode="control"` and
every fabricated bundle below stays outside control mode, so this default is never exercised
against a case where it could be wrong -- stores the bundle's own arrays under `episodes.*`/
`adaptive.*`/`fixed_pool.*` prefixes (one group per mode, module docstring above), `meta.contract`
and `meta.imported_from` (the origin directory, as `str`).

Task 5.1's red phase: `legacy.py` is still the docstring-only stub task 1.2 wrote, so every
import below fails with `ImportError`. Task 5.2 implements `legacy.py` against these tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.legacy import (
    V3Bundle,
    import_v3_artifact,
    validate_v3_bundle,
)
from worldmodel_dx.core.artifacts.store import ArtifactStore

# ================================================================================================
# Fabrication: the origin's own on-disk v3 bundle format (module docstring), built from scratch
# rather than by importing `jepa_interp` (`WMDX_LEGACY_REPO` is a frozen, read-only checkout --
# project rules: "A port cites paths relative to them", not a live dependency of this repository).
# ================================================================================================


def _provenance(**overrides: Any) -> dict[str, Any]:
    base = {
        "commit": "abc123",
        "dirty": False,
        "command": ["python", "scripts/run_mpc.py"],
        "run_id": "run-0",
        "checkpoint": "/tmp/model.ckpt",
        "dataset_id": "pusht",
        "dataset_content_hash": "sha256:data",
        "seed": 0,
    }
    base.update(overrides)
    return base


def _origin_contract_dict(*, mode: str, selector: str, episodes: int = 2) -> dict[str, Any]:
    """The origin's own `asdict(EvaluationContract)` shape (module docstring): a 7-field
    `planner`, no `cost`/`open_loop` -- this repo's `contracts.py` adds both."""
    return {
        "protocol": "v3",
        "mode": mode,
        "selector": selector,
        "seed": 0,
        "planner": {
            "horizon": 5,
            "num_samples": 3,
            "n_steps": 2,
            "topk": 2,
            "var_scale": 1.0,
            "receding_horizon": 1,
            "warm_start": True,
        },
        "task": {
            "episodes": episodes,
            "goal_offset": 24,
            "eval_budget": 50,
            "min_block_displacement": 0.02,
        },
    }


def _expected_contract(*, mode: str, selector: str, episodes: int = 2) -> EvaluationContract:
    """The `contracts.py::EvaluationContract` `import_v3_artifact` should reconstruct from
    `_origin_contract_dict` (module docstring: `planner.cost = selector`, `open_loop = False`)."""
    origin = _origin_contract_dict(mode=mode, selector=selector, episodes=episodes)
    planner = PlannerContract(**origin["planner"], cost=selector, open_loop=False)
    task = TaskContract(**origin["task"])
    contract = EvaluationContract(
        protocol=origin["protocol"],
        mode=origin["mode"],
        selector=origin["selector"],
        seed=origin["seed"],
        planner=planner,
        task=task,
    )
    contract.validate()
    return contract


def _episode_arrays() -> dict[str, np.ndarray]:
    return {
        "episode_ids": np.array([1, 2], dtype=np.int64),
        "official_success": np.array([True, False]),
        "final_success": np.array([True, False]),
        "best_criterion_distance": np.array([0.5, 2.0]),
        "final_criterion_distance": np.array([0.75, 2.5]),
    }


def _adaptive_arrays() -> dict[str, np.ndarray]:
    return {
        "episode_ids": np.array([1, 2], dtype=np.int64),
        "replan_indices": np.array([0, 0], dtype=np.int64),
        "candidate_ids": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64),
        "selector_costs": np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        "final_costs": np.array([[1.1, 1.2, 1.3], [1.4, 1.5, 1.6]]),
    }


def _fixed_pool_arrays(*, selector: str = "latent_mse") -> dict[str, np.ndarray]:
    return {
        "episode_ids": np.array([1, 2], dtype=np.int64),
        "candidate_ids": np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64),
        "actions": np.arange(2 * 3 * 5 * 2, dtype=np.float64).reshape(2, 3, 5, 2),
        "task_final_costs": np.array([[2.1, 2.2, 2.3], [2.4, 2.5, 2.6]]),
        f"{selector}_predicted_costs": np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        f"{selector}_real_costs": np.array([[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]]),
    }


def _write_npz(path: Path, arrays: dict[str, np.ndarray], *, schema_version: int = 3) -> None:
    np.savez(path, schema_version=np.asarray(schema_version), **arrays)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _write_bundle(
    output_dir: Path,
    *,
    mode: str,
    selector: str,
    episode_arrays: dict[str, np.ndarray] | None,
    adaptive_arrays: dict[str, np.ndarray] | None,
    fixed_pool_arrays: dict[str, np.ndarray] | None,
    provenance: dict[str, Any] | None = None,
    episodes: int = 2,
    npz_schema_version: int = 3,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = _origin_contract_dict(mode=mode, selector=selector, episodes=episodes)
    _write_json(
        output_dir / "metrics.json",
        {"schema_version": 3, "protocol": "v3", "contract": contract, "artifacts": {}},
    )
    _write_json(
        output_dir / "provenance.json", {"schema_version": 3, **(provenance or _provenance())}
    )
    if episode_arrays is not None:
        _write_npz(output_dir / "episodes.npz", episode_arrays, schema_version=npz_schema_version)
    if adaptive_arrays is not None:
        _write_npz(
            output_dir / "adaptive_candidates.npz",
            adaptive_arrays,
            schema_version=npz_schema_version,
        )
    if fixed_pool_arrays is not None:
        _write_npz(
            output_dir / "fixed_pool.npz", fixed_pool_arrays, schema_version=npz_schema_version
        )
    return output_dir


def _closed_loop_dir(
    tmp_path: Path, *, name: str = "v3-test-closed-loop", **overrides: Any
) -> Path:
    kwargs = dict(
        mode="closed_loop",
        selector="latent_mse",
        episode_arrays=_episode_arrays(),
        adaptive_arrays=_adaptive_arrays(),
        fixed_pool_arrays=None,
    )
    kwargs.update(overrides)
    return _write_bundle(tmp_path / name, **kwargs)


def _fixed_pool_dir(tmp_path: Path, *, name: str = "v3-test-fixed-pool", **overrides: Any) -> Path:
    kwargs = dict(
        mode="fixed_pool",
        selector="latent_mse",
        episode_arrays=None,
        adaptive_arrays=None,
        fixed_pool_arrays=_fixed_pool_arrays(),
    )
    kwargs.update(overrides)
    return _write_bundle(tmp_path / name, **kwargs)


# ================================================================================================
# validate_v3_bundle: accepts well-formed bundles.
# ================================================================================================


def test_validate_v3_bundle_accepts_a_well_formed_closed_loop_bundle(tmp_path: Path) -> None:
    directory = _closed_loop_dir(tmp_path)

    bundle = validate_v3_bundle(directory)

    assert isinstance(bundle, V3Bundle)
    assert bundle.path == directory
    assert bundle.contract == _expected_contract(mode="closed_loop", selector="latent_mse")
    assert bundle.provenance["run_id"] == "run-0"
    assert bundle.provenance["dataset_content_hash"] == "sha256:data"
    np.testing.assert_array_equal(bundle.episode_arrays["episode_ids"], [1, 2])
    np.testing.assert_array_equal(bundle.adaptive_arrays["candidate_ids"], [[0, 1, 2], [0, 1, 2]])
    assert bundle.fixed_pool_arrays is None


def test_validate_v3_bundle_accepts_a_well_formed_fixed_pool_bundle(tmp_path: Path) -> None:
    directory = _fixed_pool_dir(tmp_path)

    bundle = validate_v3_bundle(directory)

    assert bundle.contract == _expected_contract(mode="fixed_pool", selector="latent_mse")
    assert bundle.episode_arrays is None
    assert bundle.adaptive_arrays is None
    np.testing.assert_array_equal(bundle.fixed_pool_arrays["episode_ids"], [1, 2])
    assert "latent_mse_predicted_costs" in bundle.fixed_pool_arrays


# ================================================================================================
# validate_v3_bundle: rejects (ported mutation set, module docstring groups 1-2).
# ================================================================================================


def test_validate_v3_bundle_rejects_a_closed_loop_bundle_missing_adaptive_candidates(
    tmp_path: Path,
) -> None:
    """`test_mpc_artifacts.py`'s "missing" mutation: origin `"closed_loop requires episodes and
    adaptive candidates only"`."""
    directory = _closed_loop_dir(tmp_path, adaptive_arrays=None)

    with pytest.raises(ValueError, match="episodes and adaptive candidates only"):
        validate_v3_bundle(directory)


def test_validate_v3_bundle_rejects_a_closed_loop_bundle_with_an_extra_fixed_pool_payload(
    tmp_path: Path,
) -> None:
    """Origin `validate_evaluation_bundle`: `closed_loop` requires episodes and adaptive
    candidates *only* -- an extra `fixed_pool.npz` is rejected the same way as a missing one."""
    directory = _closed_loop_dir(tmp_path, fixed_pool_arrays=_fixed_pool_arrays())

    with pytest.raises(ValueError, match="episodes and adaptive candidates only"):
        validate_v3_bundle(directory)


def test_validate_v3_bundle_rejects_misaligned_candidate_costs(tmp_path: Path) -> None:
    """`test_mpc_artifacts.py`'s "misaligned" mutation: `candidate_ids` shrinks to fewer
    candidates than the cost arrays still carry -- origin `"... is not aligned to candidate
    IDs"`."""
    adaptive = _adaptive_arrays()
    adaptive["candidate_ids"] = np.array([[0, 1], [0, 1]], dtype=np.int64)
    directory = _closed_loop_dir(tmp_path, adaptive_arrays=adaptive)

    with pytest.raises(ValueError, match="aligned to candidate IDs"):
        validate_v3_bundle(directory)


def test_validate_v3_bundle_rejects_a_non_finite_cost(tmp_path: Path) -> None:
    """`test_mpc_artifacts.py`'s "infinite" mutation: origin `"... contains non-finite defined
    costs"` (any array whose name contains `"cost"`)."""
    adaptive = _adaptive_arrays()
    adaptive["final_costs"][0, 1] = np.inf
    directory = _closed_loop_dir(tmp_path, adaptive_arrays=adaptive)

    with pytest.raises(ValueError, match="non-finite"):
        validate_v3_bundle(directory)


def test_validate_v3_bundle_rejects_provenance_missing_the_dataset_content_hash(
    tmp_path: Path,
) -> None:
    """`test_mpc_artifacts.py`'s "hash" mutation: origin `"Protocol-v3 provenance is
    missing: ..."`."""
    provenance = _provenance()
    del provenance["dataset_content_hash"]
    directory = _closed_loop_dir(tmp_path, provenance=provenance)

    with pytest.raises(ValueError, match="dataset_content_hash"):
        validate_v3_bundle(directory)


def test_validate_v3_bundle_rejects_a_directory_without_the_v3_namespace(tmp_path: Path) -> None:
    """`test_validate_mpc_v3.py`'s own namespace requirement (module docstring, origin
    `write_evaluation_artifacts`: `"Protocol-v3 artifacts require a v3-* namespace"`)."""
    directory = _closed_loop_dir(tmp_path, name="not-v3-prefixed")

    with pytest.raises(ValueError, match="v3-"):
        validate_v3_bundle(directory)


def test_validate_v3_bundle_rejects_a_wrong_npz_schema_version(tmp_path: Path) -> None:
    """`test_validate_mpc_v3.py`'s own `_validate_npz` (module docstring): a per-file
    `schema_version != 3` is rejected."""
    directory = _closed_loop_dir(tmp_path, npz_schema_version=2)

    with pytest.raises(ValueError, match="schema version"):
        validate_v3_bundle(directory)


# ================================================================================================
# import_v3_artifact: stores the bundle's own arrays under episodes.*/adaptive.*/fixed_pool.*
# (module docstring), meta.contract and meta.imported_from, read back bitwise through a fresh
# store (task 5.1's own wording).
# ================================================================================================


def test_import_v3_artifact_stores_arrays_bitwise_with_contract_and_imported_from(
    tmp_path: Path,
) -> None:
    directory = _closed_loop_dir(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    episode_arrays = _episode_arrays()
    adaptive_arrays = _adaptive_arrays()

    artifact = import_v3_artifact(directory, store)

    assert (
        artifact.meta["contract"]
        == _expected_contract(mode="closed_loop", selector="latent_mse").to_dict()
    )
    assert artifact.meta["imported_from"] == str(directory)

    for name, expected in episode_arrays.items():
        np.testing.assert_array_equal(artifact.arrays[f"episodes.{name}"], expected)
    for name, expected in adaptive_arrays.items():
        np.testing.assert_array_equal(artifact.arrays[f"adaptive.{name}"], expected)
    assert not any(key.startswith("fixed_pool.") for key in artifact.arrays)

    # "reads back bitwise": a *fresh* ArtifactStore instance over the same disk root, not the
    # in-memory object `import_v3_artifact` just returned (module docstring; `store.py`'s own
    # memory-first/disk-second contract, decision 3: `get` never returns a loader's view).
    reopened = ArtifactStore(tmp_path / "store")
    reread = reopened.get(artifact.hash)
    assert reread is not None
    assert reread.meta["contract"] == artifact.meta["contract"]
    assert reread.meta["imported_from"] == str(directory)
    for name, expected in episode_arrays.items():
        np.testing.assert_array_equal(reread.arrays[f"episodes.{name}"], expected)
    for name, expected in adaptive_arrays.items():
        np.testing.assert_array_equal(reread.arrays[f"adaptive.{name}"], expected)


def test_import_v3_artifact_stores_fixed_pool_arrays_bitwise(tmp_path: Path) -> None:
    directory = _fixed_pool_dir(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    fixed_pool_arrays = _fixed_pool_arrays()

    artifact = import_v3_artifact(directory, store)

    assert (
        artifact.meta["contract"]
        == _expected_contract(mode="fixed_pool", selector="latent_mse").to_dict()
    )
    assert artifact.meta["imported_from"] == str(directory)
    for name, expected in fixed_pool_arrays.items():
        np.testing.assert_array_equal(artifact.arrays[f"fixed_pool.{name}"], expected)
    assert not any(key.startswith("episodes.") for key in artifact.arrays)
    assert not any(key.startswith("adaptive.") for key in artifact.arrays)


def test_import_v3_artifact_refuses_an_invalid_bundle(tmp_path: Path) -> None:
    """`import_v3_artifact` validates before storing anything (decision 6: "validates a stored
    directory with the ported logic") -- an invalid bundle must not reach the store at all."""
    directory = _closed_loop_dir(tmp_path, adaptive_arrays=None)
    store = ArtifactStore(tmp_path / "store")

    with pytest.raises(ValueError, match="episodes and adaptive candidates only"):
        import_v3_artifact(directory, store)
