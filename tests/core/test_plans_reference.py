"""Reference tests for the plans artifact (design "Contracts": legacy.py, producer.py, worlds.py,
goals.py, solver.py, cost.py, execution.py; design "Verification": "Ten episodes"; spec.md
"Import of v3 artifacts", "Smoke on the source cell"; `tasks.md` task 6.1).

Three groups, against the real, stored outputs of `tp_pusht_4090_converge_20260616-221527` in
`WMDX_LEGACY_OUTPUTS`, never the synthetic fixture:

1. `test_validate_v3_bundle_...`: `legacy.py::validate_v3_bundle` run over every one of the 63
   `mpc/v3-*` directories of the source run. `contracts.py`'s own module docstring narrows the
   origin's selector vocabulary on purpose (proposal.md "Non-goals": "no probe-based selectors")
   -- `SELECTOR_NAMES = ("latent_mse",)`, `CONTROL_SELECTOR_NAMES = ("oracle",)` -- so a real
   stored bundle produced under a probe selector (`probe_state`, `probe_threshold`,
   `probe_rowspace`, `probe_residual`) or `random_subspace` is *correctly* refused by
   `EvaluationContract.validate()`, not a bug this test papers over. This test pins the exact
   split empirically found against the real run (32 accepted under this port's supported
   selector scope, 31 rejected, every rejection naming exactly an out-of-scope selector and
   nothing else -- confirmed by running `validate_v3_bundle` over all 63 directories during this
   task's own research: zero rejections for any other reason, e.g. a schema or provenance
   mismatch), so a future regression in either direction (a bundle that should validate no longer
   does, or a probe-selector bundle silently starts passing) fails loudly here.

2. `test_import_v3_artifact_...`: three of the accepted bundles above -- one per supported mode
   (`closed_loop`, `fixed_pool`, `control`) -- imported into a fresh `ArtifactStore` and read back
   bitwise against the origin's own `.npz` arrays, with `meta.contract` and `meta.imported_from`
   (spec.md "Import of v3 artifacts": "the imported arrays read back bitwise with `meta.contract`
   and `meta.imported_from`"), including after reopening the store from disk (`store.py`'s own
   memory-first/disk-second contract, decision 3: `get` never returns a loader's view).

3. `test_closed_loop_smoke_...`: ten closed-loop episodes on the source run itself, under
   `configs/mpc_eval_v3.yaml`'s own contract (`WMDX_LEGACY_REPO`, frozen at `2e5abcb`) with
   `task.episodes` overridden to 10 (task 6.1's own wording) -- every other planner/task field
   copied verbatim (`horizon=5, num_samples=300, n_steps=10, topk=30, var_scale=1.0,
   receding_horizon=1, warm_start=true, cost=latent_mse, open_loop=false`; `goal_offset=24,
   eval_budget=100, min_block_displacement=20.0`; `seed=0`). The real `LewmModel` this run
   trained (`load_lewm_run`), the real `PushTAdapter` `worlds.py::WorldSpec.from_manifest`
   derives from the dataset's own manifest (`env_id="swm/PushT-v1"`, no `env_kwargs`: this is the
   unmodified "weak" collection), and the real `pusht_weak_10k_64_swm__PushT-v1.lance` dataset's
   `test` split. `model.action_scaler` is set from `action_stats` over the *train* split, tiled
   by `frameskip` (`core/data/windows.py::action_stats`; the same derivation
   `test_artifacts_reference.py`'s own module docstring already documents in full for the
   rollout reference: the origin trained on raw per-step action statistics z-scored and
   *then* concatenated across one frameskip window, arithmetically identical to z-scoring the
   already-concatenated window with the same two stats repeated once per frameskip chunk) --
   without it, `LewmModel.predict`'s action embedding sees an action scale the model never
   trained on, which would not produce a wrong-but-plausible plan so much as make the whole
   exercise meaningless. `select_goal_windows(..., split="test", stride=5, rng=default_rng(0))`
   is confirmed (this task's own research) to select exactly ten windows at these parameters --
   pinned as a precondition, not a coincidence relied on silently.

   The produced `Artifact` is validated the same way `test_producer.py`'s own structural
   assertions validate any `closed_loop`-mode artifact (design.md names no separate "plans
   artifact validator" beyond `EvaluationContract.validate()`, already checked, and
   `legacy.py::validate_v3_bundle`, which reads the *origin's* disk format -- a different array
   schema from `produce_plans`'s own namespaced `episodes.*`/`adaptive.*` arrays, module
   docstring; `producer.py`'s own module docstring: "the artifact is the origin's v3 bundle minus
   frames"): `meta.contract` equals the ten-episode contract, every `episodes.*`/`adaptive.*`
   array is present, correctly shaped and finite, no `fixed_pool.*` or pixel/frame array is
   stored, and exactly one audited replan lands per episode. The success count is printed and
   recorded in `progress.md` (task 6.2), never compared (proposal.md "Verification": "the
   success count is recorded, not compared" -- a real, once-trained checkpoint's closed-loop
   success rate on ten screened goals is not a number this test pins as a pass/fail bar).

`slow` and skipped outright (`pytest.skip` in the module-scoped `legacy_outputs` fixture, not
just the marker) when `WMDX_LEGACY_OUTPUTS` is unset, the same convention `test_data_reference.py`,
`test_lewm_reference.py`, `test_pusht_reference.py` and `test_runs.py` already use, so CI --
which never sets it -- never touches the stored outputs tree.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.plans.contracts import (
    CONTROL_SELECTOR_NAMES,
    SELECTOR_NAMES,
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.cost import LatentMSECost, SimulatorCost
from worldmodel_dx.core.artifacts.plans.goals import select_goal_windows
from worldmodel_dx.core.artifacts.plans.legacy import import_v3_artifact, validate_v3_bundle
from worldmodel_dx.core.artifacts.plans.policy import Planner
from worldmodel_dx.core.artifacts.plans.producer import output_schema, produce_plans
from worldmodel_dx.core.artifacts.plans.solver import BoundedCEMSolver
from worldmodel_dx.core.artifacts.plans.worlds import WorldSpec, build_adapter
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec, load_composition
from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run, resolve_checkpoint

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_DATASET_RELPATH = Path("data") / "pusht_weak_10k_64_swm__PushT-v1.lance"
_MPC_RELPATH = Path("mpc")

_IMAGE_SIZE = 64
_FRAMESKIP = 5
_SEED = 0

# Empirically found against the real run (module docstring, group 1): every one of the 63
# `mpc/v3-*` directories validates or is rejected for exactly one documented reason.
_N_V3_DIRECTORIES = 63
_N_ACCEPTED = 32
_N_REJECTED = 31

# One accepted bundle per supported mode (module docstring, group 2), chosen for their small
# two-episode budgets so the bitwise comparison stays fast.
_IMPORT_DIRS = {
    "closed_loop": "v3-20260822-mpc-v3-smoke-clean-smoke-1e49c8e6d18ce36b867d",
    "fixed_pool": "v3-20260822-mpc-v3-smoke-clean-smoke-a2a382c5f119939aba76",
    "control": "v3-20260822-mpc-v3-control-smoke-crn-latent_mse",
}

# `configs/mpc_eval_v3.yaml` (`WMDX_LEGACY_REPO`, frozen at `2e5abcb`), `task.episodes`
# overridden to 10 (module docstring, group 3; task 6.1's own wording) -- every other field
# copied verbatim.
_SPLIT = "test"
_STRIDE = 5
_SMOKE_EPISODES = 10
_GOAL_OFFSET = 24
_EVAL_BUDGET = 100
_MIN_BLOCK_DISPLACEMENT = 20.0
_HORIZON = 5
_NUM_SAMPLES = 300
_N_STEPS = 10
_TOPK = 30
_VAR_SCALE = 1.0
_RECEDING_HORIZON = 1


@pytest.fixture(scope="module")
def legacy_outputs() -> Path:
    """`WMDX_LEGACY_OUTPUTS`; skips every test in this module (not just the marker) when the
    variable is unset, so CI never touches the stored outputs tree (module docstring)."""
    value = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not value:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(value)


def _resolve_device() -> torch.device:
    """MPS when available, else CPU (the same convention `test_artifacts_reference.py` and
    `test_lewm_reference.py` use)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mpc_eval_v3_contract(*, episodes: int) -> EvaluationContract:
    """`configs/mpc_eval_v3.yaml`'s own contract, `task.episodes` overridden (module
    docstring, group 3)."""
    planner = PlannerContract(
        horizon=_HORIZON,
        num_samples=_NUM_SAMPLES,
        n_steps=_N_STEPS,
        topk=_TOPK,
        var_scale=_VAR_SCALE,
        receding_horizon=_RECEDING_HORIZON,
        warm_start=True,
        cost="latent_mse",
        open_loop=False,
    )
    task = TaskContract(
        episodes=episodes,
        goal_offset=_GOAL_OFFSET,
        eval_budget=_EVAL_BUDGET,
        min_block_displacement=_MIN_BLOCK_DISPLACEMENT,
    )
    contract = EvaluationContract(
        protocol="v3",
        mode="closed_loop",
        selector="latent_mse",
        seed=_SEED,
        planner=planner,
        task=task,
    )
    contract.validate()
    return contract


# ================================================================================================
# 1. validate_v3_bundle over every stored v3 directory of the source run.
# ================================================================================================


@pytest.mark.slow
def test_validate_v3_bundle_accepts_every_directory_the_supported_selector_scope_covers(
    legacy_outputs: Path,
) -> None:
    """spec.md "Import of v3 artifacts": every `mpc/v3-*` directory of the source run is
    validated; a rejection is accepted only when it is exactly the documented selector-scope
    gap (module docstring, group 1) -- any other failure (schema, provenance, array shape) is
    a real regression this test must catch, not silently absorb."""
    run_dir = legacy_outputs / "train" / _RUN_ID
    directories = sorted((run_dir / _MPC_RELPATH).glob("v3-*"))
    assert len(directories) == _N_V3_DIRECTORIES, (
        f"expected {_N_V3_DIRECTORIES} v3-* directories under {run_dir / _MPC_RELPATH}, "
        f"found {len(directories)}"
    )

    supported_selectors = frozenset(SELECTOR_NAMES) | frozenset(CONTROL_SELECTOR_NAMES)
    accepted: list[str] = []
    rejected: list[tuple[str, str, str]] = []  # (name, selector, message)

    for directory in directories:
        try:
            bundle = validate_v3_bundle(directory)
        except ValueError as exc:
            metrics = json.loads((directory / "metrics.json").read_text())
            selector = metrics["contract"]["selector"]
            rejected.append((directory.name, selector, str(exc)))
            continue
        accepted.append(directory.name)
        # A directory that validated must genuinely be in scope, not an accident.
        assert bundle.contract.selector in supported_selectors, directory.name

    unexplained = [
        (name, selector, message)
        for name, selector, message in rejected
        if selector in supported_selectors or "Unsupported terminal selector" not in message
    ]
    assert not unexplained, (
        f"{len(unexplained)} directory(ies) rejected for a reason other than an out-of-scope "
        f"selector: {unexplained}"
    )

    print(
        f"v3 bundle validation: {len(accepted)}/{len(directories)} accepted "
        f"(supported selector scope {sorted(supported_selectors)}), "
        f"{len(rejected)} rejected for an out-of-scope selector "
        f"({sorted({selector for _, selector, _ in rejected})})"
    )
    assert len(accepted) == _N_ACCEPTED
    assert len(rejected) == _N_REJECTED


# ================================================================================================
# 2. import_v3_artifact: one accepted bundle per supported mode, bitwise round trip.
# ================================================================================================


def _bitwise_compare(artifact_arrays: dict[str, np.ndarray], prefix: str, npz_path: Path) -> None:
    with np.load(npz_path) as npz:
        for name in npz.files:
            if name == "schema_version":
                continue
            np.testing.assert_array_equal(
                artifact_arrays[f"{prefix}.{name}"], npz[name], err_msg=name
            )


@pytest.mark.slow
@pytest.mark.parametrize("mode", sorted(_IMPORT_DIRS))
def test_import_v3_artifact_reads_back_one_real_bundle_per_mode_bitwise(
    legacy_outputs: Path, tmp_path: Path, mode: str
) -> None:
    """spec.md "Import of v3 artifacts": "the imported arrays read back bitwise with
    `meta.contract` and `meta.imported_from`" -- one real, accepted bundle per supported mode
    (module docstring, group 2)."""
    directory = legacy_outputs / "train" / _RUN_ID / _MPC_RELPATH / _IMPORT_DIRS[mode]
    bundle = validate_v3_bundle(directory)
    assert bundle.contract.mode == mode

    store = ArtifactStore(tmp_path / "store")
    artifact = import_v3_artifact(directory, store)

    assert artifact.meta["contract"] == bundle.contract.to_dict()
    assert artifact.meta["imported_from"] == str(directory)

    if bundle.episode_arrays is not None:
        _bitwise_compare(artifact.arrays, "episodes", directory / "episodes.npz")
    if bundle.adaptive_arrays is not None:
        _bitwise_compare(artifact.arrays, "adaptive", directory / "adaptive_candidates.npz")
    if bundle.fixed_pool_arrays is not None:
        _bitwise_compare(artifact.arrays, "fixed_pool", directory / "fixed_pool.npz")

    # Reads back bitwise from a *fresh* store instance too (`store.py` decision 3: `get` never
    # returns a loader's view), not merely the in-memory object `import_v3_artifact` returned.
    reopened = ArtifactStore(tmp_path / "store")
    reread = reopened.get(artifact.hash)
    assert reread is not None
    assert reread.meta["contract"] == bundle.contract.to_dict()
    assert reread.meta["imported_from"] == str(directory)
    if bundle.episode_arrays is not None:
        _bitwise_compare(reread.arrays, "episodes", directory / "episodes.npz")
    if bundle.adaptive_arrays is not None:
        _bitwise_compare(reread.arrays, "adaptive", directory / "adaptive_candidates.npz")
    if bundle.fixed_pool_arrays is not None:
        _bitwise_compare(reread.arrays, "fixed_pool", directory / "fixed_pool.npz")


# ================================================================================================
# 3. Ten-episode closed-loop smoke on the source run under `configs/mpc_eval_v3.yaml`'s contract.
# ================================================================================================


@pytest.mark.slow
def test_closed_loop_smoke_runs_ten_episodes_under_the_mpc_eval_v3_contract(
    legacy_outputs: Path, tmp_path: Path
) -> None:
    """spec.md "Smoke on the source cell": ten closed-loop episodes on the source run under
    `configs/mpc_eval_v3.yaml`'s contract (`task.episodes` overridden to 10); the produced
    artifact validates (module docstring, group 3) and the success count is printed, never
    compared (proposal.md "Verification")."""
    dataset_path = legacy_outputs / _DATASET_RELPATH
    run_dir = legacy_outputs / "train" / _RUN_ID

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))], num_steps=4, frameskip=_FRAMESKIP
    )
    dataset = load_composition(spec)
    manifest = dataset.sources[0].manifest

    world_spec = WorldSpec.from_manifest(manifest)
    assert world_spec.env_id == "swm/PushT-v1"
    adapter = build_adapter(world_spec, render_size=_IMAGE_SIZE, frameskip=_FRAMESKIP)
    adapter.reset(seed=_SEED)

    device = _resolve_device()
    model = load_lewm_run(run_dir, device=str(device))
    mean, std = action_stats(dataset, spec)
    model.action_scaler = (
        mean.repeat(1, _FRAMESKIP).to(device),
        std.repeat(1, _FRAMESKIP).to(device),
    )

    contract = _mpc_eval_v3_contract(episodes=_SMOKE_EPISODES)

    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split=_SPLIT,
        stride=_STRIDE,
        rng=np.random.default_rng(_SEED),
    )
    assert len(windows) == _SMOKE_EPISODES, (
        f"expected {_SMOKE_EPISODES} screened goal windows at stride={_STRIDE}, got {len(windows)}"
    )

    cost = LatentMSECost(model, history=model.history, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=_FRAMESKIP)
    solver = BoundedCEMSolver(
        cost,
        action_low=np.array([-1.0, -1.0], dtype=np.float32),
        action_high=np.array([1.0, 1.0], dtype=np.float32),
        action_scaler=None,
        num_samples=contract.planner.num_samples,
        n_steps=contract.planner.n_steps,
        topk=contract.planner.topk,
        var_scale=contract.planner.var_scale,
        seed=contract.seed,
        device=str(device),
    )
    solver.configure(
        action_space=Box(-1.0, 1.0, shape=(1, adapter.action_dim), dtype=np.float32),
        n_envs=1,
        config=PlanConfig(
            horizon=contract.planner.horizon,
            receding_horizon=contract.planner.receding_horizon,
            action_block=_FRAMESKIP,
        ),
    )
    planner = Planner(
        solver,
        horizon=contract.planner.horizon,
        receding_horizon=contract.planner.receding_horizon,
        warm_start=contract.planner.warm_start,
        action_block=_FRAMESKIP,
    )

    store = ArtifactStore(tmp_path / "store")
    model_identity: dict[str, Any] = {
        "run_id": _RUN_ID,
        "checkpoint": str(resolve_checkpoint(run_dir)),
    }

    with torch.no_grad():
        artifact = produce_plans(
            store,
            model,
            model_identity,
            dataset,
            spec,
            adapter,
            windows,
            contract=contract,
            screening_stride=_STRIDE,
            planner=planner,
            cost=cost,
            oracle=oracle,
        )

    # "the artifact passes the validator" (spec.md "Smoke on the source cell"): the same
    # structural checks `test_producer.py` pins for any `closed_loop`-mode artifact (module
    # docstring) -- `meta.contract`, array presence/shape/finiteness, no stray array group.
    # The array set is checked against the producer's own `output_schema` (design decision 1)
    # so a rename of a producer array leaves this test unable to go stale silently.
    schema = output_schema(mode="closed_loop", selector=contract.selector)
    assert set(artifact.arrays) == set(schema.names)
    assert artifact.meta["contract"] == contract.to_dict()
    n_episodes = len(windows)
    episode_ids = artifact.arrays["episodes.episode_ids"]
    assert episode_ids.tolist() == [w.episode for w in windows]
    state_dim = len(adapter.state_layout)
    for field in ("initial_states", "goal_states", "final_states", "best_states"):
        values = artifact.arrays[f"episodes.{field}"]
        assert values.shape == (n_episodes, state_dim), field
        assert np.all(np.isfinite(values)), field
    assert artifact.arrays["episodes.official_success"].dtype == np.bool_
    assert artifact.arrays["episodes.final_success"].dtype == np.bool_
    assert artifact.arrays["episodes.official_success"].shape == (n_episodes,)
    lengths = artifact.arrays["episodes.executed_action_lengths"]
    assert lengths.shape == (n_episodes,)
    assert np.all(lengths >= 1) and np.all(lengths <= contract.task.eval_budget)
    assert artifact.arrays["episodes.executed_actions"].shape[0] == n_episodes
    assert artifact.arrays["episodes.best_steps"].shape == (n_episodes,)

    assert artifact.arrays["adaptive.episode_ids"].tolist() == episode_ids.tolist()
    assert artifact.arrays["adaptive.replan_indices"].tolist() == [0] * n_episodes
    assert artifact.arrays["adaptive.selector_costs"].shape == (n_episodes, _NUM_SAMPLES)
    assert artifact.arrays["adaptive.final_costs"].shape == (n_episodes, _NUM_SAMPLES)
    assert artifact.arrays["adaptive.best_costs"].shape == (n_episodes, _NUM_SAMPLES)
    assert np.all(np.isfinite(artifact.arrays["adaptive.selector_costs"]))
    assert np.all(np.isfinite(artifact.arrays["adaptive.final_costs"]))
    assert np.all(np.isfinite(artifact.arrays["adaptive.best_costs"]))

    # decision 4: "the artifact is the origin's v3 bundle minus frames" -- no `fixed_pool.*`
    # or pixel/frame array; the schema equality above already forbids either, kept explicit here.
    assert not any(key.startswith("fixed_pool.") for key in artifact.arrays)
    assert not any("pixel" in key or "frame" in key for key in artifact.arrays)

    success_count = int(artifact.arrays["episodes.official_success"].sum())
    print(
        f"closed-loop smoke (run_id={_RUN_ID}, episodes={n_episodes}, "
        f"eval_budget={contract.task.eval_budget}): {success_count}/{n_episodes} episodes "
        'reached official success (recorded, not compared -- proposal.md "Verification")'
    )
    assert 0 <= success_count <= n_episodes
