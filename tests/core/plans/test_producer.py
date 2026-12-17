"""Tests for the plans producer (design "Contracts": producer.py; decisions 4, 5; spec.md
"Contract validation and identity"). Task 5.1's own wording: "artifact arrays and
`meta.contract`, identity changes with the contract, reuse through the store".

design.md names only `PLANS_REQUIRES = frozenset({"Encodes", "Predicts"})` and
`produce_plans(...) -> Artifact` for `producer.py` -- the ellipsis is deliberate (every other
symbol in that section spells its parameters out in full); this file fixes a concrete, minimal
`produce_plans` surface, empirically exercised against the already-implemented pieces this
producer wraps (`contracts.py`, `goals.py`, `worlds.py`, `solver.py`, `cost.py`, `episodes.py`,
`policy.py`, `execution.py` -- tasks 2.2, 3.2, 4.2, all green), the same way `test_execution.py`
fixed a concrete surface for `execution.py`'s own new symbols (task 4.1):

    produce_plans(
        store, model, model_identity, dataset, spec, adapter, windows, *,
        contract, screening_stride, planner=None, cost=None, oracle=None, solver=None,
        action_low=None, action_high=None,
    ) -> Artifact

`model`/`model_identity` are checked against `PLANS_REQUIRES` before anything else is touched.
`dataset`/`spec` feed `identity.py::dataset_identity_of` exactly as `produce_rollouts`
already does; `contract.to_dict()` is the third identity input decision 5 names alongside
`model`/`dataset` (`artifact_id("plans", 1, {model, dataset, contract, mode, selector, seed})`).

`contract.mode` dispatches which of the three already-implemented run paths does the actual
work, storing only the array group the origin's own `validate_evaluation_bundle` (`jepa_interp.
mpc.artifacts` at `2e5abcb`) allows for that mode -- exclusive, not additive, read directly off
that origin function during this task's own research:

- `"closed_loop"`: `execution.py::ClosedLoopEvaluator(adapter, planner, cost, oracle,
  contract=contract).run(dataset, windows)` -> `episodes.*` and `adaptive.*` arrays only, no
  `fixed_pool.*` (origin: `"closed_loop requires episodes and adaptive candidates only"`).
- `"fixed_pool"`: `execution.py::run_fixed_pool` -> `fixed_pool.*` arrays only, no `episodes.*`/
  `adaptive.*` (origin: `"fixed_pool requires exactly one fixed_pool payload"`).
- `"control"` is not exercised here: task 4.1's own CRN tests already proved `run_control`'s
  determinism at the function level, and design.md's producer.py "Contracts" line names only
  `episodes.*`/`adaptive.*`/`fixed_pool.*` for the array groups, with no fourth `control.*`
  prefix -- which of the three a control-mode run reuses is a call left to task 5.2, not
  fixed here.

`adaptive.*`/`fixed_pool.*` originally shipped only a narrow slice of what design decision 4
lists as the origin's own `adaptive` richness ("candidate actions, selector costs, top-k, true
final and best costs, official and final success per candidate") -- task 4.2's own
`ClosedLoopEvaluator._audit_replan` returned only `{n_candidates, selector_costs, true_costs}`
per audited replan. `port-planning-instruments` task 4.5 (design decision 10) widened both
groups to the origin's own full audit payload (`mpc/evaluation.py::_adaptive_payload`/
`_fixed_payload` at `2e5abcb`) so a native artifact and an imported v3 bundle
(`legacy.py::import_v3_artifact`) expose the same array names -- `adaptive.*` below is
`episode_ids`, `replan_indices`, `candidate_ids`, `actions`, `selector_costs`, `topk_indices`,
`final_costs`, `best_costs`, `official_success`, `final_success`, `refined_mean_final_cost`
and `refined_mean_final_success`; `fixed_pool.*` is `episode_ids`, `candidate_ids`, `actions`,
`task_final_costs`, `official_success`, `final_success` and, per selector,
`<selector>_predicted_costs`/`<selector>_real_costs`. `true_costs` (task 4.2's own key,
kept only in `execution.py::ClosedLoopEvaluator._audit_replan`'s in-memory capture dict for
`test_execution.py`'s own known-answer test) is never one of the stored `adaptive.*` arrays.

Every real run below uses much smaller planner numbers than `test_execution.py`'s
known-answer test (`_NUM_SAMPLES = 8`, `_N_STEPS = 1`, `_HORIZON = 3`, `_EVAL_BUDGET = 6`):
this file never asserts a solve *succeeded*, only that the artifact's own bookkeeping is
correct, so a fast, possibly-unsolved closed loop is exactly as good a fixture as a slow,
carefully-tuned one -- the screening parameters (`_GOAL_OFFSET`, `_STRIDE`,
`_MIN_BLOCK_DISPLACEMENT`) are still `test_execution.py`'s own proven values, so
`select_goal_windows` keeps returning a reliable, non-empty pool.

Task 5.1's red phase: `producer.py` is still the docstring-only stub task 1.2 wrote, so every
import below fails with `ImportError`. Task 5.2 implements `producer.py` against these tests.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.plans import producer as producer_module
from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.cost import LatentMSECost, SimulatorCost
from worldmodel_dx.core.artifacts.plans.goals import GoalWindow, select_goal_windows
from worldmodel_dx.core.artifacts.plans.policy import Planner
from worldmodel_dx.core.artifacts.plans.producer import PLANS_REQUIRES, produce_plans
from worldmodel_dx.core.artifacts.plans.solver import BoundedCEMSolver
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.world import PushWorld

_DATASET_UID = "producer-fixture-uid"
_SPLIT_SALT = "producer-fixture-salt"
_WORLD_CONFIG = SyntheticConfig()
_MODEL_CONFIG = SyntheticConfig(history=1)  # design "Risks": the origin's own history_len: 1
_MODEL_IDENTITY = {"preset": "perfect", "seed": 0}

# Screening parameters: test_execution.py's own proven values (module docstring) -- the pool
# `select_goal_windows` returns from these is already known non-empty and reliable.
_GOAL_OFFSET = 5
_MIN_BLOCK_DISPLACEMENT = 0.02
_STRIDE = 3
_SEED = 0

# Planner numbers: deliberately small and fast (module docstring) -- no test below depends on
# these actually solving anything.
_EVAL_BUDGET = 6
_NUM_SAMPLES = 8
_N_STEPS = 1
_HORIZON = 3
_TOPK = 2
_VAR_SCALE = 1.0


def _composition(
    dataset: SyntheticDataset,
) -> tuple[CombinedDataset, DatasetManifest, CompositionSpec]:
    """One-source composition over `dataset` (the same pattern `test_execution.py::_composition`
    and `tests/core/test_producers.py::_composition` use), plus the `CompositionSpec`
    `identity.py::dataset_identity_of` needs (`produce_rollouts`'s own pattern)."""
    source = SyntheticSource(dataset, dataset_uid=_DATASET_UID, name="producer-fixture")
    manifest = DatasetManifest(
        dataset_id="producer-fixture",
        content_hash="sha256:0",
        dataset_uid=_DATASET_UID,
        env_id="synthetic/PushWorld-v1",
        n_episodes=len(source.lengths),
        split_salt=_SPLIT_SALT,
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("producer-fixture", "all")])
    return combined, manifest, spec


def _contract(
    *, mode: str, selector: str, episodes: int, horizon: int = _HORIZON
) -> EvaluationContract:
    planner = PlannerContract(
        horizon=horizon,
        num_samples=_NUM_SAMPLES,
        n_steps=_N_STEPS,
        topk=_TOPK,
        var_scale=_VAR_SCALE,
        receding_horizon=1,
        warm_start=True,
        cost=selector,
        open_loop=False,
    )
    task = TaskContract(
        episodes=episodes,
        goal_offset=_GOAL_OFFSET,
        eval_budget=_EVAL_BUDGET,
        min_block_displacement=_MIN_BLOCK_DISPLACEMENT,
    )
    contract = EvaluationContract(
        protocol="v3", mode=mode, selector=selector, seed=_SEED, planner=planner, task=task
    )
    contract.validate()
    return contract


def _adapter() -> SyntheticWorldAdapter:
    return SyntheticWorldAdapter(PushWorld(_WORLD_CONFIG))


def _perfect_model() -> SyntheticModelAdapter:
    return SyntheticModelAdapter(SyntheticModel.from_preset("perfect", _MODEL_CONFIG, seed=0))


def _configured_solver(
    model, *, contract: EvaluationContract, n_steps: int | None = None
) -> BoundedCEMSolver:
    """A `BoundedCEMSolver` wired to `model` and `contract.planner` (`test_execution.py`'s own
    helper, copied here: the synthetic world has no frameskip to fold, `action_block=1`)."""
    solver = BoundedCEMSolver(
        model,
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed], dtype=np.float32),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed], dtype=np.float32),
        action_scaler=None,
        num_samples=contract.planner.num_samples,
        n_steps=contract.planner.n_steps if n_steps is None else n_steps,
        topk=contract.planner.topk,
        var_scale=contract.planner.var_scale,
        seed=contract.seed,
    )
    solver.configure(
        action_space=Box(
            -_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed, shape=(1, 2), dtype=np.float32
        ),
        n_envs=1,
        config=PlanConfig(
            horizon=contract.planner.horizon,
            receding_horizon=contract.planner.receding_horizon,
            action_block=1,
        ),
    )
    return solver


def _planner(solver: BoundedCEMSolver, *, contract: EvaluationContract) -> Planner:
    return Planner(
        solver,
        horizon=contract.planner.horizon,
        receding_horizon=contract.planner.receding_horizon,
        warm_start=contract.planner.warm_start,
        action_block=1,
    )


def _screen(
    dataset: CombinedDataset, manifest: DatasetManifest, adapter, *, contract: EvaluationContract
) -> list[GoalWindow]:
    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="train",
        stride=_STRIDE,
        rng=np.random.default_rng(_SEED),
    )
    assert windows, "the fixture's proven screening parameters (module docstring) yielded none"
    assert type(windows).__name__ == "GoalSelectionResult"
    return windows


class _EncodeOnlyModel:
    """A model declaring only `Encodes` (`tests/core/test_producers.py::_EncodeOnlyModel`,
    copied here): no `predict` method at all, so `isinstance(self, Predicts)` is structurally
    `False` -- exactly what `produce_plans` must refuse before it ever touches `adapter`."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        batch, length = pixels.shape[:2]
        return torch.zeros(batch, length, 6)


# ================================================================================================
# PLANS_REQUIRES and the capability guard (module docstring: checked before `adapter` is ever
# touched -- `adapter=None` below makes an out-of-order check observable, not just assumed).
# ================================================================================================


def test_plans_requires_matches_the_design() -> None:
    """design "Contracts": `PLANS_REQUIRES = frozenset({"Encodes", "Predicts"})`, verbatim."""
    assert PLANS_REQUIRES == frozenset({"Encodes", "Predicts"})


def test_produce_plans_requires_explicit_screening_stride(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    dataset, _manifest, spec = _composition(synthetic_dataset)
    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=1)

    with pytest.raises(TypeError, match="screening_stride"):
        produce_plans(
            ArtifactStore(tmp_path),
            _perfect_model(),
            _MODEL_IDENTITY,
            dataset,
            spec,
            _adapter(),
            (),
            contract=contract,
        )


def test_produce_plans_refuses_a_model_without_predicts(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    dataset, _manifest, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=1)

    with pytest.raises(TypeError, match="Predicts"):
        produce_plans(
            store,
            _EncodeOnlyModel(),
            {"preset": "encode-only"},
            dataset,
            spec,
            None,  # adapter: never reached if the capability check runs first (module docstring)
            (),
            contract=contract,
            screening_stride=_STRIDE,
        )


# ================================================================================================
# closed_loop: episodes.* and adaptive.* arrays, meta.contract, identity changes with the
# contract (spec.md "Contract validation and identity", scenario "Contract in the artifact").
# ================================================================================================


def _closed_loop_run(
    synthetic_dataset: SyntheticDataset, store: ArtifactStore, *, horizon: int = _HORIZON
):
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=2, horizon=horizon)
    windows = _screen(dataset, manifest, adapter, contract=contract)[: contract.task.episodes]

    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    solver = _configured_solver(cost, contract=contract)
    planner = _planner(solver, contract=contract)

    artifact = produce_plans(
        store,
        model,
        _MODEL_IDENTITY,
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
    return artifact, contract, windows


def test_produce_plans_stores_arrays_with_meta_contract_and_changing_horizon_changes_the_hash(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "Contract in the artifact": "meta.contract equals the contract and changing
    `horizon` changes the hash"."""
    store = ArtifactStore(tmp_path)
    artifact, contract, windows = _closed_loop_run(synthetic_dataset, store, horizon=_HORIZON)
    n_episodes = len(windows)

    assert artifact.meta["contract"] == contract.to_dict()
    assert artifact.meta["screening"] == windows.to_dict()
    adapter = _adapter()
    assert artifact.meta["state_layout"] == list(adapter.state_layout)
    assert artifact.meta["state_kinds"] == list(adapter.state_kinds)
    assert artifact.meta["criterion"] == {
        "id": f"{adapter.env_id}:criterion_distance",
        "units": "success_thresholds",
        "threshold": 1.0,
        "comparison_operator": "<",
        "success_relation": "criterion_distance < 1.0",
    }
    assert (
        artifact.meta["inputs"]["comparison_record"]["world"]["simulation_semantics"]
        == (artifact.meta["simulation_semantics"])
    )

    # decision 4: "the artifact is the origin's v3 bundle, minus frames" -- no rendered pixels
    # are ever stored, an instrument re-renders through `EnvAdapter.render_from_state`.
    assert not any("pixel" in key or "frame" in key for key in artifact.arrays)

    episode_ids = artifact.arrays["episodes.episode_ids"]
    assert episode_ids.tolist() == [w.episode for w in windows]
    state_dim = artifact.arrays["episodes.initial_states"].shape[-1]
    for field in ("initial_states", "goal_states", "final_states", "best_states"):
        values = artifact.arrays[f"episodes.{field}"]
        assert values.shape == (n_episodes, state_dim)
        assert np.all(np.isfinite(values))
    assert artifact.arrays["episodes.official_success"].dtype == np.bool_
    assert artifact.arrays["episodes.final_success"].dtype == np.bool_
    assert artifact.arrays["episodes.official_success"].shape == (n_episodes,)
    lengths = artifact.arrays["episodes.executed_action_lengths"]
    assert lengths.shape == (n_episodes,)
    assert np.all(lengths >= 1) and np.all(lengths <= _EVAL_BUDGET)
    assert artifact.arrays["episodes.executed_actions"].shape[0] == n_episodes
    assert artifact.arrays["episodes.best_steps"].shape == (n_episodes,)
    for field in (
        "initial_criterion_distances",
        "best_criterion_distances",
        "final_criterion_distances",
    ):
        distances = artifact.arrays[f"episodes.{field}"]
        assert distances.shape == (n_episodes,)
        assert np.all(np.isfinite(distances))
        assert np.all(distances >= 0)
    np.testing.assert_allclose(
        artifact.arrays["episodes.initial_criterion_distances"],
        [
            adapter.criterion_distance(state, goal)
            for state, goal in zip(
                artifact.arrays["episodes.initial_states"],
                artifact.arrays["episodes.goal_states"],
                strict=True,
            )
        ],
    )
    np.testing.assert_allclose(
        artifact.arrays["episodes.best_criterion_distances"],
        [
            adapter.criterion_distance(state, goal)
            for state, goal in zip(
                artifact.arrays["episodes.best_states"],
                artifact.arrays["episodes.goal_states"],
                strict=True,
            )
        ],
    )
    np.testing.assert_allclose(
        artifact.arrays["episodes.final_criterion_distances"],
        [
            adapter.criterion_distance(state, goal)
            for state, goal in zip(
                artifact.arrays["episodes.final_states"],
                artifact.arrays["episodes.goal_states"],
                strict=True,
            )
        ],
    )

    # adaptive.*: one audited replan per episode, the origin's own full audit group (module
    # docstring, design decision 10).
    assert artifact.arrays["adaptive.episode_ids"].tolist() == episode_ids.tolist()
    assert artifact.arrays["adaptive.replan_indices"].tolist() == [0] * n_episodes
    assert artifact.arrays["adaptive.selector_costs"].shape == (n_episodes, _NUM_SAMPLES)
    assert artifact.arrays["adaptive.candidate_ids"].shape == (n_episodes, _NUM_SAMPLES)
    assert artifact.arrays["adaptive.actions"].shape[:2] == (n_episodes, _NUM_SAMPLES)
    assert artifact.arrays["adaptive.topk_indices"].shape == (n_episodes, _TOPK)
    for field in ("final_costs", "best_costs"):
        values = artifact.arrays[f"adaptive.{field}"]
        assert values.shape == (n_episodes, _NUM_SAMPLES)
        assert np.all(np.isfinite(values))
    for field in ("official_success", "final_success"):
        values = artifact.arrays[f"adaptive.{field}"]
        assert values.shape == (n_episodes, _NUM_SAMPLES)
        assert values.dtype == np.bool_
    assert artifact.arrays["adaptive.refined_mean_final_cost"].shape == (n_episodes,)
    assert artifact.arrays["adaptive.refined_mean_final_success"].dtype == np.bool_
    assert np.all(np.isfinite(artifact.arrays["adaptive.selector_costs"]))
    # `true_costs` is task 4.2's own in-memory capture key (module docstring), never persisted.
    assert "adaptive.true_costs" not in artifact.arrays

    # closed_loop stores episodes.*/adaptive.* only, never fixed_pool.* (module docstring: the
    # origin's own array-group exclusivity by mode).
    assert not any(key.startswith("fixed_pool.") for key in artifact.arrays)

    # spec.md "Contract in the artifact": a different `horizon` is a different artifact.
    other_store = ArtifactStore(tmp_path)
    other_artifact, other_contract, _other_windows = _closed_loop_run(
        synthetic_dataset, other_store, horizon=_HORIZON + 1
    )
    assert other_contract.planner.horizon != contract.planner.horizon
    assert other_artifact.hash != artifact.hash
    assert other_artifact.meta["contract"] == other_contract.to_dict()


def test_produce_plans_reused_through_the_store_returns_the_same_hash_and_bitwise_equal_arrays(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    store = ArtifactStore(tmp_path)
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=2)
    windows = _screen(dataset, manifest, adapter, contract=contract)[: contract.task.episodes]

    def _produce() -> object:
        model = _perfect_model()
        cost = LatentMSECost(model, history=1, action_scaler=None)
        oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
        solver = _configured_solver(cost, contract=contract)
        planner = _planner(solver, contract=contract)
        return produce_plans(
            store,
            model,
            _MODEL_IDENTITY,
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

    first = _produce()
    second = _produce()

    assert first.hash == second.hash
    assert first.path == second.path
    assert first.arrays.keys() == second.arrays.keys()
    for key, value in first.arrays.items():
        np.testing.assert_array_equal(value, second.arrays[key])


def test_produce_plans_identity_tracks_stride_tasks_goal_and_manifest_world(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=2)
    windows = _screen(dataset, manifest, adapter, contract=contract)[:2]
    model = _perfect_model()
    calls = 0

    def fake_produce(_adapter, _dataset, windows, **_kwargs):
        nonlocal calls
        calls += 1
        return {"value": np.array([len(windows)], dtype=np.int64)}, {}

    monkeypatch.setattr(producer_module, "_produce_closed_loop", fake_produce)
    store = ArtifactStore(tmp_path)
    base_source = dataset.sources[0]
    world = {
        "env_id": "synthetic/PushWorld-v1",
        "env_kwargs": {"max_speed": 0.04, "nested": {"left": 1, "right": 2}},
    }

    def dataset_with_world(env_id: str, env_kwargs: dict[str, object]) -> CombinedDataset:
        source_manifest = replace(
            base_source.manifest,
            env_id=env_id,
            collection_config={"env_kwargs": env_kwargs},
        )
        return CombinedDataset(
            [LoadedSource(base_source.dataset, source_manifest, base_source.selection)]
        )

    def produce(
        *,
        screening_stride: int,
        selected_windows=windows,
        selected_dataset: CombinedDataset | None = None,
    ):
        return produce_plans(
            store,
            model,
            _MODEL_IDENTITY,
            selected_dataset or dataset,
            spec,
            adapter,
            selected_windows,
            contract=contract,
            planner=object(),
            cost=object(),
            oracle=object(),
            screening_stride=screening_stride,
        )

    world_dataset = dataset_with_world(**world)
    forged_uids = replace(
        windows, selected_episode_uids=("forged:uid", *windows.selected_episode_uids[1:])
    )
    with pytest.raises(ValueError, match="selected episode UID"):
        produce(
            screening_stride=_STRIDE, selected_windows=forged_uids, selected_dataset=world_dataset
        )
    forged_cap = replace(windows, episode_cap=windows.episode_cap + 1)
    with pytest.raises(ValueError, match="episode_cap must match"):
        produce(
            screening_stride=_STRIDE, selected_windows=forged_cap, selected_dataset=world_dataset
        )
    assert calls == 0

    baseline = produce(screening_stride=_STRIDE, selected_dataset=world_dataset)
    assert produce(screening_stride=_STRIDE, selected_dataset=world_dataset).hash == baseline.hash
    assert calls == 1

    reordered_kwargs = {
        "env_kwargs": {"nested": {"right": 2, "left": 1}, "max_speed": 0.04},
        "env_id": "synthetic/PushWorld-v1",
    }
    assert (
        produce(
            screening_stride=_STRIDE,
            selected_dataset=dataset_with_world(**reordered_kwargs),
        ).hash
        == baseline.hash
    )
    assert calls == 1

    with pytest.raises(ValueError, match="match the immutable selection"):
        produce(screening_stride=_STRIDE + 1, selected_dataset=world_dataset)

    with pytest.raises(ValueError, match="fidelity"):
        produce(
            screening_stride=_STRIDE,
            selected_dataset=dataset_with_world("synthetic/OtherWorld-v1", world["env_kwargs"]),
        )
    assert calls == 1

    changed = [
        produce(
            screening_stride=_STRIDE,
            selected_windows=windows[::-1],
            selected_dataset=world_dataset,
        ),
        produce(
            screening_stride=_STRIDE,
            selected_windows=replace(
                windows, windows=(replace(windows[0], offset=windows[0].offset + 1), windows[1])
            ),
            selected_dataset=world_dataset,
        ),
        produce(
            screening_stride=_STRIDE,
            selected_dataset=dataset_with_world(
                world["env_id"], {"max_speed": 0.05, "nested": {"left": 1, "right": 2}}
            ),
        ),
    ]
    assert len({baseline.hash, *(artifact.hash for artifact in changed)}) == 4
    assert calls == 4
    inputs = baseline.meta["inputs"]
    assert inputs["screening"]["stride"] == _STRIDE
    assert inputs["screening"]["record"] == windows.to_dict()
    assert inputs["state_layout"] == list(adapter.state_layout)
    assert inputs["state_kinds"] == list(adapter.state_kinds)
    assert inputs["criterion"]["units"] == "success_thresholds"
    assert [task["episode_uid"] for task in inputs["screening"]["windows"]] == [
        dataset.episode_uids()[window.episode] for window in windows
    ]
    assert inputs["world"]["env_id"] == world["env_id"]
    assert inputs["world"]["env_kwargs"] == world["env_kwargs"]
    assert inputs["world"]["simulation_semantics"] == baseline.meta["simulation_semantics"]


# ================================================================================================
# fixed_pool: one window (module docstring: multi-window aggregation and its CRN semantics are
# already proven at the `run_fixed_pool` function level by test_execution.py, task 4.1; this
# test's own job is narrower -- confirm `produce_plans`'s mode dispatch stores `fixed_pool.*`
# arrays only).
# ================================================================================================


def test_produce_plans_fixed_pool_mode_stores_fixed_pool_arrays_only(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    store = ArtifactStore(tmp_path)
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="fixed_pool", selector="latent_mse", episodes=1)
    windows = _screen(dataset, manifest, adapter, contract=contract)[:1]

    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    solver = _configured_solver(cost, contract=contract, n_steps=1)

    artifact = produce_plans(
        store,
        model,
        _MODEL_IDENTITY,
        dataset,
        spec,
        adapter,
        windows,
        contract=contract,
        screening_stride=_STRIDE,
        solver=solver,
        oracle=oracle,
    )

    assert artifact.meta["contract"] == contract.to_dict()
    assert artifact.arrays["fixed_pool.episode_ids"].tolist() == [windows[0].episode]
    assert artifact.arrays["fixed_pool.candidate_ids"].shape == (1, _NUM_SAMPLES)
    assert artifact.arrays["fixed_pool.latent_mse_predicted_costs"].shape == (1, _NUM_SAMPLES)
    assert artifact.arrays["fixed_pool.latent_mse_real_costs"].shape == (1, _NUM_SAMPLES)
    assert artifact.arrays["fixed_pool.task_final_costs"].shape == (1, _NUM_SAMPLES)
    assert artifact.arrays["fixed_pool.official_success"].dtype == np.bool_
    assert artifact.arrays["fixed_pool.final_success"].dtype == np.bool_
    assert artifact.arrays["fixed_pool.actions"].shape[:2] == (1, _NUM_SAMPLES)
    assert np.all(np.isfinite(artifact.arrays["fixed_pool.latent_mse_predicted_costs"]))
    assert np.all(artifact.arrays["fixed_pool.latent_mse_predicted_costs"] >= 0)
    assert np.all(np.isfinite(artifact.arrays["fixed_pool.latent_mse_real_costs"]))
    assert np.all(artifact.arrays["fixed_pool.latent_mse_real_costs"] >= 0)
    assert np.all(np.isfinite(artifact.arrays["fixed_pool.task_final_costs"]))
    # `oracle_costs`/`selector_costs` are task 4.2's own pre-`port-planning-instruments` names
    # (module docstring, design decision 10): the origin's own names replace them.
    assert "fixed_pool.oracle_costs" not in artifact.arrays
    assert "fixed_pool.selector_costs" not in artifact.arrays
    assert not any(key.startswith("episodes.") for key in artifact.arrays)
    assert not any(key.startswith("adaptive.") for key in artifact.arrays)


def test_control_mode_records_distances_and_the_same_immutable_screening(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="control", selector="random", episodes=2)
    selection = _screen(dataset, manifest, adapter, contract=contract)[:2]
    artifact = produce_plans(
        ArtifactStore(tmp_path),
        _perfect_model(),
        _MODEL_IDENTITY,
        dataset,
        spec,
        adapter,
        selection,
        contract=contract,
        screening_stride=_STRIDE,
        action_low=np.array([-_WORLD_CONFIG.max_speed, -_WORLD_CONFIG.max_speed]),
        action_high=np.array([_WORLD_CONFIG.max_speed, _WORLD_CONFIG.max_speed]),
    )
    assert artifact.meta["screening"] == selection.to_dict()
    assert artifact.meta["state_layout"] == list(adapter.state_layout)
    assert artifact.meta["state_kinds"] == list(adapter.state_kinds)
    assert artifact.meta["simulation_semantics"]["env_id"] == adapter.env_id
    assert artifact.meta["criterion"]["units"] == "success_thresholds"
    np.testing.assert_allclose(
        artifact.arrays["episodes.initial_criterion_distances"],
        [
            adapter.criterion_distance(state, goal)
            for state, goal in zip(
                artifact.arrays["episodes.initial_states"],
                artifact.arrays["episodes.goal_states"],
                strict=True,
            )
        ],
    )
    np.testing.assert_allclose(
        artifact.arrays["episodes.best_criterion_distances"],
        [
            adapter.criterion_distance(state, goal)
            for state, goal in zip(
                artifact.arrays["episodes.best_states"],
                artifact.arrays["episodes.goal_states"],
                strict=True,
            )
        ],
    )
    np.testing.assert_allclose(
        artifact.arrays["episodes.final_criterion_distances"],
        [
            adapter.criterion_distance(state, goal)
            for state, goal in zip(
                artifact.arrays["episodes.final_states"],
                artifact.arrays["episodes.goal_states"],
                strict=True,
            )
        ],
    )
    for field in (
        "initial_criterion_distances",
        "best_criterion_distances",
        "final_criterion_distances",
    ):
        values = artifact.arrays[f"episodes.{field}"]
        assert values.shape == (len(selection),)
        assert np.all(np.isfinite(values))
        assert np.all(values >= 0)


def test_produce_plans_rejects_selection_cap_inconsistent_with_contract(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=2)
    selection = _screen(dataset, manifest, adapter, contract=contract)[:2]
    forged = replace(selection, episode_cap=selection.episode_cap + 1)
    monkeypatch.setattr(
        producer_module,
        "_produce_closed_loop",
        lambda *_args, **_kwargs: ({"value": np.array([0])}, {}),
    )

    with pytest.raises(ValueError, match="episode_cap must match"):
        produce_plans(
            ArtifactStore(tmp_path),
            _perfect_model(),
            _MODEL_IDENTITY,
            dataset,
            spec,
            adapter,
            forged,
            contract=contract,
            planner=object(),
            cost=object(),
            oracle=object(),
            screening_stride=_STRIDE,
        )


def test_produce_plans_rejects_unvisited_episodes_before_the_declared_cap(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    screening_contract = _contract(mode="closed_loop", selector="latent_mse", episodes=3)
    screened = _screen(dataset, manifest, adapter, contract=screening_contract)
    assert len(screened.windows) == 3
    assert screened.not_visited_due_to_episode_cap

    contract = _contract(mode="closed_loop", selector="latent_mse", episodes=4)
    forged = replace(screened, episode_cap=contract.task.episodes)
    monkeypatch.setattr(
        producer_module,
        "_produce_closed_loop",
        lambda *_args, **_kwargs: ({"value": np.array([0])}, {}),
    )

    with pytest.raises(ValueError, match="unvisited episodes require the selection cap"):
        produce_plans(
            ArtifactStore(tmp_path),
            _perfect_model(),
            _MODEL_IDENTITY,
            dataset,
            spec,
            adapter,
            forged,
            contract=contract,
            planner=object(),
            cost=object(),
            oracle=object(),
            screening_stride=_STRIDE,
        )
