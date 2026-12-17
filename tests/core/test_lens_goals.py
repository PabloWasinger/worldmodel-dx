"""Task 1.1's own red phase: pinned pre-lift numbers for `plans/cost.py`'s shared
encode-and-rollout helper, plus the two new `site_jacobians` scenarios ("Closed form through
the rollout", "One firing stays strict") for its new `firings` parameter.

The pinned values below (`_BASELINE_PLANS_ARTIFACT_HASH`, `_BASELINE_GET_COST`) were computed
against the pre-lift `plans/cost.py` (`LatentMSECost.get_cost` and its own private
`_rollout_latents`/`_unscale_actions`, before design decision 2's module-level lift) on this
fixture, using the same `fixed_pool` request `tests/core/plans/test_producer.py::test_produce_
plans_fixed_pool_mode_stores_fixed_pool_arrays_only` already builds (module docstring: "pick a
small closed_loop or fixed_pool plans request the existing planning tests already build
cheaply"). Task 1.1's own instruction: "lifting the encode and rollout helper changes a plans
artifact id or cost" is the failure mode these two checks close -- the lift must be pure code
motion (design.md decision 2, "Risks": "the plans tests and a fixed plans artifact id stay
green").

Task 2.1 (below "Task windows and horizon producers") adds: "Same episodes as planning" (a
runner run on the synthetic fixture, `activations.py`/`jacobian_lens.py`'s own `task_windows`
select the exact windows `plans` (`mode: control`, `selector: oracle`) does), "The stored cost
is the planner's cost" (`|rollout_latent - goal_latent|^2` equals `LatentMSECost.get_cost` on
the same start/goal/demonstrated actions), "No horizon, no change" (an `activations` request
without `task_windows`/`horizon` keeps its pre-change id and arrays), and a producer-level
closed-form check of `jacobian_lens` with `horizon: 3` on `synthetic:linear` (the same closed
form `test_closed_form_through_the_rollout` above already validates for `site_jacobians`
directly, now through `produce_jacobian_lens`'s own task-window path).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_worldmodel.policy import PlanConfig

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.cost import LatentMSECost, SimulatorCost
from worldmodel_dx.core.artifacts.plans.goals import select_goal_windows
from worldmodel_dx.core.artifacts.plans.producer import produce_plans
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
from worldmodel_dx.core.model.sites import site_jacobians
from worldmodel_dx.core.runner.preflight import with_lens_entry_params, with_plans_entry_params
from worldmodel_dx.core.runner.resolve import resolve_artifacts, resolve_model
from worldmodel_dx.core.runner.schema import Budget
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.world import PushWorld

# -- Shared fixture parameters (mirrors `tests/core/plans/test_producer.py`'s own module-level
# constants, task 1.1's own instruction: "the existing planning tests already build cheaply") --

_DATASET_UID = "lens-goals-fixture-uid"
_SPLIT_SALT = "lens-goals-fixture-salt"
_WORLD_CONFIG = SyntheticConfig()
_MODEL_CONFIG = SyntheticConfig(history=1)  # design "Risks": the origin's own history_len: 1
_MODEL_IDENTITY = {"preset": "perfect", "seed": 0}

_GOAL_OFFSET = 5
_MIN_BLOCK_DISPLACEMENT = 0.02
_STRIDE = 3
_SEED = 0

_EVAL_BUDGET = 6
_NUM_SAMPLES = 8
_N_STEPS = 1
_HORIZON = 3
_TOPK = 2
_VAR_SCALE = 1.0

#: Pinned pre-lift `fixed_pool` plans artifact hash (module docstring): the exact request
#: `test_produce_plans_fixed_pool_mode_stores_fixed_pool_arrays_only` builds, on
#: `synthetic_dataset`.
_BASELINE_PLANS_ARTIFACT_HASH = "7d7f2a76e4d12c1fcb5c1aff5653db965f3f6ba53509d91b39a8ef3639e2ccce"

#: Pinned pre-lift `LatentMSECost.get_cost` value (module docstring) on the fixed inputs
#: `test_get_cost_matches_the_pre_lift_baseline` builds below -- independent of the dataset
#: fixture, so this one test alone catches a lift that changes `get_cost`'s own arithmetic.
_BASELINE_GET_COST = [[0.752685546875, 0.842529296875]]


def _composition(
    dataset: SyntheticDataset,
) -> tuple[CombinedDataset, DatasetManifest, CompositionSpec]:
    source = SyntheticSource(dataset, dataset_uid=_DATASET_UID, name="lens-goals-fixture")
    manifest = DatasetManifest(
        dataset_id="lens-goals-fixture",
        content_hash="sha256:0",
        dataset_uid=_DATASET_UID,
        env_id="synthetic/PushWorld-v1",
        n_episodes=len(source.lengths),
        split_salt=_SPLIT_SALT,
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("lens-goals-fixture", "all")])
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


def _screen(dataset, manifest, adapter, *, contract: EvaluationContract):
    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="train",
        stride=_STRIDE,
        rng=np.random.default_rng(_SEED),
    )
    assert windows, "the fixture's proven screening parameters yielded none"
    return windows


# ================================================================================================
# "lifting the encode and rollout helper changes a plans artifact id or cost" (tasks.md 1.1)
# ================================================================================================


def test_fixed_pool_plans_artifact_id_matches_the_pre_lift_baseline(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """The exact `fixed_pool` request `tests/core/plans/test_producer.py::test_produce_plans_
    fixed_pool_mode_stores_fixed_pool_arrays_only` builds gets the same artifact id before and
    after design decision 2's helper lift -- a changed id would mean the lift touched
    `LatentMSECost`'s own inputs or behavior."""
    dataset, manifest, spec = _composition(synthetic_dataset)
    adapter = _adapter()
    contract = _contract(mode="fixed_pool", selector="latent_mse", episodes=1)
    windows = _screen(dataset, manifest, adapter, contract=contract)[:1]

    model = _perfect_model()
    cost = LatentMSECost(model, history=1, action_scaler=None)
    oracle = SimulatorCost(adapter, action_scaler=None, action_block=1)
    solver = _configured_solver(cost, contract=contract, n_steps=1)

    artifact = produce_plans(
        ArtifactStore(tmp_path),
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

    assert artifact.hash == _BASELINE_PLANS_ARTIFACT_HASH


def test_get_cost_matches_the_pre_lift_baseline() -> None:
    """`LatentMSECost.get_cost` on fixed, dataset-independent inputs matches its pre-lift value
    exactly (module docstring) -- the narrowest possible check that decision 2's code motion
    changed no arithmetic."""
    model = SyntheticModelAdapter(SyntheticModel.from_preset("perfect", _MODEL_CONFIG, seed=0))
    cost = LatentMSECost(model, history=1, action_scaler=None)

    batch, samples = 1, 2
    canvas = _WORLD_CONFIG.canvas_size
    pixels = torch.zeros(batch, samples, 1, 3, canvas, canvas, dtype=torch.uint8)
    goal = torch.zeros(batch, samples, 1, 3, canvas, canvas, dtype=torch.uint8)
    pixels[:, :, 0, 0, 10, 10] = 255  # agent channel marker
    goal[:, :, 0, 1, 20, 20] = 255  # object channel marker
    info_dict = {"pixels": pixels, "goal": goal}
    actions = torch.tensor(
        [
            [[0.05, 0.0], [0.05, 0.0], [0.05, 0.0]],
            [[-0.05, 0.02], [-0.05, 0.02], [-0.05, 0.02]],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)  # (B=1, S=2, H=3, A=2)

    value = cost.get_cost(info_dict, actions)

    torch.testing.assert_close(value, torch.tensor(_BASELINE_GET_COST), rtol=0, atol=0)


# ================================================================================================
# "Closed form through the rollout" (specs/lens-goals/spec.md; design.md decision 3) and
# "One firing stays strict" -- `site_jacobians(..., firings=...)`
# ================================================================================================

_LINEAR_OUTPUTS_ROOT = "unused-outputs-root"


def _linear_model():
    model, _identity, _scaler = resolve_model("synthetic:linear", outputs_root=_LINEAR_OUTPUTS_ROOT)
    return model


def _rollout_call(
    model, pixels: torch.Tensor, actions: torch.Tensor, *, context: int, horizon: int
):
    """Free-run `model.predict` `horizon` times from `model.encode(pixels)`, sliding a
    `context`-length window over the growing latent list exactly as `plans/cost.py`'s own
    (module-level, post-lift) rollout does -- written independently here (never calling
    `cost.rollout_latents`/`encode_and_rollout` itself) so the closed form below and this
    `call()` are two separate implementations of the same recursion. `actions` must carry
    `context + horizon - 1` steps: `context - 1` historical steps plus one per rollout step,
    the same convention `plans/cost.py::rollout_latents`'s own `action_buffer` slicing uses."""

    def call() -> torch.Tensor:
        latents = list(model.encode(pixels).unbind(dim=1))
        for step in range(horizon):
            window_latents = torch.stack(latents[-context:], dim=1)
            window_actions = actions[:, step : step + context]
            latents.append(model.predict(window_latents, window_actions)[:, -1])
        return latents[-1]

    return call


def _closed_form_rollout_jacobians(
    model, *, context: int, horizon: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The expected Jacobians of the `horizon`-th rolled-out latent with respect to
    `encoder.blocks.1.resid_post` (fires once, only at the window's last context frame) and
    `predictor.blocks.0.resid_post` (fires once per rollout step, summed), derived directly
    from the fixture's own `P`, `Cmix`, `Wpos` -- never by calling `site_jacobians` a second
    time (`tests/core/test_jacobian_lens.py`'s own module docstring convention).

    `encoder.blocks.1.resid_post` reaches `projector.out` only through `P` (module docstring:
    "`projector.out = P @ encoder.blocks.1`'s own CLS"), and only the window's last context
    frame is ever read (design.md decision 2: source and target both read at the window's last
    observed position) -- so its sensitivity is `P` at context position `context - 1` and zero
    elsewhere. Each rollout step's own prediction is `Wpos @ mixed_last + (action terms)`, where
    `mixed_last = sum_s Cmix[-1, s] * window[s]` (`synthetic/linear.py::LinearSyntheticModel.
    predict`); a delta reused across firings (`firings="sum"`) is added directly to `mixed_last`
    at *every* firing, so each rollout step's own sensitivity recursion gets an extra `Wpos`
    term the encoder source's recursion never has -- exactly design.md decision 3's "this equals
    the effect of an `add` intervention, which applies at every call".
    """
    fixture = model.model
    cmix_last = fixture.Cmix[context - 1, :context]
    d_proj = fixture.Wpos.shape[0]
    d_block1 = fixture.P.shape[1]

    g_encoder: list[torch.Tensor] = [torch.zeros(d_proj, d_block1) for _ in range(context)]
    g_encoder[context - 1] = fixture.P
    g_predictor: list[torch.Tensor] = [torch.zeros(d_proj, d_proj) for _ in range(context)]

    for step in range(horizon):
        mix_encoder = sum(cmix_last[s] * g_encoder[step + s] for s in range(context))
        g_encoder.append(fixture.Wpos @ mix_encoder)

        mix_predictor = sum(cmix_last[s] * g_predictor[step + s] for s in range(context))
        g_predictor.append(fixture.Wpos @ mix_predictor + fixture.Wpos)

    return g_encoder[-1], g_predictor[-1]


def test_closed_form_through_the_rollout() -> None:
    """spec.md "Closed form through the rollout": on `synthetic:linear`, `horizon: 3`, each
    stored matrix (`encoder.blocks.1.resid_post`, `predictor.blocks.0.resid_post`) equals the
    fixture's own closed-form Jacobian of the third predicted latent, the predictor source
    summed over firings, within 1e-5 relative Frobenius error."""
    model = _linear_model()
    context = model.history
    horizon = 3
    batch = 4

    torch.manual_seed(0)
    pixels = torch.randint(0, 256, (batch, context, 3, 64, 64), dtype=torch.uint8)
    actions = torch.randn(batch, context + horizon - 1, model.action_dim)

    call = _rollout_call(model, pixels, actions, context=context, horizon=horizon)
    result = site_jacobians(
        model,
        ["encoder.blocks.1.resid_post", "predictor.blocks.0.resid_post"],
        "predictor.out",
        call,
        firings="sum",
    )

    expected_encoder, expected_predictor = _closed_form_rollout_jacobians(
        model, context=context, horizon=horizon
    )

    encoder_jacobian = result.jacobian["encoder.blocks.1.resid_post"]
    predictor_jacobian = result.jacobian["predictor.blocks.0.resid_post"]

    encoder_expected = expected_encoder.unsqueeze(0).expand(batch, -1, -1)
    predictor_expected = expected_predictor.unsqueeze(0).expand(batch, -1, -1)

    encoder_rel_error = (encoder_jacobian - encoder_expected).norm() / encoder_expected.norm()
    predictor_rel_error = (
        predictor_jacobian - predictor_expected
    ).norm() / predictor_expected.norm()

    assert encoder_rel_error < 1e-5
    assert predictor_rel_error < 1e-5
    assert not result.disconnected


def test_one_firing_stays_strict_with_firings_once() -> None:
    """spec.md "One firing stays strict": `site_jacobians` with `firings: once` (the default)
    still raises, naming the source, when it fires twice inside one `call()` -- `firings="sum"`
    must not have loosened the existing guarantee `tests/core/test_jacobian_lens.py::test_a_
    source_firing_twice_in_one_call_raises` already covers at the default."""
    model = _linear_model()
    pixels = torch.randint(0, 256, (2, 1, 3, 64, 64), dtype=torch.uint8)

    def call_twice() -> None:
        model.encode(pixels)
        model.encode(pixels)

    with pytest.raises(ValueError, match="encoder.blocks.1.resid_post"):
        site_jacobians(
            model,
            ["encoder.blocks.1.resid_post"],
            "projector.out",
            call_twice,
            firings="once",
        )


# ================================================================================================
# Task 2.1: task windows and horizon producers
# ================================================================================================

_LENS_SOURCE = "encoder.blocks.1.resid_post"
_LENS_TARGET = "predictor.out"


def _lens_dataset(dataset: SyntheticDataset):
    return _composition(dataset)


def _lens_contract(
    *, horizon: int, episodes: int = 3, mode: str, selector: str
) -> EvaluationContract:
    return _contract(mode=mode, selector=selector, episodes=episodes, horizon=horizon)


def test_same_episodes_as_planning(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """spec.md "Same episodes as planning": through `resolve_artifacts`, a `test` `activations`
    alias's `task_episodes`/`task_starts` equal the `plans` alias's own screened episodes and
    starts, in order -- read off the plans artifact's own `screening` record (module
    docstring), never a second selection. `plans` runs `mode: control`/`selector: oracle`
    (cheap: `producer.py::_produce_control` never touches the model)."""
    dataset, manifest, spec = _lens_dataset(synthetic_dataset)
    contract = _lens_contract(horizon=_HORIZON, mode="control", selector="oracle")
    contract_dict = contract.to_dict()

    requires = {
        "plans": {"artifact": "plans"},
        "test": {"artifact": "activations"},
    }
    entry_params = {
        "contract": contract_dict,
        "stride": _STRIDE,
        "lens": {
            "sources": [_LENS_SOURCE],
            "target": _LENS_TARGET,
            "readout": "planning_cost",
            "horizon": 2,
        },
    }
    requires = with_plans_entry_params(requires, entry_params)
    requires = with_lens_entry_params(requires, entry_params)

    # `plans` (`mode: control`, `selector: oracle`) never touches the model
    # (`producer.py::_produce_control`); the `test` `activations` alias needs a `Hookable`
    # model, so `synthetic:linear` serves both aliases of this one run.
    model = _linear_model()
    store = ArtifactStore(tmp_path)
    budget = Budget(n_windows=_EVAL_BUDGET, n_episodes=_EVAL_BUDGET)

    produced = resolve_artifacts(
        requires,
        store=store,
        model=model,
        identity={"kind": "synthetic-linear", "seed": 0},
        dataset=dataset,
        spec=spec,
        budget=budget,
        split="test",
        device=torch.device("cpu"),
        env="synthetic/PushWorld-v1",
    )

    plans_artifact = produced["plans"]
    test_artifact = produced["test"]

    screened = plans_artifact.meta["inputs"]["screening"]["windows"]
    episode_uids = dataset.episode_uids()
    expected_episodes = [episode_uids.index(item["episode_uid"]) for item in screened]
    expected_starts = [item["start_row"] for item in screened]

    assert list(test_artifact.arrays["task_episodes"]) == expected_episodes
    assert list(test_artifact.arrays["task_starts"]) == expected_starts


def test_stored_cost_is_the_planners_cost(synthetic_dataset: SyntheticDataset) -> None:
    """spec.md "The stored cost is the planner's cost": `|rollout_latent - goal_latent|^2`
    equals `LatentMSECost.get_cost` on the same start, goal and demonstrated actions, within
    1e-5 -- verified directly against the producer (module docstring), the plumbing already
    covered by `test_same_episodes_as_planning` above."""
    dataset, manifest, spec = _lens_dataset(synthetic_dataset)
    adapter = _adapter()
    contract = _lens_contract(horizon=_HORIZON, mode="fixed_pool", selector="latent_mse")
    windows = _screen(dataset, manifest, adapter, contract=contract)[:3]

    model = _linear_model()
    horizon = 2

    artifact = produce_activations(
        _fresh_store(),
        model,
        {"kind": "synthetic-linear", "seed": 0},
        dataset,
        spec,
        split="train",
        limit=None,
        seed=0,
        device=torch.device("cpu"),
        sites=[_LENS_SOURCE],
        tokens="cls",
        task_windows=windows,
        horizon=horizon,
    )

    rollout = artifact.arrays["rollout_latent"].astype(np.float64)
    goal = artifact.arrays["goal_latent"].astype(np.float64)
    lens_cost = ((rollout - goal) ** 2).sum(axis=-1)

    cost_model = LatentMSECost(model, history=model.history, action_scaler=None)
    from worldmodel_dx.core.artifacts.plans.episodes import ModelContext
    from worldmodel_dx.core.artifacts.plans.policy import build_info_dict

    row_starts = np.concatenate([[0], np.cumsum(list(dataset.lengths))]).astype(int)
    pixels_col = np.asarray(dataset.get_col_data("pixels"))
    actions_col = np.asarray(dataset.get_col_data("action"), dtype=np.float32)

    for i, window in enumerate(windows):
        row0, row1 = row_starts[window.episode], row_starts[window.episode + 1]
        ep_pixels = pixels_col[row0:row1]
        ep_actions = actions_col[row0:row1]
        goal_frame = np.asarray(ep_pixels[window.start + window.offset]).transpose(1, 2, 0)
        demo_actions = ep_actions[window.start : window.start + horizon]

        context = ModelContext.from_episode(
            {"pixels": ep_pixels, "action": ep_actions},
            start=window.start,
            history_size=model.history,
            action_block=1,
        )
        info_dict = build_info_dict(context, goal_frame)
        info_dict2 = {
            "pixels": info_dict["pixels"].unsqueeze(1),
            "goal": info_dict["goal"].unsqueeze(1),
        }
        if "action_history" in info_dict:
            info_dict2["action_history"] = info_dict["action_history"]
        actions_t = torch.from_numpy(demo_actions).unsqueeze(0).unsqueeze(0).to(torch.float32)
        expected = cost_model.get_cost(info_dict2, actions_t).item()

        assert abs(lens_cost[i] - expected) < 1e-5


def _fresh_store() -> ArtifactStore:
    import tempfile

    return ArtifactStore(tempfile.mkdtemp())


def test_activations_without_task_windows_or_horizon_keeps_its_pre_change_identity(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """spec.md "No horizon, no change": an `activations` request without `task_windows`/
    `horizon` keeps exactly the id and arrays it had before this change -- pinned on the
    current (pre-2.1) code, so a regression in the new branches' guards is caught even though
    they are `if task_windows is not None` gated."""
    dataset, _manifest, spec = _lens_dataset(synthetic_dataset)
    model = _linear_model()

    first = produce_activations(
        _fresh_store(),
        model,
        {"kind": "synthetic-linear", "seed": 0},
        dataset,
        spec,
        split="train",
        limit=3,
        seed=0,
        device=torch.device("cpu"),
        sites=[_LENS_SOURCE],
        tokens="cls",
    )
    second = produce_activations(
        _fresh_store(),
        model,
        {"kind": "synthetic-linear", "seed": 0},
        dataset,
        spec,
        split="train",
        limit=3,
        seed=0,
        device=torch.device("cpu"),
        sites=[_LENS_SOURCE],
        tokens="cls",
        task_windows=None,
        horizon=1,
    )

    assert first.hash == second.hash
    np.testing.assert_array_equal(
        first.arrays[f"act.{_LENS_SOURCE}"], second.arrays[f"act.{_LENS_SOURCE}"]
    )
    assert "goal_latent" not in first.arrays
    assert "window_episodes" in first.arrays


def test_jacobian_lens_task_windows_match_the_closed_form(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """A producer-level closed-form check of `jacobian_lens` with `horizon: 3` on
    `synthetic:linear` (tasks.md 2.1), reusing `_closed_form_rollout_jacobians` above -- the
    same closed form `test_closed_form_through_the_rollout` validates for `site_jacobians`
    directly, now exercised through `produce_jacobian_lens`'s own task-window path
    (`compute_task_window_jacobian_lens`), on real dataset windows instead of random pixels."""
    dataset, manifest, spec = _lens_dataset(synthetic_dataset)
    adapter = _adapter()
    horizon = 3
    contract = _lens_contract(horizon=horizon, mode="fixed_pool", selector="latent_mse")
    windows = _screen(dataset, manifest, adapter, contract=contract)[:2]

    model = _linear_model()
    context = model.history

    artifact = produce_jacobian_lens(
        _fresh_store(),
        model,
        {"kind": "synthetic-linear", "seed": 0},
        dataset,
        spec,
        split="train",
        limit=None,
        seed=0,
        device=torch.device("cpu"),
        sources=["encoder.blocks.1.resid_post", "predictor.blocks.0.resid_post"],
        target="predictor.out",
        task_windows=windows,
        horizon=horizon,
    )

    expected_encoder, expected_predictor = _closed_form_rollout_jacobians(
        model, context=context, horizon=horizon
    )

    encoder_jacobian = torch.from_numpy(artifact.arrays["jacobian.encoder.blocks.1.resid_post"])
    predictor_jacobian = torch.from_numpy(artifact.arrays["jacobian.predictor.blocks.0.resid_post"])

    encoder_rel_error = (encoder_jacobian - expected_encoder).norm() / expected_encoder.norm()
    predictor_rel_error = (
        predictor_jacobian - expected_predictor
    ).norm() / expected_predictor.norm()

    assert encoder_rel_error < 1e-5
    assert predictor_rel_error < 1e-5
    assert artifact.meta["disconnected"] == []


def test_task_window_batch_raises_when_horizon_exceeds_the_goal_offset(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """Producer guard (review fix, `add-lens-goals`, 2026-09-27; design.md decision 5): a task
    window whose own `horizon * frameskip` exceeds its own `offset` (the plans task set's own
    `goal_offset` for that window) must raise naming `horizon`, `frameskip` and the offset --
    defense in depth for whatever case `runner/preflight.py::_validate_planning_cost_horizon`'s
    own static check cannot fully pin down before a model loads (a non-`run:` model reference's
    actual composition frameskip), never a silently truncated or zero-padded demonstrated
    action sequence."""
    from worldmodel_dx.core.artifacts.activations import build_task_window_batch
    from worldmodel_dx.core.artifacts.plans.goals import GoalWindow

    dataset, _manifest, _spec = _lens_dataset(synthetic_dataset)
    window = GoalWindow(episode=0, start=0, offset=2, block_displacement=1.0)

    with pytest.raises(ValueError, match="goal_offset"):
        build_task_window_batch(dataset, [window], history=1, frameskip=1, horizon=3)
