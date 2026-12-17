"""Tests for the plans contracts (design "Contracts": contracts.py; decision 5). Port of
`tests/test_mpc_contracts.py` at `2e5abcb`, adapted to this design's plain-dataclass
`EvaluationContract` instead of the origin's `EvaluationContract.from_config(DictConfig)`:

- There is no `configs/mpc_eval_v3.yaml` in this repository (contracts are never loaded from
  Hydra config here), so `_PLANNER`/`_TASK` below supply the origin's own v3 defaults as plain
  keyword arguments instead of a config fixture.
- `PlannerContract` carries `cost` and `open_loop` directly (design "Contracts": listed as its
  own fields), which the origin kept on the bare `cfg.planner` outside any frozen contract;
  `EvaluationContract.selector` mirrors `planner.cost` (the deployed/control cost model chosen
  for this run), consistent with the origin's `contract.selector = str(cfg.planner.cost)`.
  Every contract built below keeps the two in agreement, since nothing here needs to exercise
  a mismatch.
- The origin's `allow_control` escape hatch on `from_config`/`validate` (a caller opting an
  eval entrypoint into control mode) has no counterpart: with no config-loading entrypoint,
  the control-only rule below is a pure function of the contract's own fields -- a control-only
  selector or `open_loop=True` is valid if and only if `mode == "control"`. `validate()` is
  called explicitly after every construction below (design "Contracts": listed as its own
  method) so the test does not depend on whether an implementation also auto-validates in
  `__post_init__`.
- The origin's probe selectors (`probe_state`, `probe_threshold`, and their `probe_protocol`
  requirement) are dropped: this change ports no probe-based selector (proposal "Non-goals":
  "no probe-based selectors ... `port-planning-instruments`"'s sibling
  `port-probing-instruments`); `cost.py` (task 3.2) implements exactly one deployed selector,
  `latent_mse`; execution also declares `oracle` and `random` as control-only policies
  (design decision 1).
- The origin's two protocol-dispatch tests (`scripts/run_mpc.py::_resolve_runner`, v2 vs v3)
  are dropped: dispatch between MPC protocol versions is not part of
  `core/artifacts/plans/contracts.py` in this design.

Task 2.1's red phase: `contracts.py` is still the docstring-only stub task 1.2 wrote, so every
import below fails with `ImportError`. Task 2.2 implements `contracts.py` against these tests.
"""

from __future__ import annotations

import hashlib

import pytest

from worldmodel_dx.core.artifacts.identity import canonical_json_bytes
from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)

# The origin's own v3 defaults (`configs/mpc_eval_v3.yaml` at `2e5abcb`), supplied directly as
# dataclass fields instead of loaded from YAML (see module docstring).
_PLANNER: dict = dict(
    horizon=5,
    num_samples=300,
    n_steps=10,
    topk=30,
    var_scale=1.0,
    receding_horizon=1,
    warm_start=True,
    cost="latent_mse",
    open_loop=False,
)
_TASK: dict = dict(
    episodes=100,
    goal_offset=24,
    eval_budget=100,
    min_block_displacement=20.0,
)


def _build(
    *,
    mode: str = "closed_loop",
    selector: str = "latent_mse",
    seed: int = 0,
    planner: dict | None = None,
    task: dict | None = None,
) -> EvaluationContract:
    """A full v3-shaped `EvaluationContract`, `validate()`d explicitly (see module docstring
    on why this test does not rely on auto-validation at construction)."""
    planner_contract = PlannerContract(**{**_PLANNER, **(planner or {})})
    task_contract = TaskContract(**{**_TASK, **(task or {})})
    contract = EvaluationContract(
        protocol="v3",
        mode=mode,
        selector=selector,
        seed=seed,
        planner=planner_contract,
        task=task_contract,
    )
    contract.validate()
    return contract


def test_v3_contract_freezes_the_comparable_planner() -> None:
    """Origin: `test_v3_contract_freezes_the_comparable_planner` -- the numbers that make two
    cells comparable survive construction unchanged."""
    contract = _build()

    assert contract.protocol == "v3"
    assert contract.mode == "closed_loop"
    assert contract.selector == "latent_mse"
    assert contract.task.episodes == 100
    assert contract.planner.horizon == 5
    assert contract.planner.num_samples == 300
    assert contract.planner.n_steps == 10
    assert contract.planner.topk == 30


def test_v3_rejects_ground_truth_as_a_deployed_selector() -> None:
    """Origin: `test_v3_rejects_ground_truth_as_a_deployed_selector` -- `oracle` (the
    `SimulatorCost` audit selector, design decision 1) may only choose the plan in control
    mode; scoring candidates with the real simulator outside an explicit control cell would
    make "success" measure the oracle, not the model."""
    with pytest.raises(ValueError, match="control-only"):
        _build(selector="oracle", planner={"cost": "oracle"})


@pytest.mark.parametrize(
    ("planner_override", "task_override", "message"),
    [
        ({"topk": 301}, {}, "topk"),
        ({"receding_horizon": 6}, {}, "receding_horizon"),
        ({}, {"episodes": 0}, "positive"),
        ({}, {"min_block_displacement": -1.0}, "non-negative"),
        ({"open_loop": True}, {}, "control mode"),
    ],
)
def test_v3_contract_rejects_incomparable_or_invalid_settings(
    planner_override: dict, task_override: dict, message: str
) -> None:
    """Origin: `test_v3_contract_rejects_incomparable_or_invalid_settings`, minus the
    `probe_protocol` case (module docstring: no probe selectors in this change)."""
    with pytest.raises(ValueError, match=message):
        _build(planner=planner_override, task=task_override)


def test_v3_contract_rejects_a_singleton_elite() -> None:
    """CEM's sample-standard-deviation update requires at least two elite samples."""
    with pytest.raises(ValueError, match="topk.*at least 2"):
        _build(planner={"topk": 1})


def test_v3_contract_rejects_an_unsupported_mode() -> None:
    """Design decision 8: `goal_latent_only` is not ported ("its metric belongs to the
    instruments and its arrays are a subset of `fixed_pool`"); only `closed_loop`,
    `fixed_pool` and `control` remain valid modes."""
    with pytest.raises(ValueError, match="mode"):
        _build(mode="goal_latent_only")


def test_random_is_an_explicit_control_selector() -> None:
    contract = _build(mode="control", selector="random", planner={"cost": "random"})
    assert contract.selector == "random"


def test_planning_simulation_semantics_guard_distinguishes_live_and_exact_claims() -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    build_semantics = getattr(contracts, "simulation_semantics_for", None)
    check_claim = getattr(contracts, "guard_claim_scope", None)
    assert callable(build_semantics), "contracts must expose the versioned semantics builder"
    assert callable(check_claim), "contracts must expose the pure claim-scope guard"
    pusht = build_semantics("swm/PushT-v1")
    assert pusht["schema"] == "planning-simulation-semantics-v1"
    assert pusht["candidate_simulation"] == "canonical_public_state"
    check_claim(pusht, "live_success")
    with pytest.raises(ValueError, match="exact|continuation"):
        check_claim(pusht, "exact_counterfactual")
    check_claim(build_semantics("synthetic/PushWorld-v1"), "exact_counterfactual")


def test_semantics_follow_the_declaration() -> None:
    """`add-env-capabilities` task 2.2 (spec "Versioned simulation semantics", scenario
    "Semantics follow the declaration"): `simulation_semantics_for` reads `exact_continuation`
    off the registered adapter class in `ADAPTERS`, never a hardcoded env-id set (failure
    modes: "an unregistered env id claims exact continuation"; "`simulation_semantics_for`
    imports `dm_control` or constructs an adapter"). Reacher's case is added here (moved from
    task 4.2 to task 5.1, `tasks.md`: "its record does not claim exact live continuation"),
    read straight off `ReacherAdapter`'s class attribute without constructing it, so this test
    stays free of `dm_control`/`mujoco`.
    """
    from worldmodel_dx.core.artifacts.plans.contracts import simulation_semantics_for
    from worldmodel_dx.core.env.adapters import ADAPTERS
    from worldmodel_dx.core.env.adapters.pusht import PushTAdapter
    from worldmodel_dx.core.env.adapters.reacher import ReacherAdapter
    from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter

    assert ADAPTERS[SyntheticWorldAdapter.env_id] is SyntheticWorldAdapter
    assert ADAPTERS[PushTAdapter.env_id] is PushTAdapter
    assert ADAPTERS[ReacherAdapter.env_id] is ReacherAdapter

    synthetic_semantics = simulation_semantics_for(SyntheticWorldAdapter.env_id)
    pusht_semantics = simulation_semantics_for(PushTAdapter.env_id)
    reacher_semantics = simulation_semantics_for(ReacherAdapter.env_id)
    unregistered_semantics = simulation_semantics_for("fake/Unregistered-v1")

    # Only the synthetic world's record claims exact live continuation.
    assert synthetic_semantics["exact_live_continuation"] is True
    assert pusht_semantics["exact_live_continuation"] is False
    assert reacher_semantics["exact_live_continuation"] is False
    assert unregistered_semantics["exact_live_continuation"] is False

    # `exact_live_continuation` is read straight off the registered class, never guessed at.
    assert (
        synthetic_semantics["exact_live_continuation"] is SyntheticWorldAdapter.exact_continuation
    )
    assert pusht_semantics["exact_live_continuation"] is PushTAdapter.exact_continuation
    assert reacher_semantics["exact_live_continuation"] is ReacherAdapter.exact_continuation

    # Never a hardcoded env-id set: an env id no adapter registers under fails closed.
    assert "fake/Unregistered-v1" not in ADAPTERS


def test_simulation_semantics_for_does_not_import_dm_control() -> None:
    """Importing `contracts.py` and calling `simulation_semantics_for` must not pull in
    `dm_control` -- `core.artifacts` stays importable without swm's DMControl dependencies
    (design decision 5), checked in a fresh subprocess so an already-loaded `sys.modules`
    entry from another test cannot hide a real import."""
    import subprocess
    import sys

    script = (
        "import sys\n"
        "from worldmodel_dx.core.artifacts.plans.contracts import simulation_semantics_for\n"
        "simulation_semantics_for('swm/PushT-v1')\n"
        "loaded = sorted(m for m in sys.modules if 'dm_control' in m)\n"
        "assert not loaded, loaded\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_planning_simulation_guard_rejects_missing_or_unknown_semantics() -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    check_claim = getattr(contracts, "guard_claim_scope", None)
    assert callable(check_claim), "contracts must expose the pure claim-scope guard"
    with pytest.raises(ValueError, match="semantic|schema"):
        check_claim({}, "live_success")
    with pytest.raises(ValueError, match="claim scope"):
        check_claim(
            {
                "schema": "planning-simulation-semantics-v1",
                "env_id": "synthetic/PushWorld-v1",
                "live_execution": "observed_adapter_steps",
                "candidate_simulation": "canonical_public_state",
                "exact_live_continuation": True,
            },
            "invented_claim",
        )
    forged_pusht = {
        "schema": "planning-simulation-semantics-v1",
        "env_id": "swm/PushT-v1",
        "live_execution": "observed_adapter_steps",
        "candidate_simulation": "canonical_public_state",
        "exact_live_continuation": True,
    }
    with pytest.raises(ValueError, match="malformed|unsupported"):
        check_claim(forged_pusht, "exact_counterfactual")


def test_to_dict_round_trips_the_contract_fields() -> None:
    """`to_dict()` (design "Contracts") is what `meta.json` stores (decision 5: "the contract
    is part of the identity and copied into the artifact") -- a JSON-safe nested mapping, not
    the dataclasses themselves."""
    contract = _build()

    payload = contract.to_dict()

    assert payload["protocol"] == "v3"
    assert payload["mode"] == "closed_loop"
    assert payload["selector"] == "latent_mse"
    assert payload["seed"] == 0
    assert payload["planner"]["horizon"] == 5
    assert payload["planner"]["cost"] == "latent_mse"
    assert payload["planner"]["open_loop"] is False
    assert payload["task"]["episodes"] == 100
    assert payload["task"]["min_block_displacement"] == 20.0


def test_certification_contract_materializes_the_fixed_native_gate() -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    contract_type = getattr(contracts, "CertificationContract", None)
    assert contract_type is not None, "task 4.1 requires a typed CertificationContract"

    contract = contract_type(uncertainty_seed=17)
    contract.validate()

    assert contract.to_dict() == {
        "schema": "planning-certification-v1",
        "evidence_target": "certification",
        "claim_scope": "live_success",
        "independent_unit": "episode",
        "required_control_kinds": ["oracle", "random_policy"],
        "intentionally_unavailable": [],
        "gate_id": "paired-oracle-discrimination-v1",
        "gate_boundary": 0.0,
        "uncertainty_method": "paired_episode_bootstrap",
        "n_resamples": 1000,
        "confidence": 0.95,
        "uncertainty_seed": 17,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_resamples": True},
        {"n_resamples": 1.5},
        {"n_resamples": 999},
        {"confidence": 0.9},
        {"confidence": float("nan")},
        {"uncertainty_seed": -1},
        {"uncertainty_seed": True},
        {"required_control_kinds": ("random_policy", "oracle")},
        {"intentionally_unavailable": ("made_up",)},
        {"evidence_target": "certification", "intentionally_unavailable": ("screening",)},
        {"evidence_target": "descriptive", "intentionally_unavailable": ()},
    ],
)
def test_certification_contract_rejects_unregistered_or_malformed_values(
    overrides: dict,
) -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    contract_type = getattr(contracts, "CertificationContract", None)
    assert contract_type is not None, "task 4.1 requires a typed CertificationContract"
    with pytest.raises((TypeError, ValueError)):
        contract_type(uncertainty_seed=0, **overrides).validate()


def test_descriptive_certification_contract_freezes_a_declared_subset() -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    contract_type = getattr(contracts, "CertificationContract", None)
    assert contract_type is not None, "task 4.1 requires a typed CertificationContract"

    contract = contract_type(
        evidence_target="descriptive",
        required_control_kinds=("random_policy",),
        intentionally_unavailable=("matched_controls", "validity_gate"),
        uncertainty_seed=3,
    )
    contract.validate()

    payload = contract.to_dict()
    assert payload["required_control_kinds"] == ["random_policy"]
    assert payload["intentionally_unavailable"] == ["matched_controls", "validity_gate"]


def _comparison_inputs() -> tuple[dict, dict]:
    import hashlib

    from worldmodel_dx.core.artifacts.identity import canonical_json_bytes

    selection = {
        "schema": "planning-goal-screening-v1",
        "selected_goals": {"ids": [{"episode_uid": "a"}, {"episode_uid": "b"}]},
    }
    selection_id = "sha256:" + hashlib.sha256(canonical_json_bytes(selection)).hexdigest()
    source = {
        "dataset_id": "fixture",
        "dataset_uid": "fixture",
        "content_hash": "sha256:data",
        "selection": "all",
        "n_episodes": 2,
        "n_selected_episodes": 2,
        "split_sizes": {"test": 2},
        "split_rule": {"version": 1, "salt": "fixture", "ratios": {"test": 1.0}},
    }
    shared = {
        "dataset_identity": {"sources": [source], "num_steps": 4, "frameskip": 1},
        "world": {
            "env_id": "synthetic/PushWorld-v1",
            "env_kwargs": {},
            "simulation_semantics": {
                "schema": "planning-simulation-semantics-v1",
                "env_id": "synthetic/PushWorld-v1",
                "live_execution": "observed_adapter_steps",
                "candidate_simulation": "canonical_public_state",
                "exact_live_continuation": True,
            },
        },
        "action_coordinates": {
            "schema": "planning-action-coordinates-v1",
            "units": "physical_actions",
            "action_dim": 2,
            "action_block_size": 1,
            "action_low": [-1.0, -1.0],
            "action_high": [1.0, 1.0],
            "model_coordinate_transform": "identity",
        },
        "criterion": {
            "id": "synthetic:criterion_distance",
            "units": "success_thresholds",
            "threshold": 1.0,
            "comparison_operator": "<",
            "success_relation": "criterion_distance < 1.0",
        },
        "taskset": {
            "selected_task_ids": ["a", "b"],
            "record": selection,
            "selection_id": selection_id,
        },
        "rng_protocol": {
            "schema": "planning-rng-protocol-v1",
            "generator": "numpy.PCG64",
            "seed": 0,
            "scope": "per-control-alias-call",
        },
        "effective_budget": {
            "physical_steps": 6,
            "physical_step_units": "actions",
            "windows": 6,
            "window_units": "starts",
            "episodes": 2,
            "episode_units": "episodes",
        },
        "observed_stop_policy": {
            "schema": "planning-observed-stop-policy-v1",
            "priority": ["success", "termination", "truncation", "budget"],
        },
        "certification": __import__(
            "worldmodel_dx.core.artifacts.plans.contracts", fromlist=["CertificationContract"]
        )
        .CertificationContract(uncertainty_seed=17)
        .to_dict(),
    }
    evaluation_contract = {
        "protocol": "v3",
        "mode": "closed_loop",
        "selector": "latent_mse",
        "seed": 0,
        "planner": {"horizon": 5, "cost": "latent_mse", "num_samples": 20},
        "task": {"episodes": 2, "goal_offset": 5},
    }
    return shared, evaluation_contract


def test_canonical_planning_comparison_ignores_runner_policy_mode_and_selector() -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    build = getattr(contracts, "build_planning_comparison", None)
    assert callable(build), "contracts must expose the canonical shared comparison builder"
    shared, primary = _comparison_inputs()
    derived_control = {
        **primary,
        "mode": "control",
        "selector": "oracle",
        # The runner derives aliases by changing only mode and selector; planner.cost stays the
        # deployed primary cost and is not used by mode=control.
        "planner": dict(primary["planner"]),
    }

    record, comparison_id = build(evaluation_contract=primary, **shared)
    control_record, control_id = build(evaluation_contract=derived_control, **shared)

    assert record["schema"] == "planning-comparison-v1"
    assert record == control_record
    assert comparison_id == control_id and comparison_id.startswith("sha256:")
    assert "mode" not in record["evaluation_contract"]
    assert "selector" not in record["evaluation_contract"]


def test_canonical_planning_comparison_changes_for_any_shared_contract_mismatch() -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    build = getattr(contracts, "build_planning_comparison", None)
    assert callable(build), "contracts must expose the canonical shared comparison builder"
    shared, primary = _comparison_inputs()
    _record, original_id = build(evaluation_contract=primary, **shared)

    changed_contracts = [
        {**primary, "seed": 1},
        {**primary, "task": {**primary["task"], "goal_offset": 6}},
        {**primary, "planner": {**primary["planner"], "horizon": 6}},
        {**primary, "planner": {**primary["planner"], "cost": "oracle"}},
    ]
    for changed in changed_contracts:
        _changed_record, changed_id = build(evaluation_contract=changed, **shared)
        assert changed_id != original_id

    for key, value in (
        (
            "dataset_identity",
            {
                "sources": [
                    {
                        "dataset_id": "other",
                        "dataset_uid": "fixture",
                        "content_hash": "sha256:data",
                        "selection": "all",
                        "n_episodes": 2,
                        "n_selected_episodes": 2,
                        "split_sizes": {"test": 2},
                        "split_rule": {"version": 1, "salt": "fixture", "ratios": {"test": 1.0}},
                    }
                ],
                "num_steps": 4,
                "frameskip": 1,
            },
        ),
        (
            "world",
            {
                "env_id": "swm/PushT-v1",
                "env_kwargs": {},
                "simulation_semantics": {
                    "schema": "planning-simulation-semantics-v1",
                    "env_id": "swm/PushT-v1",
                    "live_execution": "observed_adapter_steps",
                    "candidate_simulation": "canonical_public_state",
                    "exact_live_continuation": False,
                },
            },
        ),
        (
            "action_coordinates",
            {
                "schema": "planning-action-coordinates-v1",
                "units": "physical_actions",
                "action_dim": 2,
                "action_block_size": 1,
                "action_low": [0.0, -1.0],
                "action_high": [1.0, 1.0],
                "model_coordinate_transform": "identity",
            },
        ),
        (
            "criterion",
            {
                "id": "other",
                "units": "success_thresholds",
                "threshold": 1.0,
                "comparison_operator": "<",
                "success_relation": "criterion_distance < 1.0",
            },
        ),
        (
            "taskset",
            {
                "selected_task_ids": ["a", "c"],
                "record": {
                    "schema": "planning-goal-screening-v1",
                    "selected_goals": {"ids": [{"episode_uid": "a"}, {"episode_uid": "c"}]},
                },
                "selection_id": "sha256:"
                + hashlib.sha256(
                    canonical_json_bytes(
                        {
                            "schema": "planning-goal-screening-v1",
                            "selected_goals": {"ids": [{"episode_uid": "a"}, {"episode_uid": "c"}]},
                        }
                    )
                ).hexdigest(),
            },
        ),
        (
            "rng_protocol",
            {
                "schema": "planning-rng-protocol-v2",
                "generator": "numpy.PCG64",
                "seed": 0,
                "scope": "per-control-alias-call",
            },
        ),
        (
            "observed_stop_policy",
            {
                "schema": "planning-observed-stop-policy-v2",
                "priority": ["success", "termination", "truncation", "budget"],
            },
        ),
    ):
        _changed_record, changed_id = build(evaluation_contract=primary, **{**shared, key: value})
        assert changed_id != original_id


def test_canonical_comparison_requires_fidelity_and_explicit_criterion_semantics() -> None:
    import importlib

    build = importlib.import_module(
        "worldmodel_dx.core.artifacts.plans.contracts"
    ).build_planning_comparison
    shared, primary = _comparison_inputs()
    with_fidelity = {
        **shared,
        "world": {
            **shared["world"],
            "simulation_semantics": {
                "schema": "planning-simulation-semantics-v1",
                "env_id": "synthetic/PushWorld-v1",
                "live_execution": "observed_adapter_steps",
                "candidate_simulation": "canonical_public_state",
                "exact_live_continuation": True,
            },
        },
        "criterion": {
            **shared["criterion"],
            "threshold": 1.0,
            "comparison_operator": "<",
        },
    }
    _record, original_id = build(evaluation_contract=primary, **with_fidelity)

    changed_fidelity = {
        **with_fidelity,
        "world": {
            **with_fidelity["world"],
            "env_id": "swm/PushT-v1",
            "simulation_semantics": {
                "schema": "planning-simulation-semantics-v1",
                "env_id": "swm/PushT-v1",
                "live_execution": "observed_adapter_steps",
                "candidate_simulation": "canonical_public_state",
                "exact_live_continuation": False,
            },
        },
    }
    _changed, fidelity_id = build(evaluation_contract=primary, **changed_fidelity)
    assert fidelity_id != original_id

    changed_threshold = {
        **with_fidelity,
        "criterion": {
            **with_fidelity["criterion"],
            "threshold": 0.9,
            "success_relation": "criterion_distance < 0.9",
        },
    }
    _changed, threshold_id = build(evaluation_contract=primary, **changed_threshold)
    assert threshold_id != original_id

    changed_operator = {
        **with_fidelity,
        "criterion": {
            **with_fidelity["criterion"],
            "comparison_operator": "<=",
            "success_relation": "criterion_distance <= 1.0",
        },
    }
    _changed, operator_id = build(evaluation_contract=primary, **changed_operator)
    assert operator_id != original_id

    invalid_inputs = (
        (
            "world",
            {
                key: item
                for key, item in with_fidelity["world"].items()
                if key != "simulation_semantics"
            },
        ),
        (
            "world",
            {
                **with_fidelity["world"],
                "simulation_semantics": {
                    **with_fidelity["world"]["simulation_semantics"],
                    "candidate_simulation": "unvalidated_state",
                },
            },
        ),
        (
            "criterion",
            {key: item for key, item in with_fidelity["criterion"].items() if key != "threshold"},
        ),
        (
            "criterion",
            {
                key: item
                for key, item in with_fidelity["criterion"].items()
                if key != "comparison_operator"
            },
        ),
        ("criterion", {**with_fidelity["criterion"], "threshold": float("nan")}),
        ("criterion", {**with_fidelity["criterion"], "comparison_operator": "=="}),
    )
    for component, value in invalid_inputs:
        with pytest.raises(ValueError, match="world|fidelity|criterion|threshold|comparison"):
            build(evaluation_contract=primary, **{**with_fidelity, component: value})


def test_canonical_planning_comparison_is_order_invariant_and_rejects_non_json_values() -> None:
    import importlib

    contracts = importlib.import_module("worldmodel_dx.core.artifacts.plans.contracts")
    build = getattr(contracts, "build_planning_comparison", None)
    assert callable(build), "contracts must expose the canonical shared comparison builder"
    shared, primary = _comparison_inputs()
    _record, original_id = build(evaluation_contract=primary, **shared)
    reordered = dict(reversed(list(shared.items())))
    reordered["taskset"] = dict(reversed(list(shared["taskset"].items())))
    _record, reordered_id = build(
        evaluation_contract=dict(reversed(list(primary.items()))), **reordered
    )
    assert reordered_id == original_id

    with pytest.raises(ValueError, match="finite|JSON|non-finite"):
        build(
            evaluation_contract=primary,
            **{**shared, "criterion": {**shared["criterion"], "bad_nonfinite": float("nan")}},
        )


def test_canonical_planning_comparison_rejects_missing_nested_identity_fields() -> None:
    import importlib

    build = importlib.import_module(
        "worldmodel_dx.core.artifacts.plans.contracts"
    ).build_planning_comparison
    shared, primary = _comparison_inputs()
    with pytest.raises(ValueError, match="dataset_identity.*missing"):
        build(evaluation_contract=primary, **{**shared, "dataset_identity": {"sources": []}})
