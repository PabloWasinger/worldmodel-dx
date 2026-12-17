"""Round-2 tests for producer-owned output declarations.

The descriptor tests are intentionally lazy: this phase adds the red tests before the
output-schema module and the six producer descriptors exist.  The descriptors are pure
functions of already-bound producer parameters and must never execute a producer or inspect
an artifact store.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def _output_schema_module() -> Any:
    """Import the new helper only inside a test, so the TDD red phase collects cleanly."""
    return importlib.import_module("worldmodel_dx.core.artifacts.output_schema")


def _producer_schema(module_name: str, **kwargs: Any) -> Any:
    module = importlib.import_module(module_name)
    return module.output_schema(**kwargs)


def _names(schema: Any) -> tuple[str, ...]:
    return tuple(schema.names)


def test_output_schema_rejects_empty_duplicate_and_malformed_names() -> None:
    schema_module = _output_schema_module()

    with pytest.raises(ValueError, match="name"):
        schema_module.OutputSchema.from_names(())
    with pytest.raises(ValueError, match="duplicate"):
        schema_module.OutputSchema.from_names(("custom", "custom"))
    with pytest.raises(ValueError, match="name"):
        schema_module.OutputSchema.from_names(("",))
    with pytest.raises(ValueError, match="actual"):
        schema_module.OutputSchema.from_names(("custom",)).validate_actual_names(
            {"custom", "unexpected"}
        )


def test_latents_and_rollouts_descriptors_derive_conditional_names() -> None:
    latents = _producer_schema(
        "worldmodel_dx.core.artifacts.latents",
        targets=("state", "custom_column"),
        pixel_pool=4,
    )
    assert _names(latents) == (
        "latents",
        "window_episodes",
        "window_indices",
        "targets_state",
        "targets_custom_column",
        "pixels_pooled",
    )

    rollouts = _producer_schema(
        "worldmodel_dx.core.artifacts.rollouts", targets=("state", "custom_column")
    )
    assert _names(rollouts) == (
        "predicted",
        "real",
        "copy_last",
        "window_episodes",
        "window_indices",
        "targets_state",
        "targets_custom_column",
    )


def test_transition_and_surprise_descriptors_declare_real_fields() -> None:
    transitions = _producer_schema("worldmodel_dx.core.artifacts.transitions")
    assert set(_names(transitions)) == {
        "real",
        "action_shuffle",
        "target_shuffle",
        "copy_last",
        "transition_episodes",
    }

    surprise = _producer_schema(
        "worldmodel_dx.core.artifacts.surprise",
        violations=("freeze", "cross_episode"),
    )
    assert set(_names(surprise)) == {
        "surprise_real",
        "window_indices",
        "window_episodes",
        "partner_window_indices_valid_action",
        "partner_window_episodes_valid_action",
        "partner_episodes_valid_action",
        "partner_window_indices_cross_episode",
        "partner_window_episodes_cross_episode",
        "partner_episodes_cross_episode",
        "transition_distance_pixels_real",
        "transition_distance_latent_real",
        "history_distance_pixels_real",
        "history_distance_latent_real",
        "surprise_freeze",
        "target_distance_pixels_freeze",
        "target_distance_latent_freeze",
        "valid_action_freeze",
        "transition_distance_pixels_freeze",
        "transition_distance_latent_freeze",
        "history_distance_pixels_freeze",
        "history_distance_latent_freeze",
        "surprise_cross_episode",
        "target_distance_pixels_cross_episode",
        "target_distance_latent_cross_episode",
        "valid_action_cross_episode",
        "transition_distance_pixels_cross_episode",
        "transition_distance_latent_cross_episode",
        "history_distance_pixels_cross_episode",
        "history_distance_latent_cross_episode",
    }


@pytest.mark.parametrize(
    ("mode", "selector", "expected"),
    [
        (
            "closed_loop",
            "latent_mse",
            {
                "episodes.episode_ids",
                "episodes.task_ids",
                "episodes.initial_states",
                "episodes.goal_states",
                "episodes.final_states",
                "episodes.best_states",
                "episodes.official_success",
                "episodes.final_success",
                "episodes.first_success_steps",
                "episodes.best_steps",
                "episodes.executed_actions",
                "episodes.executed_action_lengths",
                "episodes.terminated",
                "episodes.truncated",
                "episodes.budget_exhausted",
                "episodes.stop_reasons",
                "episodes.initial_criterion_distances",
                "episodes.best_criterion_distances",
                "episodes.final_criterion_distances",
                "adaptive.episode_ids",
                "adaptive.replan_indices",
                "adaptive.candidate_ids",
                "adaptive.actions",
                "adaptive.selector_costs",
                "adaptive.topk_indices",
                "adaptive.final_costs",
                "adaptive.best_costs",
                "adaptive.official_success",
                "adaptive.final_success",
                "adaptive.refined_mean_final_cost",
                "adaptive.refined_mean_final_success",
                "adaptive.refined_mean_actions",
                "adaptive.requested_horizons",
                "adaptive.action_block_sizes",
                "adaptive.refined_mean_evaluated_horizons",
                "adaptive.candidate_evaluated_horizons",
                "adaptive.receding_prefix_horizons",
                "adaptive.audit_reducers",
                "adaptive.refined_mean_realized_action_lengths",
                "adaptive.candidate_realized_action_lengths",
            },
        ),
        (
            "control",
            "oracle",
            {
                "episodes.episode_ids",
                "episodes.task_ids",
                "episodes.initial_states",
                "episodes.goal_states",
                "episodes.final_states",
                "episodes.best_states",
                "episodes.official_success",
                "episodes.final_success",
                "episodes.first_success_steps",
                "episodes.best_steps",
                "episodes.executed_actions",
                "episodes.executed_action_lengths",
                "episodes.terminated",
                "episodes.truncated",
                "episodes.budget_exhausted",
                "episodes.stop_reasons",
                "episodes.initial_criterion_distances",
                "episodes.best_criterion_distances",
                "episodes.final_criterion_distances",
            },
        ),
        (
            "fixed_pool",
            "latent_mse",
            {
                "fixed_pool.episode_ids",
                "fixed_pool.candidate_ids",
                "fixed_pool.actions",
                "fixed_pool.task_final_costs",
                "fixed_pool.official_success",
                "fixed_pool.final_success",
                "fixed_pool.latent_mse_predicted_costs",
                "fixed_pool.latent_mse_real_costs",
            },
        ),
    ],
)
def test_plans_descriptor_is_mode_and_selector_specific(
    mode: str, selector: str, expected: set[str]
) -> None:
    schema = _producer_schema(
        "worldmodel_dx.core.artifacts.plans.producer", mode=mode, selector=selector
    )
    names = _names(schema)
    assert set(names) == expected


def test_control_descriptor_matches_arrays_emitted_by_the_producer(monkeypatch) -> None:
    from types import SimpleNamespace

    from worldmodel_dx.core.artifacts.plans import producer as producer_module
    from worldmodel_dx.core.artifacts.plans.contracts import (
        EvaluationContract,
        PlannerContract,
        TaskContract,
    )
    from worldmodel_dx.core.artifacts.plans.execution import ControlResult

    contract = EvaluationContract(
        protocol="v3",
        mode="control",
        selector="random",
        seed=7,
        planner=PlannerContract(4, 8, 1, 2, 1.0, 1, False, "random", False),
        task=TaskContract(1, 1, 2, 0.0),
    )
    contract.validate()
    result = ControlResult(
        episode_id=0,
        initial_state=np.zeros(2),
        goal_state=np.ones(2),
        final_state=np.ones(2),
        official_success=True,
        final_success=True,
        best_state=np.ones(2),
        initial_criterion_distance=2.0,
        best_criterion_distance=0.0,
        final_criterion_distance=0.0,
        best_step=1,
        first_success_step=1,
        actions=np.zeros((2, 2)),
        noise_hash="noise",
        executed_actions=np.zeros((2, 2)),
        executed_action_length=2,
        terminated=True,
        truncated=False,
        budget_exhausted=True,
        stop_reason="success",
    )
    monkeypatch.setattr(producer_module, "run_control", lambda *args, **kwargs: result)
    arrays, _ = producer_module._produce_control(
        object(),
        object(),
        [SimpleNamespace(episode=0)],
        contract=contract,
        action_low=np.array([-1.0, -1.0]),
        action_high=np.array([1.0, 1.0]),
    )

    _producer_schema(
        module_name="worldmodel_dx.core.artifacts.plans.producer",
        mode="control",
        selector="random",
    ).validate_actual_names(set(arrays))


def test_closed_loop_descriptor_matches_arrays_emitted_by_the_producer(monkeypatch) -> None:
    from types import SimpleNamespace

    from worldmodel_dx.core.artifacts.plans import producer as producer_module
    from worldmodel_dx.core.artifacts.plans.contracts import (
        EvaluationContract,
        PlannerContract,
        TaskContract,
    )
    from worldmodel_dx.core.artifacts.plans.execution import EvaluationTrace

    contract = EvaluationContract(
        protocol="v3",
        mode="closed_loop",
        selector="latent_mse",
        seed=7,
        planner=PlannerContract(4, 8, 1, 2, 1.0, 1, False, "latent_mse", False),
        task=TaskContract(1, 1, 2, 0.0),
    )
    contract.validate()
    capture = {
        "n_candidates": 2,
        "actions": np.zeros((2, 2, 1)),
        "selector_costs": np.zeros(2),
        "topk_indices": np.array([0, 1]),
        "final_costs": np.zeros(2),
        "best_costs": np.zeros(2),
        "official_success": np.zeros(2, dtype=bool),
        "final_success": np.zeros(2, dtype=bool),
        "refined_mean_final_cost": 0.0,
        "refined_mean_final_success": False,
        "refined_mean_actions": np.zeros((1, 1)),
        "requested_horizon": 1,
        "action_block_size": 1,
        "refined_mean_evaluated_horizon": 1,
        "candidate_evaluated_horizons": np.ones(2, dtype=np.int64),
        "receding_prefix_horizon": 1,
        "audit_reducer": "terminal_distance",
        "refined_mean_realized_action_length": 1,
        "candidate_realized_action_lengths": np.ones(2, dtype=np.int64),
    }
    trace = EvaluationTrace(
        episode_ids=np.array([0]),
        initial_states=np.zeros((1, 2)),
        goal_states=np.ones((1, 2)),
        final_states=np.zeros((1, 2)),
        best_states=np.zeros((1, 2)),
        initial_criterion_distances=np.array([1.0]),
        best_criterion_distances=np.array([0.5]),
        final_criterion_distances=np.array([1.0]),
        official_success=np.array([False]),
        final_success=np.array([False]),
        first_success_steps=np.array([np.nan]),
        best_steps=np.array([0]),
        executed_actions=np.zeros((1, 1, 1)),
        executed_action_lengths=np.array([1]),
        terminated=np.array([False]),
        truncated=np.array([True]),
        budget_exhausted=np.array([False]),
        stop_reasons=np.array(["truncation"]),
        adaptive_captures=(capture,),
    )

    class Evaluator:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, dataset, windows):
            return trace

    monkeypatch.setattr(producer_module, "ClosedLoopEvaluator", Evaluator)
    arrays, _ = producer_module._produce_closed_loop(
        object(),
        object(),
        [SimpleNamespace(episode=0)],
        contract=contract,
        planner=object(),
        cost=object(),
        oracle=object(),
    )

    _producer_schema(
        module_name="worldmodel_dx.core.artifacts.plans.producer",
        mode="closed_loop",
        selector="latent_mse",
    ).validate_actual_names(set(arrays))


def test_descriptor_actual_name_equality_is_strict_and_allows_unfamiliar_fields() -> None:
    schema_module = _output_schema_module()
    schema = schema_module.OutputSchema.from_names(("producer_owned_field", "nested.group"))

    schema.validate_actual_names({"producer_owned_field", "nested.group"})
    with pytest.raises(ValueError, match="declared|actual|unexpected"):
        schema.validate_actual_names({"producer_owned_field", "wrong_field"})


def test_custom_descriptor_reuses_actual_alias_and_dotted_group_dispatch() -> None:
    schema_module = _output_schema_module()
    schema = schema_module.OutputSchema.from_names(("unfamiliar", "nested.group"))

    from worldmodel_dx.core.artifacts.store import Artifact
    from worldmodel_dx.core.runner.run import _dispatch_kwargs, _named_arrays

    artifact = Artifact(
        "custom",
        {
            "unfamiliar": np.asarray([1]),
            "nested.group": np.asarray([2]),
        },
        {},
        Path("."),
    )
    named = _named_arrays({"odd": artifact})

    def measure(odd_unfamiliar: Any, odd_nested: dict[str, Any]) -> dict[str, Any]:
        return {"ok": int(odd_unfamiliar[0] + odd_nested["group"][0])}

    kwargs = _dispatch_kwargs(
        measure,
        named,
        {},
        params=None,
        label="custom measure",
    )
    assert schema.names == ("unfamiliar", "nested.group")
    assert kwargs["odd_unfamiliar"][0] == 1
    assert kwargs["odd_nested"]["group"][0] == 2


def _valid_plans_contract() -> dict[str, Any]:
    return {
        "protocol": "v3",
        "mode": "fixed_pool",
        "selector": "latent_mse",
        "seed": 3,
        "planner": {
            "horizon": 4,
            "num_samples": 8,
            "n_steps": 1,
            "topk": 2,
            "var_scale": 1.0,
            "receding_horizon": 1,
            "warm_start": False,
            "cost": "latent_mse",
            "open_loop": False,
        },
        "task": {
            "episodes": 3,
            "goal_offset": 1,
            "eval_budget": 4,
            "min_block_displacement": 0.0,
        },
    }


@pytest.mark.parametrize(
    ("env", "entry", "static_mode", "match"),
    [
        (None, {"contract": _valid_plans_contract()}, "fixed_pool", "env"),
        ("synthetic", {}, "fixed_pool", "contract"),
        (
            "synthetic",
            {"contract": _valid_plans_contract()},
            "closed_loop",
            "mode",
        ),
        (
            "synthetic",
            {"contract": _valid_plans_contract(), "stride": 0},
            "fixed_pool",
            "stride",
        ),
        (
            "synthetic",
            {"contract": _valid_plans_contract(), "stride": True},
            "fixed_pool",
            "stride",
        ),
        (
            "synthetic",
            {"contract": _valid_plans_contract(), "unknown": 1},
            "fixed_pool",
            "unknown",
        ),
    ],
)
def test_plans_declaration_validation_is_pure_and_strict(
    env: str | None, entry: dict[str, Any], static_mode: str, match: str
) -> None:
    preflight = importlib.import_module("worldmodel_dx.core.runner.preflight")
    validator = preflight.validate_plans_declaration

    with pytest.raises(ValueError, match=match):
        validator(env=env, entry_params=entry, static_mode=static_mode)


def test_valid_plans_declaration_returns_inert_effective_contract_without_resources() -> None:
    preflight = importlib.import_module("worldmodel_dx.core.runner.preflight")
    validator = preflight.validate_plans_declaration

    declaration = validator(
        env="synthetic",
        entry_params={"contract": _valid_plans_contract(), "stride": 2},
        static_mode="fixed_pool",
    )

    assert declaration.mode == "fixed_pool"
    assert declaration.stride == 2
    assert declaration.contract.task.episodes == 3
    assert not hasattr(declaration, "adapter")
    assert not hasattr(declaration, "windows")


def test_plans_schema_declares_canonical_task_uids_for_native_comparisons() -> None:
    module = "worldmodel_dx.core.artifacts.plans.producer"
    assert "episodes.task_ids" in _names(_producer_schema(module, mode="closed_loop"))
    assert "episodes.task_ids" in _names(_producer_schema(module, mode="control"))
    assert "episodes.task_ids" not in _names(
        _producer_schema(module, mode="fixed_pool", selector="latent_mse")
    )
