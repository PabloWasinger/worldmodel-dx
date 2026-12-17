"""Runner integration for the four planning instruments (design.md decisions 7-9; spec.md
`planning-instruments`, "Runner integration"; tasks.md 4.1: "the four instruments run through
`run_resolved` on plans of `synthetic:perfect` produced with the fixture contract, controls
resolved from a control-mode artifact of the same contract and from shuffled costs,
`metrics.json` per instrument, index naming the plans artifact"). The project rules
instruments.md` split -- "one synthetic with a known answer, one integration run through the
runner on the synthetic fixture" -- puts exact known-answer numbers in tasks 2.1/2.2/3.1/3.2's
own test files; this one is the second half, plumbing only: does the instrument actually run
through `run_resolved`, and does `metrics.json`/the index carry the shape spec.md names.

Red phase (this task, 4.1): none of the four directories under `src/worldmodel_dx/instruments/
planning/` carries a `requires.yaml` yet -- removed at task 2.2's own review (progress.md
"2.2 (ledger by the orchestrating session)": "removed the four placeholder `requires.yaml` of
the skeleton (they broke registry discovery for the whole tree) ... task 4.2 writes the real
files"). `core.runner.registry.discover()` therefore returns nothing for any of
`"planning/certified_success"`, `"planning/selection_availability"`, `"planning/
calibration_gap"`, `"planning/control_resolution"` -- and `run_instrument` (`core/runner/
run.py`) checks `spec.instrument in instruments` *before* it resolves a model, a dataset or
any artifact, so every test below raises `ValueError: unknown instrument: ...` immediately --
"fails before the registry finds the instruments" (tasks.md 4.1's own verify wording),
independent of every judgment call below. Made green by tasks 4.0/4.0a/4.2.

Judgment calls this file pins for that implementer (`tests/core/test_runner.py`'s own
precedent, module docstring: "judgment calls this file pins ... none of them touch a
protected surface -- task 4.1 only writes this file"):

1. `env` names `SyntheticWorldAdapter.env_id` verbatim (`core/env/adapters/synthetic.py`):
   `"synthetic/PushWorld-v1"` -- design decision 7's `ADAPTERS` registry key for the synthetic
   world, task 4.0's own job to add.
2. The fixture contract reaches `produce_plans` without a change to `producer.py` (not in
   this proposal's protected-surface list for *any* task): `produce_plans` already declares
   `adapter`, `windows`, `contract`, `planner`, `cost`, `oracle`, `solver` by name, and
   `resolve.py::_producer_kwargs` already matches `resolve_artifacts`' common arguments to a
   producer's own parameter names. This file's instrument-run `params` therefore carry a
   nested `contract` dict shaped exactly like `EvaluationContract.to_dict()`
   (`plans/contracts.py`) plus a `stride`; `resolve_artifacts` (`resolve.py`, authorized) is
   the one place that turns `env` and that dict into the adapter/contract/windows/planner/
   cost/oracle/solver objects `produce_plans` already accepts.
3. Every planner/task number below is `tests/core/plans/test_producer.py`'s own proven
   fixture ("deliberately small and fast"; its screening parameters -- `goal_offset`,
   `stride`, `min_block_displacement` -- are that file's own "already known non-empty and
   reliable" values), so `select_goal_windows` keeps returning a reliable pool here too.
4. `certified_success`/`control_resolution`'s threshold-derived and per-dimension fields:
   task 1.2 added state layout and state kinds to native metadata, so task 2.2 now computes
   per-dimension errors from the stored final/goal states. The synthetic adapter labels all
   four dimensions linear. The native producer persists best criterion distances under the
   plural `episodes.best_criterion_distances` key, consumed by the shared accessor.

A further gap, confirmed during this task's own research (not previously logged, the same
shape task 3.1's progress.md entry already flagged for these two instruments' known-answer
tests -- "presently only exercisable end-to-end on imported artifacts"): `selection_
availability/measure.py` and `calibration_gap/measure.py` read `adaptive`/`fixed_pool` array
names an *imported* v3 bundle carries (`adaptive`: `final_costs`, `official_success`,
`final_success`, `refined_mean_final_cost`, `refined_mean_final_success`; `fixed_pool`:
`task_final_costs`, `final_success`, per-selector `<name>_predicted_costs`/`<name>_real_
costs`) that `producer.py::_produce_closed_loop`/`_produce_fixed_pool` do not write at all
(they write `episode_ids`, `replan_index`, `selector_costs`, `true_costs` for `adaptive`;
`episode_ids`, `actions`, `selector_costs`, `oracle_costs` for `fixed_pool`) -- a hard
`KeyError` on a *native* artifact, not a degrade-to-`None`, and outside every task's
protected-surface allowance in this proposal (`producer.py`/`execution.py`). The two test
functions below are still written against the array shape `measure()` needs, so once the
registry gap above is closed they fail loudly and specifically on this one, rather than being
silently skipped; closing it is a follow-up this proposal's own protected surfaces cannot
reach.

Controls (design decision 9, "controls are artifacts, not recomputation"): `random_policy`/
`oracle` resolve a *separate* `plans` artifact (`mode: control`) from inside `controls.py`
itself -- still a docstring-only skeleton for all four instruments today (unlike `measure.py`,
tasks 2.2/3.2 implemented only the pure in-memory array transform half, `shuffled_costs`'s
own shape). Exactly how a `controls.py` function reaches the store -- a capability no other
instrument's control needs today -- is task 4.0/4.2's own call, so this file only asserts
each control's *name* is present in `metrics.json`, never its values.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra.utils
import numpy as np
import pytest
import torch
import yaml
from omegaconf import OmegaConf

from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.producer import produce_plans
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
)
from worldmodel_dx.core.data.manifest import DEFAULT_SPLIT_SALT, DatasetManifest
from worldmodel_dx.core.model.families.lewm.loading import remap_targets
from worldmodel_dx.core.runner.resolve import (
    _build_plans_kwargs,
    prepare_artifact_calls,
    resolve_data,
    resolve_model,
)
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, RunModel, parse_run
from worldmodel_dx.core.runs.index import append_to_index, find_run
from worldmodel_dx.core.runs.records import RunKind, RunRecord
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import collect

# `SyntheticWorldAdapter.env_id` verbatim (`core/env/adapters/synthetic.py`; judgment call 1).
_ENV_ID = "synthetic/PushWorld-v1"
_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"

# The fixture contract's own numbers: `tests/core/plans/test_producer.py`'s proven values
# (judgment call 3), reproduced here rather than imported, since that file's own module
# docstring notes it fixes a *test-local* `produce_plans` surface, not a public one.
_PROTOCOL = "v3"
_SEED = 0
_GOAL_OFFSET = 5
_MIN_BLOCK_DISPLACEMENT = 0.02
_STRIDE = 3
_EVAL_BUDGET = 6
_NUM_SAMPLES = 8
_N_STEPS = 1
_HORIZON = 3
_TOPK = 2
_VAR_SCALE = 1.0
_RECEDING_HORIZON = 1


class _FrameskipSource:
    """Small synthetic source with frameskip-aligned model windows."""

    def __init__(self, config: SyntheticConfig, *, frameskip: int) -> None:
        self.raw = collect(config, "mixed", n_episodes=8, seed=23)
        self.windows = self.raw.windows(config.history, frameskip)
        self.lengths = [config.max_steps] * 8
        self.clip_indices = [
            (int(ep), int(steps[0]))
            for ep, steps in zip(self.windows.episode_idx, self.windows.step_idx, strict=True)
        ]
        self.config = config

    def __len__(self) -> int:
        return len(self.clip_indices)

    def get_col_data(self, column: str) -> np.ndarray:
        return np.asarray(getattr(self.raw, column))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "pixels": torch.from_numpy(self.windows.pixels[index]),
            "state": torch.from_numpy(self.windows.state[index]),
            "action": torch.from_numpy(self.windows.action[index].reshape(self.config.history, -1)),
        }

    def manifest(self) -> DatasetManifest:
        return DatasetManifest(
            dataset_id="runner-frameskip-fixture",
            content_hash="sha256:runner-frameskip-fixture",
            dataset_uid="runner-frameskip-fixture",
            n_episodes=8,
            split_salt=DEFAULT_SPLIT_SALT,
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            env_id=_ENV_ID,
            collection_config={"env_kwargs": {"max_speed": self.config.max_speed}},
            version=3,
        )


def _tiny_trained_run(outputs_root: Path, *, action_width: int) -> str:
    """Train the action encoder for one SGD step, then index the real tiny checkpoint."""
    config = f"""
_target_: jepa_interp.models.jepa.JEPA
encoder:
  _target_: stable_pretraining.backbone.utils.vit_hf
  size: tiny
  patch_size: 8
  image_size: 16
  pretrained: false
  use_mask_token: false
  hidden_size: 32
  num_hidden_layers: 1
  num_attention_heads: 2
  intermediate_size: 128
predictor:
  _target_: jepa_interp.models.module.ARPredictor
  num_frames: 3
  input_dim: 32
  hidden_dim: 32
  output_dim: 32
  depth: 1
  heads: 2
  mlp_dim: 128
  dim_head: 16
  dropout: 0.0
  emb_dropout: 0.0
action_encoder:
  _target_: jepa_interp.models.module.Embedder
  input_dim: {action_width}
  emb_dim: 32
projector:
  _target_: jepa_interp.models.module.MLP
  input_dim: 32
  output_dim: 32
  hidden_dim: 64
  norm_fn:
    _target_: torch.nn.BatchNorm1d
    _partial_: true
pred_proj:
  _target_: jepa_interp.models.module.MLP
  input_dim: 32
  output_dim: 32
  hidden_dim: 64
  norm_fn:
    _target_: torch.nn.BatchNorm1d
    _partial_: true
"""
    run_id = f"tiny-trained-action-{action_width}"
    run_dir = outputs_root / "runs" / run_id
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    config_path = (
        "model:\n"
        + "\n".join(f"  {line}" for line in config.strip().splitlines())
        + "\ninput_norm: false\n"
    )
    (run_dir / "config.yaml").write_text(config_path)
    jepa = hydra.utils.instantiate(remap_targets(OmegaConf.create(config)))
    action_encoder = jepa.action_encoder
    before = action_encoder.patch_embed.weight.detach().clone()
    optimizer = torch.optim.SGD(action_encoder.parameters(), lr=1e-2)
    action_blocks = torch.tensor(
        [[[0.2, -0.1, 0.4, -0.3]], [[-0.5, 0.1, 0.3, 0.2]]], dtype=torch.float32
    )
    loss = action_encoder(action_blocks).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, action_encoder.patch_embed.weight)
    torch.save(
        {"state_dict": {f"model.{key}": value for key, value in jepa.state_dict().items()}},
        checkpoints / "last.ckpt",
    )
    append_to_index(
        outputs_root,
        RunRecord(
            run_id=run_id,
            kind=RunKind.TRAIN,
            run_dir=str(run_dir),
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            why="tiny fixture with one SGD action-encoder update on action-block MSE",
            seed=0,
            model=None,
            env=_ENV_ID,
            dataset_id=None,
            dataset_content_hash=None,
            inputs=(),
            tags={},
            source="native",
            commit=None,
            legacy_dir=None,
        ),
    )
    return run_id


def _planner_params(*, selector: str) -> dict[str, Any]:
    return {
        "horizon": _HORIZON,
        "num_samples": _NUM_SAMPLES,
        "n_steps": _N_STEPS,
        "topk": _TOPK,
        "var_scale": _VAR_SCALE,
        "receding_horizon": _RECEDING_HORIZON,
        "warm_start": True,
        "cost": selector,
        "open_loop": False,
    }


def _task_params(*, episodes: int) -> dict[str, Any]:
    return {
        "episodes": episodes,
        "goal_offset": _GOAL_OFFSET,
        "eval_budget": _EVAL_BUDGET,
        "min_block_displacement": _MIN_BLOCK_DISPLACEMENT,
    }


def _contract_params(*, mode: str, selector: str, episodes: int) -> dict[str, Any]:
    """The fixture contract, nested exactly like `EvaluationContract.to_dict()`
    (`plans/contracts.py`) -- judgment call 2: `entry_params["contract"]` for `resolve_
    artifacts` to turn into the objects `produce_plans` already declares by name."""
    return {
        "protocol": _PROTOCOL,
        "mode": mode,
        "selector": selector,
        "seed": _SEED,
        "planner": _planner_params(selector=selector),
        "task": _task_params(episodes=episodes),
    }


def _instrument_spec(name: str, *, mode: str, selector: str, episodes: int) -> RunModel:
    """One `InstrumentRun` for `"planning/<name>"` on the fixture contract (judgment calls
    1-3, module docstring)."""
    return parse_run(
        {
            "kind": "instrument",
            "name": f"planning-{name.replace('_', '-')}-integration",
            "why": (
                "tasks.md 4.1: run the planning instruments through run_resolved on plans of "
                "synthetic:perfect produced with the fixture contract"
            ),
            "instrument": f"planning/{name}",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": _ENV_ID,
            "params": {
                "contract": _contract_params(mode=mode, selector=selector, episodes=episodes),
                "stride": _STRIDE,
            },
        }
    )


def test_plans_bridge_passes_screening_stride_for_every_mode(tmp_path: Path) -> None:
    model, identity, _action_scaler = resolve_model(_MODEL_REF, outputs_root=tmp_path)
    dataset, composition_spec = resolve_data(_DATA_REF)
    budget = Budget(n_windows=6, n_episodes=2, horizons=[1, 2])

    for mode in ("control", "closed_loop", "fixed_pool"):
        requires = {
            "plans": {
                "contract": _contract_params(mode=mode, selector="latent_mse", episodes=2),
                "stride": _STRIDE,
            }
        }
        prepared = prepare_artifact_calls(
            requires,
            store=None,
            model=model,
            identity=identity,
            dataset=dataset,
            spec=composition_spec,
            budget=budget,
            split="test",
            env=_ENV_ID,
        )

        assert len(prepared) == 1
        assert prepared[0][2]["screening_stride"] == _STRIDE


def _assert_index_names_the_plans_artifact(record: Any, tmp_path: Path) -> None:
    """Spec.md "Runner integration": "the index names the plans artifact" -- `record.inputs`
    (and the same record read back through the persisted index) names at least one
    `artifact:<hash>` input."""
    assert any(entry.startswith("artifact:") for entry in record.inputs), record.inputs
    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert indexed.inputs == record.inputs


# ================================================================================================
# certified_success: episodes.* only, controls random_policy and oracle (design.md "What
# Changes"; decision 3, decision 9).
# ================================================================================================


def test_plans_bridge_uses_manifest_world_and_trained_frameskip_action_block(
    tmp_path: Path,
) -> None:
    """A checkpoint with a trained action encoder maps width-4 blocks to two raw 2D actions."""
    config = SyntheticConfig(max_steps=18, history=3, frameskip=2, max_speed=0.04)
    source = _FrameskipSource(config, frameskip=2)
    manifest = source.manifest()
    dataset = CombinedDataset(
        [LoadedSource(source, manifest, frozenset(range(manifest.n_episodes)))]
    )
    spec = CompositionSpec(
        sources=[SourceSpec("runner-frameskip-fixture", "all")],
        format=None,
        num_steps=3,
        frameskip=2,
    )
    run_id = _tiny_trained_run(tmp_path, action_width=4)
    model, model_identity, _ = resolve_model(f"run:{run_id}", outputs_root=tmp_path)
    assert model.action_dim == 4

    contract = EvaluationContract(
        protocol="v3",
        mode="closed_loop",
        selector="latent_mse",
        seed=4,
        planner=PlannerContract(
            horizon=2,
            num_samples=4,
            n_steps=1,
            topk=2,
            var_scale=1.0,
            receding_horizon=1,
            warm_start=False,
            cost="latent_mse",
            open_loop=False,
        ),
        task=TaskContract(
            episodes=1,
            goal_offset=6,
            eval_budget=2,
            min_block_displacement=0.0,
        ),
    )
    kwargs = _build_plans_kwargs(
        _ENV_ID,
        {"contract": contract.to_dict(), "stride": 2},
        dataset=dataset,
        spec=spec,
        model=model,
        split="train",
        budget=Budget(),
    )
    adapter = kwargs["adapter"]
    planner = kwargs["planner"]
    assert adapter.world.config.max_speed == pytest.approx(config.max_speed)
    assert planner.action_block == 2
    assert planner.solver.action_dim == 4
    assert kwargs["oracle"].action_block == 2

    predicted_action_widths: list[int] = []
    original_predict = model.predict

    def record_predict(context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        predicted_action_widths.append(int(actions.shape[-1]))
        return original_predict(context, actions)

    model.predict = record_predict
    planned: list[np.ndarray] = []
    original_plan = planner.plan

    def record_plan(context: Any, goal: np.ndarray) -> torch.Tensor:
        actions = original_plan(context, goal)
        planned.append(actions.detach().cpu().numpy())
        return actions

    planner.plan = record_plan
    physical_steps: list[np.ndarray] = []
    original_step = adapter.step

    def record_step(action: np.ndarray) -> Any:
        physical_steps.append(np.asarray(action).copy())
        return original_step(action)

    adapter.step = record_step
    artifact = produce_plans(
        ArtifactStore(tmp_path / "artifacts"),
        model,
        model_identity,
        dataset,
        spec,
        adapter,
        kwargs["windows"],
        contract=contract,
        planner=planner,
        cost=kwargs["cost"],
        oracle=kwargs["oracle"],
        screening_stride=2,
    )

    assert predicted_action_widths and set(predicted_action_widths) == {4}
    assert planned and planned[0].shape == (1, 4)
    expected_physical = adapter.unblock_actions(planned[0], frameskip=2)[0]
    assert expected_physical.shape == (2, 2)
    actual_physical = np.stack(physical_steps)
    assert actual_physical.shape == expected_physical.shape
    np.testing.assert_allclose(actual_physical, expected_physical)
    assert artifact.arrays["episodes.executed_actions"].shape == (1, 2, 2)


def test_certified_success_runs_through_the_runner_on_the_fixture_contract(
    tmp_path: Path,
) -> None:
    spec = _instrument_spec(
        "certified_success", mode="closed_loop", selector="latent_mse", episodes=2
    )

    record = run_resolved(spec, outputs_root=tmp_path)

    assert record.kind is RunKind.INSTRUMENT
    _assert_index_names_the_plans_artifact(record, tmp_path)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["planning/certified_success"]

    assert entry.keys() >= {
        "success_rate",
        "success_rate_ci",
        "official_success_rate",
        "threshold_units_median",
        "per_dim_final_error",
        "n_episodes",
        "oracle_success_rate",
        "model_over_oracle",
        "screened_out",
        "already_solved",
        "controls",
        "comparison_id",
        "comparison_record",
        "certification_contract",
        "measurement_evidence",
        "gate",
        "eligibility",
        "eligibility_reason",
    }
    assert isinstance(entry["success_rate"], float)
    assert 0.0 <= entry["success_rate"] <= 1.0
    assert entry["n_episodes"] > 0
    assert entry["certification_contract"] == {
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
        "uncertainty_seed": 0,
    }
    evidence = entry["measurement_evidence"]
    assert evidence["measurement_run_id"] == record.run_id
    assert {control["run_id"] for control in evidence["controls"]} == {record.run_id}
    assert entry["comparison_id"].startswith("sha256:")
    assert f"comparison:{entry['comparison_id']}" in record.inputs
    assert evidence["estimand"] == "episode_final_success_rate"
    assert evidence["reference"] == f"comparison:{entry['comparison_id']}"
    assert entry["comparison_record"]["schema"] == "planning-comparison-v1"
    # `official_success` is any-time success; the per-step check in `execution.py::
    # ClosedLoopEvaluator._run_episode` also fires on the very last executed state, so
    # `final_success` implies `official_success` by construction -- the rate inequality holds
    # regardless of whether the CEM solver actually solves anything in this fast fixture.
    assert entry["official_success_rate"] >= entry["success_rate"]
    # Native task-1.2 state semantics make per-dimension errors available; derive the
    # integration expectation independently from the exact persisted states and semantics.
    assert entry["threshold_units_median"] is not None
    assert entry["per_dim_final_error_status"] == "defined"
    plans_refs = [
        value.removeprefix("artifact:") for value in record.inputs if value.startswith("artifact:")
    ]
    assert len(plans_refs) == 3
    artifacts = [ArtifactStore(tmp_path).get(reference) for reference in plans_refs]
    assert all(artifact is not None for artifact in artifacts)
    assert {control["reference"] for control in evidence["controls"]} == {
        f"artifact:{artifact.hash}"
        for artifact in artifacts
        if artifact.meta["inputs"]["mode"] == "control"
    }
    by_contract = {
        (
            artifact.meta["inputs"]["contract"]["mode"],
            artifact.meta["inputs"]["contract"]["selector"],
        ): artifact
        for artifact in artifacts
    }
    assert set(by_contract) == {
        ("closed_loop", "latent_mse"),
        ("control", "oracle"),
        ("control", "random"),
    }
    primary = by_contract[("closed_loop", "latent_mse")]
    expected_primary = _contract_params(mode="closed_loop", selector="latent_mse", episodes=2)
    for (mode, selector), artifact in by_contract.items():
        contract = artifact.meta["inputs"]["contract"]
        expected = dict(expected_primary)
        expected["mode"] = mode
        expected["selector"] = selector
        assert contract == expected
        assert artifact.meta["screening"] == primary.meta["screening"]
        assert artifact.meta["certification_contract"] == entry["certification_contract"]
        assert artifact.meta["comparison_record"] == primary.meta["comparison_record"]
        assert artifact.meta["comparison_id"] == entry["comparison_id"]
    layout = primary.meta["state_layout"]
    kinds = primary.meta["state_kinds"]
    assert len(layout) == len(kinds)
    assert set(kinds) == {"linear"}
    differences = np.abs(
        primary.arrays["episodes.final_states"] - primary.arrays["episodes.goal_states"]
    )
    expected_per_dim = {
        name: float(differences[:, index].mean()) for index, name in enumerate(layout)
    }
    assert entry["per_dim_final_error"] == pytest.approx(expected_per_dim)

    config = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())
    realized = config["execution"]["realized"]["artifacts"]
    assert config["params"]["certification"] == entry["certification_contract"]
    assert set(realized) == {"plans", "oracle_plans", "random_plans"}
    assert {item["cache_status"] for item in realized.values()} == {"computed"}
    assert set(entry["controls"]) == {"random_policy", "oracle"}
    assert config["params"]["certification"] == entry["certification_contract"]


# ================================================================================================
# control_resolution: episodes.* only, control random_policy (design.md decision 6, decision
# 9).
# ================================================================================================


def test_descriptive_profile_projects_out_unselected_certification_controls(
    tmp_path: Path,
) -> None:
    """A declared descriptive scope resolves only its selected aliases through the runner."""
    spec = _instrument_spec(
        "certified_success", mode="closed_loop", selector="latent_mse", episodes=2
    )
    profile = {
        "evidence_target": "descriptive",
        "required_control_kinds": [],
        "intentionally_unavailable": ["matched_controls", "validity_gate", "uncertainty"],
    }
    spec = spec.model_copy(update={"params": {**spec.params, "certification": profile}})

    record = run_resolved(spec, outputs_root=tmp_path)

    plans_refs = [
        value.removeprefix("artifact:") for value in record.inputs if value.startswith("artifact:")
    ]
    assert len(plans_refs) == 1
    artifact = ArtifactStore(tmp_path).get(plans_refs[0])
    assert artifact is not None
    assert artifact.meta["inputs"]["contract"] == _contract_params(
        mode="closed_loop", selector="latent_mse", episodes=2
    )

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["planning/certified_success"]
    assert metrics["oracle_success_rate"] is None
    assert "controls" not in metrics

    config = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())
    assert config["params"]["certification"]["evidence_target"] == "descriptive"
    assert config["params"]["certification"]["required_control_kinds"] == []
    assert (
        config["params"]["certification"]["intentionally_unavailable"]
        == profile["intentionally_unavailable"]
    )
    assert set(config["execution"]["realized"]["artifacts"]) == {"plans"}


def test_certified_success_requires_yaml_has_unique_mapping_keys() -> None:
    """Duplicate YAML keys silently hide required aliases in the default safe loader."""
    requirements_path = (
        Path(__file__).parents[3]
        / "src/worldmodel_dx/instruments/planning/certified_success/requires.yaml"
    )

    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def construct_unique_mapping(
        loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
    ) -> dict[str, Any]:
        loader.flatten_mapping(node)
        mapping: dict[str, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(f"duplicate YAML mapping key: {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    UniqueKeyLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_unique_mapping
    )
    with requirements_path.open() as stream:
        requirements = yaml.load(stream, Loader=UniqueKeyLoader)

    assert set(requirements["artifacts"]) == {"plans", "oracle_plans", "random_plans"}


def test_control_resolution_runs_through_the_runner_on_the_fixture_contract(
    tmp_path: Path,
) -> None:
    spec = _instrument_spec(
        "control_resolution", mode="closed_loop", selector="latent_mse", episodes=2
    )

    record = run_resolved(spec, outputs_root=tmp_path)

    assert record.kind is RunKind.INSTRUMENT
    _assert_index_names_the_plans_artifact(record, tmp_path)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["planning/control_resolution"]

    assert entry.keys() >= {
        "frac_within_2_thresholds",
        "frac_within_5_thresholds",
        "threshold_units_mean",
        "threshold_units_median",
        "difficulty_bins",
        "controls",
    }
    assert entry["frac_within_2_thresholds"] is not None
    assert entry["frac_within_5_thresholds"] is not None
    assert entry["threshold_units_mean"] is not None
    assert entry["threshold_units_median"] is not None
    assert sum(item["n"] for item in entry["difficulty_bins"]) > 0
    assert [entry["n"] for entry in entry["difficulty_bins"]] == [0, 0, 2, 0]

    assert set(entry["controls"]) == {"random_policy"}

    plans_refs = [
        value.removeprefix("artifact:") for value in record.inputs if value.startswith("artifact:")
    ]
    assert len(plans_refs) == 2
    artifacts = [ArtifactStore(tmp_path).get(reference) for reference in plans_refs]
    assert all(artifact is not None for artifact in artifacts)
    contracts = {
        (
            artifact.meta["inputs"]["contract"]["mode"],
            artifact.meta["inputs"]["contract"]["selector"],
        ): artifact
        for artifact in artifacts
    }
    assert set(contracts) == {("closed_loop", "latent_mse"), ("control", "random")}
    primary = contracts[("closed_loop", "latent_mse")]
    random_control = contracts[("control", "random")]
    assert primary.meta["screening"] == random_control.meta["screening"]

    second_record = run_resolved(spec, outputs_root=tmp_path)
    second_config = yaml.safe_load((Path(second_record.run_dir) / "config.yaml").read_text())
    reused = second_config["execution"]["realized"]["artifacts"]
    assert {name: item["cache_status"] for name, item in reused.items()} == {
        "plans": "reused",
        "random_plans": "reused",
    }
    assert set(second_record.inputs) == set(record.inputs)


# ================================================================================================
# selection_availability: adaptive.* only, control shuffled_costs (design.md "What Changes";
# decision 9). Array-name gap: module docstring's own "further gap" paragraph.
# ================================================================================================


def test_selection_availability_runs_through_the_runner_on_the_fixture_contract(
    tmp_path: Path,
) -> None:
    spec = _instrument_spec(
        "selection_availability", mode="closed_loop", selector="latent_mse", episodes=2
    )

    record = run_resolved(spec, outputs_root=tmp_path)

    assert record.kind is RunKind.INSTRUMENT
    _assert_index_names_the_plans_artifact(record, tmp_path)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["planning/selection_availability"]

    assert entry.keys() >= {
        "candidate_available_official_rate",
        "candidate_available_final_rate",
        "argmin_final_success_rate",
        "refined_mean_final_success_rate",
        "spearman_final_mean",
        "argmin_regret_median",
        "refined_mean_regret_median",
        "oracle_best_rank_percentile_median",
        "n_replans",
        "selection_failure_fraction",
        "controls",
    }
    assert entry["n_replans"] > 0
    assert set(entry["controls"]) == {"shuffled_costs"}


# ================================================================================================
# calibration_gap: fixed_pool.* only, control shuffled_costs (design.md "What Changes";
# decision 9). Array-name gap: module docstring's own "further gap" paragraph.
# ================================================================================================


def test_calibration_gap_runs_through_the_runner_on_the_fixture_contract(tmp_path: Path) -> None:
    spec = _instrument_spec("calibration_gap", mode="fixed_pool", selector="latent_mse", episodes=1)

    record = run_resolved(spec, outputs_root=tmp_path)

    assert record.kind is RunKind.INSTRUMENT
    _assert_index_names_the_plans_artifact(record, tmp_path)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["planning/calibration_gap"]

    assert "controls" in entry
    assert set(entry["controls"]) == {"shuffled_costs"}

    per_selector = {key: value for key, value in entry.items() if key != "controls"}
    assert per_selector, "calibration_gap must report at least one selector"
    for report in per_selector.values():
        assert report.keys() >= {
            "rho_predicted_mean",
            "rho_real_latent_mean",
            "calibration_gap_mean",
            "spearman_mean",
            "selection_regret_median",
            "oracle_best_rank_percentile_median",
            "selector_best_final_success_rate",
        }


def _pusht_fixture_contract() -> dict[str, Any]:
    contract = _contract_params(mode="closed_loop", selector="latent_mse", episodes=1)
    contract["task"].update(goal_offset=1, eval_budget=2, min_block_displacement=0.0)
    return contract


class _PushTFixtureDataset:
    """Tiny finite PushT state windows for the actual unsupported-oracle runner path."""

    def __init__(self, adapter: Any) -> None:
        self.lengths = [2, 2, 2]
        self.clip_indices = [(episode, 0) for episode in range(len(self.lengths))]
        states = []
        pixels = []
        actions = []
        for episode in range(len(self.lengths)):
            _frame, info = adapter.reset(seed=episode)
            start = np.asarray(info["state"], dtype=np.float64)
            goal = start.copy()
            goal[2] += 40.0 if goal[2] <= 430.0 else -40.0
            states.extend((start, goal))
            pixels.extend(
                np.ascontiguousarray(
                    adapter.render_from_state(state, goal).transpose(2, 0, 1), dtype=np.uint8
                )
                for state in (start, goal)
            )
            actions.extend((np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)))
        self._columns = {
            "state": np.asarray(states, dtype=np.float32),
            "pixels": np.asarray(pixels, dtype=np.uint8),
            "action": np.asarray(actions, dtype=np.float32),
        }

    def __len__(self) -> int:
        return len(self.clip_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode, start = self.clip_indices[index]
        row = episode * 2 + start
        return {
            "pixels": torch.from_numpy(self._columns["pixels"][row : row + 1]),
            "state": torch.from_numpy(self._columns["state"][row : row + 1]),
            "action": torch.from_numpy(self._columns["action"][row : row + 1]),
        }

    def get_col_data(self, column: str) -> np.ndarray:
        return self._columns[column]


def test_actual_pusht_runner_uses_declared_descriptive_profile_without_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from worldmodel_dx.core.env.adapters.pusht import PushTAdapter

    data_adapter = PushTAdapter(render_size=64, frameskip=1)
    source_dataset = _PushTFixtureDataset(data_adapter)
    manifest = DatasetManifest(
        dataset_id="pusht-runner-fixture",
        content_hash="sha256:pusht-runner-fixture",
        dataset_uid="pusht-runner-fixture",
        n_episodes=3,
        split_salt=DEFAULT_SPLIT_SALT,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        env_id="swm/PushT-v1",
        collection_config={"env_kwargs": {}},
        version=3,
    )
    dataset = CombinedDataset(
        [LoadedSource(source_dataset, manifest, frozenset(range(manifest.n_episodes)))]
    )
    composition = CompositionSpec(
        sources=[SourceSpec("pusht-runner-fixture", "all")],
        format=None,
        num_steps=1,
        frameskip=1,
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.run.resolve_data",
        lambda *_args, **_kwargs: (dataset, composition),
    )
    profile = {
        "evidence_target": "descriptive",
        "required_control_kinds": [],
        "intentionally_unavailable": ["matched_controls", "validity_gate", "uncertainty"],
    }
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "pusht-descriptive-certification-fixture",
            "why": "task 4.1: exercise unsupported PushT oracle via the runner",
            "instrument": "planning/certified_success",
            "model": "synthetic:perfect",
            "dataset": "pusht-runner-fixture",
            "env": "swm/PushT-v1",
            "params": {
                "certification": profile,
                "contract": _pusht_fixture_contract(),
                "stride": 1,
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)

    artifacts = [
        value.removeprefix("artifact:") for value in record.inputs if value.startswith("artifact:")
    ]
    assert len(artifacts) == 1
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["planning/certified_success"]
    assert metrics["certification_contract"]["evidence_target"] == "descriptive"
    assert metrics["eligibility"] == "descriptive"
    assert metrics["oracle_unavailable"]["reason"] == "adapter_has_no_oracle_policy"
    config = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())
    assert set(config["execution"]["realized"]["artifacts"]) == {"plans"}


def test_push_t_certification_member_reports_incomplete_without_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fix-slow-suite` task 2.1, superseding this test's own former "preflight refuses
    missing oracle before production": spec.md `native-planning-certification` "Explicit
    unsupported oracle" now reads "inside a suite or instrument run ... SHALL NOT abort the
    run" -- the default certification profile on PushT (no `OraclePolicy`) no longer raises.
    The runner drops the unsupported `oracle_plans` alias, produces the primary plans and the
    still-supported `random_plans` control, and the member reports an incomplete result
    naming the unmet `OraclePolicy` requirement with its target still `certification`."""
    from worldmodel_dx.core.env.adapters.pusht import PushTAdapter

    data_adapter = PushTAdapter(render_size=64, frameskip=1)
    source_dataset = _PushTFixtureDataset(data_adapter)
    manifest = DatasetManifest(
        dataset_id="pusht-certification-fixture",
        content_hash="sha256:pusht-certification-fixture",
        dataset_uid="pusht-certification-fixture",
        n_episodes=3,
        split_salt=DEFAULT_SPLIT_SALT,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        env_id="swm/PushT-v1",
        collection_config={"env_kwargs": {}},
        version=3,
    )
    dataset = CombinedDataset(
        [LoadedSource(source_dataset, manifest, frozenset(range(manifest.n_episodes)))]
    )
    composition = CompositionSpec(
        sources=[SourceSpec("pusht-certification-fixture", "all")],
        format=None,
        num_steps=1,
        frameskip=1,
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.run.resolve_data",
        lambda *_args, **_kwargs: (dataset, composition),
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "pusht-certification-refusal-fixture",
            "why": "task 4.1: default certification cannot invent PushT OraclePolicy",
            "instrument": "planning/certified_success",
            "model": "synthetic:perfect",
            "dataset": "pusht-certification-fixture",
            "env": "swm/PushT-v1",
            "params": {
                "contract": _pusht_fixture_contract(),
                "stride": 1,
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["planning/certified_success"]
    assert metrics["certification_contract"]["evidence_target"] == "certification"
    assert metrics["eligibility"] == "incomplete"
    assert metrics["unmet_requirements"] == {"oracle_plans": "OraclePolicy"}
    assert "OraclePolicy" in metrics["eligibility_reason"]

    config = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())
    realized_artifacts = config["execution"]["realized"]["artifacts"]
    assert "oracle_plans" not in realized_artifacts
    assert set(realized_artifacts) == {"plans", "random_plans"}
