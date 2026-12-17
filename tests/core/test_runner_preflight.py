"""Tests for task3.2's complete runner preflight boundary.

These tests intentionally exercise the public native runner path with tiny temporary
instruments and explicit spies.  They pin the task3.2 contract that declarations are checked
before loading and that every loaded suite member is prepared before the first producer runs.
No real checkpoint, dataset, environment or GPU is used.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from worldmodel_dx.benchmarks.synthetic import write_synthetic_benchmark
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.model.protocol import Site
from worldmodel_dx.core.runner.preflight import (
    peek_dataset_env_ids,
    resolve_run_derived_targets,
    validate_auxiliary_declaration,
    validate_goal_error_attribution_declaration,
    validate_goal_error_attribution_head_declaration,
    validate_lens_declaration,
    validate_lens_head_declaration,
    with_derived_targets_entry_params,
    with_exemplars_entry_params,
    with_head_entry_params,
    with_interventions_entry_params,
    with_lens_entry_params,
    with_sae_entry_params,
    with_source_entry_params,
)
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run

_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"


def _write_benchmarks_root(tmp_path: Path, *, name: str = "synthetic", **overrides: Any) -> Path:
    """A `WMDX_BENCHMARKS` root holding one synthetic benchmark under `name` (the pattern
    `tests/core/test_benchmark_activations.py::_write_benchmark` already uses): `clip_lengths`
    of `(6,)` gives `min_readout_length == 6`, and the default `above` label declares `train`
    and `test` splits."""
    root = tmp_path / "benchmarks_root"
    params: dict[str, Any] = {
        "label": "above",
        "n_groups": 4,
        "clips_per_group": 2,
        "clip_lengths": (6,),
        "seed": 0,
    }
    params.update(overrides)
    write_synthetic_benchmark(root / name, **params)
    return root


def _write_instrument(
    root: Path,
    name: str,
    *,
    artifacts: str,
    measure_source: str,
    model_methods: str = "[]",
) -> str:
    instrument_dir = root / "preflight" / name
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(
        f"artifacts:\n{artifacts}"
        f"model_methods: {model_methods}\nlabels: false\nsimulator: false\n"
        "cost: 1\ndescriptive: true\n"
    )
    (instrument_dir / "measure.py").write_text(measure_source)
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return f"preflight/{name}"


def _loader_spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"model": 0, "data": 0}

    def resolve_model(*args: Any, **kwargs: Any) -> Any:
        calls["model"] += 1
        raise AssertionError("preflight failure must precede model loading")

    def resolve_data(*args: Any, **kwargs: Any) -> Any:
        calls["data"] += 1
        raise AssertionError("preflight failure must precede dataset loading")

    import worldmodel_dx.core.runner.run as run_module

    monkeypatch.setattr(run_module, "resolve_model", resolve_model)
    monkeypatch.setattr(run_module, "resolve_data", resolve_data)
    return calls


@pytest.mark.parametrize(
    ("artifact_yaml", "expected"),
    [
        ("  missing: {artifact: no_such_native_producer}\n", "no_such_native_producer"),
        ("  required: {artifact: preflight_required}\n", "required parameter"),
        ("  '': {}\n", "alias"),
    ],
)
def test_static_instrument_declarations_fail_before_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_yaml: str,
    expected: str,
) -> None:
    """Unknown producers, missing producer arguments and empty aliases are static errors."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "invalid_declaration",
        artifacts=artifact_yaml,
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )

    if "preflight_required" in artifact_yaml:
        module_name = "worldmodel_dx.core.artifacts.preflight_required"
        fake_module = ModuleType(module_name)

        def produce_preflight_required(store: Any, required_parameter: int) -> Artifact:
            return Artifact(
                "required",
                {"required": np.zeros(1, dtype=np.float32)},
                {},
                tmp_path,
            )

        from worldmodel_dx.core.artifacts.output_schema import OutputSchema

        produce_preflight_required.output_schema = lambda **kwargs: OutputSchema.from_names(
            ("required",)
        )

        fake_module.produce_preflight_required = produce_preflight_required
        monkeypatch.setitem(sys.modules, module_name, fake_module)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "invalid_static_declaration",
            "why": "static declarations must be checked before loading",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=expected):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize(
    ("certification", "expected"),
    [
        (
            {
                "evidence_target": "unsupported",
                "required_control_kinds": ["random_policy"],
                "intentionally_unavailable": [],
            },
            "evidence_target",
        ),
        (
            {
                "evidence_target": [],
                "required_control_kinds": ["oracle", "random_policy"],
                "intentionally_unavailable": [],
            },
            "evidence_target",
        ),
        (
            {
                "evidence_target": "descriptive",
                "required_control_kinds": ["unknown_control"],
                "intentionally_unavailable": ["matched_controls"],
            },
            "required_control_kinds",
        ),
        (
            {
                "evidence_target": "descriptive",
                "required_control_kinds": [],
                "intentionally_unavailable": ["invented_marker"],
            },
            "intentionally_unavailable",
        ),
        (
            {
                "evidence_target": "descriptive",
                "required_control_kinds": [],
                "intentionally_unavailable": [],
            },
            "requires unavailable prerequisite markers",
        ),
    ],
)
def test_invalid_certification_profiles_fail_before_model_or_dataset_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    certification: dict[str, Any],
    expected: str,
) -> None:
    """The target and unavailable prerequisites are declarations, not capability fallbacks."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "invalid_certification_profile",
            "why": "certification scope is fixed before any native work",
            "instrument": "planning/certified_success",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic/PushWorld-v1",
            "params": {
                "certification": certification,
                "contract": {
                    "protocol": "v3",
                    "mode": "closed_loop",
                    "selector": "latent_mse",
                    "seed": 0,
                    "planner": {
                        "horizon": 1,
                        "num_samples": 2,
                        "n_steps": 1,
                        "topk": 2,
                        "var_scale": 1.0,
                        "receding_horizon": 1,
                        "warm_start": False,
                        "cost": "latent_mse",
                        "open_loop": False,
                    },
                    "task": {
                        "episodes": 1,
                        "goal_offset": 1,
                        "eval_budget": 1,
                        "min_block_displacement": 0.0,
                    },
                },
                "stride": 1,
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=expected):
        run_resolved(spec, outputs_root=tmp_path)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_control_resolution_rejects_certification_scope_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Certification declarations cannot be silently ignored by another instrument."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unsupported_certification_scope",
            "why": "unsupported certification declarations must fail preflight",
            "instrument": "planning/control_resolution",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic/PushWorld-v1",
            "params": {
                "certification": {
                    "evidence_target": "descriptive",
                    "required_control_kinds": [],
                    "intentionally_unavailable": ["matched_controls"],
                },
                "contract": {
                    "protocol": "v3",
                    "mode": "closed_loop",
                    "selector": "latent_mse",
                    "seed": 0,
                    "planner": {
                        "horizon": 1,
                        "num_samples": 2,
                        "n_steps": 1,
                        "topk": 2,
                        "var_scale": 1.0,
                        "receding_horizon": 1,
                        "warm_start": False,
                        "cost": "latent_mse",
                        "open_loop": False,
                    },
                    "task": {
                        "episodes": 1,
                        "goal_offset": 1,
                        "eval_budget": 1,
                        "min_block_displacement": 0.0,
                    },
                },
                "stride": 1,
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="certification"):
        run_resolved(spec, outputs_root=tmp_path)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_postload_argument_validation_precedes_first_member_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later measure binding error must not let the valid first member produce anything."""
    marker = tmp_path / "first_measure_called"
    instruments_root = tmp_path / "instruments"
    first = _write_instrument(
        instruments_root,
        "valid_first",
        artifacts="  latents: {}\n",
        measure_source=(
            "from pathlib import Path\n"
            f"def measure(latents):\n    Path({str(marker)!r}).write_text('called')\n"
            "    return {'ok': True}\n"
        ),
    )
    second = _write_instrument(
        instruments_root,
        "invalid_second",
        artifacts="  latents: {}\n",
        measure_source="def measure(required_array):\n    return {'ok': True}\n",
    )

    fake_dataset = SimpleNamespace(sources=[], episode_uids=lambda: ["dataset:0"])
    fake_spec = SimpleNamespace()
    fake_artifact = Artifact(
        "preflight-spy-artifact",
        {"latents": np.zeros((1, 1), dtype=np.float32)},
        {},
        tmp_path,
    )
    producer_calls = 0

    import worldmodel_dx.core.runner.run as run_module

    monkeypatch.setattr(
        run_module,
        "resolve_model",
        lambda *args, **kwargs: (SimpleNamespace(), {}, None),
    )
    monkeypatch.setattr(
        run_module,
        "resolve_data",
        lambda *args, **kwargs: (fake_dataset, fake_spec),
    )

    def resolve_artifacts(*args: Any, **kwargs: Any) -> dict[str, Artifact]:
        nonlocal producer_calls
        producer_calls += 1
        return {"latents": fake_artifact}

    monkeypatch.setattr(run_module, "resolve_artifacts", resolve_artifacts)
    spec = parse_run(
        {
            "kind": "suite",
            "name": "postload_binding_failure",
            "why": "all member bindings must be prepared before compute",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"instruments": [{first: {}}, {second: {}}]},
        }
    )

    with pytest.raises(ValueError, match="required_array"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert producer_calls == 0
    assert not marker.exists()
    assert not (tmp_path / "artifacts").exists()


def test_empty_requirements_do_not_invent_arrays_or_load_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A measure cannot request an array that an empty producer declaration cannot provide."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "empty_requirements",
        artifacts="  {}\n",
        measure_source="def measure(latents):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "empty_requirements",
            "why": "empty requirements must not gain conventional arrays",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="latents"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_ambiguous_bare_array_is_rejected_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "ambiguous_bare",
        artifacts=("  first: {artifact: latents}\n  second: {artifact: latents}\n"),
        measure_source="def measure(latents):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "ambiguous_bare",
            "why": "bare names are available only for a unique producer output",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="latents|ambiguous|available"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_plans_static_declaration_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "malformed_plans",
        artifacts="  plans: {artifact: plans, mode: closed_loop}\n",
        measure_source="def measure(episodes):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "malformed_plans",
            "why": "plans declarations are checked before resources",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic",
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="contract|plans"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, "sites"),
        ({"sites": []}, "sites"),
        ({"sites": ["projector.out"], "tokens": "unknown"}, "tokens"),
    ],
)
def test_activations_sites_and_tokens_are_validated_before_model_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    expected: str,
) -> None:
    """`add-model-sites` design decision 7 / spec.md "Missing sites": an omitted, empty or
    non-string `sites`, or an unknown `tokens`, is a static error naming the offending
    parameter, raised before any model is loaded -- whether declared at the run's own
    top level (projected into the alias) or missing from both."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "missing_sites",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "missing_sites",
            "why": "sites/tokens are validated statically, before any model load",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": params,
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=expected):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_sites_and_tokens_project_into_every_activations_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add-model-sites` design decision 7: `sites`/`tokens` declared at the run's own top
    level reach every alias whose producer is `activations`, the same way the `plans`
    `contract` already reaches every `plans` alias -- so static declarations succeed and the
    runner proceeds to load the model, even though neither alias names `sites` itself."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "activations_projection",
        artifacts=("  train: {artifact: activations}\n  test: {artifact: activations}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    reached_model = {"called": False}

    import worldmodel_dx.core.runner.run as run_module

    def stop_after_declarations(*args: Any, **kwargs: Any) -> Any:
        reached_model["called"] = True
        raise RuntimeError("stop before production")

    monkeypatch.setattr(run_module, "resolve_model", stop_after_declarations)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "activations_projection",
            "why": "sites/tokens must reach every activations alias, not just the primary one",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"sites": ["projector.out"], "tokens": "mean"},
        }
    )

    with pytest.raises(RuntimeError, match="stop before production"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert reached_model["called"] is True


def test_head_entry_params_project_and_preserve_the_control_alias_own_label_shuffle_seed() -> None:
    """`add-site-heads` design decision 7: the run's own `head` mapping (site, tokens,
    benchmark, kind, ...) reaches every alias whose producer is `head`, the same precedence
    `with_activations_entry_params` gives `sites`/`tokens` -- and the `control` alias's own
    `label_shuffle_seed`, which the mapping never carries, survives the projection untouched
    (decision 7's own "The `control` alias keeps its own `label_shuffle_seed`")."""
    head_params = {
        "site": "encoder.blocks.1.resid_post",
        "tokens": "cls",
        "kind": "linear",
        "benchmark": "column:state",
    }
    requirements = {
        "head": {},
        "control": {"artifact": "head", "label_shuffle_seed": 0},
        "unrelated": {"artifact": "activations"},
    }

    projected = with_head_entry_params(requirements, {"head": head_params})

    assert projected["head"] == head_params
    assert projected["control"] == {
        "artifact": "head",
        "label_shuffle_seed": 0,
        **head_params,
    }
    assert projected["unrelated"] == {"artifact": "activations"}
    # The projected mapping is never mutated in place.
    assert head_params == {
        "site": "encoder.blocks.1.resid_post",
        "tokens": "cls",
        "kind": "linear",
        "benchmark": "column:state",
    }


def test_head_entry_params_leave_non_head_requirements_untouched_when_absent() -> None:
    """No `head` run parameter declared: requirements pass through unchanged (`head` never
    reaching the aliases is exactly the omission this guards, not this helper's own no-op)."""
    requirements = {"acts": {"artifact": "activations"}}

    assert with_head_entry_params(requirements, {}) is requirements


def test_head_entry_params_sites_expands_one_alias_per_site_in_request_order() -> None:
    """`unify-probes` design.md decisions 3, 4: a run-level `head` mapping's `sites` (in
    place of `site`) expands every `head`-producer alias into `<alias>[<site>]`, one per
    site, in `sites`' own request order -- each carrying its own `site` and the *full*
    `sites` list, plus every other run-level key, and (for `control`) its own untouched
    `label_shuffle_seed` -- while an unrelated alias is left exactly as it was."""
    head_params = {
        "sites": ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
        "tokens": "cls",
        "kind": "linear",
        "benchmark": "column:state",
    }
    requirements = {
        "head": {"artifact": "head"},
        "control": {"artifact": "head", "label_shuffle_seed": 0},
        "unrelated": {"artifact": "activations"},
    }

    projected = with_head_entry_params(requirements, {"head": head_params})

    assert list(projected) == [
        "head[encoder.blocks.0.resid_post]",
        "head[encoder.blocks.1.resid_post]",
        "control[encoder.blocks.0.resid_post]",
        "control[encoder.blocks.1.resid_post]",
        "unrelated",
    ]
    assert projected["head[encoder.blocks.0.resid_post]"] == {
        "artifact": "head",
        "tokens": "cls",
        "kind": "linear",
        "benchmark": "column:state",
        "site": "encoder.blocks.0.resid_post",
        "sites": ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
    }
    assert projected["head[encoder.blocks.1.resid_post]"] == {
        "artifact": "head",
        "tokens": "cls",
        "kind": "linear",
        "benchmark": "column:state",
        "site": "encoder.blocks.1.resid_post",
        "sites": ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
    }
    assert projected["control[encoder.blocks.0.resid_post]"] == {
        "artifact": "head",
        "label_shuffle_seed": 0,
        "tokens": "cls",
        "kind": "linear",
        "benchmark": "column:state",
        "site": "encoder.blocks.0.resid_post",
        "sites": ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
    }
    assert projected["unrelated"] == {"artifact": "activations"}
    # The projected mapping is never mutated in place.
    assert head_params["sites"] == [
        "encoder.blocks.0.resid_post",
        "encoder.blocks.1.resid_post",
    ]


def test_head_entry_params_a_single_site_keeps_todays_alias_shape() -> None:
    """`sites` absent from the `head` mapping keeps today's single-alias projection exactly
    (`unify-probes` design.md decision 3: "a single `site` keeps today's flat result") --
    the failure mode "a single `site` changing today's aliases or result shape"."""
    head_params = {
        "site": "encoder.blocks.1.resid_post",
        "tokens": "cls",
        "kind": "linear",
        "benchmark": "column:state",
    }
    requirements = {"head": {}, "control": {"artifact": "head", "label_shuffle_seed": 0}}

    projected = with_head_entry_params(requirements, {"head": head_params})

    assert list(projected) == ["head", "control"]
    assert projected["head"] == head_params
    assert projected["control"] == {
        "artifact": "head",
        "label_shuffle_seed": 0,
        **head_params,
    }


def test_head_entry_params_site_and_sites_together_fails() -> None:
    """Scenario "`site` and `sites` together": declaring both keys in the run-level `head`
    mapping fails naming both, before any alias is expanded."""
    head_params = {
        "site": "encoder.blocks.1.resid_post",
        "sites": ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
        "kind": "linear",
        "benchmark": "column:state",
    }
    requirements = {"head": {}}

    with pytest.raises(ValueError, match="site.*sites"):
        with_head_entry_params(requirements, {"head": head_params})


def test_head_entry_params_sites_must_be_a_non_empty_list() -> None:
    requirements = {"head": {}}

    with pytest.raises(ValueError, match="sites"):
        with_head_entry_params(
            requirements, {"head": {"sites": [], "kind": "linear", "benchmark": "column:state"}}
        )


def test_sae_entry_params_project_into_every_sae_alias() -> None:
    """`add-sae` design.md decision 3: the run's own `sae` mapping reaches every alias whose
    producer is `sae`, the same `with_head_entry_params` precedence -- and a run with no `sae`
    parameter leaves every requirement untouched (failure mode "the run-level `sae` mapping not
    reaching the alias")."""
    sae_params = {
        "site": "encoder.blocks.1.resid_post",
        "tokens": "cls",
        "k": 4,
        "expansion": 2,
    }
    requirements = {
        "sae": {},
        "other_sae": {"artifact": "sae", "steps": 500},
        "unrelated": {"artifact": "activations"},
    }

    projected = with_sae_entry_params(requirements, {"sae": sae_params})

    assert projected["sae"] == sae_params
    assert projected["other_sae"] == {"artifact": "sae", "steps": 500, **sae_params}
    assert projected["unrelated"] == {"artifact": "activations"}
    # The projected mapping is never mutated in place.
    assert sae_params == {
        "site": "encoder.blocks.1.resid_post",
        "tokens": "cls",
        "k": 4,
        "expansion": 2,
    }

    assert with_sae_entry_params(requirements, {}) is requirements


@pytest.mark.parametrize(
    ("head_params", "expected"),
    [
        (
            {"site": "encoder.blocks.1.resid_post", "kind": "bogus", "benchmark": "column:state"},
            "kind",
        ),
        (
            {"site": "encoder.blocks.1.resid_post", "kind": "linear", "benchmark": "bogus"},
            "benchmark",
        ),
        (
            {"site": "encoder.blocks.1.resid_post", "tokens": "cls"},
            "kind",
        ),
        # `unify-probes` spec "Training knobs refused": a closed-form `linear` head has no
        # optimizer grid and no epochs, and says so before any model loads.
        (
            {
                "site": "encoder.blocks.1.resid_post",
                "kind": "linear",
                "benchmark": "column:state",
                "grid": [{"lr": 0.01, "weight_decay": 0.01}],
            },
            "'linear' together with 'grid'",
        ),
        (
            {
                "site": "encoder.blocks.1.resid_post",
                "kind": "linear",
                "benchmark": "column:state",
                "epochs": 5,
            },
            "'linear' together with 'epochs'",
        ),
    ],
)
def test_head_kind_and_benchmark_are_validated_before_model_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head_params: dict[str, Any],
    expected: str,
) -> None:
    """`add-site-heads` design decision 7: an unknown `kind` or `benchmark` -- or a `head`
    mapping missing `kind` entirely -- is a static error raised before any model loads,
    whether the run declares it through the projected `head` mapping or not at all."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "unknown_head_params",
        artifacts="  head: {artifact: head}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unknown_head_params",
            "why": "head kind/benchmark are validated statically, before any model load",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"head": head_params},
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=expected):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_head_params_project_into_every_head_alias_and_reach_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add-site-heads` design decision 7: `head` declared at the run's own top level reaches
    every alias whose producer is `head`, the same way `sites`/`tokens` reach every
    `activations` alias -- so static declarations succeed and the runner proceeds to load the
    model, even though neither alias names `kind`/`benchmark`/`site` itself."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "head_projection",
        artifacts=(
            "  primary: {artifact: head}\n  control: {artifact: head, label_shuffle_seed: 0}\n"
        ),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    reached_model = {"called": False}

    import worldmodel_dx.core.runner.run as run_module

    def stop_after_declarations(*args: Any, **kwargs: Any) -> Any:
        reached_model["called"] = True
        raise RuntimeError("stop before production")

    monkeypatch.setattr(run_module, "resolve_model", stop_after_declarations)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "head_projection",
            "why": "head must reach every head alias, not just the primary one",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "head": {
                    "site": "encoder.blocks.1.resid_post",
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                }
            },
        }
    )

    with pytest.raises(RuntimeError, match="stop before production"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert reached_model["called"] is True


# `add-unit-exemplars` task 3.1: `exemplars` projection and static units-kind validation


def test_exemplars_entry_params_project_and_preserve_the_control_alias_own_keys() -> None:
    """`add-unit-exemplars` design decision 3: the run's own `exemplars` mapping (`units`,
    `tokens`, `aggregate`, `k`, `select`) reaches every alias whose producer is `exemplars`,
    the same precedence `with_head_entry_params` gives its own `head` mapping -- an alias's own
    key the mapping never carries survives the projection untouched."""
    exemplars_params = {
        "units": {"kind": "neuron", "site": "encoder.blocks.1.resid_post", "index": [0]},
        "tokens": "cls",
        "k": 4,
        "select": [0],
    }
    requirements = {
        "exemplars": {},
        "control": {"artifact": "exemplars", "seed": 0},
        "unrelated": {"artifact": "activations"},
    }

    projected = with_exemplars_entry_params(requirements, {"exemplars": exemplars_params})

    assert projected["exemplars"] == exemplars_params
    assert projected["control"] == {"artifact": "exemplars", "seed": 0, **exemplars_params}
    assert projected["unrelated"] == {"artifact": "activations"}


def test_exemplars_entry_params_leave_non_exemplars_requirements_untouched_when_absent() -> None:
    """No `exemplars` run parameter declared: requirements pass through unchanged."""
    requirements = {"acts": {"artifact": "activations"}}

    assert with_exemplars_entry_params(requirements, {}) is requirements


def test_exemplars_unknown_units_kind_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add-unit-exemplars` design decision 3/task 3.1: an unknown `units.kind` is a static
    error, raised by `exemplars.py::output_schema` before any model or dataset loads (task
    3.1's own "a bad units spec loading a model before failing")."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "unknown_units_kind",
        artifacts="  primary: {artifact: exemplars}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unknown_units_kind",
            "why": "an unknown units kind is validated statically, before any model load",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "exemplars": {
                    "units": {"kind": "bogus", "site": "encoder.blocks.1.resid_post"},
                    "select": [0],
                }
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="bogus"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_exemplars_params_project_into_every_exemplars_alias_and_reach_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add-unit-exemplars` design decision 3: `exemplars` declared at the run's own top level
    reaches every alias whose producer is `exemplars`, so static declarations succeed and the
    runner proceeds to load the model."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "exemplars_projection",
        artifacts="  primary: {artifact: exemplars}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    reached_model = {"called": False}

    import worldmodel_dx.core.runner.run as run_module

    def stop_after_declarations(*args: Any, **kwargs: Any) -> Any:
        reached_model["called"] = True
        raise RuntimeError("stop before production")

    monkeypatch.setattr(run_module, "resolve_model", stop_after_declarations)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "exemplars_projection",
            "why": "exemplars must reach every exemplars alias",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "exemplars": {
                    "units": {
                        "kind": "neuron",
                        "site": "encoder.blocks.1.resid_post",
                        "index": [0],
                    },
                    "select": [0],
                }
            },
        }
    )

    with pytest.raises(RuntimeError, match="stop before production"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert reached_model["called"] is True


def test_interventions_entry_params_project_into_model_calling_aliases_only() -> None:
    """`add-interventions` design decision 6: the run's own `interventions` list reaches
    every alias whose producer calls the model directly (`latents`, `activations`,
    `transitions`, `rollouts`, `surprise`, `head`), and a `plans` alias only when its own
    (already-merged) contract is model-backed (`mode` `closed_loop`/`fixed_pool`) -- a
    `plans` alias in `control` mode (the `oracle`/`random_policy` selectors, design decision
    5: "Plans controls that never call the model are unaffected") is left untouched, exactly
    like `with_head_entry_params` leaves the control alias's own `label_shuffle_seed`
    untouched."""
    interventions = [{"site": "encoder.blocks.1.resid_post", "op": "scale", "where": "cls"}]
    requirements = {
        "lat": {"artifact": "latents"},
        "acts": {"artifact": "activations"},
        "trans": {"artifact": "transitions"},
        "rollouts": {"artifact": "rollouts"},
        "surprise": {"artifact": "surprise"},
        "head": {"artifact": "head"},
        "plans": {"artifact": "plans", "contract": {"mode": "closed_loop"}},
        "oracle_plans": {"artifact": "plans", "contract": {"mode": "control"}},
        "unrelated": {"artifact": "activations"},
    }

    projected = with_interventions_entry_params(requirements, {"interventions": interventions})

    for alias in ("lat", "acts", "trans", "rollouts", "surprise", "head", "plans", "unrelated"):
        assert projected[alias]["interventions"] == interventions
    assert "interventions" not in projected["oracle_plans"]
    # The projected mapping is never mutated in place.
    assert interventions == [{"site": "encoder.blocks.1.resid_post", "op": "scale", "where": "cls"}]


def test_interventions_entry_params_leave_requirements_untouched_when_absent() -> None:
    requirements = {"acts": {"artifact": "activations"}}

    assert with_interventions_entry_params(requirements, {}) is requirements


# ---------------------------------------------------------------------------
# `add-benchmarks` task 4.1: `source` projection and preflight benchmark resolution
# ---------------------------------------------------------------------------


def test_source_entry_params_project_into_activations_and_head_aliases_only() -> None:
    """`add-benchmarks` design decision 6: the run's own `source` mapping reaches every alias
    whose producer is `activations` or `head`, the same precedence `with_activations_entry_params`
    gives `sites`/`tokens` -- an alias's own `split` is left untouched, and an unrelated
    producer (`plans`) never receives it."""
    source = {"benchmark": "synthetic", "frames": 3}
    requirements = {
        "acts": {"artifact": "activations", "split": "train"},
        "head": {"artifact": "head", "site": "encoder.blocks.1.resid_post"},
        "unrelated": {"artifact": "plans"},
    }

    projected = with_source_entry_params(requirements, {"source": source})

    assert projected["acts"] == {"artifact": "activations", "split": "train", "source": source}
    assert projected["head"] == {
        "artifact": "head",
        "site": "encoder.blocks.1.resid_post",
        "source": source,
    }
    assert projected["unrelated"] == {"artifact": "plans"}
    # The projected mapping is never mutated in place.
    assert source == {"benchmark": "synthetic", "frames": 3}


def test_source_entry_params_leave_requirements_untouched_when_absent() -> None:
    requirements = {"acts": {"artifact": "activations"}}

    assert with_source_entry_params(requirements, {}) is requirements


def test_source_reaches_activations_and_head_aliases_and_proceeds_to_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A well-formed benchmark `source` passes every preflight check and the runner proceeds
    to load the model -- mirroring `test_head_params_project_into_every_head_alias_and_reach_
    model_loading`'s own stop-before-production pattern."""
    benchmarks_root = _write_benchmarks_root(tmp_path)
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))

    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "source_projection",
        artifacts=("  acts: {artifact: activations, split: train}\n  head: {artifact: head}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    reached_model = {"called": False}

    import worldmodel_dx.core.runner.run as run_module

    def stop_after_declarations(*args: Any, **kwargs: Any) -> Any:
        reached_model["called"] = True
        raise RuntimeError("stop before production")

    monkeypatch.setattr(run_module, "resolve_model", stop_after_declarations)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "source_projection",
            "why": "source must reach every activations/head alias before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "source": {"benchmark": "synthetic", "frames": 3},
                "head": {
                    "site": "encoder.blocks.1.resid_post",
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "external",
                },
            },
        }
    )

    with pytest.raises(RuntimeError, match="stop before production"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert reached_model["called"] is True


# `add-inlp` task 3.1: `inlp` projection and static task/stop checks


def test_inlp_multiclass_external_benchmark_refused_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Multiclass refused": an `external` benchmark with more than two classes fails
    naming the benchmark and its class count, before any model loads. `sites` and the run's own
    `inlp` mapping (design decision 1) both reach the alias through the top-level projection,
    even though the alias itself names neither."""
    benchmarks_root = _write_benchmarks_root(tmp_path)
    manifest_path = benchmarks_root / "synthetic" / "benchmark.json"
    manifest_payload = json.loads(manifest_path.read_text())
    manifest_payload["label"]["n_classes"] = 3
    manifest_path.write_text(json.dumps(manifest_payload))
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))

    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "inlp_multiclass",
        artifacts=(
            "  sequence: {artifact: inlp, benchmark: external, source: {benchmark: synthetic}}\n"
        ),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "inlp_multiclass",
            "why": "a multiclass external benchmark must be refused before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "inlp": {
                    "alpha": 1.0,
                    "stop": {"metric": "auroc", "below": 0.55},
                    "max_rounds": 4,
                },
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=r"multiclass.*synthetic.*3 classes"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_inlp_wrong_metric_for_task_refused_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Wrong metric for the task": a classification benchmark declaring the `r2`
    stopping metric fails naming the metric and the task, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "inlp_wrong_metric",
        artifacts="  sequence: {artifact: inlp, benchmark: frame_order}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "inlp_wrong_metric",
            "why": "a metric that does not fit the task must be refused before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "inlp": {
                    "alpha": 1.0,
                    "stop": {"metric": "r2", "below": 0.1},
                    "max_rounds": 4,
                },
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=r"'r2'.*does not apply to task 'classification'"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_benchmark_root_unset_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Benchmark root not configured": an unset `WMDX_BENCHMARKS` fails naming the
    variable, before any model loads."""
    monkeypatch.delenv("WMDX_BENCHMARKS", raising=False)
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "benchmark_root_unset",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "benchmark_root_unset",
            "why": "an unset WMDX_BENCHMARKS must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "source": {"benchmark": "synthetic"},
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=r"WMDX_BENCHMARKS.*synthetic/benchmark\.json"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_benchmark_manifest_missing_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Benchmark root not configured": `WMDX_BENCHMARKS/<name>/benchmark.json` not
    existing fails naming the variable and the expected path, before any model loads."""
    monkeypatch.setenv("WMDX_BENCHMARKS", str(tmp_path / "benchmarks_root"))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "benchmark_manifest_missing",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "benchmark_manifest_missing",
            "why": "a missing benchmark manifest must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "source": {"benchmark": "synthetic"},
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError) as exc_info:
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    message = str(exc_info.value)
    assert "WMDX_BENCHMARKS" in message
    assert str(Path(tmp_path / "benchmarks_root" / "synthetic" / "benchmark.json")) in message
    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_unknown_benchmark_lists_registered_ones_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Unknown benchmark": a name no adapter registered fails listing the registered
    ones, before any model loads."""
    benchmarks_root = _write_benchmarks_root(tmp_path)
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "unknown_benchmark",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unknown_benchmark",
            "why": "an unregistered benchmark name must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "source": {"benchmark": "no_such_benchmark"},
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=r"no_such_benchmark.*synthetic"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_unknown_split_names_the_declared_ones_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Unknown split": an alias split the manifest does not declare fails naming the
    split and the declared ones, before any model loads."""
    benchmarks_root = _write_benchmarks_root(tmp_path)
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "unknown_split",
        artifacts="  acts: {artifact: activations, split: validation}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unknown_split",
            "why": "a split the manifest does not declare must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "source": {"benchmark": "synthetic"},
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=r"validation.*train"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_frames_beyond_min_readout_length_names_both_numbers_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "More frames than the window holds": `frames` exceeding the manifest's
    `min_readout_length` fails naming both numbers, before any model loads."""
    benchmarks_root = _write_benchmarks_root(tmp_path, clip_lengths=(6,))
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "frames_too_long",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "frames_too_long",
            "why": "frames beyond min_readout_length must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "source": {"benchmark": "synthetic", "frames": 10},
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=r"frames=10.*min_readout_length=6"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_predict_stage_site_on_a_benchmark_source_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Predict-stage site on a benchmark": a predict-stage site requested with a
    benchmark source fails stating benchmark clips carry no actions, before any model loads.
    The site's stage is inferred from its name prefix (`_INTERVENTIONS_SEQUENCE_PREFIXES`),
    since no model has resolved it yet."""
    benchmarks_root = _write_benchmarks_root(tmp_path)
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "predict_stage_benchmark",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "predict_stage_benchmark",
            "why": "a predict-stage site on a benchmark source must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["predictor.blocks.0.resid_post"],
                "source": {"benchmark": "synthetic"},
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="predictor.blocks.0.resid_post"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_head_positions_frames_on_a_predict_stage_site_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Frames on a predict-stage site": `head.positions: frames` at a predict-stage
    site fails naming the site, before any model loads -- independent of any benchmark
    `source`, since an ordinary dataset-window head can name a predict-stage site too."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "head_frames_predict_stage",
        artifacts="  head: {artifact: head}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "head_frames_predict_stage",
            "why": "positions='frames' at a predict-stage site must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "head": {
                    "site": "predictor.blocks.0.resid_post",
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                    "positions": "frames",
                },
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="predictor.blocks.0.resid_post"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_head_positions_frames_without_a_site_fails_clearly_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `head` alias that names `positions: frames` without a `site` at all must not crash
    with an `AttributeError` from classifying `None` as predict-stage; it fails with a clear
    `ValueError` (here, the producer's own required-parameter check, since `site` is missing
    entirely) before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "head_frames_without_site",
        artifacts="  head: {artifact: head}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "head_frames_without_site",
            "why": "a missing site must not crash the predict-stage classification",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "head": {
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                    "positions": "frames",
                },
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="site"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_external_head_without_source_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "External task without a source": `benchmark: external` with no run-level
    `source` fails naming the head benchmark and the missing source, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "external_without_source",
        artifacts="  head: {artifact: head}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "external_without_source",
            "why": "benchmark 'external' without a source must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "head": {
                    "site": "encoder.blocks.1.resid_post",
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "external",
                },
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="external"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("benchmark", ["column:state", "frame_order"])
def test_dataset_head_benchmark_with_a_source_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark: str
) -> None:
    """spec.md "External task without a source": `column:<key>` or `frame_order` with a
    `source` fails naming the head benchmark and the conflicting source, before any model
    loads -- both read dataset windows, never a benchmark."""
    benchmarks_root = _write_benchmarks_root(tmp_path)
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        f"dataset_head_with_source_{benchmark.replace(':', '_')}",
        artifacts="  head: {artifact: head}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": f"dataset_head_with_source_{benchmark.replace(':', '_')}",
            "why": "a dataset head benchmark with a source must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "source": {"benchmark": "synthetic"},
                "head": {
                    "site": "encoder.blocks.1.resid_post",
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": benchmark,
                },
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=benchmark.split(":")[0]):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_interventions_missing_head_artifact_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Missing head artifact": a `head` source id the store does not hold raises
    `ValueError` naming the id, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "missing_head_artifact",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "missing_head_artifact",
            "why": "a head source that does not exist must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["projector.out"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "project_out",
                        "where": "cls",
                        "source": {"head": {"artifact": "no-such-head-artifact"}},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="no-such-head-artifact"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_interventions_cls_on_sequence_site_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "CLS on a sequence site": `where: cls` at a `predictor.` (sequence-family) site
    raises `ValueError` naming the site, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "cls_on_sequence_site",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "cls_on_sequence_site",
            "why": "where must fit the site's layout family, checked before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["projector.out"],
                "interventions": [
                    {
                        "site": "predictor.blocks.0.resid_post",
                        "op": "scale",
                        "where": "cls",
                        "params": {"factor": 2.0},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="predictor.blocks.0.resid_post"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_interventions_scale_units_refuses_head_units_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add-jspace` specs/interventions/spec.md "Head units refused": a `scale_units` op naming
    `head` units raises `ValueError` naming the op and the kind, before any model loads --
    a plain string check against the declared spec (`validate_interventions_declaration`),
    since no artifact needs to exist for this to fail."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "scale_units_head_refused",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "scale_units_head_refused",
            "why": "scale_units must refuse head units before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["projector.out"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "scale_units",
                        "where": "cls",
                        "units": {"kind": "head", "artifact": "no-such-head-artifact"},
                        "a": 0.0,
                        "b": 1.0,
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="scale_units"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_interventions_set_code_refuses_head_units_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add-sae` specs/interventions/spec.md "Head units refused": a `set_code` op naming
    `head` units raises `ValueError` naming the op and the kind, before any model loads --
    the same static check `scale_units` already has."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "set_code_head_refused",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "set_code_head_refused",
            "why": "set_code must refuse head units before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["projector.out"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "set_code",
                        "where": "cls",
                        "units": {"kind": "head", "artifact": "no-such-head-artifact"},
                        "values": {"0": 1.0},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="set_code"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_interventions_set_code_refuses_times_max_without_a_stored_maximum_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure mode "`times_max` accepted on units without maxima": a `set_code` op declaring
    `times_max` against a units kind that never carries a stored `code_max` (`neuron`, here)
    raises `ValueError` before any model loads. A `randomize`d `sae` units spec is refused the
    same way (`code_max` is `None` for a randomized dictionary, `add-sae` design decision 4),
    checked separately below."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "set_code_times_max_refused",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )

    def _spec_with_units(units: dict) -> Any:
        return parse_run(
            {
                "kind": "instrument",
                "name": "set_code_times_max_refused",
                "why": "set_code must refuse times_max on units with no stored maximum",
                "instrument": instrument_key,
                "model": _MODEL_REF,
                "dataset": _DATA_REF,
                "params": {
                    "sites": ["projector.out"],
                    "interventions": [
                        {
                            "site": "encoder.blocks.1.resid_post",
                            "op": "set_code",
                            "where": "cls",
                            "units": units,
                            "values": {"0": {"times_max": 1.0}},
                        }
                    ],
                },
            }
        )

    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="code_max"):
        run_resolved(
            _spec_with_units({"kind": "neuron", "site": "encoder.blocks.1.resid_post"}),
            outputs_root=tmp_path,
            instruments_root=instruments_root,
        )

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()

    with pytest.raises(ValueError, match="code_max"):
        run_resolved(
            _spec_with_units(
                {
                    "kind": "sae",
                    "artifact": "no-such-sae-artifact",
                    "randomize": {"seed": 0},
                }
            ),
            outputs_root=tmp_path,
            instruments_root=instruments_root,
        )

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def _put_fake_lens(tmp_path: Path, artifact_id: str, *, sources: list[str], target: str) -> None:
    """A minimal `jacobian_lens`-shaped artifact (`core/artifacts/jacobian_lens.py`'s own
    `meta['inputs']['sources']`/`meta['inputs']['target']`), just enough for
    `validate_interventions_declaration`'s own `jlens` checks -- static metadata alone, no real
    Jacobian arrays, since preflight never reads them."""
    ArtifactStore(tmp_path).put(
        artifact_id,
        {f"jacobian.{name}": np.zeros((2, 2), dtype=np.float32) for name in sources},
        {"inputs": {"sources": sources, "target": target}},
    )


def _put_fake_head(tmp_path: Path, artifact_id: str, *, site: str, kind: str = "linear") -> None:
    """A minimal `head`-shaped artifact (`core/artifacts/heads.py`'s own
    `meta['inputs']['site']`/`meta['inputs']['kind']`), just enough for
    `validate_interventions_declaration`'s own `jlens` checks."""
    ArtifactStore(tmp_path).put(
        artifact_id,
        {"marker": np.zeros((1,), dtype=np.float32)},
        {"inputs": {"site": site, "kind": kind}},
    )


def test_interventions_jlens_missing_lens_artifact_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Jacobian lens source preflight": a `jlens` source whose lens artifact is
    missing raises `ValueError` naming it, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "jlens_missing_lens",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    _put_fake_head(tmp_path, "fake-head", site="projector.out")
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "jlens_missing_lens",
            "why": "a jlens source with a missing lens artifact must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.1.resid_post"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "add",
                        "where": "cls",
                        "source": {"jlens": {"artifact": "no-such-lens", "head": "fake-head"}},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="no-such-lens"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts" / "no-such-lens").exists()


def test_interventions_jlens_site_outside_lens_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Jacobian lens source preflight": "Site outside the lens": the intervention
    site is not among the lens's own sources, so preflight fails listing the lens sources,
    before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "jlens_site_outside_lens",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    _put_fake_lens(
        tmp_path, "fake-lens", sources=["encoder.blocks.1.resid_post"], target="projector.out"
    )
    _put_fake_head(tmp_path, "fake-head", site="projector.out")
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "jlens_site_outside_lens",
            "why": "a jlens site outside the lens's own sources must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "interventions": [
                    {
                        "site": "encoder.blocks.0.resid_post",
                        "op": "add",
                        "where": "cls",
                        "source": {"jlens": {"artifact": "fake-lens", "head": "fake-head"}},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="encoder.blocks.0.resid_post"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_interventions_jlens_head_on_wrong_site_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Jacobian lens source preflight": "Head on the wrong site": the `jlens` head
    was trained on a site other than the lens target, so preflight fails naming both sites,
    before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "jlens_head_wrong_site",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    _put_fake_lens(
        tmp_path, "fake-lens", sources=["encoder.blocks.1.resid_post"], target="projector.out"
    )
    _put_fake_head(tmp_path, "fake-head", site="encoder.blocks.1.resid_post")
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "jlens_head_wrong_site",
            "why": "a jlens head trained off the lens target must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.1.resid_post"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "add",
                        "where": "cls",
                        "source": {"jlens": {"artifact": "fake-lens", "head": "fake-head"}},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(
        ValueError,
        match="encoder.blocks.1.resid_post.*projector.out|projector.out.*encoder.blocks.1.resid_post",
    ):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_interventions_jlens_non_linear_head_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Jacobian lens source preflight": a `jlens` head that is not linear fails
    naming the kind, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "jlens_non_linear_head",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    _put_fake_lens(
        tmp_path, "fake-lens", sources=["encoder.blocks.1.resid_post"], target="projector.out"
    )
    _put_fake_head(tmp_path, "fake-head", site="projector.out", kind="mlp")
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "jlens_non_linear_head",
            "why": "a non-linear jlens head must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.1.resid_post"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "add",
                        "where": "cls",
                        "source": {"jlens": {"artifact": "fake-lens", "head": "fake-head"}},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="mlp"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_interventions_jlens_bad_where_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Jacobian lens source preflight": a `jlens` `where` other than `cls` on a token
    site fails before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "jlens_bad_where",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    _put_fake_lens(
        tmp_path, "fake-lens", sources=["encoder.blocks.1.resid_post"], target="projector.out"
    )
    _put_fake_head(tmp_path, "fake-head", site="projector.out")
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "jlens_bad_where",
            "why": "a jlens where other than cls/last must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.1.resid_post"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "add",
                        "where": "patches",
                        "source": {"jlens": {"artifact": "fake-lens", "head": "fake-head"}},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="where"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def _put_fake_inlp(
    tmp_path: Path,
    artifact_id: str,
    *,
    site: str,
    circular: bool,
    benchmark: str,
    n_rounds: int = 2,
) -> None:
    """A minimal `inlp`-shaped artifact (`core/artifacts/inlp.py::produce_inlp`'s own
    `arrays['rank.<site>']`/`meta['sites'][site]['circular']`/`meta['inputs']['benchmark']`),
    just enough for `validate_interventions_declaration`'s own `inlp` checks (`add-inlp`
    design.md decision 8) -- static metadata alone, no real weight/bias arrays, since preflight
    never reads those."""
    ArtifactStore(tmp_path).put(
        artifact_id,
        {f"rank.{site}": np.ones((n_rounds,), dtype=np.int64)},
        {"inputs": {"benchmark": benchmark}, "sites": {site: {"circular": circular}}},
    )


def test_interventions_inlp_set_readout_angle_on_a_linear_target_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Angle on a linear target": `set_readout`'s `inlp` source with `target_angle`
    against an artifact whose site is not circular fails naming the benchmark, before any
    model loads (`add-inlp` design.md decision 8)."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "inlp_angle_on_linear",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    _put_fake_inlp(
        tmp_path,
        "fake-inlp",
        site="encoder.blocks.1.resid_post",
        circular=False,
        benchmark="column:state",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "inlp_angle_on_linear",
            "why": "target_angle against a linear inlp benchmark must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.1.resid_post"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "set_readout",
                        "where": "cls",
                        "source": {
                            "inlp": {"artifact": "fake-inlp", "site": "encoder.blocks.1.resid_post"}
                        },
                        "params": {"target_angle": 90},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="column:state"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_interventions_project_into_every_model_calling_alias_and_reach_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A well-formed `interventions` list reaches static validation and projection without
    error, and the runner proceeds to load the model."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "interventions_projection",
        artifacts=("  acts: {artifact: activations}\n  lat: {artifact: latents}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    reached_model = {"called": False}

    import worldmodel_dx.core.runner.run as run_module

    def stop_after_declarations(*args: Any, **kwargs: Any) -> Any:
        reached_model["called"] = True
        raise RuntimeError("stop before production")

    monkeypatch.setattr(run_module, "resolve_model", stop_after_declarations)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "interventions_projection",
            "why": "interventions must reach every model-calling alias, not just one",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["projector.out"],
                "interventions": [
                    {
                        "site": "encoder.blocks.1.resid_post",
                        "op": "scale",
                        "where": "cls",
                        "params": {"factor": 2.0},
                    }
                ],
            },
        }
    )

    with pytest.raises(RuntimeError, match="stop before production"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert reached_model["called"] is True


def test_later_invalid_member_precedes_plans_resource_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No adapter/window bridge may run while a later member is still unvalidated."""
    instruments_root = tmp_path / "instruments"
    first = _write_instrument(
        instruments_root,
        "planning_first",
        artifacts="  plans: {artifact: plans, mode: closed_loop}\n",
        measure_source="def measure(episodes):\n    return {'ok': True}\n",
    )
    second = _write_instrument(
        instruments_root,
        "invalid_later",
        artifacts="  latents: {}\n",
        measure_source="def measure(missing_array):\n    return {'ok': True}\n",
    )
    fake_dataset = SimpleNamespace(sources=[], episode_uids=lambda: ["dataset:0"])
    fake_spec = SimpleNamespace()
    bridge_calls = 0
    valid_contract = {
        "protocol": "v3",
        "mode": "closed_loop",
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

    import worldmodel_dx.core.runner.resolve as resolve_module
    import worldmodel_dx.core.runner.run as run_module

    monkeypatch.setattr(
        run_module,
        "resolve_model",
        lambda *args, **kwargs: (SimpleNamespace(), {}, None),
    )
    monkeypatch.setattr(
        run_module,
        "resolve_data",
        lambda *args, **kwargs: (fake_dataset, fake_spec),
    )

    def build_plans_spy(*args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_calls
        bridge_calls += 1
        raise AssertionError("plans resources were prepared before all members were bound")

    monkeypatch.setattr(resolve_module, "_build_plans_kwargs", build_plans_spy)
    spec = parse_run(
        {
            "kind": "suite",
            "name": "planning_then_invalid",
            "why": "all bindings precede planning resources",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic",
            "params": {
                "instruments": [
                    {first: {"contract": valid_contract, "stride": 1}},
                    {second: {}},
                ]
            },
        }
    )

    with pytest.raises((ValueError, AssertionError)):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert bridge_calls == 0


def test_external_producer_contract_supports_unfamiliar_output_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner discovers a custom producer's declaration instead of using an allowlist."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "custom_output",
        artifacts="  novel: {artifact: custom_fixture}\n",
        measure_source=(
            "def measure(novel_unfamiliar_tensor):\n"
            "    return {'seen': int(novel_unfamiliar_tensor[0])}\n"
        ),
    )
    calls = 0

    import worldmodel_dx.core.runner.resolve as resolve_module
    import worldmodel_dx.core.runner.run as run_module

    def output_schema(**kwargs: Any) -> Any:
        from worldmodel_dx.core.artifacts.output_schema import OutputSchema

        return OutputSchema.from_names(("unfamiliar_tensor",))

    def produce_custom(store: Any, **kwargs: Any) -> Artifact:
        nonlocal calls
        calls += 1
        return Artifact(
            "custom-fixture",
            {"unfamiliar_tensor": np.asarray([7], dtype=np.int64)},
            {},
            tmp_path,
        )

    produce_custom.output_schema = output_schema
    monkeypatch.setattr(
        resolve_module,
        "producer_for",
        lambda name: produce_custom if name == "custom_fixture" else pytest.fail(name),
    )
    monkeypatch.setattr(
        run_module,
        "resolve_model",
        lambda *args, **kwargs: (SimpleNamespace(), {}, None),
    )
    fake_spec = SimpleNamespace()
    monkeypatch.setattr(
        run_module,
        "resolve_data",
        lambda *args, **kwargs: (
            SimpleNamespace(sources=[], episode_uids=lambda: ["dataset:0"]),
            fake_spec,
        ),
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "custom_output",
            "why": "custom producer fields use the source-owned contract",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == 1
    assert load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]["seen"] == 7


def test_source_less_producer_without_descriptor_fails_before_any_loading_or_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dynamically injected producer still needs an explicit source-owned descriptor."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "source_less_producer",
        artifacts="  custom: {artifact: source_less_fixture}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = {"producer": 0}

    module_name = "worldmodel_dx.core.artifacts.source_less_fixture"
    fake_module = ModuleType(module_name)

    def produce_source_less_fixture(store: Any) -> Artifact:
        calls["producer"] += 1
        return Artifact(
            "source-less-fixture",
            {"custom_tensor": np.asarray([1], dtype=np.int64)},
            {},
            tmp_path,
        )

    produce_source_less_fixture.__module__ = module_name
    fake_module.produce_source_less_fixture = produce_source_less_fixture
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    import worldmodel_dx.core.runner.resolve as resolve_module

    monkeypatch.setattr(
        resolve_module,
        "producer_for",
        lambda name: (
            produce_source_less_fixture if name == "source_less_fixture" else pytest.fail(name)
        ),
    )
    store_calls = 0
    import worldmodel_dx.core.runner.run as run_module

    real_store = ArtifactStore

    class StoreSpy(real_store):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal store_calls
            store_calls += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(run_module, "ArtifactStore", StoreSpy)
    loader_calls = _loader_spies(monkeypatch)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "source_less_descriptor",
            "why": "source-less producers must fail closed before resources",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )

    with pytest.raises(ValueError, match=r"(?i)(output_schema|descriptor|source_less_fixture)"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert loader_calls == {"model": 0, "data": 0}
    assert calls == {"producer": 0}
    assert store_calls == 0
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize(
    ("case", "artifact_name", "params", "expected"),
    [
        ("unknown_producer", "no_such_artifact", {}, "no_such_artifact"),
        ("missing_descriptor", "artifact_without_descriptor", {}, "output_schema|descriptor"),
        (
            "invalid_signature",
            "artifact_with_signature_error",
            {"unexpected": 1},
            "unexpected|parameter",
        ),
        (
            "malformed_plans",
            "plans",
            {"contract": {}},
            "plans|contract",
        ),
    ],
)
def test_artifact_run_static_errors_precede_model_data_store_and_producer_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    artifact_name: str,
    params: dict[str, Any],
    expected: str,
) -> None:
    """ArtifactRun uses the shared static gate before any resource materialization."""
    import worldmodel_dx.core.runner.resolve as resolve_module
    import worldmodel_dx.core.runner.run as run_module

    calls = {"model": 0, "data": 0, "producer": 0, "store": 0}
    original_producer_for = resolve_module.producer_for
    dynamic_producers: dict[str, Any] = {}

    real_store = ArtifactStore

    class StoreSpy(real_store):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls["store"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(run_module, "ArtifactStore", StoreSpy)

    if case == "missing_descriptor":
        module_name = "worldmodel_dx.core.artifacts.artifact_without_descriptor"
        fake_module = ModuleType(module_name)

        def produce_without_descriptor(store: Any) -> Artifact:
            calls["producer"] += 1
            return Artifact(
                "without-descriptor",
                {"custom_tensor": np.asarray([1], dtype=np.int64)},
                {},
                tmp_path,
            )

        produce_without_descriptor.__module__ = module_name
        fake_module.produce_artifact_without_descriptor = produce_without_descriptor
        monkeypatch.setitem(sys.modules, module_name, fake_module)
        dynamic_producers[artifact_name] = produce_without_descriptor

    if case == "invalid_signature":
        module_name = "worldmodel_dx.core.artifacts.artifact_with_signature_error"
        fake_module = ModuleType(module_name)

        def produce_signature_error(store: Any, required_parameter: int) -> Artifact:
            calls["producer"] += 1
            return Artifact(
                "signature-error",
                {"signature": np.asarray([1], dtype=np.int64)},
                {},
                tmp_path,
            )

        from worldmodel_dx.core.artifacts.output_schema import OutputSchema

        produce_signature_error.__module__ = module_name
        produce_signature_error.output_schema = lambda **kwargs: OutputSchema.from_names(
            ("signature",)
        )
        fake_module.produce_artifact_with_signature_error = produce_signature_error
        monkeypatch.setitem(sys.modules, module_name, fake_module)
        dynamic_producers[artifact_name] = produce_signature_error

    def producer_for(name: str) -> Any:
        if name in dynamic_producers:
            return dynamic_producers[name]
        return original_producer_for(name)

    monkeypatch.setattr(resolve_module, "producer_for", producer_for)

    def resolve_model(*args: Any, **kwargs: Any) -> Any:
        calls["model"] += 1
        raise AssertionError("static ArtifactRun validation must precede model loading")

    def resolve_data(*args: Any, **kwargs: Any) -> Any:
        calls["data"] += 1
        raise AssertionError("static ArtifactRun validation must precede dataset loading")

    monkeypatch.setattr(run_module, "resolve_model", resolve_model)
    monkeypatch.setattr(run_module, "resolve_data", resolve_data)

    spec = parse_run(
        {
            "kind": "artifact",
            "name": f"artifact_static_{case}",
            "why": "artifact declarations fail before external resources",
            "artifact": artifact_name,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic",
            "params": params,
        }
    )

    with pytest.raises(ValueError, match=expected):
        run_resolved(spec, outputs_root=tmp_path)

    assert calls == {"model": 0, "data": 0, "producer": 0, "store": 0}
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "runs").exists()


def test_cached_wrong_output_names_fail_before_measurement_and_warm_reuse_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runtime name equality covers cached artifacts while retaining valid warm reuse."""
    instruments_root = tmp_path / "instruments"
    wrong_measure_marker = tmp_path / "wrong_measure_called"
    instrument_key = _write_instrument(
        instruments_root,
        "cached_output",
        artifacts="  novel: {artifact: cached_fixture}\n",
        measure_source=(
            "from pathlib import Path\n"
            f"def measure(novel_unfamiliar_tensor):\n"
            f"    Path({str(wrong_measure_marker)!r}).write_text('called')\n"
            "    return {'seen': int(novel_unfamiliar_tensor[0])}\n"
        ),
    )

    import worldmodel_dx.core.runner.resolve as resolve_module
    import worldmodel_dx.core.runner.run as run_module

    calls = {"producer": 0, "factory": 0}
    wrong_mode = False
    module_name = "worldmodel_dx.core.artifacts.cached_fixture"
    fake_module = ModuleType(module_name)

    from worldmodel_dx.core.artifacts.output_schema import OutputSchema

    def output_schema(**kwargs: Any) -> OutputSchema:
        return OutputSchema.from_names(("unfamiliar_tensor",))

    def produce_cached(store: Any) -> Artifact:
        nonlocal wrong_mode
        calls["producer"] += 1
        if wrong_mode:
            cached = store.get("cache-wrong")
            assert cached is not None
            return cached

        def factory() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
            calls["factory"] += 1
            return {"unfamiliar_tensor": np.asarray([7], dtype=np.int64)}, {}

        return store.get_or_produce("cache-valid", factory)

    produce_cached.__module__ = module_name
    produce_cached.output_schema = output_schema
    fake_module.produce_cached_fixture = produce_cached
    monkeypatch.setitem(sys.modules, module_name, fake_module)
    monkeypatch.setattr(
        resolve_module,
        "producer_for",
        lambda name: produce_cached if name == "cached_fixture" else pytest.fail(name),
    )
    monkeypatch.setattr(
        run_module,
        "resolve_model",
        lambda *args, **kwargs: (SimpleNamespace(), {}, None),
    )
    fake_spec = SimpleNamespace()
    monkeypatch.setattr(
        run_module,
        "resolve_data",
        lambda *args, **kwargs: (
            SimpleNamespace(sources=[], episode_uids=lambda: ["dataset:0"]),
            fake_spec,
        ),
    )

    valid_spec = parse_run(
        {
            "kind": "instrument",
            "name": "cached_output_valid",
            "why": "valid cached output names remain reusable",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )
    first = run_resolved(valid_spec, outputs_root=tmp_path, instruments_root=instruments_root)
    second = run_resolved(valid_spec, outputs_root=tmp_path, instruments_root=instruments_root)
    assert first.run_id != second.run_id
    assert calls == {"producer": 2, "factory": 1}
    wrong_measure_marker.unlink()

    ArtifactStore(tmp_path).put(
        "cache-wrong",
        {"unexpected_tensor": np.asarray([9], dtype=np.int64)},
        {},
    )
    index_path = tmp_path / "runs" / "index.jsonl"
    index_before = index_path.read_bytes()
    wrong_spec = parse_run(
        {
            "kind": "instrument",
            "name": "cached_output_wrong",
            "why": "cached output names must match the producer declaration",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )
    wrong_mode = True

    with pytest.raises(ValueError, match="output names differ"):
        run_resolved(wrong_spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"producer": 3, "factory": 1}
    assert not wrong_measure_marker.exists()
    assert index_path.read_bytes() == index_before


def test_capability_skip_remains_an_explicit_skip_without_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instruments_root = tmp_path / "instruments"
    skip_measure_source = (
        "def measure(latents):\n    raise AssertionError('skip must avoid measure')\n"
    )
    instrument_key = _write_instrument(
        instruments_root,
        "needs_decode",
        artifacts="  latents: {}\n",
        model_methods="[Decodes]",
        measure_source=skip_measure_source,
    )
    fake_dataset = SimpleNamespace(sources=[], episode_uids=lambda: [])
    producer_calls = 0

    import worldmodel_dx.core.runner.run as run_module

    monkeypatch.setattr(
        run_module,
        "resolve_model",
        lambda *args, **kwargs: (SimpleNamespace(), {}, None),
    )
    monkeypatch.setattr(
        run_module,
        "resolve_data",
        lambda *args, **kwargs: (fake_dataset, SimpleNamespace()),
    )

    def resolve_artifacts(*args: Any, **kwargs: Any) -> dict[str, Artifact]:
        nonlocal producer_calls
        producer_calls += 1
        raise AssertionError("capability skips must not produce artifacts")

    monkeypatch.setattr(run_module, "resolve_artifacts", resolve_artifacts)
    spec = parse_run(
        {
            "kind": "suite",
            "name": "capability_skip",
            "why": "unsupported capabilities remain explicit skips",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"instruments": [{instrument_key: {}}]},
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)
    assert load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]["skipped"]
    assert producer_calls == 0


def test_invalid_auxiliary_declaration_fails_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "auxiliary_probe",
        artifacts="",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "invalid_auxiliary",
            "why": "auxiliary declarations must be complete and compatible",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"artifact_sets": {"random_encoder_features": "not-three-paired-members"}},
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match=r"(?i)(auxiliary|random_encoder_features|pair)"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_reuse_accepts_only_explicit_run_references_and_reports_missing_ids(
    tmp_path: Path,
) -> None:
    for reference in ("run:missing-run", "bare-metric-id"):
        spec = parse_run(
            {
                "kind": "suite",
                "name": f"missing_reuse_{reference.replace(':', '_')}",
                "why": "reuse references must be explicit and resolvable",
                "params": {"instruments": [{"dummy/latent_norm": {"use": reference}}]},
            }
        )
        with pytest.raises(ValueError, match=r"(?i)(run|reuse|no such)"):
            run_resolved(spec, outputs_root=tmp_path)


def _control_contract(*, selector: str) -> dict[str, Any]:
    return {
        "protocol": "v3",
        "mode": "control",
        "selector": selector,
        "seed": 0,
        "planner": {
            "horizon": 4,
            "num_samples": 8,
            "n_steps": 1,
            "topk": 2,
            "var_scale": 1.0,
            "receding_horizon": 1,
            "warm_start": False,
            "cost": "latent_mse",
            "open_loop": True,
        },
        "task": {"episodes": 3, "goal_offset": 1, "eval_budget": 4, "min_block_displacement": 0.0},
    }


def test_world_without_rendering_fails_in_preflight_before_any_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered adapter lacking `render_from_state` must be refused before the model or
    dataset load, with the env and the missing capability both named in the message (spec
    "Planning declares its own capability requirements": preflight names the world and the
    capability before touching either)."""

    class _NoRenderAdapter:
        env_id = "test/NoRender-v0"
        state_layout = ("x", "y")
        state_kinds = ("linear", "linear")
        action_dim = 2
        state_columns = ("state",)
        exact_continuation = False

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def reset(self, *, seed=None, options=None):
            return np.zeros(2), {}

        def step(self, action):
            return np.zeros(2), 0.0, False, False, {}

        def get_state(self):
            return np.zeros(2)

        def set_state(self, state):
            pass

        def success(self, state, goal_state):
            return False

        def criterion_distance(self, state, goal_state):
            return 1.0

        def task_displacement(self, start_states, goal_states):
            return np.zeros(())

        def simulate(self, state, actions):
            return np.zeros((len(actions), 2))

        def block_actions(self, actions, frameskip):
            return actions

        def unblock_actions(self, blocked, frameskip):
            return blocked

    from worldmodel_dx.core.env.adapters import ADAPTERS

    monkeypatch.setitem(ADAPTERS, _NoRenderAdapter.env_id, _NoRenderAdapter)
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "artifact",
            "name": "no_render_world",
            "why": "task 2.3: a missing planning capability must be named before any resource",
            "artifact": "plans",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": _NoRenderAdapter.env_id,
            "params": {"contract": _control_contract(selector="random"), "stride": 1},
        }
    )

    with pytest.raises(ValueError, match=re.escape(_NoRenderAdapter.env_id)) as excinfo:
        run_resolved(spec, outputs_root=tmp_path)
    assert "RendersState" in str(excinfo.value)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "runs").exists()


def test_pusht_oracle_refusal_still_reports_via_the_capability_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PushT's existing explicit oracle refusal (`native-planning-certification` "Explicit
    unsupported oracle") still fires in preflight, now sourced from `plans_env_requires`
    instead of the removed inline `OraclePolicy` check in `resolve.py`."""
    calls = _loader_spies(monkeypatch)
    spec = parse_run(
        {
            "kind": "artifact",
            "name": "pusht_oracle_refusal",
            "why": "task 2.3: PushT's oracle refusal keeps working from the new check",
            "artifact": "plans",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "swm/PushT-v1",
            "params": {"contract": _control_contract(selector="oracle"), "stride": 1},
        }
    )

    with pytest.raises(ValueError, match=r"(?i)(oracle|OraclePolicy|capability)"):
        run_resolved(spec, outputs_root=tmp_path)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "runs").exists()


# ---------------------------------------------------------------------------
# `add-backbone-adapter` task 5.2: static site maps reach preflight
# ---------------------------------------------------------------------------


def test_unknown_backbone_site_fails_naming_declared_sites_with_weights_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "The site map derives from the recipe": a run naming a site the recipe does not
    declare fails naming the unknown site and listing the declared ones, before any model
    loads -- even though `vit_tiny`'s weights directory does not exist (the static map is
    derived from the recipe alone, design decision 6)."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "unknown_backbone_site",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unknown_backbone_site",
            "why": "an unknown backbone site must fail before any model loads",
            "instrument": instrument_key,
            "model": "backbone:vit_tiny",
            "dataset": _DATA_REF,
            "params": {"sites": ["encoder.blocks.9.resid_post"], "tokens": "mean"},
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="encoder.blocks.9.resid_post"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_cls_tokens_rejected_at_a_site_without_a_cls_token_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "CLS requested where none exists": `tokens: cls` at a site the static map
    declares with `prefix=0, cls=False` fails naming the site, before any model loads. The
    site map itself is monkeypatched (`preflight.static_site_map`), so this exercises the
    check in isolation from any real recipe."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "cls_without_token",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )

    import worldmodel_dx.core.runner.preflight as preflight_module

    fake_site_map = {
        "encoder.blocks.0.resid_post": Site(
            "backbone.encoder.blocks.0", "encode", "frame_tokens", prefix=0, cls=False
        )
    }
    monkeypatch.setattr(preflight_module, "static_site_map", lambda *args, **kwargs: fake_site_map)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "cls_without_token",
            "why": "tokens='cls' at a site without a CLS token must fail before any model loads",
            "instrument": instrument_key,
            "model": "backbone:vit_tiny",
            "dataset": _DATA_REF,
            "params": {"sites": ["encoder.blocks.0.resid_post"], "tokens": "cls"},
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(ValueError, match="encoder.blocks.0.resid_post"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_steering_resid_mid_fails_naming_both_sites_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Readable-only sites cannot be steered", first scenario ("Steering resid_mid"):
    an intervention at a backbone's `resid_mid` (declared `read='input'`) fails naming both
    `resid_mid` and its steerable alternative `attn_out`, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "steer_resid_mid",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "steer_resid_mid",
            "why": "steering a read-only backbone site must fail before any model loads",
            "instrument": instrument_key,
            "model": "backbone:vit_tiny",
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.1.resid_post"],
                "interventions": [
                    {
                        "site": "encoder.blocks.0.resid_mid",
                        "op": "scale",
                        "where": "cls",
                        "params": {"factor": 2.0},
                    }
                ],
            },
        }
    )
    calls = _loader_spies(monkeypatch)

    with pytest.raises(
        ValueError, match=r"encoder\.blocks\.0\.resid_mid.*encoder\.blocks\.0\.attn_out"
    ):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_backbone_primary_accepted_by_auxiliary_declaration_with_expanded_references() -> None:
    """design.md decision 7: `validate_auxiliary_declaration` accepts a `backbone:` primary
    (not only `run:<id>`), expanding each seed's pair the same way -- `f"random:{seed}@
    {primary_model}"` -- to `random:<seed>@backbone:<name>` (spec.md "Random-encoder pairs for
    a backbone primary")."""
    primary = "backbone:vit_tiny"
    requires = {
        f"{split}_{seed}": {"artifact": "latents", "split": split}
        for seed in (0, 1, 2)
        for split in ("train", "test")
    }
    pairs = [
        (
            {"model": f"random:{seed}@primary", "alias": f"train_{seed}", "split": "train"},
            {"model": f"random:{seed}@primary", "alias": f"test_{seed}", "split": "test"},
        )
        for seed in (0, 1, 2)
    ]
    params = {"artifact_sets": {"random_encoder_features": pairs}}

    def measure(**kwargs: Any) -> dict[str, Any]:
        return {"ok": True}

    normalized = validate_auxiliary_declaration(
        params,
        primary_model=primary,
        requires=requires,
        measure=measure,
        default_split="test",
    )

    assert [pair.seed for pair in normalized] == [0, 1, 2]
    for pair in normalized:
        for member in pair.members:
            assert member.expanded_ref == f"random:{pair.seed}@{primary}"
            assert member.expanded_ref == f"random:{pair.seed}@backbone:vit_tiny"


def test_direct_oracle_artifact_run_still_refused_when_a_suite_carve_out_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fix-slow-suite` task 2.1, spec.md "Direct oracle request still refused": the suite/
    instrument carve-out that drops an unsupported `oracle_plans` control alias
    (`prune_unsupported_oracle_control`, only called from suite/instrument entries) must
    never reach a direct `ArtifactRun` -- `validate_plans_declaration` keeps failing it in
    preflight, before any artifact or run directory is written."""

    class _NoOracleWorldAdapter:
        env_id = "test/NoOracle-v0"
        state_layout = ("x", "y")
        state_kinds = ("linear", "linear")
        action_dim = 2
        state_columns = ("state",)
        exact_continuation = False

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def reset(self, *, seed=None, options=None):
            return np.zeros(2), {}

        def step(self, action):
            return np.zeros(2), 0.0, False, False, {}

        def get_state(self):
            return np.zeros(2)

        def set_state(self, state):
            pass

        def success(self, state, goal_state):
            return False

        def criterion_distance(self, state, goal_state):
            return 1.0

        def task_displacement(self, start_states, goal_states):
            return np.zeros(())

        def simulate(self, state, actions):
            return np.zeros((len(actions), 2))

        def block_actions(self, actions, frameskip):
            return actions

        def unblock_actions(self, blocked, frameskip):
            return blocked

        def render_from_state(self, state, goal_state):
            return np.zeros((1, 1, 3), dtype=np.uint8)

    from worldmodel_dx.core.env.adapters import ADAPTERS

    monkeypatch.setitem(ADAPTERS, _NoOracleWorldAdapter.env_id, _NoOracleWorldAdapter)
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "artifact",
            "name": "no_oracle_direct_request",
            "why": "task 2.1: a direct oracle request keeps failing despite the suite carve-out",
            "artifact": "plans",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": _NoOracleWorldAdapter.env_id,
            "params": {"contract": _control_contract(selector="oracle"), "stride": 1},
        }
    )

    with pytest.raises(ValueError, match=r"(?i)(oracle|OraclePolicy|capability)") as excinfo:
        run_resolved(spec, outputs_root=tmp_path)
    assert "OraclePolicy" in str(excinfo.value)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "runs").exists()


# ---------------------------------------------------------------------------
# `add-input-views` task 4.1: the `view` run parameter reaches the runner's preflight
# boundary (design.md decision 8; spec.md "Frame differences" second scenario, "Models
# declare their encoding modes", "Views only on encode-stage producers")
# ---------------------------------------------------------------------------


def test_view_window_too_short_fails_naming_transform_and_minimum_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Window too short": `view: {transform: diff}` over a benchmark source whose
    `frames` is below `diff`'s own `min_frames` (2) fails naming the transform and the
    minimum, before any model loads -- the one window length preflight can read without
    loading a dataset or a benchmark clip."""
    benchmarks_root = _write_benchmarks_root(tmp_path, clip_lengths=(6,))
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "view_window_too_short",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "view_window_too_short",
            "why": "a window shorter than a transform's min_frames must fail before loading",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "view": {"transform": "diff"},
                "source": {"benchmark": "synthetic", "frames": 1},
            },
        }
    )

    with pytest.raises(ValueError, match=r"diff.*(2|minimum)|(2|minimum).*diff"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize(
    "model_ref",
    ["run:no-such-run-id", "random:0@backbone:vit_tiny"],
    ids=["lewm_run", "random_backbone"],
)
def test_view_clip_mode_on_a_per_frame_model_fails_naming_declared_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_ref: str
) -> None:
    """spec.md "Clip on a per-frame model": `view: {mode: clip}` on a LeWM run or on
    `random:0@backbone:vit_tiny` fails naming `per_frame` as the only supported mode, before
    any model loads -- `static_encode_modes` classifies both references from the string
    alone, so this never reads a run directory or a recipe."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "view_clip_on_per_frame",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "view_clip_on_per_frame",
            "why": "a mode the model does not declare must fail before any model loads",
            "instrument": instrument_key,
            "model": model_ref,
            "dataset": _DATA_REF,
            "params": {"view": {"mode": "clip"}},
        }
    )

    with pytest.raises(ValueError, match=r"per_frame"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_view_non_default_on_predictor_producer_fails_naming_it_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Prediction under a view": a non-default `view` on a run producing
    `transitions` (a predictor-calling producer) fails naming that producer, before any model
    loads, and the store holds no new artifact."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "view_on_predictor",
        artifacts="  pred: {artifact: transitions}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "view_on_predictor",
            "why": "a non-default view on a predictor-calling producer must fail before loading",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"view": {"transform": "diff"}},
        }
    )

    with pytest.raises(ValueError, match="transitions"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_view_unknown_transform_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unknown `view.transform` fails naming it, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "view_unknown_transform",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "view_unknown_transform",
            "why": "an unknown transform must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"view": {"transform": "not_a_real_transform"}},
        }
    )

    with pytest.raises(ValueError, match="not_a_real_transform"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


def test_view_unknown_key_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unknown key in the `view` mapping fails naming it, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "view_unknown_key",
        artifacts="  acts: {artifact: activations}\n",
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "view_unknown_key",
            "why": "an unknown view key must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {"view": {"transform": "raw", "not_a_real_key": 1}},
        }
    )

    with pytest.raises(ValueError, match="not_a_real_key"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


# ---------------------------------------------------------------------------
# `add-jacobian-lens` task 3.1: `lens` projection into `jacobian_lens`/`activations` aliases
# ---------------------------------------------------------------------------


def test_lens_entry_params_project_sources_and_target_into_jacobian_lens_and_activations() -> None:
    """`add-jacobian-lens` design.md decision 8: the run's own `lens` mapping reaches every
    `jacobian_lens` alias as `sources`/`target`, and, since no `sites` is declared, every
    `activations` alias as `sites: sources + [target]`, `tokens: cls` -- an unrelated producer
    is left untouched."""
    lens = {"sources": ["encoder.blocks.0.resid_post"], "target": "projector.out"}
    requirements = {
        "lens": {"artifact": "jacobian_lens", "split": "train"},
        "acts": {"artifact": "activations", "split": "train"},
        "unrelated": {"artifact": "plans"},
    }

    projected = with_lens_entry_params(requirements, {"lens": lens})

    assert projected["lens"] == {
        "artifact": "jacobian_lens",
        "split": "train",
        "sources": ["encoder.blocks.0.resid_post"],
        "target": "projector.out",
    }
    assert projected["acts"] == {
        "artifact": "activations",
        "split": "train",
        "sites": ["encoder.blocks.0.resid_post", "projector.out"],
        "tokens": "cls",
    }
    assert projected["unrelated"] == {"artifact": "plans"}


def test_lens_entry_params_leave_activations_sites_untouched_when_sites_declared() -> None:
    """`add-jacobian-lens` design.md decision 8: when the run also declares `sites`, `lens`
    still reaches `jacobian_lens` aliases, but an `activations` alias's own `sites`/`tokens`
    (or absence of a run-level `sites` projection) is left untouched."""
    lens = {"sources": ["encoder.blocks.0.resid_post"], "target": "projector.out"}
    requirements = {
        "lens": {"artifact": "jacobian_lens"},
        "acts": {"artifact": "activations", "sites": ["projector.out"], "tokens": "mean"},
    }

    projected = with_lens_entry_params(requirements, {"lens": lens, "sites": ["projector.out"]})

    assert projected["lens"] == {
        "artifact": "jacobian_lens",
        "sources": ["encoder.blocks.0.resid_post"],
        "target": "projector.out",
    }
    assert projected["acts"] == {
        "artifact": "activations",
        "sites": ["projector.out"],
        "tokens": "mean",
    }


def test_lens_entry_params_leave_requirements_untouched_when_absent() -> None:
    requirements = {"acts": {"artifact": "activations"}}

    assert with_lens_entry_params(requirements, {}) is requirements


def test_lens_projects_into_jacobian_lens_and_activations_aliases_and_reaches_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Projection without sites": a run declaring `lens` and no `sites` captures the
    lens sources and target into every `activations` alias, with `tokens: cls`, and proceeds to
    model loading even though neither `activations` alias names `sites` itself (design.md
    decision 8)."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "lens_projection",
        artifacts=(
            "  lens: {artifact: jacobian_lens, split: train}\n"
            "  train: {artifact: activations, split: train}\n"
            "  test: {artifact: activations, split: test}\n"
        ),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    reached_model = {"called": False}

    import worldmodel_dx.core.runner.run as run_module

    def stop_after_declarations(*args: Any, **kwargs: Any) -> Any:
        reached_model["called"] = True
        raise RuntimeError("stop before production")

    monkeypatch.setattr(run_module, "resolve_model", stop_after_declarations)
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "lens_projection",
            "why": "lens must reach jacobian_lens and activations aliases before model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                }
            },
        }
    )

    with pytest.raises(RuntimeError, match="stop before production"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert reached_model["called"] is True


def test_lens_inconsistent_sites_fail_naming_the_missing_lens_site_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Inconsistent sites": a run declaring `sites` that omit the lens target fails
    naming it, before any model loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "lens_inconsistent_sites",
        artifacts=(
            "  lens: {artifact: jacobian_lens, split: train}\n"
            "  acts: {artifact: activations, split: train}\n"
        ),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "lens_inconsistent_sites",
            "why": "sites omitting a lens site must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                },
            },
        }
    )

    with pytest.raises(ValueError, match="projector.out"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


# ---------------------------------------------------------------------------
# `add-jacobian-lens` task 4.2/4.3: `lens.readout` defaults, `prediction_loss`, "Wrong target"
# ---------------------------------------------------------------------------


def test_lens_entry_params_default_a_linear_head_on_the_target_when_readout_is_head() -> None:
    """`add-jacobian-lens` design.md decision 4: with no run-level `head`, the `lens`
    projection sets `site: <target>`, `tokens: cls`, `benchmark: column:state`, `kind: linear`
    on the `readout` alias."""
    lens = {"sources": ["encoder.blocks.0.resid_post"], "target": "projector.out"}
    requirements = {"readout": {"artifact": "head"}}

    projected = with_lens_entry_params(requirements, {"lens": lens})

    assert projected["readout"] == {
        "artifact": "head",
        "site": "projector.out",
        "tokens": "cls",
        "benchmark": "column:state",
        "kind": "linear",
    }


def test_lens_entry_params_let_a_run_level_head_override_the_defaults() -> None:
    """A run-level `head` mapping (projected afterward by `with_head_entry_params`) overrides
    the `lens` projection's own defaults key-by-key (design.md decision 4: "a run-level head
    overrides it")."""
    lens = {"sources": ["encoder.blocks.0.resid_post"], "target": "projector.out"}
    requirements = {"readout": {"artifact": "head"}}
    entry_params = {"lens": lens, "head": {"benchmark": "column:goal"}}

    projected = with_lens_entry_params(requirements, entry_params)
    projected = with_head_entry_params(projected, entry_params)

    assert projected["readout"] == {
        "artifact": "head",
        "site": "projector.out",
        "tokens": "cls",
        "benchmark": "column:goal",
        "kind": "linear",
    }


def test_lens_entry_params_drop_the_readout_alias_and_add_projector_out_under_prediction_loss() -> (
    None
):
    """Task 4.3: `readout: prediction_loss` removes the `readout` head alias entirely (no head
    is trained) and inserts `projector.out` into the activations `sites`, before the target so
    `target` stays the lens's own last requested site."""
    lens = {
        "sources": ["predictor.blocks.0.resid_post"],
        "target": "predictor.out",
        "readout": "prediction_loss",
    }
    requirements = {
        "readout": {"artifact": "head"},
        "acts": {"artifact": "activations", "split": "train"},
    }

    projected = with_lens_entry_params(requirements, {"lens": lens})

    assert "readout" not in projected
    assert projected["acts"]["sites"] == [
        "predictor.blocks.0.resid_post",
        "projector.out",
        "predictor.out",
    ]


def test_lens_entry_params_insert_projector_out_before_target_when_sites_declared() -> None:
    """The same insertion, when the run already declares its own `sites` (mutated in place, so
    `with_activations_entry_params` -- called right after -- still sees `projector.out`)."""
    lens = {
        "sources": ["predictor.blocks.0.resid_post"],
        "target": "predictor.out",
        "readout": "prediction_loss",
    }
    entry_params = {
        "lens": lens,
        "sites": ["predictor.blocks.0.resid_post", "predictor.out"],
    }
    requirements = {"acts": {"artifact": "activations"}}

    with_lens_entry_params(requirements, entry_params)

    assert entry_params["sites"] == [
        "predictor.blocks.0.resid_post",
        "projector.out",
        "predictor.out",
    ]


def test_validate_lens_declaration_rejects_an_unknown_readout() -> None:
    with pytest.raises(ValueError, match="readout"):
        validate_lens_declaration(
            {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                    "readout": "bogus",
                }
            }
        )


def test_validate_lens_declaration_rejects_prediction_loss_off_predictor_out() -> None:
    """spec.md "Wrong target": `readout: prediction_loss` naming a target other than
    `predictor.out` fails naming the target."""
    with pytest.raises(ValueError, match="projector.out"):
        validate_lens_declaration(
            {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                    "readout": "prediction_loss",
                }
            }
        )


def _planning_cost_contract(*, horizon: int, goal_offset: int) -> dict[str, Any]:
    """A minimal `EvaluationContract.to_dict()`-shaped mapping for the `planning_cost`
    preflight tests below -- only `planner.horizon` and `task.goal_offset` matter to
    `_validate_planning_cost_horizon`, but the mapping still needs every field the payload
    parsing in `_build_plans_kwargs`/`validate_plans_declaration` would eventually require, so
    it stays a faithful fixture rather than a partial stand-in."""
    return {
        "protocol": "v3",
        "mode": "fixed_pool",
        "selector": "latent_mse",
        "seed": 0,
        "planner": {
            "horizon": horizon,
            "num_samples": 4,
            "n_steps": 1,
            "topk": 2,
            "var_scale": 1.0,
            "receding_horizon": 1,
            "warm_start": False,
            "cost": "latent_mse",
            "open_loop": False,
        },
        "task": {
            "episodes": 1,
            "goal_offset": goal_offset,
            "eval_budget": 4,
            "min_block_displacement": 0.0,
        },
    }


def test_validate_lens_declaration_rejects_planning_cost_without_contract() -> None:
    """spec.md "Missing contract": `readout: planning_cost` with no run-level `contract` fails
    naming it, before any model loads."""
    with pytest.raises(ValueError, match="contract"):
        validate_lens_declaration(
            {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "predictor.out",
                    "readout": "planning_cost",
                }
            }
        )


def test_validate_lens_declaration_rejects_horizon_past_the_goal() -> None:
    """spec.md "Horizon past the goal": `horizon * frameskip` exceeding the contract's own
    `goal_offset` fails naming both values, before any model loads. `horizon` defaults to the
    contract's own `planner.horizon` (design.md decision 5)."""
    contract = _planning_cost_contract(horizon=5, goal_offset=3)
    with pytest.raises(ValueError, match="goal_offset"):
        validate_lens_declaration(
            {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "predictor.out",
                    "readout": "planning_cost",
                },
                "contract": contract,
            }
        )


def test_validate_lens_declaration_accepts_horizon_within_the_goal() -> None:
    """The mirror of the failure above: `horizon * frameskip <= goal_offset` passes, and an
    explicit `lens.horizon` overrides the contract's own `planner.horizon`."""
    contract = _planning_cost_contract(horizon=5, goal_offset=3)
    validate_lens_declaration(
        {
            "lens": {
                "sources": ["encoder.blocks.0.resid_post"],
                "target": "predictor.out",
                "readout": "planning_cost",
                "horizon": 2,
            },
            "contract": contract,
        }
    )


def test_planning_cost_wrong_target_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`readout: planning_cost` off `predictor.out`, through the runner, fails before any model
    or dataset loads -- the same gate `prediction_loss` already has."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "planning_cost_wrong_target",
        artifacts=("  acts: {artifact: activations, split: train}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "planning_cost_wrong_target",
            "why": "readout: planning_cost off predictor.out must fail before model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                    "readout": "planning_cost",
                },
                "contract": _planning_cost_contract(horizon=2, goal_offset=5),
            },
        }
    )

    with pytest.raises(ValueError, match="predictor.out"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_planning_cost_missing_contract_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Missing contract", through the runner: `readout: planning_cost` with no
    run-level `contract` fails before any model or dataset loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "planning_cost_missing_contract",
        artifacts=("  acts: {artifact: activations, split: train}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "planning_cost_missing_contract",
            "why": "readout: planning_cost with no contract must fail before model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "predictor.out",
                    "readout": "planning_cost",
                },
            },
        }
    )

    with pytest.raises(ValueError, match="contract"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


#: A minimal effective `config.yaml` a `run:<id>` model reference resolves against
#: (`tests/core/test_runner_data_frameskip.py::_EFFECTIVE_MODEL_CONFIG`'s own template,
#: reused here so `resolve_model_data_frameskip` reads a real `data.frameskip` field instead of
#: the run-level `frameskip` parameter the old preflight code read).
_FRAMESKIP_MODEL_CONFIG = """
model:
  encoder: {{image_size: 16}}
  predictor: {{num_frames: 3}}
  action_encoder: {{input_dim: 10}}
input_norm: false
data:
  format: lance
  num_steps: 4
  frameskip: {frameskip}
  sources:
    - name: outputs/data/tiny.lance
      episodes: all
"""


def _write_frameskip_run(tmp_path: Path, *, frameskip: int) -> Any:
    """A fabricated `run:<id>` model reference whose training composition used `frameskip`
    (mirrors `test_runner_data_frameskip.py::_write_run_dir`/`_record_for_resolution`): a
    `RunRecord` a monkeypatched `find_run` returns, backed by a real `config.yaml` on disk so
    `resolve_model_data_frameskip` reads it without loading any checkpoint weights."""
    from worldmodel_dx.core.runs.records import RunKind, RunRecord

    run_dir = tmp_path / "outputs" / "runs" / "frameskip-source-run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(_FRAMESKIP_MODEL_CONFIG.format(frameskip=frameskip))
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    return RunRecord(
        run_id="frameskip-source-run",
        kind=RunKind.TRAIN,
        run_dir=str(run_dir),
        created="2026-01-01T00:00:00+00:00",
        why="fixture",
        seed=0,
        model=None,
        env=None,
        dataset_id=None,
        dataset_content_hash=None,
        inputs=(),
        tags={},
        source="native",
        commit=None,
        legacy_dir=None,
    )


def test_planning_cost_horizon_uses_the_run_models_exact_frameskip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preflight fix (`add-lens-goals`): the planning-cost horizon check reads a `run:<id>`
    model's own recorded training frameskip (`resolve_model_data_frameskip`, off its
    `config.yaml`, no checkpoint loaded) instead of an ad-hoc run-level `frameskip` parameter
    that silently defaulted to 1. A model trained at `frameskip: 2` with `horizon * 2 >
    goal_offset` (`horizon: 2`, `goal_offset: 3` -- `2*2=4 > 3`, which a `frameskip: 1` default
    would have passed at `2*1=2 <= 3`) fails naming both the horizon*frameskip product and the
    goal_offset, before any model loads.

    The run's own `dataset` is a real (fabricated, never loaded) collected reference here, not
    `_DATA_REF` (`"synthetic"`, review fix, `add-lens-goals`, 2026-09-27): `resolve_data
    ("synthetic", ...)` always composes at `frameskip: 1` regardless of the model
    (`_build_synthetic_composition`'s own hardcoded value), which would make this model's own
    `frameskip: 2` the *wrong* number to gate this check against -- exactly the mismatch
    `test_planning_cost_horizon_synthetic_dataset_ignores_the_run_models_frameskip` below now
    covers directly."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "planning_cost_run_frameskip",
        artifacts=("  acts: {artifact: activations, split: train}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    record = _write_frameskip_run(tmp_path, frameskip=2)

    import worldmodel_dx.core.runner.resolve as resolve_module

    monkeypatch.setattr(resolve_module, "find_run", lambda *_args, **_kwargs: record)
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "planning_cost_run_frameskip",
            "why": "a run model's own frameskip must gate the planning-cost horizon check",
            "instrument": instrument_key,
            "model": "run:frameskip-source-run",
            "dataset": "collected-dataset-uid",
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "predictor.out",
                    "readout": "planning_cost",
                },
                "contract": _planning_cost_contract(horizon=2, goal_offset=3),
            },
        }
    )

    with pytest.raises(ValueError, match="goal_offset"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}, (
        "a bad horizon*frameskip must fail before resolve_model/resolve_data run"
    )


def test_planning_cost_horizon_synthetic_dataset_ignores_the_run_models_frameskip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review fix (`add-lens-goals`, 2026-09-27): `dataset: "synthetic"` always composes at
    `frameskip: 1` (`resolve_data`'s own `_build_synthetic_composition`, which ignores the
    composing model's own training frameskip entirely) -- so the same `run:<id>` model trained
    at `frameskip: 2` that fails `test_planning_cost_horizon_uses_the_run_models_exact_
    frameskip` above against a real dataset must instead *pass* here (`horizon: 2` *
    `frameskip: 1` = `2 <= goal_offset: 3`), because the composition it will actually run
    against is never the model's own training data. A prior version of this preflight check
    read the model's own frameskip unconditionally and would have wrongly rejected this run."""
    record = _write_frameskip_run(tmp_path, frameskip=2)

    import worldmodel_dx.core.runner.resolve as resolve_module

    monkeypatch.setattr(resolve_module, "find_run", lambda *_args, **_kwargs: record)

    validate_lens_declaration(
        {
            "lens": {
                "sources": ["encoder.blocks.0.resid_post"],
                "target": "predictor.out",
                "readout": "planning_cost",
            },
            "contract": _planning_cost_contract(horizon=2, goal_offset=3),
        },
        model_ref="run:frameskip-source-run",
        dataset_ref="synthetic",
        outputs_root=tmp_path,
    )


def test_lens_wrong_target_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Wrong target", through the runner: a suite declaring `readout:
    prediction_loss` off `predictor.out` fails before any model or dataset loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "lens_wrong_target",
        artifacts=("  acts: {artifact: activations, split: train}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "lens_wrong_target",
            "why": "readout: prediction_loss off predictor.out must fail before model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                    "readout": "prediction_loss",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="predictor.out"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_validate_lens_head_declaration_rejects_a_non_linear_head() -> None:
    """spec.md "A non-linear head is rejected": `head: {kind: mlp}` fails naming the kind."""
    with pytest.raises(ValueError, match="linear"):
        validate_lens_head_declaration(
            {"readout": {"artifact": "head", "kind": "mlp", "site": "projector.out"}},
            {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                }
            },
        )


def test_lens_non_linear_head_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "A non-linear head is rejected", through the runner."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "lens_non_linear_head",
        artifacts=("  readout: {artifact: head}\n  acts: {artifact: activations, split: train}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "lens_non_linear_head",
            "why": "a non-linear head readout must fail before any model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.0.resid_post"],
                    "target": "projector.out",
                },
                "head": {"kind": "mlp"},
            },
        }
    )

    with pytest.raises(ValueError, match="linear"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


# ---------------------------------------------------------------------------
# `add-lens-diagnosis` tasks.md 2.1: `planning/goal_error_attribution`'s own head, independent
# of the lens's own readout head (design.md decisions 2, 3).
# ---------------------------------------------------------------------------

_GOAL_ERROR_ATTRIBUTION = "planning/goal_error_attribution"


def _goal_error_attribution_contract(*, horizon: int = 2, goal_offset: int = 5) -> dict[str, Any]:
    """A minimal `EvaluationContract.to_dict()`-shaped mapping, reusing
    `_planning_cost_contract`'s own shape -- only `planner.horizon`/`task.goal_offset` matter to
    the preflight checks below, which all fail before `_validate_plans_entries` would ever
    compare this contract's own `mode` against the `plans` alias's fixed `mode: closed_loop`."""
    return _planning_cost_contract(horizon=horizon, goal_offset=goal_offset)


def test_with_lens_entry_params_keeps_goal_error_attributions_own_head_under_planning_cost() -> (
    None
):
    """design.md decision 2: `own_head=True` keeps the `readout` alias under `readout:
    planning_cost` (which drops it for every other lens instrument, task 4.3) and defaults its
    `site` to `projector.out` -- never the lens target `predictor.out` -- with `tokens: cls`,
    `benchmark: column:state`, `kind: linear`, the same four keys every lens instrument's own
    head default sets."""
    lens = {
        "sources": ["encoder.blocks.1.resid_post"],
        "target": "predictor.out",
        "readout": "planning_cost",
    }
    requirements = {
        "readout": {"artifact": "head"},
        "test": {"artifact": "activations"},
    }

    projected = with_lens_entry_params(requirements, {"lens": lens}, own_head=True)

    assert projected["readout"] == {
        "artifact": "head",
        "site": "projector.out",
        "tokens": "cls",
        "benchmark": "column:state",
        "kind": "linear",
    }


def test_with_lens_entry_params_own_head_never_pushes_task_windows_onto_the_readout_alias() -> None:
    """The `planning_cost` branch sets `horizon`/`task_windows` on `jacobian_lens`/`activations`
    aliases only -- an `own_head` instrument's own head activations must stay ordinary dataset
    windows (tasks.md 2.1's own failure mode: "the lens projection must not push
    task_windows/horizon into the head's internal activations")."""
    lens = {
        "sources": ["encoder.blocks.1.resid_post"],
        "target": "predictor.out",
        "readout": "planning_cost",
    }
    entry_params = {
        "lens": lens,
        "contract": _goal_error_attribution_contract(),
    }
    requirements = {"readout": {"artifact": "head"}}

    projected = with_lens_entry_params(requirements, entry_params, own_head=True)

    assert "task_windows" not in projected["readout"]
    assert "horizon" not in projected["readout"]
    assert "contract" not in projected["readout"]


def test_validate_goal_error_attribution_declaration_requires_planning_cost_readout() -> None:
    """spec `lens-diagnosis`/design.md decision 3: this instrument needs `lens.readout:
    'planning_cost'` even though `validate_lens_declaration`'s own generic planning-cost checks
    never run when the run declares no `lens`, or a different readout."""
    with pytest.raises(ValueError, match="planning_cost"):
        validate_goal_error_attribution_declaration(_GOAL_ERROR_ATTRIBUTION, {})


def test_validate_goal_error_attribution_declaration_rejects_a_non_planning_cost_readout() -> None:
    with pytest.raises(ValueError, match="planning_cost"):
        validate_goal_error_attribution_declaration(
            _GOAL_ERROR_ATTRIBUTION,
            {
                "lens": {
                    "sources": ["encoder.blocks.1.resid_post"],
                    "target": "predictor.out",
                    "readout": "head",
                },
                "contract": _goal_error_attribution_contract(),
            },
        )


def test_validate_goal_error_attribution_declaration_requires_a_contract() -> None:
    with pytest.raises(ValueError, match="contract"):
        validate_goal_error_attribution_declaration(
            _GOAL_ERROR_ATTRIBUTION,
            {
                "lens": {
                    "sources": ["encoder.blocks.1.resid_post"],
                    "target": "predictor.out",
                    "readout": "planning_cost",
                }
            },
        )


def test_validate_goal_error_attribution_declaration_is_a_noop_for_other_instruments() -> None:
    """A run with no `lens`/`contract` at all is fine for every instrument that is not
    `planning/goal_error_attribution` -- this function only enforces its own instrument."""
    validate_goal_error_attribution_declaration("probing/jacobian_lens", {})


def test_validate_goal_error_attribution_head_declaration_rejects_the_lens_target_as_site() -> None:
    """design.md decision 2: this instrument's head reads `projector.out`, never the lens
    target -- unlike `validate_lens_head_declaration`'s own "head site == lens target" rule,
    which must not apply here."""
    with pytest.raises(ValueError, match="projector.out"):
        validate_goal_error_attribution_head_declaration(
            _GOAL_ERROR_ATTRIBUTION,
            {"readout": {"artifact": "head", "site": "predictor.out", "kind": "linear"}},
        )


def test_validate_goal_error_attribution_head_declaration_rejects_a_non_linear_head() -> None:
    with pytest.raises(ValueError, match="linear"):
        validate_goal_error_attribution_head_declaration(
            _GOAL_ERROR_ATTRIBUTION,
            {"readout": {"artifact": "head", "site": "projector.out", "kind": "mlp"}},
        )


def test_validate_goal_error_attribution_head_declaration_accepts_projector_out() -> None:
    validate_goal_error_attribution_head_declaration(
        _GOAL_ERROR_ATTRIBUTION,
        {"readout": {"artifact": "head", "site": "projector.out", "kind": "linear"}},
    )


def test_goal_error_attribution_readout_missing_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the runner, on the real `planning/goal_error_attribution` instrument: a run that
    declares no `lens` at all fails naming `planning_cost`, before any model or dataset loads."""
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "goal-error-attribution-no-lens",
            "why": "planning/goal_error_attribution always needs lens.readout: planning_cost",
            "instrument": _GOAL_ERROR_ATTRIBUTION,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic/PushWorld-v1",
            "params": {},
        }
    )

    with pytest.raises(ValueError, match="planning_cost"):
        run_resolved(spec, outputs_root=tmp_path)

    assert calls == {"model": 0, "data": 0}


def test_goal_error_attribution_missing_contract_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the runner: `lens.readout: planning_cost` with no run-level `contract` fails
    naming it, before any model or dataset loads."""
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "goal-error-attribution-no-contract",
            "why": "planning/goal_error_attribution always needs a run-level contract",
            "instrument": _GOAL_ERROR_ATTRIBUTION,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic/PushWorld-v1",
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.1.resid_post"],
                    "target": "predictor.out",
                    "readout": "planning_cost",
                }
            },
        }
    )

    with pytest.raises(ValueError, match="contract"):
        run_resolved(spec, outputs_root=tmp_path)

    assert calls == {"model": 0, "data": 0}


def test_goal_error_attribution_wrong_head_site_fails_before_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the runner: a run-level `head` override naming a site other than `projector.out`
    fails, before any model or dataset loads -- `validate_lens_head_declaration`'s own "head
    site == lens target" rule does not apply here (it no-ops off `readout: 'head'`, which this
    instrument's run never declares), so `validate_goal_error_attribution_head_declaration` is
    the check that must catch it."""
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "goal-error-attribution-wrong-head-site",
            "why": "planning/goal_error_attribution's head must read projector.out",
            "instrument": _GOAL_ERROR_ATTRIBUTION,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "env": "synthetic/PushWorld-v1",
            "params": {
                "lens": {
                    "sources": ["encoder.blocks.1.resid_post"],
                    "target": "predictor.out",
                    "readout": "planning_cost",
                },
                "contract": _goal_error_attribution_contract(),
                "head": {"site": "predictor.out"},
            },
        }
    )

    with pytest.raises(ValueError, match="projector.out"):
        run_resolved(spec, outputs_root=tmp_path)

    assert calls == {"model": 0, "data": 0}


# ---------------------------------------------------------------------------
# derived_targets (`add-derived-targets` task 2.1): runner resolution
# ---------------------------------------------------------------------------


def test_derived_targets_unknown_column_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Unknown column": a `derived_targets` entry naming a column the synthetic
    world's `state_layout` does not declare must fail before any model or dataset loads."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "derived_targets_unknown_column",
        artifacts=(
            "  head_alias: {artifact: head, benchmark: 'derived:agent_speed', site: "
            "encoder.blocks.0.resid_post, tokens: cls, kind: linear}\n"
        ),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "derived_targets_unknown_column",
            "why": "an unknown derived_targets column must fail before model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "derived_targets": {
                    "agent_speed": {"op": "norm", "of": ["agent_x", "no_such_column"]}
                }
            },
        }
    )

    with pytest.raises(ValueError, match="no_such_column"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_derived_targets_missing_min_norm_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Missing threshold": a `direction` derived target without `min_norm` must
    fail before any model or dataset loads, naming the target."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "derived_targets_missing_min_norm",
        artifacts=(
            "  head_alias: {artifact: head, benchmark: 'derived:agent_heading', site: "
            "encoder.blocks.0.resid_post, tokens: cls, kind: linear}\n"
        ),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "derived_targets_missing_min_norm",
            "why": "a direction target without min_norm must fail before model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "params": {
                "derived_targets": {
                    "agent_heading": {"op": "direction", "of": ["agent_x", "agent_y"]}
                }
            },
        }
    )

    with pytest.raises(ValueError, match="agent_heading"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_derived_targets_undeclared_target_fails_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Undeclared target": a `head` alias naming `derived:<name>` must fail before
    any model or dataset loads when the run declares no `derived_targets` at all, naming the
    benchmark and listing the (empty) declared derived targets."""
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "derived_targets_undeclared",
        artifacts=(
            "  head_alias: {artifact: head, benchmark: 'derived:agent_heading', site: "
            "encoder.blocks.0.resid_post, tokens: cls, kind: linear}\n"
        ),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    calls = _loader_spies(monkeypatch)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "derived_targets_undeclared",
            "why": "a derived: benchmark naming an undeclared target must fail before model loads",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
        }
    )

    with pytest.raises(ValueError, match="derived:agent_heading"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}


def test_derived_targets_mixed_environments_names_every_source() -> None:
    """spec.md "Mixed environments": composition sources carrying different `env_id`
    values, or a source without one, are rejected together with every source named -- the
    function-level equivalent of "before any model loads" (`peek_dataset_env_ids`'s own
    `(dataset_id, env_id)` shape), since a single `dataset:` reference always composes one
    source and cannot itself exhibit this failure mode through the runner."""
    sources = (("pusht_weak", "swm/PushT-v1"), ("pusht_damp", "synthetic/PushWorld-v1"))

    with pytest.raises(ValueError, match="pusht_weak"):
        resolve_run_derived_targets(
            {"agent_speed": {"op": "norm", "of": ["agent_x", "agent_y"]}}, sources
        )


def test_derived_targets_mixed_environments_names_the_source_without_one() -> None:
    """The other half of "Mixed environments": a source whose manifest carries no `env_id`
    at all is named too, not silently dropped."""
    sources = (("collected_a", "swm/PushT-v1"), ("collected_b", None))

    with pytest.raises(ValueError, match="collected_b"):
        resolve_run_derived_targets(
            {"agent_speed": {"op": "norm", "of": ["agent_x", "agent_y"]}}, sources
        )


def test_derived_targets_resolved_and_projected_onto_matching_head_alias() -> None:
    """Happy path: a valid `derived_targets` mapping resolves and its `DerivedTarget` is
    projected onto the `head` alias whose `benchmark` names it `derived:<name>`, as the
    entry parameter `derived_target` -- the projection
    `with_derived_targets_entry_params` performs after `resolve_run_derived_targets` has
    already resolved the mapping. A mutation that drops the assignment line
    (`entry["derived_target"] = by_name[name]`) leaves this test failing, since the
    aliases would otherwise never carry the resolved target at all."""
    derived_targets_spec = {"agent_speed": {"op": "norm", "of": ["agent_x", "agent_y"]}}
    requires = {
        "head_alias": {
            "artifact": "head",
            "benchmark": "derived:agent_speed",
            "site": "encoder.blocks.0.resid_post",
        },
        "other_alias": {"artifact": "activations"},
    }

    projected = with_derived_targets_entry_params(
        requires,
        {"derived_targets": derived_targets_spec},
        dataset_ref="synthetic",
    )

    expected = resolve_run_derived_targets(derived_targets_spec, peek_dataset_env_ids("synthetic"))
    assert len(expected) == 1
    assert projected["head_alias"]["derived_target"] == expected[0]
    assert projected["head_alias"]["derived_target"].name == "agent_speed"
    assert "derived_target" not in projected["other_alias"]


def test_derived_targets_absent_never_changes_behavior() -> None:
    """A run without `derived_targets` and without any `derived:` benchmark reference is a
    no-op: `with_derived_targets_entry_params` never even resolves a dataset for it."""
    requires = {"acts": {"artifact": "activations"}}

    projected = with_derived_targets_entry_params(requires, {}, dataset_ref="synthetic")

    assert projected == requires


def test_peek_dataset_env_ids_resolves_the_synthetic_composition_without_touching_disk() -> None:
    """`"synthetic"` always resolves to its one fixed source (`resolve_data`'s own
    `_build_synthetic_composition`), read here from a hardcoded constant, never the
    filesystem."""
    assert peek_dataset_env_ids("synthetic") == (("synthetic", "synthetic/PushWorld-v1"),)


def test_peek_dataset_env_ids_is_none_for_an_unresolvable_reference(tmp_path: Path) -> None:
    """A dataset reference with no discoverable manifest resolves to `env_id=None` --
    spec.md's "a source without one" -- rather than raising: the mixed/missing check in
    `resolve_run_derived_targets` is the one place that raises."""
    missing_ref = str(tmp_path / "no-such-dataset")

    assert peek_dataset_env_ids(missing_ref) == ((missing_ref, None),)
