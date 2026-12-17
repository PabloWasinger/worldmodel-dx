"""Real study-cell execution and retained outcome evidence (tasks 4.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, parse_run
from worldmodel_dx.core.runs.index import find_run, query_runs
from worldmodel_dx.core.runs.records import RunKind


def _suite_file(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "kind": "suite",
                "name": "eval/study-cell",
                "why": "exercise a real synthetic study cell",
                "model": "synthetic:perfect",
                "env": "synthetic",
                "dataset": "synthetic",
                "params": {"instruments": [{"dummy/latent_norm": {}}]},
            }
        )
    )
    return path


def _fixture_instrument(root: Path) -> str:
    instrument = root / "fixture" / "study_measure"
    instrument.mkdir(parents=True)
    (instrument / "requires.yaml").write_text(
        "artifacts:\n  latents: {}\nmodel_methods: []\nlabels: false\n"
        "simulator: false\ncost: 1\ndescriptive: true\n"
    )
    (instrument / "measure.py").write_text(
        "def measure(latents, *, params=None):\n    return {'rows': int(latents.shape[0])}\n"
    )
    (instrument / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return "fixture/study_measure"


def _study(suite: Path, **overrides: Any) -> Any:
    payload = {
        "kind": "study",
        "name": "study/native-cells",
        "why": "verify cells execute and retain native artifacts",
        "models": ["synthetic:perfect", "synthetic:noisy"],
        "envs": ["synthetic"],
        "seeds": [17],
        "suites": [str(suite)],
        "mode": "logs",
        "budget": {"n_windows": 20, "n_episodes": 10, "horizons": [1], "seeds": 1},
        **overrides,
    }
    return parse_run(payload)


def test_study_runs_cells_with_effective_api_execution_and_parent_link(
    tmp_path: Path,
) -> None:
    instruments_root = tmp_path / "instruments"
    external_instrument = _fixture_instrument(instruments_root)
    suite = _suite_file(tmp_path / "cell.yaml")
    payload = yaml.safe_load(suite.read_text())
    payload["params"]["instruments"].append({external_instrument: {}})
    payload["mode"] = "logs"
    suite_budget = Budget(n_windows=12, n_episodes=4, horizons=[1, 2], seeds=1)
    payload["budget"] = suite_budget.model_dump(mode="json")
    suite.write_text(yaml.safe_dump(payload))
    budget = Budget(n_windows=3, n_episodes=2, horizons=[1], seeds=1)

    parent = run_resolved(
        _study(suite),
        outputs_root=tmp_path / "outputs",
        mode="sim",
        budget=budget,
        instruments_root=instruments_root,
    )

    children = query_runs(
        tmp_path / "outputs",
        kind=RunKind.SUITE,
        inputs_contain=f"run:{parent.run_id}",
    )
    assert parent.inputs == ()  # The manifest names children without a provenance cycle.
    assert [child.model for child in children] == ["synthetic:perfect", "synthetic:noisy"]
    assert [child.seed for child in children] == [17, 17]
    assert len({child.run_id for child in children}) == 2
    for child in children:
        assert f"run:{parent.run_id}" in child.inputs
        assert "artifact:" in " ".join(child.inputs)
        child_config = yaml.safe_load((Path(child.run_dir) / "config.yaml").read_text())
        assert child_config["model"] == child.model
        assert child_config["env"] == "synthetic"
        assert child_config["dataset"] == "synthetic"
        assert child_config["seed"] == 17
        assert child_config["why"] == "exercise a real synthetic study cell"
        assert child_config["execution"]["yaml"]["mode"] == "logs"
        assert child_config["execution"]["yaml"]["budget"] == suite_budget.model_dump(mode="json")
        assert child_config["execution"]["effective"]["mode"] == "sim"
        assert child_config["execution"]["effective"]["budget"] == budget.model_dump(mode="json")
        metrics = load_metrics(child.run_id, outputs_root=tmp_path / "outputs")
        assert metrics["dummy/latent_norm"]["mean_norm"] >= 0
        assert metrics[external_instrument]["rows"] == 3
        realized = child_config["execution"]["realized"]["artifacts"]["dummy/latent_norm"][
            "latents"
        ]["rows"]
        assert realized == 3
    manifest = json.loads((Path(parent.run_dir) / "study_manifest.json").read_text())
    assert [cell["child_run_id"] for cell in manifest["cells"]] == [
        item.run_id for item in children
    ]


def test_study_retains_first_child_and_truthful_failed_second_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as run_module

    suite = _suite_file(tmp_path / "cell.yaml")
    outputs = tmp_path / "outputs"
    original = run_module.run_suite
    calls = 0

    def fail_second(spec: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected second-cell failure")
        return original(spec, **kwargs)

    monkeypatch.setattr(run_module, "run_suite", fail_second)
    with pytest.raises(
        RuntimeError, match="study/native-cells.*failed cell.*synthetic:noisy"
    ) as error:
        run_resolved(_study(suite), outputs_root=outputs)

    parent_id = error.value.args[0].split("parent run:")[-1].split()[0]
    parent = find_run(outputs, parent_id)
    assert parent is not None and parent.kind == RunKind.STUDY
    assert parent.tags["execution_status"] == "failed"
    children = query_runs(outputs, kind=RunKind.SUITE, inputs_contain=f"run:{parent_id}")
    assert len(children) == 1 and children[0].model == "synthetic:perfect"
    assert load_metrics(children[0].run_id, outputs_root=outputs)["dummy/latent_norm"]
    manifest = json.loads((Path(parent.run_dir) / "study_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["cells"][0]["child_run_id"] == children[0].run_id
    assert manifest["cells"][1]["child_run_id"] is None
    assert "injected second-cell failure" in manifest["cells"][1]["reason"]


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"models": []}, "models"),
        ({"suites": []}, "suites"),
        ({"seeds": [True]}, "seed"),
        (
            {
                "seeds": [17, 17],
                "budget": {"n_windows": 20, "n_episodes": 10, "horizons": [1], "seeds": 2},
            },
            "duplicate",
        ),
    ],
)
def test_study_rejects_invalid_grid_before_publishing_parent(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    suite = _suite_file(tmp_path / "cell.yaml")
    outputs = tmp_path / "outputs"

    with pytest.raises((ValueError, TypeError), match=match):
        run_resolved(_study(suite, **overrides), outputs_root=outputs)

    assert not (outputs / "runs" / "index.jsonl").exists()


def test_study_api_budget_can_raise_seed_ceiling_over_yaml(tmp_path: Path) -> None:
    suite = _suite_file(tmp_path / "cell.yaml")
    study = _study(suite, seeds=[17, 18])
    api_budget = Budget(n_windows=3, n_episodes=2, horizons=[1], seeds=2)

    parent = run_resolved(study, outputs_root=tmp_path / "outputs", budget=api_budget)

    children = query_runs(
        tmp_path / "outputs",
        kind=RunKind.SUITE,
        inputs_contain=f"run:{parent.run_id}",
    )
    assert [(child.model, child.seed) for child in children] == [
        ("synthetic:perfect", 17),
        ("synthetic:perfect", 18),
        ("synthetic:noisy", 17),
        ("synthetic:noisy", 18),
    ]


def test_study_generates_ordered_implicit_seeds_from_study_seed(tmp_path: Path) -> None:
    suite = _suite_file(tmp_path / "cell.yaml")
    study = _study(
        suite,
        seed=30,
        seeds=[],
        budget={"n_windows": 3, "n_episodes": 2, "horizons": [1], "seeds": 2},
    )

    parent = run_resolved(study, outputs_root=tmp_path / "outputs")
    assert parent.seed == 30
    provenance = json.loads((Path(parent.run_dir) / "provenance.json").read_text())
    assert provenance["seed"] == 30

    children = query_runs(
        tmp_path / "outputs",
        kind=RunKind.SUITE,
        inputs_contain=f"run:{parent.run_id}",
    )
    assert [(child.model, child.seed) for child in children] == [
        ("synthetic:perfect", 30),
        ("synthetic:perfect", 31),
        ("synthetic:noisy", 30),
        ("synthetic:noisy", 31),
    ]


def test_study_preflights_later_suite_before_any_cell_runs(tmp_path: Path) -> None:
    import worldmodel_dx.core.runner.run as run_module

    first = _suite_file(tmp_path / "first.yaml")
    later = _suite_file(tmp_path / "later.yaml")
    malformed = yaml.safe_load(later.read_text())
    malformed["params"]["instruments"] = [{"unknown/missing": {}}]
    later.write_text(yaml.safe_dump(malformed))
    outputs = tmp_path / "outputs"
    model_resolutions = 0
    original_resolve = run_module.resolve_model

    def count_resolution(*args: Any, **kwargs: Any) -> Any:
        nonlocal model_resolutions
        model_resolutions += 1
        return original_resolve(*args, **kwargs)

    run_module.resolve_model = count_resolution
    try:
        with pytest.raises(ValueError, match="unknown instrument"):
            run_resolved(_study(first, suites=[str(first), str(later)]), outputs_root=outputs)
    finally:
        run_module.resolve_model = original_resolve

    assert model_resolutions == 0
    assert not (outputs / "runs" / "index.jsonl").exists()


def test_study_defers_plans_resources_until_every_cell_finishes_post_load_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import worldmodel_dx.core.runner.resolve as resolve_module
    import worldmodel_dx.core.runner.run as run_module

    instrument_root = tmp_path / "instruments" / "fixture" / "needs_plans"
    instrument_root.mkdir(parents=True)
    (instrument_root / "requires.yaml").write_text(
        "artifacts:\n  plans: {mode: control}\nmodel_methods: []\nlabels: false\n"
        "simulator: false\ncost: 1\ndescriptive: true\n"
    )
    (instrument_root / "measure.py").write_text("def measure(episodes):\n    return {'rows': 0}\n")
    (instrument_root / "report.py").write_text("def report(metrics):\n    return metrics\n")
    suite = _suite_file(tmp_path / "plans-cell.yaml")
    suite_payload = yaml.safe_load(suite.read_text())
    suite_payload["params"]["instruments"] = [
        {
            "fixture/needs_plans": {
                "contract": {
                    "protocol": "v3",
                    "mode": "control",
                    "selector": "oracle",
                    "seed": 17,
                    "planner": {
                        "horizon": 5,
                        "num_samples": 8,
                        "n_steps": 1,
                        "topk": 2,
                        "var_scale": 1.0,
                        "receding_horizon": 1,
                        "warm_start": False,
                        "cost": "latent_mse",
                        "open_loop": True,
                    },
                    "task": {
                        "episodes": 2,
                        "goal_offset": 5,
                        "eval_budget": 2,
                        "min_block_displacement": 0.02,
                    },
                }
            }
        }
    ]
    suite.write_text(yaml.safe_dump(suite_payload))

    adapter_calls = 0

    def build_adapter(*args: Any, **kwargs: Any) -> Any:
        nonlocal adapter_calls
        adapter_calls += 1
        return SimpleNamespace(action_dim=2)

    monkeypatch.setattr(resolve_module, "build_adapter", build_adapter)
    monkeypatch.setattr(resolve_module, "select_goal_windows", lambda *args, **kwargs: [])
    original_resolve_model = run_module.resolve_model

    def fail_later_model(reference: str, **kwargs: Any) -> Any:
        if reference == "synthetic:unavailable":
            raise ValueError("injected later-cell model failure")
        return original_resolve_model(reference, **kwargs)

    monkeypatch.setattr(run_module, "resolve_model", fail_later_model)
    outputs = tmp_path / "outputs"
    with pytest.raises(ValueError, match="injected later-cell model failure"):
        run_resolved(
            _study(suite, models=["synthetic:perfect", "synthetic:unavailable"]),
            outputs_root=outputs,
            instruments_root=tmp_path / "instruments",
        )

    assert adapter_calls == 0
    assert not (outputs / "runs" / "index.jsonl").exists()


@pytest.mark.parametrize("reference", ["missing-suite"])
def test_study_rejects_missing_suite_name_before_parent_publication(
    tmp_path: Path, reference: str
) -> None:
    study = _study(tmp_path / "unused.yaml", suites=[reference])
    outputs = tmp_path / "outputs"

    with pytest.raises(ValueError, match="does not resolve"):
        run_resolved(study, outputs_root=outputs)

    assert not (outputs / "runs" / "index.jsonl").exists()


def test_study_rejects_ambiguous_suite_name_before_parent_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as run_module

    fake_repo = tmp_path / "repo"
    for section in ("eval", "interp"):
        root = fake_repo / "suites" / section
        root.mkdir(parents=True)
        _suite_file(root / "shared.yaml")
    fake_module = fake_repo / "src/worldmodel_dx/core/runner/run.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.touch()
    monkeypatch.setattr(run_module, "__file__", str(fake_module))
    study = _study(tmp_path / "unused.yaml", suites=["shared"])
    outputs = tmp_path / "outputs"

    with pytest.raises(ValueError, match="ambiguous"):
        run_resolved(study, outputs_root=outputs)

    assert not (outputs / "runs" / "index.jsonl").exists()


def test_study_resolves_later_cell_before_first_cell_produces_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as run_module

    suite = _suite_file(tmp_path / "cell.yaml")
    outputs = tmp_path / "outputs"
    original_resolve_artifacts = run_module.resolve_artifacts
    artifact_calls = 0

    def count_artifacts(*args: Any, **kwargs: Any) -> Any:
        nonlocal artifact_calls
        artifact_calls += 1
        return original_resolve_artifacts(*args, **kwargs)

    monkeypatch.setattr(run_module, "resolve_artifacts", count_artifacts)
    study = _study(suite, models=["synthetic:perfect", "missing:model"])

    with pytest.raises(ValueError, match="unknown model reference"):
        run_resolved(study, outputs_root=outputs)

    assert artifact_calls == 0
    assert not (outputs / "runs" / "index.jsonl").exists()


def test_study_manifest_recovers_child_indexed_before_runner_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as run_module

    suite = _suite_file(tmp_path / "cell.yaml")
    outputs = tmp_path / "outputs"
    original = run_module.run_suite
    calls = 0

    def raise_after_publication(spec: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        child = original(spec, **kwargs)
        if calls == 1:
            raise RuntimeError(f"post-publication failure for {child.run_id}")
        return child

    monkeypatch.setattr(run_module, "run_suite", raise_after_publication)
    with pytest.raises(RuntimeError, match="post-publication failure"):
        run_resolved(_study(suite), outputs_root=outputs)

    parent = query_runs(outputs, kind=RunKind.STUDY)
    assert len(parent) == 1
    children = query_runs(
        outputs,
        kind=RunKind.SUITE,
        inputs_contain=f"run:{parent[0].run_id}",
    )
    assert len(children) == 1
    manifest = json.loads((Path(parent[0].run_dir) / "study_manifest.json").read_text())
    assert manifest["cells"][0]["status"] == "failed"
    assert manifest["cells"][0]["child_run_id"] == children[0].run_id
    assert "post-publication failure" in manifest["cells"][0]["reason"]


def test_study_records_failed_parent_when_indexed_child_config_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as run_module

    suite = _suite_file(tmp_path / "cell.yaml")
    outputs = tmp_path / "outputs"
    original = run_module.run_suite

    def remove_config_after_publication(spec: Any, **kwargs: Any) -> Any:
        child = original(spec, **kwargs)
        (Path(child.run_dir) / "config.yaml").unlink()
        return child

    monkeypatch.setattr(run_module, "run_suite", remove_config_after_publication)
    with pytest.raises(RuntimeError, match="failed cell"):
        run_resolved(_study(suite), outputs_root=outputs)

    parents = query_runs(outputs, kind=RunKind.STUDY)
    assert len(parents) == 1
    assert parents[0].tags["execution_status"] == "failed"
    manifest = json.loads((Path(parents[0].run_dir) / "study_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["cells"][0]["status"] == "failed"
    assert manifest["cells"][0]["child_run_id"] is not None
    assert "FileNotFoundError" in manifest["cells"][0]["reason"]


def test_study_resolves_shipped_suite_path_from_outside_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as run_module

    repository_suite = (
        Path(run_module.__file__).resolve().parents[4] / "configs/suite/dummy_eval.yaml"
    )
    monkeypatch.chdir(tmp_path)

    resolved, spec = run_module._resolve_study_suite("configs/suite/dummy_eval.yaml")

    assert resolved == repository_suite
    assert spec.name == "eval/dummy"


def test_intervention_sweep_study_expands_to_one_cell_per_grid_point_on_the_fixture(
    tmp_path: Path,
) -> None:
    """add-interventions tasks.md 5.1: `configs/study/intervention_sweep.yaml` (design.md
    decision 7, "a sweep over interventions values -- site x op x strength, and the matching
    random control -- running a declared instrument list") is a real, loadable study, not
    just a doc example: parsed as plain YAML (as `_resolve_study_suite` reads a suite file)
    and run through `run_resolved` on the synthetic fixture, it expands to exactly one child
    suite cell per `suites` entry, and each child's `dummy/latent_norm` metrics.json shows
    that its own intervention actually reached the stored `latents` (not merely that the
    study parsed): zero ablation collapses the CLS norm relative to the unintervened
    baseline, the `alpha: 1.0` add-toward-the-mean cell shifts the norm further from baseline
    than the `alpha: 0.5` cell does (the strength axis), and the matched random-direction
    control at the same `alpha` moves the norm by a different amount than the mean-direction
    shift (the two are not interchangeable, `intervention_add_random_control_alpha_1_0.yaml`'s
    own docstring)."""
    import worldmodel_dx.core.runner.run as run_module

    repo_root = Path(run_module.__file__).resolve().parents[4]
    study_path = repo_root / "configs" / "study" / "intervention_sweep.yaml"
    study = parse_run(yaml.safe_load(study_path.read_text()))
    outputs = tmp_path / "outputs"
    budget = Budget(n_windows=24, n_episodes=2, horizons=[1], seeds=1)

    parent = run_resolved(study, outputs_root=outputs, mode="sim", budget=budget)

    children = query_runs(outputs, kind=RunKind.SUITE, inputs_contain=f"run:{parent.run_id}")
    assert len(children) == len(study.suites) == 5

    norms = {}
    for suite_ref, child in zip(study.suites, children, strict=True):
        metrics = load_metrics(child.run_id, outputs_root=outputs)
        norms[Path(suite_ref).stem] = metrics["dummy/latent_norm"]["mean_norm"]

    baseline = norms["intervention_none"]
    assert norms["intervention_ablate_zero"] < baseline

    shift_half = abs(norms["intervention_add_mean_alpha_0_5"] - baseline)
    shift_full = abs(norms["intervention_add_mean_alpha_1_0"] - baseline)
    assert shift_full > shift_half

    assert (
        norms["intervention_add_random_control_alpha_1_0"]
        != norms["intervention_add_mean_alpha_1_0"]
    )
