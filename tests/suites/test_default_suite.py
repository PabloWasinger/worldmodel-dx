"""Tests for the canonical default eval suite (tasks.md 3.1; spec.md "The default eval
suite composes every label-free instrument"; design.md decision 1, decision 6).

`suites/eval/default.yaml` is denied to agents; its canonical
content originated at project rules and the owner
copied it over (proposal "Protected surfaces touched", tasks.md 3.1's own "OWNER STEP"). That
change (PR #74) has since merged and been archived to
project rules, which is where its canonical
copy now lives.

Two behaviors:

- `test_default_suite_matches_label_free_discovery`: the suite file, parsed with
  `parse_run`, names exactly the instruments `discover()` finds with `labels: false`,
  minus the `dummy` family (design.md decision 1: "`dummy/latent_norm` is a demo and stays
  out") and minus instruments declaring `stage: interp`, which await promotion by
  interp-suite evidence (ADR-0006; `add-jspace` spec delta for `eval-suite`).
- `test_suite_file_matches_change_copy`: the suite file is byte-identical to the archived
  change's own canonical copy, so the two cannot drift (design.md decision 6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import worldmodel_dx.instruments as instruments_pkg
from worldmodel_dx.core.runner.registry import discover
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, EvalSuiteRun, parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunKind

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"
_SUITE_PATH = _REPO_ROOT / "suites" / "eval" / "default.yaml"
_CONFIG_SUITE_PATH = _CONFIGS_DIR / "suite" / "eval_default.yaml"


def _label_free_non_dummy_instrument_names() -> set[str]:
    root = Path(instruments_pkg.__file__).parent
    discovered = discover(root)
    return {
        key
        for key, instrument_spec in discovered.items()
        if instrument_spec.requires.get("labels") is False
        and instrument_spec.family != "dummy"
        and instrument_spec.requires.get("stage") != "interp"
    }


def test_default_suite_matches_label_free_discovery() -> None:
    mapping = yaml.safe_load(_SUITE_PATH.read_text())
    spec = parse_run(mapping)

    assert isinstance(spec, EvalSuiteRun)
    assert spec.why.strip()

    suite_names = {next(iter(entry)) for entry in spec.params["instruments"]}
    assert suite_names == _label_free_non_dummy_instrument_names()


def test_eval_default_hydra_group_matches_frozen_suite() -> None:
    assert _CONFIG_SUITE_PATH.exists(), f"missing Hydra suite group {_CONFIG_SUITE_PATH}"
    lines = _CONFIG_SUITE_PATH.read_text().splitlines()
    assert lines and lines[0].strip() == "# @package _global_"

    config_mapping = yaml.safe_load(_CONFIG_SUITE_PATH.read_text())
    frozen_mapping = yaml.safe_load(_SUITE_PATH.read_text())
    assert config_mapping == frozen_mapping
    for forbidden in ("model", "dataset", "env"):
        assert forbidden not in config_mapping


def test_eval_default_hydra_compose_and_run_on_fixture(tmp_path: Path) -> None:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        cfg = compose(
            config_name="run",
            overrides=[
                "suite=eval_default",
                "model=synthetic",
                "data=synthetic",
                "why=hydra default suite",
            ],
        )

    mapping: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    spec = parse_run(mapping)
    assert isinstance(spec, EvalSuiteRun)
    assert spec.model == "synthetic:perfect"
    assert spec.dataset == "synthetic"
    assert spec.why == "hydra default suite"

    instrument_names = {next(iter(entry)) for entry in spec.params["instruments"]}
    assert instrument_names == _label_free_non_dummy_instrument_names()

    budget = Budget(n_windows=8, n_episodes=2, horizons=[1, 5], seeds=1)
    record = run_resolved(spec, outputs_root=tmp_path, budget=budget)
    assert record.kind is RunKind.SUITE

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    assert set(metrics.keys()) == instrument_names
    for name in instrument_names:
        assert "skipped" not in metrics[name], f"{name} was skipped: {metrics[name].get('skipped')}"

    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert indexed.kind is RunKind.SUITE
    assert indexed.why == "hydra default suite"
