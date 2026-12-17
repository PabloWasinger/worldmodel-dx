"""Tests for the two entry-point scripts (design "Contracts": `scripts/run.py`, `scripts/
index.py`; decision 1; tasks.md 5.1).

`scripts/run.py` and `scripts/index.py` do not exist yet (task 1.1 only created the
skeleton's `core/runner/` modules and the `configs/` group placeholders); loading either one
below, at module scope, raises `FileNotFoundError` at collection time -- task 5.1's "fails
on import" red phase, made green by task 5.2's implementation.

Five judgment calls this file pins for task 5.2's implementer (none of them touch the
declared protected surface `src/worldmodel_dx/core/runner/`: task 5.1 only writes this test):

1. `scripts/` is not an installed package (no `scripts/__init__.py`, not on `sys.path`), so
   this file loads `run.py` and `index.py` by file location -- the same technique
   `core.runner.registry._load_module` already uses for instrument directories -- under
   private module names, at module scope. That is exactly why importing this test file fails
   right now: `importlib.util.spec_from_file_location` happily builds a spec for a path that
   does not exist yet, and it is `exec_module` that raises `FileNotFoundError` when it tries
   to read it, at collection time.
2. `scripts/run.py` exposes `run_from_config(cfg, *, outputs_root=<default>) -> RunRecord`,
   undecorated by `hydra.main` -- the standard split for testable Hydra apps: a thin
   `@hydra.main(config_path="../configs", config_name="run", version_base=None)`-decorated
   `main()` that composes `cfg` from `sys.argv` and calls `run_from_config(cfg)`, and this
   plain function that takes an already-composed `DictConfig` and does design decision 1's
   "resolves, writes `config.yaml` and hands a plain mapping to `parse_run`" (via
   `run_resolved`, which already writes `config.yaml` into the run directory it creates).
   This file builds that `DictConfig` itself, through `initialize_config_dir`/`compose`, with
   exactly the override list tasks.md 5.1 quotes -- `why="test"` becomes the bare token
   `"why=test"` below since a Python list element is never shell-tokenized, so no literal
   quote character is needed for a single-word value -- and calls `run_from_config` directly,
   never `main()`, so `hydra.main` never parses `sys.argv` or changes the working directory
   (tasks.md 5.1: "with `hydra.main` disabled").
3. `scripts/index.py` exposes `main(argv, *, outputs_root=<default>) -> int`: a plain,
   non-Hydra CLI (design "Contracts": "`scripts/index.py`: `query` over `query_runs`") whose
   first token is the subcommand (`"query"`, the only one this change needs) and the rest are
   `key=value` filters passed through to `query_runs`; a successful query prints one line per
   matching run naming its run id -- so a real invocation "lists" them on the terminal, the
   behavior tasks.md 5.1 names -- and returns exit code `0`.
4. Both entry points default `outputs_root` to the repository's own `outputs/` directory
   (already `.gitignore`d) when the caller does not pass one, since neither design.md's
   Verification bullet's example invocation nor tasks.md 5.1's own
   `scripts/index.py query kind=instrument` ever names one on the command line. Every test
   below passes `tmp_path` explicitly instead, so nothing here ever touches the real
   `outputs/` directory.
5. "Produces the same metrics as the direct runner" is checked by resolving the composed
   config into a plain mapping once (`OmegaConf.to_container(cfg, resolve=True)`) and handing
   a deep copy of that *same* mapping to `parse_run`/`run_resolved` directly, rather than
   hand-writing a second mapping with a guessed model preset: `configs/model/synthetic.yaml`'s
   exact default preset is task 5.2's own choice (design decision 9 only fixes the
   `synthetic:<preset>` shape, not which preset the bare `model=synthetic` override selects),
   and a mismatched preset would make the two runs' actual `mean_norm` values differ for a
   reason this test does not care about.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.records import RunKind

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_CONFIGS_DIR = _REPO_ROOT / "configs"

_INSTRUMENT = "dummy/latent_norm"
_CONTROL_NAME = "shuffled_dims"

# The override list tasks.md 5.1 quotes verbatim, `why="test"` translated to the bare
# override token (module docstring, judgment call 2).
_RUN_OVERRIDES = [
    "instrument=dummy_latent_norm",
    "model=synthetic",
    "data=synthetic",
    "why=test",
]


def _load_script(path: Path, module_name: str) -> ModuleType:
    """Import the script at `path` under a private, unique name -- `scripts/` is not an
    installed package (module docstring, judgment call 1), the same technique
    `core.runner.registry._load_module` uses for instrument directories."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Loaded at module scope, on purpose: neither file exists yet, so importing this test module
# itself fails with `FileNotFoundError` at collection time (module docstring) -- tasks.md
# 5.1's "fails on import" verification.
run_script = _load_script(_SCRIPTS_DIR / "run.py", "_worldmodel_dx_scripts_run")
index_script = _load_script(_SCRIPTS_DIR / "index.py", "_worldmodel_dx_scripts_index")


@pytest.fixture
def composed_cfg() -> Any:
    """The `DictConfig` `scripts/run.py`'s own `hydra.main`-decorated `main()` would compose
    from `_RUN_OVERRIDES`, built through `initialize_config_dir`/`compose` instead so this
    test never invokes `hydra.main` itself (module docstring, judgment call 2)."""
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(config_name="run", overrides=list(_RUN_OVERRIDES))


# ---------------------------------------------------------------------------
# scripts/run.py: composes, writes the resolved YAML, runs the dummy instrument
# ---------------------------------------------------------------------------


def test_run_script_composes_the_overrides_into_an_instrument_spec(composed_cfg: Any) -> None:
    mapping = OmegaConf.to_container(composed_cfg, resolve=True)

    assert mapping["kind"] == "instrument"
    assert mapping["instrument"] == _INSTRUMENT
    assert mapping["dataset"] == "synthetic"
    assert str(mapping["model"]).startswith("synthetic:")
    assert mapping["why"] == "test"


def test_run_script_writes_the_resolved_yaml_into_the_run_directory(
    composed_cfg: Any, tmp_path: Path
) -> None:
    record = run_script.run_from_config(composed_cfg, outputs_root=tmp_path)

    assert record.kind == RunKind.INSTRUMENT
    run_dir = Path(record.run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["kind"] == "instrument"
    assert config["instrument"] == _INSTRUMENT
    assert config["why"] == "test"


def test_run_script_dummy_instrument_metrics_hold_the_known_answer_contract(
    composed_cfg: Any, tmp_path: Path
) -> None:
    """The end-to-end sanity check `tests/instruments/test_dummy_latent_norm.py` pins for
    `measure`/`shuffled_dims` directly: whatever the fixture's own encoder produces, the
    control's `mean_norm` equals the instrument's own (design decision 10)."""
    record = run_script.run_from_config(composed_cfg, outputs_root=tmp_path)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    instrument_metrics = metrics[_INSTRUMENT]
    assert "mean_norm" in instrument_metrics
    assert instrument_metrics["controls"][_CONTROL_NAME]["mean_norm"] == pytest.approx(
        instrument_metrics["mean_norm"]
    )


def test_run_script_produces_the_same_metrics_as_the_direct_runner(
    composed_cfg: Any, tmp_path: Path
) -> None:
    """Composing and running through `scripts/run.py`'s own pipeline is behaviorally
    equivalent to handing the same resolved mapping straight to `parse_run`/`run_resolved`
    (module docstring, judgment call 5)."""
    mapping = OmegaConf.to_container(composed_cfg, resolve=True)

    via_script_root = tmp_path / "via_script"
    direct_root = tmp_path / "direct"

    script_record = run_script.run_from_config(composed_cfg, outputs_root=via_script_root)
    direct_record = run_resolved(parse_run(copy.deepcopy(mapping)), outputs_root=direct_root)

    script_metrics = load_metrics(script_record.run_id, outputs_root=via_script_root)
    direct_metrics = load_metrics(direct_record.run_id, outputs_root=direct_root)
    assert script_metrics == direct_metrics


def test_run_script_saved_effective_config_reparses_with_budget(
    tmp_path: Path,
) -> None:
    cfg = OmegaConf.create(
        {
            "kind": "instrument",
            "name": "script_budget_round_trip",
            "why": "verify saved execution controls remain reconstructible",
            "instrument": _INSTRUMENT,
            "model": "synthetic:perfect",
            "dataset": "synthetic",
            "mode": "logs",
            "budget": {
                "n_windows": 2,
                "n_episodes": 1,
                "horizons": [1, 2],
                "seeds": 1,
            },
        }
    )

    record = run_script.run_from_config(cfg, outputs_root=tmp_path)
    saved = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())
    reparsed = parse_run(saved)

    assert reparsed.mode == "logs"
    assert reparsed.budget.n_windows == 2
    assert saved["execution"]["effective"]["mode"] == "logs"
    assert saved["execution"]["realized"]["artifacts"]["latents"]["rows"] == 2


# ---------------------------------------------------------------------------
# scripts/index.py: query kind=instrument lists the run
# ---------------------------------------------------------------------------


def test_index_script_query_kind_instrument_lists_the_run(
    composed_cfg: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = run_script.run_from_config(composed_cfg, outputs_root=tmp_path)

    exit_code = index_script.main(["query", "kind=instrument"], outputs_root=tmp_path)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert record.run_id in captured.out


def test_index_script_query_kind_suite_does_not_list_an_instrument_run(
    composed_cfg: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = run_script.run_from_config(composed_cfg, outputs_root=tmp_path)

    exit_code = index_script.main(["query", "kind=suite"], outputs_root=tmp_path)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert record.run_id not in captured.out
