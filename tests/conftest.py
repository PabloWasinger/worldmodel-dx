"""Pytest fixtures for the synthetic world arrive with the change `add-synthetic-fixture`.

Task 6.1: shared fixtures over `src/worldmodel_dx/synthetic/` (tasks 1-5), so the runner and
instrument tests project rules requires can request a config, a world, a
dataset or a model without re-deriving one. Named `synthetic_*` (not `config`/`world`, which
several files under `tests/synthetic/` already define as local, file-scoped fixtures) since
`conftest.py` at the `tests/` root is visible to every test in the tree.

    synthetic_config:  the default `SyntheticConfig` (canvas 64, max_steps 72, seed-independent).
    synthetic_world:   a `PushWorld` built from `synthetic_config`, unreset -- callers reset it.
    synthetic_dataset: 64 episodes of 72 steps, seed 0, the "mixed" policy (design.md decision
                       11's "default for tests"), session-scoped: collection over ~4600 steps is
                       the costliest fixed cost `tests/synthetic` pays, `collect` is a pure,
                       deterministic function of its arguments (data.py's own docstring), and
                       nothing in the package's public API mutates a `SyntheticDataset` (or its
                       `.windows()` result) in place, so sharing one instance read-only across
                       the whole session is safe. Built from its own `SyntheticConfig()`, not
                       from `synthetic_config`, because a session-scoped fixture cannot depend on
                       a narrower-scoped one; the two happen to agree since `SyntheticConfig()`'s
                       defaults already are the "64 episodes of 72 steps" config.
    synthetic_model:   one `SyntheticModel` per named preset (`SyntheticModel.PRESETS`, seed 0),
                       via pytest's own fixture parametrization -- a test that requests
                       `synthetic_model` runs once per preset automatically.

Task 1.2 of `add-env-adapter` (design.md "Risks / Trade-offs", proposal.md "Impact"): sets
`SDL_VIDEODRIVER=dummy` at import time, below, before pytest collects any test module that
imports `worldmodel_dx.core.env.adapters.pusht` -- pygame reads this variable only the first
time it is imported, so it must land in `os.environ` before that first import, anywhere in
the process. Nothing this file itself imports pulls in pygame, so the assignment's position
among the imports below does not matter; it runs at module load, ahead of test collection.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable
from typing import Any

import pytest

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset, collect
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.world import PushWorld

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# : project rules decision 2: a test that calls
#: `run_training` without this marker fails before any training step runs.
_TRAIN_MARKER = "train"
_RUN_TRAINING_MODULE = "worldmodel_dx.train.run"
_RUN_TRAINING_NAME = "run_training"


def _guarded_run_training(original: Callable[..., Any], node: pytest.Item) -> Callable[..., Any]:
    """Wrap `original` (`worldmodel_dx.train.run.run_training`) so calling it fails `node`
    with `pytest.fail` unless `node` carries `@pytest.mark.train` -- checked before `original`
    runs, so the guard itself never trains anything (spec.md "Training tests carry the train
    marker", scenario "Unmarked training call")."""

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if node.get_closest_marker(_TRAIN_MARKER) is None:
            pytest.fail(
                f"{_RUN_TRAINING_NAME} called without @pytest.mark.train; mark this test with "
                "@pytest.mark.train.",
                pytrace=False,
            )
        return original(*args, **kwargs)

    return _guarded


@pytest.fixture(autouse=True)
def _train_marker_guard(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Patches `worldmodel_dx.train.run.run_training`, and every already-imported module that
    holds its own `from worldmodel_dx.train.run import run_training` reference, with the guard
    from `_guarded_run_training` for the duration of this test. `monkeypatch` restores every
    patched attribute afterward, so the guard adds no state between tests."""
    run_module = sys.modules.get(_RUN_TRAINING_MODULE) or importlib.import_module(
        _RUN_TRAINING_MODULE
    )
    original = getattr(run_module, _RUN_TRAINING_NAME)
    guarded = _guarded_run_training(original, request.node)

    monkeypatch.setattr(run_module, _RUN_TRAINING_NAME, guarded)
    for module in list(sys.modules.values()):
        if module is None or module is run_module:
            continue
        if getattr(module, _RUN_TRAINING_NAME, None) is original:
            monkeypatch.setattr(module, _RUN_TRAINING_NAME, guarded, raising=False)


#: The dataset fixture's own budget (design.md decision 11's "default for tests"). Equal to
#: `SyntheticConfig().max_steps` today; kept as a literal so a future change to that default
#: does not silently change what this fixture collects.
_DATASET_N_EPISODES = 64
_DATASET_MAX_STEPS = 72
_DATASET_SEED = 0
_DATASET_POLICY = "mixed"


@pytest.fixture
def synthetic_config() -> SyntheticConfig:
    """The default `SyntheticConfig` most tests build on."""
    return SyntheticConfig()


@pytest.fixture
def synthetic_world(synthetic_config: SyntheticConfig) -> PushWorld:
    """An unreset `PushWorld` built from `synthetic_config`; callers reset it themselves."""
    return PushWorld(synthetic_config)


@pytest.fixture(scope="session")
def synthetic_dataset() -> SyntheticDataset:
    """64 episodes of 72 steps, seed 0, collected once per test session (see module docstring)."""
    config = SyntheticConfig()
    assert config.max_steps == _DATASET_MAX_STEPS, (
        "synthetic_dataset assumes SyntheticConfig()'s default max_steps matches its own budget"
    )
    return collect(config, _DATASET_POLICY, n_episodes=_DATASET_N_EPISODES, seed=_DATASET_SEED)


@pytest.fixture(params=sorted(SyntheticModel.PRESETS))
def synthetic_model(
    request: pytest.FixtureRequest, synthetic_config: SyntheticConfig
) -> SyntheticModel:
    """One `SyntheticModel` per named preset (`SyntheticModel.PRESETS`), seed 0."""
    return SyntheticModel.from_preset(request.param, synthetic_config, seed=0)
