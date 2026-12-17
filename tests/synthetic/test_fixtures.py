"""Tests for the shared fixtures in `tests/conftest.py` (task 6.1 of `add-synthetic-fixture`).

Pins the contract of the four fixtures `conftest.py` exposes, so that later ports
 can request them by name without
re-deriving a config, a world, a dataset or a model:

    synthetic_config:  SyntheticConfig            -- the default config most tests build on.
    synthetic_world:   PushWorld                  -- built from `synthetic_config`, unreset.
    synthetic_dataset: SyntheticDataset            -- 64 episodes of 72 steps, seed 0, "mixed"
                                                       policy; session-scoped (design.md decision
                                                       11's "default for tests"; collected once
                                                       per test session since ~4600 steps of
                                                       collection is the costliest fixed cost
                                                       `tests/synthetic` pays for, and `collect`
                                                       is a pure, deterministic function of its
                                                       arguments so sharing the result read-only
                                                       across tests is safe).
    synthetic_model:   SyntheticModel               -- one instance per named preset
                                                       (`SyntheticModel.PRESETS`, seed 0), via
                                                       pytest's own fixture parametrization: a
                                                       test that requests `synthetic_model` runs
                                                       once per preset automatically, no
                                                       `@pytest.mark.parametrize` of its own
                                                       needed.

This file does not re-test `dynamics.py`, `render.py`, `world.py`, `oracle.py`, `data.py` or
`model.py` themselves -- their own test files (tasks 2-5) already do. It only checks that each
fixture builds the right kind of object, with the parameters the task names, and that
`synthetic_dataset`'s session scope actually shares one instance across tests.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.world import PushWorld

N_EPISODES = 64
MAX_STEPS = 72

# ---------------------------------------------------------------------------
# synthetic_config
# ---------------------------------------------------------------------------


def test_synthetic_config_is_the_default_config(synthetic_config: SyntheticConfig) -> None:
    assert synthetic_config == SyntheticConfig()


# ---------------------------------------------------------------------------
# synthetic_world
# ---------------------------------------------------------------------------


def test_synthetic_world_is_built_from_synthetic_config(
    synthetic_config: SyntheticConfig, synthetic_world: PushWorld
) -> None:
    assert isinstance(synthetic_world, PushWorld)
    assert synthetic_world.config == synthetic_config


def test_synthetic_world_resets_and_steps(synthetic_world: PushWorld) -> None:
    _, reset_info = synthetic_world.reset(seed=0)
    action = np.zeros(2, dtype=np.float32)
    _, _, terminated, truncated, step_info = synthetic_world.step(action)

    for info in (reset_info, step_info):
        assert info["pixels"].shape == (
            synthetic_world.config.canvas_size,
            synthetic_world.config.canvas_size,
            3,
        )
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


# ---------------------------------------------------------------------------
# synthetic_dataset
# ---------------------------------------------------------------------------


def test_synthetic_dataset_has_the_task_budget(synthetic_dataset: SyntheticDataset) -> None:
    assert isinstance(synthetic_dataset, SyntheticDataset)
    assert synthetic_dataset.metadata["n_episodes"] == N_EPISODES
    assert synthetic_dataset.metadata["seed"] == 0
    assert synthetic_dataset.config.max_steps == MAX_STEPS

    n_rows = N_EPISODES * MAX_STEPS
    assert synthetic_dataset.pixels.shape == (
        n_rows,
        3,
        synthetic_dataset.config.canvas_size,
        synthetic_dataset.config.canvas_size,
    )
    assert synthetic_dataset.episode_idx.shape == (n_rows,)
    assert synthetic_dataset.episode_idx.min() == 0
    assert synthetic_dataset.episode_idx.max() == N_EPISODES - 1


_seen_dataset_ids: set[int] = set()


def test_synthetic_dataset_is_session_scoped_first(synthetic_dataset: SyntheticDataset) -> None:
    _seen_dataset_ids.add(id(synthetic_dataset))


def test_synthetic_dataset_is_session_scoped_second(synthetic_dataset: SyntheticDataset) -> None:
    _seen_dataset_ids.add(id(synthetic_dataset))
    assert len(_seen_dataset_ids) == 1, "synthetic_dataset must be the same instance across tests"


# ---------------------------------------------------------------------------
# synthetic_model
# ---------------------------------------------------------------------------


def test_synthetic_model_is_parameterized_by_preset(
    request: pytest.FixtureRequest, synthetic_model: SyntheticModel
) -> None:
    assert isinstance(synthetic_model, SyntheticModel)
    # `request.node.callspec` exists because this test depends (transitively, through the
    # fixture) on `synthetic_model`'s own `params=SyntheticModel.PRESETS` -- proof that the
    # *fixture* is what varies the preset, not a `@pytest.mark.parametrize` of this test's own.
    preset_name = request.node.callspec.params["synthetic_model"]
    assert preset_name in SyntheticModel.PRESETS


def test_synthetic_model_covers_every_preset() -> None:
    # `synthetic_model`'s own `params` is `SyntheticModel.PRESETS` (conftest.py), so every test
    # above that requests it already ran once per preset; this only pins the preset count so a
    # change to `PRESETS` is felt here too, not only by the count of collected test ids.
    assert len(SyntheticModel.PRESETS) == 10


def test_synthetic_model_encodes_and_predicts(synthetic_model: SyntheticModel) -> None:
    config = synthetic_model.config
    pixels = np.zeros(
        (1, config.history, 3, config.canvas_size, config.canvas_size), dtype=np.uint8
    )
    latents = synthetic_model.encode(pixels)
    assert isinstance(latents, torch.Tensor)
    assert latents.shape[:2] == (1, config.history)

    actions = np.zeros((1, config.history, 2), dtype=np.float32)
    prediction = synthetic_model.predict(latents, actions)
    assert isinstance(prediction, torch.Tensor)
    assert prediction.shape == (1, latents.shape[-1])
