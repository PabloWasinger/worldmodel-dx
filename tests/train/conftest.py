"""Session-scoped sharing of fixture-preset trainings within `tests/train/`: tests that train the
identical
`+train/preset=fixture` configuration read one shared run instead of each training their own.

Currently shared: `test_fixture_preset_trains_under_120s_and_writes_a_run` and
`test_reload_through_load_lewm_run_gives_finite_latents` in `test_run_training.py`, the only two
train-marked tests in this directory that compose the exact same config (`+train/preset=fixture,
why=<_SHARED_WHY>`) and only read the resulting run directory. Every other train-marked test
needs a distinct configuration -- parent/child `init_from`, `input_norm` true/false, the
validation-error config -- and keeps its own `run_training` call.

The shared run lives under a session-scoped temporary directory (`tmp_path_factory`, not the
per-test `tmp_path`) and is read-only: neither consuming test writes into `record.run_dir` or
`outputs_root`, so no test needs to copy it before use (design.md decision 3, "A test that
mutates a run directory copies it first").
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir

from worldmodel_dx.train.run import run_training

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"

#: Must match the `why` the two sharing tests previously composed with, so
#: `test_fixture_preset_trains_under_120s_and_writes_a_run`'s `indexed.why == _WHY` assertion
#: still holds -- exposed on `SharedFixtureRun.why` so neither test needs its own copy.
_SHARED_WHY = "test_run_training_fixture"


def _compose(overrides: list[str]) -> Any:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(config_name="train", overrides=overrides)


@dataclass(frozen=True)
class SharedFixtureRun:
    """One `run_training` call on `+train/preset=fixture`, shared by every test in this session
    that trains that identical configuration."""

    record: Any
    outputs_root: Path
    why: str
    elapsed_s: float


@pytest.fixture(scope="session")
def shared_fixture_run(tmp_path_factory: pytest.TempPathFactory) -> SharedFixtureRun:
    """Trains `+train/preset=fixture` once per session and hands every requesting test the same
    `record`/`outputs_root`, plus the wall time of that one training so a consumer can keep its
    own timing assertion (design.md decision 3)."""
    cfg = _compose(["+train/preset=fixture", f"why={_SHARED_WHY}"])
    outputs_root = tmp_path_factory.mktemp("shared_fixture_run")

    started = time.monotonic()
    record = run_training(cfg, outputs_root=outputs_root)
    elapsed_s = time.monotonic() - started

    return SharedFixtureRun(
        record=record, outputs_root=outputs_root, why=_SHARED_WHY, elapsed_s=elapsed_s
    )
