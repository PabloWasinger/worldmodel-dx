"""Task 5.1 (`port-train`): `run_training` trains the fixture preset end to end on CPU.

Composes `configs/train.yaml` with `+train/preset=fixture` through `initialize_config_dir`/
`compose` (`tests/train/test_config.py`'s own pattern), the same technique `tests/core/
test_scripts.py` uses for a Hydra config without invoking `hydra.main`, and calls
`run_training` directly with `tmp_path` as `outputs_root`.

`test_fixture_preset_trains_under_120s_and_writes_a_run` and
`test_reload_through_load_lewm_run_gives_finite_latents` train the identical configuration, so
both read `tests/train/conftest.py`'s session-scoped `shared_fixture_run` instead of each calling
`run_training` themselves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir
from pydantic import ValidationError

from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run
from worldmodel_dx.core.runner.resolve import (
    resolve_data,
    resolve_model,
    resolve_model_data_frameskip,
)
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.train.run import run_training

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"

_WHY = "test_run_training_fixture"


def _compose(overrides: list[str]) -> Any:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(config_name="train", overrides=overrides)


@pytest.fixture
def fixture_cfg() -> Any:
    return _compose(["+train/preset=fixture", f"why={_WHY}"])


@pytest.mark.train
def test_fixture_preset_trains_under_120s_and_writes_a_run(
    shared_fixture_run: Any,
) -> None:
    assert shared_fixture_run.elapsed_s < 120.0, (
        f"fixture training took {shared_fixture_run.elapsed_s:.1f}s, budget is 120s"
    )

    record = shared_fixture_run.record
    run_dir = Path(record.run_dir)
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "provenance.json").is_file()
    checkpoints = sorted((run_dir / "checkpoints").glob("*.ckpt"))
    assert checkpoints, "expected at least one checkpoint"

    indexed = find_run(shared_fixture_run.outputs_root, record.run_id)
    assert indexed is not None
    assert indexed.kind == RunKind.TRAIN
    assert indexed.why == shared_fixture_run.why


@pytest.mark.train
def test_reload_through_load_lewm_run_gives_finite_latents(
    shared_fixture_run: Any,
) -> None:
    model = load_lewm_run(shared_fixture_run.record.run_dir)

    batch, history, channels, size = 2, 3, 3, 128
    pixels = torch.randint(0, 256, (batch, history, channels, size, size), dtype=torch.uint8)
    with torch.no_grad():
        latents = model.encode(pixels)

    assert latents.shape[:2] == (batch, history)
    assert torch.isfinite(latents).all()


@pytest.mark.train
def test_init_from_records_parent_run_in_inputs(fixture_cfg: Any, tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    parent_cfg = _compose(["+train/preset=fixture", f"why={_WHY}_parent"])
    parent = run_training(parent_cfg, outputs_root=outputs_root)

    child_cfg = _compose(
        [
            "+train/preset=fixture",
            f"why={_WHY}_child",
            f"init_from={{run: {parent.run_id}, load: [encoder]}}",
        ]
    )
    child = run_training(child_cfg, outputs_root=outputs_root)

    assert child.inputs == (f"run:{parent.run_id}",)


@pytest.mark.train
def test_run_training_rejects_a_config_without_why(tmp_path: Path) -> None:
    cfg = _compose(["+train/preset=fixture"])
    with pytest.raises(ValidationError):
        run_training(cfg, outputs_root=tmp_path / "outputs")


@pytest.mark.train
def test_fixture_preset_with_frameskip_2_stacks_actions_and_roundtrips(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    cfg = _compose(
        [
            "+train/preset=fixture",
            f"why={_WHY}_frameskip2",
            "frameskip=2",
            "num_workers=0",
        ]
    )
    record = run_training(cfg, outputs_root=outputs_root)

    run_dir = Path(record.run_dir)
    payload = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert payload["frameskip"] == 2
    assert payload["data"]["frameskip"] == 2

    raw_action_dim = 2
    expected_action_dim = 2 * raw_action_dim
    assert payload["model"]["action_encoder"]["input_dim"] == expected_action_dim
    assert len(payload["action_scaler"]["mean"]) == expected_action_dim
    assert len(payload["action_scaler"]["std"]) == expected_action_dim

    assert resolve_model_data_frameskip(f"run:{record.run_id}", outputs_root=outputs_root) == 2

    loaded = load_lewm_run(run_dir)
    assert loaded.action_dim == expected_action_dim
    pixels = torch.randint(0, 256, (2, 3, 3, 128, 128), dtype=torch.uint8)
    with torch.no_grad():
        latents = loaded.encode(pixels)
    assert torch.isfinite(latents).all()

    resolved_model, _identity, action_scaler = resolve_model(
        f"run:{record.run_id}", outputs_root=outputs_root
    )
    assert resolved_model.action_dim == expected_action_dim
    assert isinstance(action_scaler, tuple)
    assert action_scaler[0].shape == (1, expected_action_dim)
    assert action_scaler[1].shape == (1, expected_action_dim)

    raw_dataset, raw_spec = resolve_data("synthetic")
    raw_mean, raw_std = action_stats(raw_dataset, raw_spec)
    assert torch.allclose(action_scaler[0].cpu(), raw_mean.repeat(1, 2))
    assert torch.allclose(action_scaler[1].cpu(), raw_std.repeat(1, 2))
