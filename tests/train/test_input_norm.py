"""Task 8.1 (`port-train`, review follow-up): input normalization parity.

The origin trains with `input_norm: true` by default (`configs/train/lewm.yaml:71` at
2e5abcb; the reference run `tp_pusht_4090_converge_20260616-221527` has `input_norm: true`),
z-scoring the non-pixel inputs (actions) with train-episode statistics
(`training/transforms.py::attach_input_transform`). With `input_norm: true` (the new default
in `configs/train.yaml`), the fixture run z-scores actions with train-only statistics
(`core/data/windows.py::action_stats`, via `train/data.py::JEPATrainDataModule.action_stats`),
persists them in the run in exactly the form `core/runner/resolve.py` accepts for
`input_norm: true`, and the run then resolves through the runner (`resolve_model("run:<id>")`)
without the fail-closed error. With `input_norm: false`, actions are passed raw and the run
still resolves through the runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir

from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec
from worldmodel_dx.core.data.windows import action_stats
from worldmodel_dx.core.runner.resolve import resolve_data, resolve_model
from worldmodel_dx.train.data import JEPATrainDataModule
from worldmodel_dx.train.run import run_training

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"

_WHY = "test_input_norm"


def _compose(overrides: list[str]) -> Any:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(config_name="train", overrides=overrides)


def _reference_action_stats(
    ref: str, *, history_size: int, num_preds: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same train-only statistics `windows.action_stats` gives, computed independently
    of `JEPATrainDataModule` (a fresh composition, not the datamodule's cached one), so the
    persisted values can be checked against a source outside the code under test."""
    spec = CompositionSpec(
        sources=[SourceSpec(ref, "all")],
        num_steps=history_size + num_preds,
    )
    dataset, spec = resolve_data(ref, spec=spec)
    return action_stats(dataset, spec)


def test_input_norm_true_by_default() -> None:
    cfg = _compose(["+train/preset=fixture", f"why={_WHY}"])
    assert cfg.input_norm is True


def test_datamodule_zscores_actions_with_train_only_statistics_when_input_norm_true() -> None:
    datamodule = JEPATrainDataModule(
        "synthetic",
        history_size=3,
        num_preds=1,
        img_size=128,
        batch_size=4,
        input_norm=True,
    )
    datamodule.setup()
    mean, std = datamodule.action_stats()

    raw_dataset, raw_spec = resolve_data(
        "synthetic",
        spec=CompositionSpec(sources=[SourceSpec("synthetic", "all")], num_steps=4),
    )
    expected_mean, expected_std = action_stats(raw_dataset, raw_spec)
    assert torch.allclose(mean, expected_mean)
    assert torch.allclose(std, expected_std)

    index = datamodule.train_dataset._indices[0]
    raw_action = datamodule.dataset[index]["action"]
    normalized_action = datamodule.train_dataset[0]["action"]
    expected = (raw_action - mean) / std
    assert torch.allclose(normalized_action, expected)
    # Sanity: normalization actually changed the values (mean/std are not trivially 0/1).
    assert not torch.allclose(normalized_action, raw_action)


def test_datamodule_passes_raw_actions_when_input_norm_false() -> None:
    datamodule = JEPATrainDataModule(
        "synthetic",
        history_size=3,
        num_preds=1,
        img_size=128,
        batch_size=4,
        input_norm=False,
    )
    datamodule.setup()

    index = datamodule.train_dataset._indices[0]
    raw_action = datamodule.dataset[index]["action"]
    served_action = datamodule.train_dataset[0]["action"]
    assert torch.equal(served_action, raw_action)


@pytest.mark.train
def test_fixture_run_with_input_norm_true_persists_zscore_stats_and_resolves(
    tmp_path: Path,
) -> None:
    outputs_root = tmp_path / "outputs"
    cfg = _compose(["+train/preset=fixture", f"why={_WHY}_true"])
    record = run_training(cfg, outputs_root=outputs_root)

    run_dir = Path(record.run_dir)
    payload = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert payload["input_norm"] is True

    action_dim = payload["model"]["action_encoder"]["input_dim"]
    scaler = payload["action_scaler"]
    assert scaler["method"] == "zscore"
    assert len(scaler["mean"]) == action_dim
    assert len(scaler["std"]) == action_dim

    expected_mean, expected_std = _reference_action_stats(
        payload["dataset"],
        history_size=payload["history_size"],
        num_preds=payload["num_preds"],
    )
    assert torch.allclose(
        torch.as_tensor(scaler["mean"], dtype=torch.float32), expected_mean.reshape(-1)
    )
    assert torch.allclose(
        torch.as_tensor(scaler["std"], dtype=torch.float32), expected_std.reshape(-1)
    )

    model, identity, action_scaler = resolve_model(
        f"run:{record.run_id}", outputs_root=outputs_root
    )
    del model, identity
    assert action_scaler is not None
    assert action_scaler != "identity"


@pytest.mark.train
def test_fixture_run_with_input_norm_false_resolves_with_identity_scaler(
    tmp_path: Path,
) -> None:
    outputs_root = tmp_path / "outputs"
    cfg = _compose(["+train/preset=fixture", f"why={_WHY}_false", "input_norm=false"])
    record = run_training(cfg, outputs_root=outputs_root)

    run_dir = Path(record.run_dir)
    payload = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert payload["input_norm"] is False
    assert "action_scaler" not in payload

    model, identity, action_scaler = resolve_model(
        f"run:{record.run_id}", outputs_root=outputs_root
    )
    del model, identity
    assert action_scaler is None
