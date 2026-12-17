"""Task 2.1 (`port-train`): the model builder assembles the vendored JEPA graph.

Ported from the origin's `training/model.py::build_jepa_model` (2e5abcb), adapted to build
from the composed `configs/train.yaml` (task 1.1) against the vendored classes
(`core/model/families/lewm/{jepa,module,vit_hf}.py`) instead of `jepa_interp`/
`stable_pretraining`. `action_encoder.input_dim` is left `???` in the config (design
decision 1); the origin resolved it from the dataset's action dimension, so this test
supplies it directly the way `run_training` (task 5.1) will from the datamodule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir

from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.train.build import build_model

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"

_ACTION_DIM = 2
_EMBED_DIM = 192


@pytest.fixture
def composed_cfg() -> Any:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(config_name="train")


@pytest.fixture
def model(composed_cfg: Any) -> JEPA:
    return build_model(composed_cfg, action_dim=_ACTION_DIM)


def test_build_model_returns_jepa_with_expected_submodules(model: JEPA) -> None:
    assert isinstance(model, JEPA)
    for name in ("encoder", "predictor", "action_encoder", "projector", "pred_proj"):
        assert hasattr(model, name)
        assert isinstance(getattr(model, name), torch.nn.Module)


def test_action_encoder_input_dim_matches_dataset_action_dim(model: JEPA) -> None:
    assert model.action_encoder.patch_embed.in_channels == _ACTION_DIM


def test_forward_shapes_on_history3_128px_batch(model: JEPA) -> None:
    batch, history, channels, size = 2, 3, 3, 128
    pixels = torch.randn(batch, history, channels, size, size)
    action = torch.randn(batch, history, _ACTION_DIM)

    model.eval()
    with torch.no_grad():
        info = model.encode({"pixels": pixels, "action": action})
        assert info["emb"].shape == (batch, history, _EMBED_DIM)
        assert info["act_emb"].shape == (batch, history, _EMBED_DIM)

        preds = model.predict(info["emb"], info["act_emb"])
        assert preds.shape == (batch, history, _EMBED_DIM)
        assert torch.isfinite(preds).all()
