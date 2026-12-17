"""Task 1.1 (`port-train`): the root training config composes with the origin's regime.

Ported from the origin's `configs/train/lewm.yaml` (2e5abcb): the composed config must keep
ADR-0007's default regime (`img_size: 128`, `history_size: 3`) and assemble its architecture
from the three swappable config groups this task adds (`train/encoder`, `train/predictor`,
`train/objective`), default-packaged by Hydra under `train.encoder`/`train.predictor`/
`train.objective` (no `# @package` override in those group files).

Built through `initialize_config_dir`/`compose`, following `tests/core/test_scripts.py`'s own
pattern for testing a Hydra config without invoking `hydra.main`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import ValidationError

from worldmodel_dx.train.schema import parse_train_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"


@pytest.fixture
def composed_cfg() -> Any:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(config_name="train")


def test_default_regime_matches_adr_0007(composed_cfg: Any) -> None:
    assert composed_cfg.img_size == 128
    assert composed_cfg.history_size == 3


def test_architecture_groups_are_composed(composed_cfg: Any) -> None:
    assert "encoder" in composed_cfg.train
    assert "predictor" in composed_cfg.train
    assert "objective" in composed_cfg.train
    assert composed_cfg.train.encoder is not None
    assert composed_cfg.train.predictor is not None
    assert composed_cfg.train.objective is not None


def test_default_and_preset_frameskip(composed_cfg: Any) -> None:
    assert composed_cfg.frameskip == 1
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        fixture_cfg = compose(config_name="train", overrides=["+train/preset=fixture"])
        pusht_cfg = compose(config_name="train", overrides=["+train/preset=pusht_smoke"])
    assert fixture_cfg.frameskip == 1
    assert pusht_cfg.frameskip == 5


def _base_train_mapping() -> dict[str, Any]:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="train", overrides=["+train/preset=fixture", "why=schema_test"])
    mapping = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(mapping, dict)
    return mapping


def test_parse_train_config_accepts_default_and_positive_frameskip() -> None:
    base = _base_train_mapping()
    base.pop("frameskip", None)
    assert parse_train_config(base).frameskip == 1
    for value in (1, 2, 5):
        assert parse_train_config({**base, "frameskip": value}).frameskip == value


@pytest.mark.parametrize("bad_frameskip", [0, -1, True, "5"])
def test_parse_train_config_rejects_invalid_frameskip(bad_frameskip: Any) -> None:
    base = _base_train_mapping()
    with pytest.raises(ValidationError):
        parse_train_config({**base, "frameskip": bad_frameskip})
