"""Model builder for LeWM training runs (task 2.1 of `port-train`).

Assembles the vendored JEPA graph (`core/model/families/lewm/jepa.py`) from the resolved
`train.*` config groups (`configs/train.yaml`, task 1.1) through `hydra.utils.instantiate`,
mirroring the origin's `training/model.py::build_jepa_model` (2e5abcb) but instantiating the
vendored classes directly from config, rather than a hand-built `ModelSpec`.

The config leaves `train.action_encoder.input_dim` unresolved (`???`, design decision 1):
the origin read it off the dataset's action dimension at build time, and `run_training`
(task 5.1) will do the same through the datamodule, so `build_model` takes it as an explicit
`action_dim` argument instead of a config key.
"""

from __future__ import annotations

from typing import Any

from hydra.utils import instantiate
from omegaconf import OmegaConf

from worldmodel_dx.core.model.families.lewm.jepa import JEPA


def build_model(cfg: Any, action_dim: int) -> JEPA:
    """Build the JEPA model graph from the composed training config.

    `cfg` is the root composed config (e.g. `configs/train.yaml` via `hydra.compose`), so
    `cfg.train.{encoder,predictor,action_encoder,projector,pred_proj}` hold the submodule
    sub-configs (design decision 1: `encoder`/`predictor`/`objective` are swappable groups;
    `action_encoder`/`projector`/`pred_proj` stay inline). `action_dim` overrides
    `action_encoder.input_dim`.
    """
    model_cfg = cfg.train

    action_encoder_cfg = OmegaConf.merge(model_cfg.action_encoder, {"input_dim": action_dim})

    return JEPA(
        encoder=instantiate(model_cfg.encoder),
        predictor=instantiate(model_cfg.predictor),
        action_encoder=instantiate(action_encoder_cfg),
        projector=instantiate(model_cfg.projector),
        pred_proj=instantiate(model_cfg.pred_proj),
    )
