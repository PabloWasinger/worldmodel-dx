"""Task 3.1 (`port-train`): the Lightning module's loss matches the origin.

Ported from the origin's `tests/test_training_lightning.py` (2e5abcb), which exercises
`training/lightning.py::JEPALightningModule` against a tiny dummy JEPA-shaped model instead
of the full vendored graph, to keep the loss-contract test independent of `build.py` (task
2.1). Adds the spec's validation-determinism scenario (`compute_losses` called twice in
`stage="val"` on the same batch returns identical `prediction_mse`/`sigreg`/`loss`), which
the origin's test suite did not cover directly but `module.py`'s design (design decision 3:
validation SIGReg under a forked RNG seeded 1234) implies.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel_dx.train.module import JEPALightningModule


class DummyJEPA(nn.Module):
    def __init__(self, embed_dim=6):
        super().__init__()
        self.pixel_proj = nn.Linear(1, embed_dim)
        self.action_encoder = nn.Linear(2, embed_dim)
        self.predictor = nn.Linear(embed_dim * 2, embed_dim)

    def encode(self, info):
        pixels = info["pixels"].float().mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
        info = dict(info)
        info["emb"] = self.pixel_proj(pixels)
        info["act_emb"] = self.action_encoder(info["action"].float())
        return info

    def predict(self, emb, act_emb):
        return self.predictor(torch.cat([emb, act_emb], dim=-1))


def _batch(batch_size=2, steps=4):
    return {
        "pixels": torch.arange(
            batch_size * steps * 3 * 8 * 8,
            dtype=torch.uint8,
        ).reshape(batch_size, steps, 3, 8, 8),
        "action": torch.randn(batch_size, steps, 2),
        "state": torch.randn(batch_size, steps, 2),
    }


def test_compute_losses_returns_finite_components_and_backpropagates():
    module = JEPALightningModule(
        model=DummyJEPA(),
        lr=1e-3,
        weight_decay=0.0,
        sigreg_weight=0.0,
    )

    losses = module.compute_losses(_batch())

    assert set(losses) == {"loss", "prediction_mse", "sigreg"}
    assert torch.isfinite(losses["loss"])
    assert losses["sigreg"].item() == 0.0

    losses["loss"].backward()
    assert module.model.pixel_proj.weight.grad is not None
    assert module.model.predictor.weight.grad is not None


def test_loss_equals_prediction_mse_plus_weighted_sigreg():
    module = JEPALightningModule(
        model=DummyJEPA(),
        lr=1e-3,
        weight_decay=0.0,
        sigreg_weight=0.09,
    )

    losses = module.compute_losses(_batch())

    assert torch.isfinite(losses["prediction_mse"])
    assert torch.isfinite(losses["sigreg"])
    expected = losses["prediction_mse"] + module.sigreg_weight * losses["sigreg"]
    assert torch.allclose(losses["loss"], expected)


def test_validation_stage_is_deterministic_across_repeated_calls():
    module = JEPALightningModule(
        model=DummyJEPA(),
        lr=1e-3,
        weight_decay=0.0,
        sigreg_weight=0.09,
    )
    batch = _batch()

    first = module.compute_losses(batch, stage="val")
    second = module.compute_losses(batch, stage="val")

    assert torch.isfinite(first["loss"])
    assert torch.isfinite(second["loss"])
    assert torch.equal(first["prediction_mse"], second["prediction_mse"])
    assert torch.equal(first["sigreg"], second["sigreg"])
    assert torch.equal(first["loss"], second["loss"])


def test_validation_step_logs_finite_collapse_diagnostics():
    """Task 8.3: a validation step's losses include the collapse-diagnostic keys
    (`emb_variance`, `participation_ratio`, `cov_eps`), ported from the origin's
    `training/lightning.py::embedding_diagnostics`, all finite, and absent from a training
    step's losses."""
    module = JEPALightningModule(
        model=DummyJEPA(),
        lr=1e-3,
        weight_decay=0.0,
        sigreg_weight=0.09,
    )

    val_losses = module.compute_losses(_batch(), stage="val")
    assert set(val_losses) == {
        "loss",
        "prediction_mse",
        "sigreg",
        "emb_variance",
        "participation_ratio",
        "cov_eps",
    }
    for key in ("emb_variance", "participation_ratio", "cov_eps"):
        assert torch.isfinite(val_losses[key]), f"{key} is not finite"

    train_losses = module.compute_losses(_batch(), stage="train")
    assert set(train_losses) == {"loss", "prediction_mse", "sigreg"}


def test_training_step_returns_loss_tensor_and_backprops():
    module = JEPALightningModule(
        model=DummyJEPA(),
        lr=1e-3,
        weight_decay=0.0,
        sigreg_weight=0.0,
    )

    loss = module.training_step(_batch(), batch_idx=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()
    assert module.model.pixel_proj.weight.grad is not None
    assert module.model.predictor.weight.grad is not None
