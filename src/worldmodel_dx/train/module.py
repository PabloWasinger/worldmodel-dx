"""Lightning module for training LeWM world models (task 3.1 of `port-train`).

Loss ported byte for byte from the origin's `training/lightning.py::JEPALightningModule`
(2e5abcb): next-latent MSE *without* stop-gradient on the target by default (SIGReg on both
branches is the anti-collapse mechanism in the LeJEPA scheme) plus weighted SIGReg, with the
validation-stage SIGReg computed under a forked RNG seeded ``VAL_SIGREG_SEED`` so `val/*`
losses are deterministic across epochs (design decision 3). Uses the vendored
`SIGReg` (`core/model/families/lewm/module.py`) and the local warmup-cosine schedule
(`train/schedule.py`, task 2.2) instead of `stable_pretraining` (design decision 2).

`freeze` (task 4.1, design decision 4) sets `requires_grad=False` *and* eval mode on the
named submodules: a frozen BatchNorm's running stats only stay put in eval mode. The pinned
Lightning version (2.6.6) does *not* call a blanket `model.train()` at the start of every
epoch or after validation: its evaluation loop (`_on_evaluation_model_eval`/
`_on_evaluation_model_train`, `lightning/pytorch/loops/evaluation_loop.py`) captures each
submodule's `training` flag before switching the whole model to eval, and restores that same
per-submodule snapshot afterward, so a submodule already in eval mode when validation starts
comes back out of validation still in eval mode. `on_train_epoch_start` (task 8.2) is
nonetheless the one place we defensively re-apply freeze on every training epoch, since
nothing in Lightning's contract guarantees the snapshot mechanism survives a resumed run or a
future Lightning version.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F

from worldmodel_dx.core.model.families.lewm.module import SIGReg
from worldmodel_dx.train.schedule import build_schedule

VAL_SIGREG_SEED = 1234


class JEPALightningModule(L.LightningModule):
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        lr: float = 5e-5,
        weight_decay: float = 1e-3,
        sigreg_weight: float = 0.09,
        sigreg_knots: int = 17,
        sigreg_num_proj: int = 1024,
        detach_target: bool = False,
        scheduler: str = "warmup_cosine",
        warmup_pct: float = 0.01,
        freeze: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if scheduler not in {"warmup_cosine", "none"}:
            raise ValueError(f"scheduler must be 'warmup_cosine' or 'none', got {scheduler!r}")
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.sigreg_weight = sigreg_weight
        self.sigreg = SIGReg(knots=sigreg_knots, num_proj=sigreg_num_proj)
        self.detach_target = detach_target
        self.scheduler = scheduler
        self.warmup_pct = warmup_pct
        self.freeze_names = tuple(freeze)
        self._freeze_submodules()
        self.save_hyperparameters(ignore=["model"])

    def _freeze_submodules(self) -> None:
        """`requires_grad_(False)` and eval mode on every submodule named in `freeze_names`
        (design decision 4). Called once at construction and again from
        `on_train_epoch_start` as a defensive re-application each training epoch (task 8.2):
        Lightning's own validation loop only restores the exact per-submodule mode it
        captured before switching to eval, so it does not by itself undo a frozen
        submodule's eval mode, but nothing guarantees that snapshot mechanism across a
        resume or a future Lightning version, and a frozen BatchNorm's running stats would
        otherwise keep moving despite `requires_grad=False` if it were ever left in train
        mode."""
        for name in self.freeze_names:
            submodule = getattr(self.model, name, None)
            if submodule is None:
                raise AttributeError(f"Model has no submodule {name!r} to freeze")
            submodule.requires_grad_(False)
            submodule.eval()

    def on_train_epoch_start(self) -> None:
        super().on_train_epoch_start()
        self._freeze_submodules()

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.model.encode(dict(batch))

    def compute_losses(
        self, batch: dict[str, torch.Tensor], *, stage: str = "train"
    ) -> dict[str, torch.Tensor]:
        batch = dict(batch)
        # NaN actions occur at sequence boundaries in SWM datasets (le-wm parity).
        batch["action"] = torch.nan_to_num(batch["action"], 0.0)

        encoded = self.forward(batch)
        emb = encoded["emb"]
        act_emb = encoded["act_emb"]

        if emb.size(1) < 2:
            raise ValueError("JEPA training requires at least two time steps per sample.")

        pred = self.model.predict(emb[:, :-1], act_emb[:, :-1])
        target = emb[:, 1:]
        if self.detach_target:
            target = target.detach()
        prediction_mse = F.mse_loss(pred, target)

        if self.sigreg_weight:
            sigreg = self._sigreg(emb, stage=stage)
        else:
            sigreg = emb.new_zeros(())

        loss = prediction_mse + self.sigreg_weight * sigreg
        losses = {
            "loss": loss,
            "prediction_mse": prediction_mse.detach(),
            "sigreg": sigreg.detach(),
        }
        if stage == "val":
            # Task 8.3: collapse diagnostics, port of the origin's
            # `training/lightning.py::embedding_diagnostics` (2e5abcb).
            losses.update(embedding_diagnostics(emb.detach()))
        return losses

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        losses = self.compute_losses(batch, stage="train")
        self._log_losses(losses, stage="train")
        return losses["loss"]

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        losses = self.compute_losses(batch, stage="val")
        self._log_losses(losses, stage="val")
        return losses["loss"]

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        if self.scheduler == "none":
            return optimizer

        total_steps = max(int(self.trainer.estimated_stepping_batches), 2)
        scheduler = build_schedule(
            optimizer,
            total_steps=total_steps,
            peak_step=self.warmup_pct,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def _sigreg(self, emb: torch.Tensor, *, stage: str) -> torch.Tensor:
        proj = emb.transpose(0, 1)
        if stage != "val":
            return self.sigreg(proj)
        # Frozen projections in validation: SIGReg samples random projections
        # per forward, which would make val/loss stochastic across epochs.
        accel = emb.device.type in ("cuda", "mps")
        devices = [emb.device] if accel else []
        kwargs = {"device_type": emb.device.type} if accel else {}
        with torch.random.fork_rng(devices=devices, **kwargs):
            torch.manual_seed(VAL_SIGREG_SEED)
            return self.sigreg(proj)

    def _log_losses(self, losses: dict[str, torch.Tensor], *, stage: str) -> None:
        if self._trainer is None:
            return
        for name, value in losses.items():
            self.log(
                f"{stage}/{name}",
                value,
                on_step=stage == "train",
                on_epoch=True,
                prog_bar=name == "loss",
                logger=True,
            )


def embedding_diagnostics(emb: torch.Tensor) -> dict[str, torch.Tensor]:
    """Cheap collapse diagnostics on a batch of embeddings (B, T, D) (task 8.3, port of the
    origin's `training/lightning.py::embedding_diagnostics` at 2e5abcb, byte for byte).

    - ``emb_variance``: mean per-dimension variance (collapse -> 0).
    - ``participation_ratio``: effective dimensionality of the covariance
      spectrum, (sum lambda)^2 / sum lambda^2 (collapse -> 1). For a covariance
      matrix this is trace(cov)^2 / ||cov||_F^2, which avoids eigendecomposition
      and works on MPS.
    - ``cov_eps``: ||cov - I||_F, the epsilon of the gaussianity ladder.
    """
    flat = emb.reshape(-1, emb.shape[-1])
    if flat.shape[0] < 2:
        zero = emb.new_zeros(())
        return {"emb_variance": zero, "participation_ratio": zero, "cov_eps": zero}
    # Outside autocast: eigvalsh has no bf16 kernel, and mixed-precision
    # covariance estimates are noisy anyway.
    with torch.autocast(device_type=flat.device.type, enabled=False):
        flat = flat.float()
        centered = flat - flat.mean(0, keepdim=True)
        cov = centered.T @ centered / (flat.shape[0] - 1)
        cov_fro_sq = cov.square().sum()
        participation = cov.diagonal().sum().square() / cov_fro_sq.clamp_min(1e-12)
        identity = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
        return {
            "emb_variance": flat.var(0).mean(),
            "participation_ratio": participation,
            "cov_eps": (cov - identity).square().sum().sqrt(),
        }
