"""Task 4.1 (`port-train`): buffer-aware freezing and `init_from` checkpoint reuse.

Two independent behaviors, per the task and the spec's "Frozen submodules keep parameters
and buffers" and "init_from copies named submodules" requirements:

- `JEPALightningModule(..., freeze=[...])` keeps a frozen submodule's parameters *and*
  BatchNorm running buffers bitwise unchanged across several `training_step`s under
  `module.train()` plus the re-applied `on_train_epoch_start` hook (design decision 4:
  Lightning calls `model.train()` at the start of every epoch, which would otherwise let a
  frozen BatchNorm's running stats drift even with `requires_grad=False`), while an unfrozen
  submodule's parameters do change.
- `train/init_from.py::apply_init_from` copies named submodules from a parent run's
  checkpoint, found through the run index (`core/runs.find_run`), reusing
  `core/model/families/lewm/loading.py::{resolve_checkpoint, load_submodules}` (design
  decision 6) rather than a duplicate implementation; it raises on a submodule absent from
  the parent checkpoint and on a `run_id` the index does not know.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from torch import nn

from worldmodel_dx.core.runs.index import append_to_index, make_run_dir
from worldmodel_dx.core.runs.records import RunKind, RunRecord
from worldmodel_dx.train.init_from import apply_init_from
from worldmodel_dx.train.module import JEPALightningModule

# ---------------------------------------------------------------------------
# Frozen submodules keep parameters and buffers.
# ---------------------------------------------------------------------------


class _DummyJEPA(nn.Module):
    """A JEPA-shaped model with a BatchNorm-bearing `projector`, mirroring the vendored
    graph's `projector`/`pred_proj` MLPs (`core/model/families/lewm/module.py::MLP`), so
    freezing it exercises buffer drift the way a real run's `freeze: [projector]` would."""

    def __init__(self, embed_dim: int = 6) -> None:
        super().__init__()
        self.pixel_proj = nn.Linear(1, embed_dim)
        self.projector = nn.BatchNorm1d(embed_dim)
        self.action_encoder = nn.Linear(2, embed_dim)
        self.predictor = nn.Linear(embed_dim * 2, embed_dim)

    def encode(self, info: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pixels = info["pixels"].float().mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
        info = dict(info)
        batch, steps = pixels.shape[0], pixels.shape[1]
        emb = self.pixel_proj(pixels)
        emb = self.projector(emb.reshape(batch * steps, -1)).reshape(batch, steps, -1)
        info["emb"] = emb
        info["act_emb"] = self.action_encoder(info["action"].float())
        return info

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return self.predictor(torch.cat([emb, act_emb], dim=-1))


def _batch(batch_size: int = 4, steps: int = 4) -> dict[str, torch.Tensor]:
    return {
        "pixels": torch.randn(batch_size, steps, 3, 8, 8),
        "action": torch.randn(batch_size, steps, 2),
    }


def test_frozen_projector_keeps_params_and_buffers_while_predictor_changes() -> None:
    module = JEPALightningModule(
        model=_DummyJEPA(),
        lr=1e-1,
        weight_decay=0.0,
        sigreg_weight=0.09,
        freeze=["projector"],
    )

    # `Trainer.fit` calls `model.train()` at the start of every epoch, then this repository's
    # own `on_train_epoch_start` hook re-applies eval mode to frozen submodules (design
    # decision 4); reproduce that ordering without a real `Trainer`.
    module.train()
    module.on_train_epoch_start()

    projector_params_before = [p.clone() for p in module.model.projector.parameters()]
    running_mean_before = module.model.projector.running_mean.clone()
    running_var_before = module.model.projector.running_var.clone()
    predictor_params_before = [p.clone() for p in module.model.predictor.parameters()]

    optimizer = torch.optim.SGD(module.parameters(), lr=0.5)
    for _ in range(5):
        optimizer.zero_grad()
        loss = module.training_step(_batch(), batch_idx=0)
        loss.backward()
        optimizer.step()

    for before, after in zip(
        projector_params_before, module.model.projector.parameters(), strict=True
    ):
        assert torch.equal(before, after)
    assert torch.equal(running_mean_before, module.model.projector.running_mean)
    assert torch.equal(running_var_before, module.model.projector.running_var)

    changed = [
        not torch.equal(before, after)
        for before, after in zip(
            predictor_params_before, module.model.predictor.parameters(), strict=True
        )
    ]
    assert any(changed), "predictor is not frozen and should have changed"


def test_frozen_projector_survives_validation_interleaved_with_training() -> None:
    """Task 8.2: interleave `validation_step` (with the module toggled to eval and back the
    way Lightning's evaluation loop does, via `_on_evaluation_model_eval`/
    `_on_evaluation_model_train` in the pinned Lightning 2.6.6) between training steps, and
    assert the frozen `projector`'s parameters and BatchNorm buffers stay bitwise equal and
    it is still in eval mode once back in training."""
    module = JEPALightningModule(
        model=_DummyJEPA(),
        lr=1e-1,
        weight_decay=0.0,
        sigreg_weight=0.09,
        freeze=["projector"],
    )
    module.train()
    module.on_train_epoch_start()

    projector_params_before = [p.clone() for p in module.model.projector.parameters()]
    running_mean_before = module.model.projector.running_mean.clone()
    running_var_before = module.model.projector.running_var.clone()

    optimizer = torch.optim.SGD(module.parameters(), lr=0.5)

    def _run_training_step() -> None:
        optimizer.zero_grad()
        loss = module.training_step(_batch(), batch_idx=0)
        loss.backward()
        optimizer.step()

    def _run_validation_step_lightning_style() -> None:
        # Mirror `EvaluationLoop._on_evaluation_model_eval`/`_on_evaluation_model_train`
        # (`lightning/pytorch/loops/evaluation_loop.py`, pinned Lightning 2.6.6): capture the
        # per-submodule `training` flags, switch the whole module to eval, run the step,
        # then restore exactly the captured flags (not a blanket `.train()`).
        captured = {name: sub.training for name, sub in module.named_modules()}
        module.eval()
        with torch.no_grad():
            module.validation_step(_batch(), batch_idx=0)
        for name, sub in module.named_modules():
            sub.training = captured[name]

    for _ in range(3):
        _run_training_step()
        _run_validation_step_lightning_style()
        module.on_train_epoch_start()  # re-applied at each epoch's start, per design decision 4

    assert module.model.projector.training is False
    for before, after in zip(
        projector_params_before, module.model.projector.parameters(), strict=True
    ):
        assert torch.equal(before, after)
    assert torch.equal(running_mean_before, module.model.projector.running_mean)
    assert torch.equal(running_var_before, module.model.projector.running_var)


def test_freeze_raises_on_missing_submodule() -> None:
    with pytest.raises(AttributeError):
        JEPALightningModule(model=_DummyJEPA(), sigreg_weight=0.0, freeze=["decoder"])


# ---------------------------------------------------------------------------
# init_from copies named submodules from a parent run's checkpoint.
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _make_parent_run(
    outputs_root: Path, state_dict: dict[str, torch.Tensor], *, name: str = "parent"
) -> str:
    """Fabricate an indexed `train` run whose `checkpoints/last.ckpt` holds `state_dict`
    (Lightning-style, keys prefixed `model.<submodule>.`), the shape `resolve_checkpoint`/
    `load_submodules` (`core/model/families/lewm/loading.py`) expect."""
    run_id, run_dir = make_run_dir(outputs_root, name)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True)
    torch.save({"state_dict": state_dict}, checkpoints_dir / "last.ckpt")
    record = RunRecord(
        run_id=run_id,
        kind=RunKind.TRAIN,
        run_dir=str(run_dir),
        created=_now(),
        why="init_from fixture parent",
        seed=None,
        model=None,
        env=None,
        dataset_id=None,
        dataset_content_hash=None,
        inputs=(),
        tags={},
        source="native",
        commit=None,
        legacy_dir=None,
    )
    append_to_index(outputs_root, record)
    return run_id


class _EncoderPredictorModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.predictor = nn.Linear(4, 4)


def test_apply_init_from_copies_encoder_from_parent_checkpoint(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    state_dict = {
        "model.encoder.weight": torch.randn(4, 3),
        "model.encoder.bias": torch.randn(4),
    }
    run_id = _make_parent_run(outputs_root, state_dict)

    model = _EncoderPredictorModel()
    loaded = apply_init_from(model, outputs_root, run_id, names=["encoder"])

    assert loaded == {"encoder": 2}
    assert torch.equal(model.encoder.weight, state_dict["model.encoder.weight"])
    assert torch.equal(model.encoder.bias, state_dict["model.encoder.bias"])


def test_apply_init_from_raises_on_missing_submodule(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    state_dict = {
        "model.encoder.weight": torch.randn(4, 3),
        "model.encoder.bias": torch.randn(4),
    }
    run_id = _make_parent_run(outputs_root, state_dict)

    model = _EncoderPredictorModel()
    with pytest.raises(KeyError):
        apply_init_from(model, outputs_root, run_id, names=["encoder", "predictor"])


def test_apply_init_from_raises_on_unindexed_parent_run(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    model = _EncoderPredictorModel()
    with pytest.raises(FileNotFoundError):
        apply_init_from(model, outputs_root, "does-not-exist", names=["encoder"])
