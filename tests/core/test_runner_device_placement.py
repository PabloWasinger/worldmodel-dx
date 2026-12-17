"""Device-placement adjudication for `run:` models (tasks.md 1.1; design.md decision 4;
spec.md "Model and producers share a device").

`prepare_artifact_calls` (`core/runner/resolve.py`) selects a device for producer
preparation through `_select_device` -- MPS on a Mac, else CUDA, else CPU. `resolve_model`'s
`run:` branch loads the model itself through `load_lewm_run`, which defaults its own
`device` keyword to `"cpu"`. On a machine with an accelerator, the model would then load on
CPU while the producers computing its inputs run on the accelerator `_select_device` picked --
a device mismatch this test reproduces by monkeypatching `_select_device` to return a sentinel
device name distinct from the loader's `"cpu"` default, and asserting the loader receives that
same device.

Builds a minimal `run:` source with `import_legacy_run` (same fabrication `test_lewm_loading.py`
uses for `resolve_model`'s `run:` branch): a `config.yaml` with the real run's `model:` shape at
tiny dims, and a `checkpoints/` directory whose file names alone matter to
`resolve_checkpoint` (its bytes are never loaded here -- `load_lewm_run` itself is
monkeypatched out, so only `resolve_model`'s surrounding config/identity machinery runs for
real).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import worldmodel_dx.core.runner.resolve as resolve_module
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runs.legacy import import_legacy_run

_EMBED_DIM = 32
_DEPTH = 1
_HEADS = 2
_IMG_SIZE = 16
_PATCH_SIZE = 8
_ACTION_DIM = 2
_HISTORY = 3
_DIM_HEAD = _EMBED_DIM // _HEADS
_MLP_DIM = _EMBED_DIM * 4
_HIDDEN_DIM = _EMBED_DIM * 2

_SENTINEL_DEVICE = torch.device("mps")


def _model_config_yaml() -> str:
    """The source run's `config.yaml` `model:` section, field for field, at the same tiny
    dims `tests/core/test_lewm_loading.py` uses -- only shape matters here since
    `load_lewm_run` itself is monkeypatched out below."""
    return f"""
model:
  _target_: jepa_interp.models.jepa.JEPA
  encoder:
    _target_: stable_pretraining.backbone.utils.vit_hf
    size: tiny
    patch_size: {_PATCH_SIZE}
    image_size: {_IMG_SIZE}
    pretrained: false
    use_mask_token: false
    hidden_size: {_EMBED_DIM}
    num_hidden_layers: {_DEPTH}
    num_attention_heads: {_HEADS}
    intermediate_size: {_MLP_DIM}
  predictor:
    _target_: jepa_interp.models.module.ARPredictor
    num_frames: {_HISTORY}
    input_dim: {_EMBED_DIM}
    hidden_dim: {_EMBED_DIM}
    output_dim: {_EMBED_DIM}
    depth: {_DEPTH}
    heads: {_HEADS}
    mlp_dim: {_MLP_DIM}
    dim_head: {_DIM_HEAD}
    dropout: 0.1
    emb_dropout: 0.0
  action_encoder:
    _target_: jepa_interp.models.module.Embedder
    input_dim: {_ACTION_DIM}
    emb_dim: {_EMBED_DIM}
  projector:
    _target_: jepa_interp.models.module.MLP
    input_dim: {_EMBED_DIM}
    output_dim: {_EMBED_DIM}
    hidden_dim: {_HIDDEN_DIM}
    norm_fn:
      _target_: torch.nn.BatchNorm1d
      _partial_: true
  pred_proj:
    _target_: jepa_interp.models.module.MLP
    input_dim: {_EMBED_DIM}
    output_dim: {_EMBED_DIM}
    hidden_dim: {_HIDDEN_DIM}
    norm_fn:
      _target_: torch.nn.BatchNorm1d
      _partial_: true
"""


def _write_legacy_run_dir(tmp_path: Path) -> Path:
    """A fabricated legacy run directory: `config.yaml` plus `checkpoints/` holding
    `last.ckpt` and one best-by-monitor file (`resolve_checkpoint`'s own naming convention).
    Checkpoint contents are arbitrary bytes -- `resolve_checkpoint` only globs file names, and
    the monkeypatched `load_lewm_run` never reads them."""
    legacy_root = tmp_path / "legacy" / "outputs"
    legacy_root.mkdir(parents=True)
    run_dir = legacy_root / "tp_pusht_tiny_run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(_model_config_yaml())

    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir()
    (checkpoints_dir / "last.ckpt").write_bytes(b"last")
    (checkpoints_dir / "epoch=002-val_pred_mse=0.0100.ckpt").write_bytes(b"best")

    run_id = run_dir.name
    (run_dir / "run_record.json").write_text(json.dumps({"run_id": run_id, "seed": 0}))
    (run_dir / "provenance.json").write_text(json.dumps({"commit_hash": "fixture"}))
    return run_dir


def test_resolve_model_loads_run_on_the_selected_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Model and producers share a device": when `_select_device` picks an
    accelerator, `resolve_model("run:<id>", ...)` loads the model on that same device --
    reproduced by monkeypatching `_select_device` to a sentinel device distinct from
    `load_lewm_run`'s own `"cpu"` default, and `load_lewm_run` to record the `device` keyword
    it receives."""
    legacy_run = _write_legacy_run_dir(tmp_path)
    run_id = legacy_run.name
    outputs_root = tmp_path / "imported"
    import_legacy_run(legacy_run, outputs_root)

    received_devices: list[object] = []

    def fake_load_lewm_run(*args: object, **kwargs: object) -> object:
        received_devices.append(kwargs.get("device"))
        return SimpleNamespace()

    monkeypatch.setattr(resolve_module, "_select_device", lambda: _SENTINEL_DEVICE)
    monkeypatch.setattr(resolve_module, "load_lewm_run", fake_load_lewm_run)

    resolve_model(f"run:{run_id}", outputs_root=outputs_root)

    # `load_lewm_run`'s own `device` keyword is a `str` (`loading.py::load_lewm_run`), so the
    # selected `torch.device` arrives stringified.
    assert received_devices == [str(_SENTINEL_DEVICE)], (
        f"load_lewm_run should receive the selected device {_SENTINEL_DEVICE!r}, "
        f"got {received_devices!r}"
    )


def test_resolve_model_moves_action_scaler_tensors_to_the_selected_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Model and producers share a device": an `input_norm: true` `run:` model's
    `action_scaler` mean/std tensors must land on the same device `_select_device` picks for
    producer preparation, not stay on CPU (`_resolve_lewm_action_scaler` -> `action_stats`
    always returns CPU tensors; `resolve_model`'s `run:` branch must move them before
    assigning `model.action_scaler`, mirroring `load_lewm_run`'s own `device=` keyword).
    Reproduced by monkeypatching `_input_norm_enabled` true and `_resolve_lewm_action_scaler`
    to return real CPU tensors, and `_select_device` to a sentinel device distinct from CPU;
    asserts the tensors assigned to `model.action_scaler` are on that sentinel device."""
    legacy_run = _write_legacy_run_dir(tmp_path)
    run_id = legacy_run.name
    outputs_root = tmp_path / "imported"
    import_legacy_run(legacy_run, outputs_root)

    sentinel_device = torch.device("meta")
    cpu_mean = torch.zeros(1, 2)
    cpu_std = torch.ones(1, 2)

    def fake_load_lewm_run(*args: object, **kwargs: object) -> object:
        return SimpleNamespace()

    monkeypatch.setattr(resolve_module, "_select_device", lambda: sentinel_device)
    monkeypatch.setattr(resolve_module, "load_lewm_run", fake_load_lewm_run)
    monkeypatch.setattr(resolve_module, "_input_norm_enabled", lambda payload: True)
    monkeypatch.setattr(
        resolve_module,
        "_resolve_lewm_action_scaler",
        lambda *args, **kwargs: ((cpu_mean, cpu_std), {"policy": "test"}),
    )

    _model, _identity, action_scaler = resolve_model(f"run:{run_id}", outputs_root=outputs_root)

    assert action_scaler != "identity"
    mean, std = action_scaler
    assert mean.device.type == sentinel_device.type, (
        f"action_scaler mean should be on {sentinel_device!r}, got {mean.device!r}"
    )
    assert std.device.type == sentinel_device.type, (
        f"action_scaler std should be on {sentinel_device!r}, got {std.device!r}"
    )
