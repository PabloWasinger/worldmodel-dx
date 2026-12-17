"""Tests for loading a LeWM run (design "Contracts": `loading.py` of the change
`add-model-protocol`; design decisions 4 and 6; `spec.md` "Loading a LeWM run").

Fabricates a run directory in `tmp_path` shaped like the source run's own
(`tp_pusht_4090_converge_20260616-221527`, `WMDX_LEGACY_OUTPUTS`): a `config.yaml` whose
`model:` section matches the real one field for field, with every dim shrunk to the same tiny
sizes `tests/core/test_model_protocol.py` builds its own LeWM graph with (embed 32, depth 1,
heads 2, image 16, patch 8, action dim 2, history 3), and a `checkpoints/` directory holding
`last.ckpt` plus one best-by-monitor file, both Lightning-style (`torch.save({"state_dict":
...})`, keys prefixed `model.<submodule>.` for the five submodules `training/init_from.py`
loads: `encoder`, `predictor`, `action_encoder`, `projector`, `pred_proj`).

Covers, one test per behavior:
    - `load_lewm_run` picks the best-by-monitor checkpoint over `last.ckpt` (spec.md "Best
      checkpoint by default").
    - `load_submodules` reports the number of tensors each submodule received (same scenario,
      the "every submodule reports the number of tensors it received" half).
    - a checkpoint missing a requested submodule's tensors raises, at both the `load_submodules`
      level (isolated) and through `load_lewm_run`'s own `checkpoint=` override (spec.md
      "Missing submodule").
    - `remap_targets` rewrites the three origin target prefixes
      (`jepa_interp.models.jepa`, `jepa_interp.models.module`,
      `stable_pretraining.backbone.utils`) to the vendored modules, leaving an unrelated target
      (`torch.nn.BatchNorm1d`) untouched (design decision 4).

Task 3.1's own verification is collection-level: `loading.py` is still docstring-only (task
1.2), so importing `load_lewm_run`, `load_submodules`, `remap_targets` from it fails on import
-- the red phase task 3.2 turns green.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import hydra.utils
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.loading import (
    load_lewm_run,
    load_submodules,
    remap_targets,
)
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runs.legacy import import_legacy_run

# The same tiny dims `tests/core/test_model_protocol.py` builds its own LeWM graph with (task
# 2.1), reused here so the fabricated `config.yaml` and the fabricated checkpoints describe the
# exact same graph shape.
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

#: `training/init_from.py::DEFAULT_LOAD` at `2e5abcb` -- the five submodules a Lightning JEPA
#: checkpoint's `model.<name>.` prefixes cover.
_SUBMODULE_NAMES = ("encoder", "predictor", "action_encoder", "projector", "pred_proj")


def _model_config_yaml() -> str:
    """The source run's `config.yaml` `model:` section, field for field (same `_target_`s,
    same keys), with every dim shrunk from the real run's (`embed_dim` 192, `tiny` ViT preset)
    to the tiny sizes above -- fast enough to build and load in a unit test, and still enough to
    exercise `remap_targets`'s three origin prefixes exactly as the real config does."""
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


def _build_jepa(seed: int) -> JEPA:
    """A vendored `JEPA` graph matching `_model_config_yaml()`'s dims exactly (same
    constructors `hydra.utils.instantiate` would call against the remapped config), built
    directly so its `state_dict()` supplies fabricated checkpoint tensors of exactly the shapes
    `load_lewm_run`'s own graph will try to load them into. `seed` lets a test tell two builds
    apart -- everything but the buffers `nn.BatchNorm1d`/`nn.LayerNorm` initialize deterministic
    (running stats, `num_batches_tracked`) differs between two seeds with overwhelming
    probability, since each build re-draws every weight from scratch."""
    torch.manual_seed(seed)
    encoder = vit_hf(
        size="tiny",
        patch_size=_PATCH_SIZE,
        image_size=_IMG_SIZE,
        pretrained=False,
        use_mask_token=False,
        hidden_size=_EMBED_DIM,
        num_hidden_layers=_DEPTH,
        num_attention_heads=_HEADS,
        intermediate_size=_MLP_DIM,
    )
    predictor = ARPredictor(
        num_frames=_HISTORY,
        depth=_DEPTH,
        heads=_HEADS,
        mlp_dim=_MLP_DIM,
        input_dim=_EMBED_DIM,
        hidden_dim=_EMBED_DIM,
        output_dim=_EMBED_DIM,
        dim_head=_DIM_HEAD,
        dropout=0.1,
    )
    action_encoder = Embedder(input_dim=_ACTION_DIM, emb_dim=_EMBED_DIM)
    projector = MLP(
        input_dim=_EMBED_DIM, hidden_dim=_HIDDEN_DIM, output_dim=_EMBED_DIM, norm_fn=nn.BatchNorm1d
    )
    pred_proj = MLP(
        input_dim=_EMBED_DIM, hidden_dim=_HIDDEN_DIM, output_dim=_EMBED_DIM, norm_fn=nn.BatchNorm1d
    )
    return JEPA(encoder, predictor, action_encoder, projector=projector, pred_proj=pred_proj)


def _checkpoint_state_dict(jepa: JEPA, *, omit_submodule: str | None = None) -> dict:
    """A Lightning-style `state_dict`: every key of `jepa.state_dict()` prefixed `model.`
    (`jepa.state_dict()`'s own keys already carry the `<submodule>.` half, since `encoder`,
    `predictor`, `action_encoder`, `projector` and `pred_proj` are `JEPA`'s own attributes) --
    `training/init_from.py::load_submodules`'s exact prefix convention. `omit_submodule` drops
    every tensor of one submodule, fabricating the "checkpoint without predictor tensors"
    scenario (spec.md "Missing submodule")."""
    state = {}
    for key, value in jepa.state_dict().items():
        if key.split(".", 1)[0] == omit_submodule:
            continue
        state[f"model.{key}"] = value
    return state


def _write_checkpoint(path: Path, jepa: JEPA, *, omit_submodule: str | None = None) -> Path:
    """Write a Lightning-style checkpoint (`torch.save({"state_dict": ...})`) for `jepa` to
    `path`, returning `path`."""
    torch.save({"state_dict": _checkpoint_state_dict(jepa, omit_submodule=omit_submodule)}, path)
    return path


def _write_run_dir(tmp_path: Path) -> tuple[Path, JEPA, JEPA]:
    """A fabricated run directory: `config.yaml` (`_model_config_yaml`) plus `checkpoints/`
    holding `last.ckpt` and one best-by-monitor file (`resolve_checkpoint`'s own naming
    convention, `epoch=NNN-val_<metric>=X.ckpt`) -- built from two different seeds, so a test
    can tell which one `load_lewm_run` actually picked. Returns `(run_dir, last_jepa,
    best_jepa)`."""
    run_dir = tmp_path / "tp_pusht_tiny_run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(_model_config_yaml())

    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir()
    last_jepa = _build_jepa(seed=1)
    best_jepa = _build_jepa(seed=2)
    _write_checkpoint(checkpoints_dir / "last.ckpt", last_jepa)
    _write_checkpoint(checkpoints_dir / "epoch=002-val_pred_mse=0.0100.ckpt", best_jepa)
    return run_dir, last_jepa, best_jepa


def _params_equal(a: nn.Module, b: nn.Module) -> bool:
    """Whether every trainable parameter of `a` and `b` is bitwise equal -- deliberately over
    `named_parameters()`, not `state_dict()`: `nn.BatchNorm1d`'s running-stat buffers start
    identical (zero mean, unit variance, zero `num_batches_tracked`) regardless of the seed
    each module was built with, so a `state_dict()` comparison would report two differently
    seeded builds as equal on those keys alone. Compares on CPU: `a` may be a resolved model
    living on the runner's selected accelerator (task 1.1) while `b` is a fixture built on
    CPU, and `torch.equal` refuses to compare tensors across devices."""
    a_params = dict(a.named_parameters())
    b_params = dict(b.named_parameters())
    return a_params.keys() == b_params.keys() and all(
        torch.equal(a_params[key].cpu(), b_params[key].cpu()) for key in a_params
    )


def test_load_lewm_run_picks_the_best_checkpoint_over_last(tmp_path: Path) -> None:
    """spec.md "Best checkpoint by default": a run directory holding `last.ckpt` and one
    best-by-monitor checkpoint loads the best one -- every submodule's parameters match the
    best build, none match `last.ckpt`'s."""
    run_dir, last_jepa, best_jepa = _write_run_dir(tmp_path)

    model = load_lewm_run(run_dir)

    assert isinstance(model, LewmModel)
    for name in _SUBMODULE_NAMES:
        loaded_submodule = getattr(model.jepa, name)
        assert _params_equal(loaded_submodule, getattr(best_jepa, name))
        assert not _params_equal(loaded_submodule, getattr(last_jepa, name))


def test_imported_run_loads_original_checkpoint_with_content_identity(tmp_path: Path) -> None:
    """A metadata-only import resolves and loads weights from the original legacy run."""
    legacy_root = tmp_path / "legacy" / "outputs"
    legacy_root.mkdir(parents=True)
    legacy_run, last_jepa, best_jepa = _write_run_dir(legacy_root)
    run_id = legacy_run.name
    (legacy_run / "run_record.json").write_text(json.dumps({"run_id": run_id, "seed": 0}))
    (legacy_run / "provenance.json").write_text(json.dumps({"commit_hash": "fixture"}))

    outputs_root = tmp_path / "imported"
    record = import_legacy_run(legacy_run, outputs_root)
    metadata_run = Path(record.run_dir)
    assert record.legacy_dir == str(legacy_run.resolve())
    assert not (metadata_run / "checkpoints").exists()

    # If resolution reads the copied metadata config, the model identity records this dropout.
    metadata_config = metadata_run / "config.yaml"
    metadata_config.write_text(
        metadata_config.read_text().replace("dropout: 0.1", "dropout: 0.5", 1)
    )
    assert "dropout: 0.5" in metadata_config.read_text()

    model, identity, _scaler = resolve_model(f"run:{run_id}", outputs_root=outputs_root)

    source_checkpoint = legacy_run / "checkpoints" / "epoch=002-val_pred_mse=0.0100.ckpt"
    checkpoint_bytes = source_checkpoint.read_bytes()
    assert identity["checkpoint"] == {
        "sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "shape": [len(checkpoint_bytes)],
        "dtype": "uint8",
    }
    assert identity["model_config"]["predictor"]["dropout"] == 0.1
    for name in _SUBMODULE_NAMES:
        loaded_submodule = getattr(model.jepa, name)
        assert _params_equal(loaded_submodule, getattr(best_jepa, name))
        assert not _params_equal(loaded_submodule, getattr(last_jepa, name))


def test_load_lewm_run_declares_the_config_dims(tmp_path: Path) -> None:
    """The loaded model's declarations (`img_size`, `history`, `action_dim`) come from the
    run's own config, not a caller-supplied default -- the only place those three numbers are
    recorded once a run is trained (`predictor.num_frames`, `action_encoder.input_dim`,
    `encoder.image_size` of `_model_config_yaml()`)."""
    run_dir, _, _ = _write_run_dir(tmp_path)

    model = load_lewm_run(run_dir)

    assert model.img_size == _IMG_SIZE
    assert model.history == _HISTORY
    assert model.action_dim == _ACTION_DIM


def test_load_submodules_reports_the_number_of_tensors_per_submodule(tmp_path: Path) -> None:
    """spec.md "Best checkpoint by default", the "every submodule reports the number of
    tensors it received" half: `load_submodules`'s own return value (design decision 6, kept
    from `training/init_from.py::load_submodules`'s `{name: n_tensors}` contract), and the
    loaded submodule's parameters actually match the checkpoint."""
    source = _build_jepa(seed=0)
    checkpoint_path = _write_checkpoint(tmp_path / "ckpt.ckpt", source)
    target = _build_jepa(seed=7)

    counts = load_submodules(target, checkpoint_path, _SUBMODULE_NAMES)

    for name in _SUBMODULE_NAMES:
        expected = len(dict(getattr(source, name).state_dict()))
        assert counts[name] == expected
        assert _params_equal(getattr(target, name), getattr(source, name))


def test_load_submodules_raises_on_a_checkpoint_without_predictor_tensors(tmp_path: Path) -> None:
    """spec.md "Missing submodule": a checkpoint with no tensors for a requested submodule
    raises instead of loading the rest of the graph partially -- `load_submodules` in
    isolation."""
    broken_checkpoint = _write_checkpoint(
        tmp_path / "broken.ckpt", _build_jepa(seed=0), omit_submodule="predictor"
    )
    target = _build_jepa(seed=1)

    with pytest.raises(KeyError):
        load_submodules(target, broken_checkpoint, _SUBMODULE_NAMES)


def test_load_lewm_run_raises_on_a_checkpoint_without_predictor_tensors(tmp_path: Path) -> None:
    """Same scenario through the full pipeline: `load_lewm_run`'s own `checkpoint=` override
    propagates `load_submodules`'s raise instead of returning a partially loaded model."""
    run_dir, _, _ = _write_run_dir(tmp_path)
    broken_checkpoint = _write_checkpoint(
        run_dir / "checkpoints" / "broken.ckpt",
        _build_jepa(seed=3),
        omit_submodule="predictor",
    )

    with pytest.raises(KeyError):
        load_lewm_run(run_dir, checkpoint=broken_checkpoint)


def test_lewm_model_predict_accepts_a_history_shorter_than_history(tmp_path: Path) -> None:
    """`port-prediction-instruments` tasks.md 2.4: `transitions.py`'s producer calls
    `model.predict` with a growing, `history`-truncated prefix (as short as one frame), never
    padded up to `model.history` -- so `LewmModel.predict` must accept a `latent_history`
    shorter than `model.history` frames, not only the full-length case
    `test_encode_predict_roll_out_shapes_match_the_tensor_layout`
    (`tests/core/test_model_protocol.py`) already covers. This holds because the vendored
    `ARPredictor` indexes its positional embedding by the call's own length, not a fixed
    `history`-sized slice (`ARPredictor.forward`: `x = x + self.pos_embedding[:, :T]` with
    `T = x.size(1)`, `module.py`) -- the same fact design decision 1 (amended) cites for why
    the producer's prefix calls reproduce the origin's causal pass bit-identically. Checked at
    `T = 1` (the shortest a transition's context can be) and `T = model.history` (the
    untruncated case), on a real `LewmModel`, not the synthetic adapter."""
    run_dir, _, _ = _write_run_dir(tmp_path)
    model = load_lewm_run(run_dir)

    batch = 2
    for context_length in (1, model.history):
        latent_history = torch.randn(batch, context_length, _EMBED_DIM)
        actions = torch.zeros(batch, context_length, _ACTION_DIM)

        next_latent = model.predict(latent_history, actions)

        assert next_latent.shape == (batch, 1, _EMBED_DIM), context_length
        assert next_latent.dtype == torch.float32


def test_remap_targets_rewrites_the_three_origin_target_prefixes() -> None:
    """design decision 4: `remap_targets` rewrites every `_target_` under the three origin
    prefixes -- `jepa_interp.models.jepa` (the top-level `JEPA`), `jepa_interp.models.module`
    (`ARPredictor`, `Embedder`, and `MLP` twice, for `projector` and `pred_proj`) and
    `stable_pretraining.backbone.utils` (`vit_hf`) -- to the vendored modules
    `hydra.utils.instantiate` actually resolves against, and leaves an unrelated target
    (`torch.nn.BatchNorm1d`, not an origin module) untouched."""
    cfg = OmegaConf.create(_model_config_yaml())["model"]

    remapped = remap_targets(cfg)

    assert remapped["_target_"] == "worldmodel_dx.core.model.families.lewm.jepa.JEPA"
    assert remapped["encoder"]["_target_"] == "worldmodel_dx.core.model.families.lewm.vit_hf.vit_hf"
    assert (
        remapped["predictor"]["_target_"]
        == "worldmodel_dx.core.model.families.lewm.module.ARPredictor"
    )
    assert (
        remapped["action_encoder"]["_target_"]
        == "worldmodel_dx.core.model.families.lewm.module.Embedder"
    )
    assert remapped["projector"]["_target_"] == "worldmodel_dx.core.model.families.lewm.module.MLP"
    assert remapped["pred_proj"]["_target_"] == "worldmodel_dx.core.model.families.lewm.module.MLP"
    assert remapped["projector"]["norm_fn"]["_target_"] == "torch.nn.BatchNorm1d"


def test_load_lewm_run_rejects_config_mutation_during_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model cannot be built from a config snapshot that changes while it loads."""
    run_dir, _last_jepa, _best_jepa = _write_run_dir(tmp_path)
    original_instantiate = hydra.utils.instantiate

    def instantiate_then_mutate(cfg):
        model = original_instantiate(cfg)
        config_path = run_dir / "config.yaml"
        config_path.write_text(config_path.read_text().replace("num_frames: 3", "num_frames: 4"))
        return model

    monkeypatch.setattr(hydra.utils, "instantiate", instantiate_then_mutate)

    with pytest.raises(RuntimeError, match="config.yaml.*changed during loading"):
        load_lewm_run(run_dir)


def test_load_lewm_run_rejects_checkpoint_mutation_during_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exact checkpoint selected before loading must remain byte stable."""
    run_dir, _last_jepa, _best_jepa = _write_run_dir(tmp_path)
    original_load_submodules = load_submodules

    def load_then_mutate(model, checkpoint_path, names):
        result = original_load_submodules(model, checkpoint_path, names)
        Path(checkpoint_path).write_bytes(Path(checkpoint_path).read_bytes() + b"mutation")
        return result

    monkeypatch.setattr(
        "worldmodel_dx.core.model.families.lewm.loading.load_submodules", load_then_mutate
    )

    with pytest.raises(RuntimeError, match="checkpoint.*changed during loading"):
        load_lewm_run(run_dir)
