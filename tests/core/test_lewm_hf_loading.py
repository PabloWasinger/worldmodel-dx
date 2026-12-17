"""Tests for HuggingFace LeWM checkpoint loading (`loading.py`) and runner integration.

Covers `specs/hf-lewm-loading/spec.md` using real local HuggingFace-format directory fixtures
(tiny vendored `JEPA` `weights.pt` + `config.json`) with zero network access in fast tests:

- `parse_hf_model_ref` accepts `hf:<owner>/<name>` and `hf:<owner>/<name>@<revision>` and rejects
  malformed references.
- `load_lewm_hf(local_dir=...)` loads both Hydra-target configs (remapping upstream
  `stable_worldmodel` / `le_wm` targets) and flat architectural configs, strictly loads all five
  submodules with `torch.load(..., map_location="cpu", weights_only=True)`, and returns a frozen
  `LewmModel` with honest capabilities (`Encodes`, `Predicts`, `RollsOut`, `Costable`, `Hookable`,
  excluding `Decodes`) and matching `sites()`.
- Disallowed `_target_` values (e.g. `os.system`, `builtins.eval`) are rejected before
  `hydra.utils.instantiate` executes.
- Missing submodules, unexpected/missing keys, and mid-load file mutations fail closed.
- Action scaler handling: persisted z-score validated and applied, explicit override validated,
  explicit identity recorded, and `input_norm: true` without stats fails closed.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import hydra.utils
import pytest
import torch
from torch import nn

from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.loading import (
    HfModelRef,
    build_lewm_from_hf_config,
    load_lewm_hf,
    parse_hf_model_ref,
)
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf
from worldmodel_dx.core.model.protocol import (
    Costable,
    Decodes,
    Encodes,
    Hookable,
    Predicts,
    RollsOut,
    capabilities_of,
)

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
_SUBMODULE_NAMES = ("encoder", "predictor", "action_encoder", "projector", "pred_proj")


def _build_tiny_jepa(seed: int) -> JEPA:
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
        dropout=0.0,
    )
    action_encoder = Embedder(
        input_dim=_ACTION_DIM,
        smoothed_dim=_ACTION_DIM,
        emb_dim=_EMBED_DIM,
    )
    projector = MLP(
        input_dim=_EMBED_DIM,
        hidden_dim=_HIDDEN_DIM,
        output_dim=_EMBED_DIM,
        norm_fn=nn.BatchNorm1d,
    )
    pred_proj = MLP(
        input_dim=_EMBED_DIM,
        hidden_dim=_HIDDEN_DIM,
        output_dim=_EMBED_DIM,
        norm_fn=nn.BatchNorm1d,
    )
    return JEPA(encoder, predictor, action_encoder, projector=projector, pred_proj=pred_proj)


def _hydra_hf_config(
    *,
    jepa_prefix: str = "stable_worldmodel.models.jepa",
    module_prefix: str = "le_wm.models.module",
    extra: dict | None = None,
) -> dict:
    payload: dict = {
        "model": {
            "_target_": f"{jepa_prefix}.JEPA",
            "encoder": {
                "_target_": "stable_pretraining.backbone.utils.vit_hf",
                "size": "tiny",
                "patch_size": _PATCH_SIZE,
                "image_size": _IMG_SIZE,
                "pretrained": False,
                "use_mask_token": False,
                "hidden_size": _EMBED_DIM,
                "num_hidden_layers": _DEPTH,
                "num_attention_heads": _HEADS,
                "intermediate_size": _MLP_DIM,
            },
            "predictor": {
                "_target_": f"{module_prefix}.ARPredictor",
                "num_frames": _HISTORY,
                "input_dim": _EMBED_DIM,
                "hidden_dim": _EMBED_DIM,
                "output_dim": _EMBED_DIM,
                "depth": _DEPTH,
                "heads": _HEADS,
                "mlp_dim": _MLP_DIM,
                "dim_head": _DIM_HEAD,
                "dropout": 0.0,
                "emb_dropout": 0.0,
            },
            "action_encoder": {
                "_target_": f"{module_prefix}.Embedder",
                "input_dim": _ACTION_DIM,
                "smoothed_dim": _ACTION_DIM,
                "emb_dim": _EMBED_DIM,
            },
            "projector": {
                "_target_": f"{module_prefix}.MLP",
                "input_dim": _EMBED_DIM,
                "output_dim": _EMBED_DIM,
                "hidden_dim": _HIDDEN_DIM,
                "norm_fn": {"_target_": "torch.nn.BatchNorm1d", "_partial_": True},
            },
            "pred_proj": {
                "_target_": f"{module_prefix}.MLP",
                "input_dim": _EMBED_DIM,
                "output_dim": _EMBED_DIM,
                "hidden_dim": _HIDDEN_DIM,
                "norm_fn": {"_target_": "torch.nn.BatchNorm1d", "_partial_": True},
            },
        }
    }
    if extra:
        payload.update(extra)
    return payload


def _flat_hf_config(*, extra: dict | None = None) -> dict:
    payload: dict = {
        "image_size": _IMG_SIZE,
        "patch_size": _PATCH_SIZE,
        "embed_dim": _EMBED_DIM,
        "history": _HISTORY,
        "action_dim": _ACTION_DIM,
        "encoder_depth": _DEPTH,
        "encoder_heads": _HEADS,
        "encoder_mlp_dim": _MLP_DIM,
        "predictor_depth": _DEPTH,
        "predictor_heads": _HEADS,
        "predictor_mlp_dim": _MLP_DIM,
        "predictor_dim_head": _DIM_HEAD,
        "projector_hidden_dim": _HIDDEN_DIM,
        "pred_proj_hidden_dim": _HIDDEN_DIM,
    }
    if extra:
        payload.update(extra)
    return payload


def _write_hf_dir(
    directory: Path,
    *,
    config: dict,
    jepa: JEPA,
    weights_name: str = "weights.pt",
    wrap_key: str | None = None,
    prefix: str = "",
    omit_submodule: str | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    state: dict[str, torch.Tensor] = {}
    for key, value in jepa.state_dict().items():
        if key.split(".", 1)[0] == omit_submodule:
            continue
        state[f"{prefix}{key}"] = value
    payload = {wrap_key: state} if wrap_key is not None else state
    torch.save(payload, directory / weights_name)
    return directory


def _params_equal(a: nn.Module, b: nn.Module) -> bool:
    a_params = dict(a.named_parameters())
    b_params = dict(b.named_parameters())
    return a_params.keys() == b_params.keys() and all(
        torch.equal(a_params[k].cpu(), b_params[k].cpu()) for k in a_params
    )


# ---------------------------------------------------------------------------
# Reference parsing
# ---------------------------------------------------------------------------


def test_parse_hf_model_ref_accepts_repo_and_optional_revision() -> None:
    assert parse_hf_model_ref("hf:quentinll/lewm-pusht") == HfModelRef(
        repo_id="quentinll/lewm-pusht", revision=None
    )
    assert parse_hf_model_ref("hf:quentinll/lewm-pusht@a1b2c3d") == HfModelRef(
        repo_id="quentinll/lewm-pusht", revision="a1b2c3d"
    )


@pytest.mark.parametrize(
    "bad_ref",
    [
        "hf:",
        "hf:no-slash",
        "hf:/leading-slash",
        "hf:owner/",
        "hf:owner/repo/extra",
        "hf:owner/repo@",
        "hf:owner/repo@rev@extra",
        "hf:owner/repo with space",
        "hf:../escape",
        "hf:owner/..repo",
        "hf:owner/repo@../bad",
        "run:some-run",
    ],
)
def test_parse_hf_model_ref_rejects_malformed_references(bad_ref: str) -> None:
    with pytest.raises(ValueError):
        parse_hf_model_ref(bad_ref)


# ---------------------------------------------------------------------------
# Safe local-dir loading (remapped Hydra targets & flat architectural configs)
# ---------------------------------------------------------------------------


def test_load_lewm_hf_from_local_dir_with_remapped_targets(tmp_path: Path) -> None:
    source = _build_tiny_jepa(seed=11)
    hf_dir = _write_hf_dir(
        tmp_path / "hf_hydra",
        config=_hydra_hf_config(
            jepa_prefix="stable_worldmodel.models.jepa",
            module_prefix="le_wm.models.module",
        ),
        jepa=source,
    )

    model = load_lewm_hf(local_dir=hf_dir)

    assert isinstance(model, LewmModel)
    assert model.img_size == _IMG_SIZE
    assert model.history == _HISTORY
    assert model.action_dim == _ACTION_DIM
    assert model.action_scaler is None
    assert model.encode_modes == ("per_frame",)
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())

    caps = capabilities_of(model)
    assert caps == frozenset({"Encodes", "Predicts", "RollsOut", "Costable", "Hookable"})
    assert "Decodes" not in caps
    assert model.capabilities() == caps
    assert isinstance(model, Encodes)
    assert isinstance(model, Predicts)
    assert isinstance(model, RollsOut)
    assert isinstance(model, Costable)
    assert isinstance(model, Hookable)
    assert not isinstance(model, Decodes)

    sites = model.sites()
    assert "encoder.blocks.0.resid_post" in sites
    assert "encoder.blocks.1.resid_post" not in sites
    assert "projector.out" in sites
    assert "predictor.blocks.0.resid_post" in sites
    assert "predictor.out" in sites

    for name in _SUBMODULE_NAMES:
        assert _params_equal(getattr(model.jepa, name), getattr(source, name))

    # Forward smoke check across protocol methods
    pixels = torch.randint(0, 256, (2, _HISTORY, 3, _IMG_SIZE, _IMG_SIZE), dtype=torch.uint8)
    latents = model.encode(pixels)
    assert latents.shape == (2, _HISTORY, _EMBED_DIM)
    actions = torch.zeros(2, _HISTORY, _ACTION_DIM)
    assert model.predict(latents, actions).shape == (2, 1, _EMBED_DIM)
    assert model.roll_out(latents, torch.zeros(2, 4, _ACTION_DIM)).shape == (2, 4, _EMBED_DIM)


def test_load_lewm_hf_from_local_dir_with_flat_architectural_config(tmp_path: Path) -> None:
    source = _build_tiny_jepa(seed=22)
    hf_dir = _write_hf_dir(
        tmp_path / "hf_flat",
        config=_flat_hf_config(),
        jepa=source,
        wrap_key="state_dict",
        prefix="model.",
    )

    model = load_lewm_hf(local_dir=hf_dir)

    assert isinstance(model, LewmModel)
    assert model.img_size == _IMG_SIZE
    assert model.history == _HISTORY
    assert model.action_dim == _ACTION_DIM
    for name in _SUBMODULE_NAMES:
        assert _params_equal(getattr(model.jepa, name), getattr(source, name))


def test_load_lewm_hf_from_local_dir_with_stable_worldmodel_wm_lewm_targets(
    tmp_path: Path,
) -> None:
    """Regression test matching `quentinll/lewm-pusht`: root-level `config.json` with
    `stable_worldmodel.wm.lewm.*` targets and raw `OrderedDict` `weights.pt`."""
    torch.manual_seed(29)
    action_dim = 10
    source = JEPA(
        encoder=vit_hf(
            size="tiny",
            patch_size=_PATCH_SIZE,
            image_size=_IMG_SIZE,
            pretrained=False,
            use_mask_token=False,
            hidden_size=_EMBED_DIM,
            num_hidden_layers=_DEPTH,
            num_attention_heads=_HEADS,
            intermediate_size=_MLP_DIM,
        ),
        predictor=ARPredictor(
            num_frames=_HISTORY,
            depth=_DEPTH,
            heads=_HEADS,
            mlp_dim=_MLP_DIM,
            input_dim=_EMBED_DIM,
            hidden_dim=_EMBED_DIM,
            output_dim=_EMBED_DIM,
            dim_head=_DIM_HEAD,
            dropout=0.1,
            emb_dropout=0.0,
        ),
        action_encoder=Embedder(input_dim=action_dim, emb_dim=_EMBED_DIM),
        projector=MLP(
            input_dim=_EMBED_DIM,
            hidden_dim=_HIDDEN_DIM,
            output_dim=_EMBED_DIM,
            norm_fn=nn.BatchNorm1d,
        ),
        pred_proj=MLP(
            input_dim=_EMBED_DIM,
            hidden_dim=_HIDDEN_DIM,
            output_dim=_EMBED_DIM,
            norm_fn=nn.BatchNorm1d,
        ),
    )
    config = {
        "_target_": "stable_worldmodel.wm.lewm.LeWM",
        "encoder": {
            "_target_": "stable_pretraining.backbone.utils.vit_hf",
            "size": "tiny",
            "patch_size": _PATCH_SIZE,
            "image_size": _IMG_SIZE,
            "pretrained": False,
            "use_mask_token": False,
            "hidden_size": _EMBED_DIM,
            "num_hidden_layers": _DEPTH,
            "num_attention_heads": _HEADS,
            "intermediate_size": _MLP_DIM,
        },
        "predictor": {
            "_target_": "stable_worldmodel.wm.lewm.module.Predictor",
            "num_frames": _HISTORY,
            "input_dim": _EMBED_DIM,
            "hidden_dim": _EMBED_DIM,
            "output_dim": _EMBED_DIM,
            "depth": _DEPTH,
            "heads": _HEADS,
            "mlp_dim": _MLP_DIM,
            "dim_head": _DIM_HEAD,
            "dropout": 0.1,
            "emb_dropout": 0.0,
        },
        "action_encoder": {
            "_target_": "stable_worldmodel.wm.lewm.module.Embedder",
            "input_dim": action_dim,
            "emb_dim": _EMBED_DIM,
        },
        "projector": {
            "_target_": "stable_worldmodel.wm.lewm.module.MLP",
            "input_dim": _EMBED_DIM,
            "output_dim": _EMBED_DIM,
            "hidden_dim": _HIDDEN_DIM,
            "norm_fn": {"_target_": "torch.nn.BatchNorm1d", "_partial_": True},
        },
        "pred_proj": {
            "_target_": "stable_worldmodel.wm.lewm.module.MLP",
            "input_dim": _EMBED_DIM,
            "output_dim": _EMBED_DIM,
            "hidden_dim": _HIDDEN_DIM,
            "norm_fn": {"_target_": "torch.nn.BatchNorm1d", "_partial_": True},
        },
    }
    hf_dir = tmp_path / "hf_lewm_pusht_shape"
    hf_dir.mkdir(parents=True, exist_ok=True)
    (hf_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    raw_weights = OrderedDict(source.state_dict())
    torch.save(raw_weights, hf_dir / "weights.pt")

    model = load_lewm_hf(local_dir=hf_dir)

    assert isinstance(model, LewmModel)
    assert model.img_size == _IMG_SIZE
    assert model.history == _HISTORY
    assert model.action_dim == action_dim
    for name in _SUBMODULE_NAMES:
        assert _params_equal(getattr(model.jepa, name), getattr(source, name))

    pixels = torch.randint(0, 256, (2, _HISTORY, 3, _IMG_SIZE, _IMG_SIZE), dtype=torch.uint8)
    latents = model.encode(pixels)
    assert latents.shape == (2, _HISTORY, _EMBED_DIM)
    assert torch.isfinite(latents).all()
    next_latent = model.predict(latents, torch.zeros(2, _HISTORY, action_dim))
    assert next_latent.shape == (2, 1, _EMBED_DIM)
    assert torch.isfinite(next_latent).all()


# ---------------------------------------------------------------------------
# Security: target allowlist, weights_only=True, strict submodules, mutation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_target", "expected_match"),
    [
        ("os.system", "os.system"),
        ("builtins.eval", "builtins.eval"),
        ("subprocess.Popen", "subprocess.Popen"),
        ("stable_worldmodel.wm.lewm.Evil", "stable_worldmodel.wm.lewm.Evil"),
        (
            "stable_worldmodel.wm.lewm.module.Evil",
            "worldmodel_dx.core.model.families.lewm.module.Evil",
        ),
    ],
)
def test_load_lewm_hf_rejects_disallowed_target_before_instantiation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_target: str, expected_match: str
) -> None:
    cfg = _hydra_hf_config()
    cfg["model"]["projector"] = {"_target_": bad_target}
    hf_dir = _write_hf_dir(tmp_path / "hf_evil", config=cfg, jepa=_build_tiny_jepa(seed=1))

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("hydra.utils.instantiate must not be called for disallowed targets")

    monkeypatch.setattr(hydra.utils, "instantiate", fail_if_called)

    with pytest.raises(ValueError, match=expected_match):
        load_lewm_hf(local_dir=hf_dir)
    assert not called


def test_load_lewm_hf_rejects_omegaconf_interpolation_without_resolving_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WMDX_TEST_SECRET_PATH", "/secret/should/never/leak")
    cfg = _hydra_hf_config()
    cfg["model"]["encoder"]["size"] = "${oc.env:WMDX_TEST_SECRET_PATH}"
    hf_dir = _write_hf_dir(tmp_path / "hf_interp", config=cfg, jepa=_build_tiny_jepa(seed=1))

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("hydra.utils.instantiate must not be called on interpolations")

    monkeypatch.setattr(hydra.utils, "instantiate", fail_if_called)

    with pytest.raises(ValueError, match="interpolation") as exc_info:
        load_lewm_hf(local_dir=hf_dir)
    assert not called
    assert "/secret/should/never/leak" not in str(exc_info.value)

    flat_cfg = _flat_hf_config(extra={"note": "${oc.env:PATH}"})
    with pytest.raises(ValueError, match="interpolation"):
        build_lewm_from_hf_config(flat_cfg)


@pytest.mark.parametrize("pretrained_val", [True, 1, "true"])
def test_load_lewm_hf_rejects_pretrained_true_on_vit_hf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pretrained_val: object
) -> None:
    cfg = _hydra_hf_config()
    cfg["model"]["encoder"]["pretrained"] = pretrained_val
    hf_dir = _write_hf_dir(
        tmp_path / f"hf_pretrained_{pretrained_val}", config=cfg, jepa=_build_tiny_jepa(seed=1)
    )

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("hydra.utils.instantiate must not be called when pretrained is truthy")

    monkeypatch.setattr(hydra.utils, "instantiate", fail_if_called)

    with pytest.raises(ValueError, match="pretrained"):
        load_lewm_hf(local_dir=hf_dir)
    assert not called


def test_load_lewm_hf_rejects_conflicting_inline_and_explicit_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_fetch(*args, **kwargs):
        raise AssertionError("fetch_hf_lewm_files must not be called on conflicting revisions")

    monkeypatch.setattr(
        "worldmodel_dx.core.model.families.lewm.loading.fetch_hf_lewm_files",
        fail_fetch,
    )

    with pytest.raises(ValueError, match="revision"):
        load_lewm_hf("quentinll/lewm-pusht@rev1", revision="rev2")
    with pytest.raises(ValueError, match="revision"):
        load_lewm_hf("hf:quentinll/lewm-pusht@rev1", revision="rev2")


def test_load_lewm_hf_always_uses_weights_only_true_and_refuses_missing_submodule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _build_tiny_jepa(seed=33)
    hf_dir = _write_hf_dir(
        tmp_path / "hf_missing_pred",
        config=_hydra_hf_config(),
        jepa=source,
        omit_submodule="predictor",
    )

    observed_weights_only: list[bool | None] = []
    real_torch_load = torch.load

    def spy_load(*args, **kwargs):
        observed_weights_only.append(kwargs.get("weights_only"))
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)

    with pytest.raises(KeyError, match="predictor"):
        load_lewm_hf(local_dir=hf_dir)

    assert observed_weights_only == [True]


def test_load_lewm_hf_rejects_mid_load_config_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf_dir = _write_hf_dir(
        tmp_path / "hf_mut_cfg",
        config=_hydra_hf_config(),
        jepa=_build_tiny_jepa(seed=4),
    )
    original_instantiate = hydra.utils.instantiate

    def instantiate_then_mutate(cfg):
        model = original_instantiate(cfg)
        cfg_path = hf_dir / "config.json"
        cfg_path.write_text(cfg_path.read_text() + " ")
        return model

    monkeypatch.setattr(hydra.utils, "instantiate", instantiate_then_mutate)

    with pytest.raises(RuntimeError, match="config.json.*changed during loading"):
        load_lewm_hf(local_dir=hf_dir)


def test_load_lewm_hf_rejects_mid_load_weights_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf_dir = _write_hf_dir(
        tmp_path / "hf_mut_w",
        config=_hydra_hf_config(),
        jepa=_build_tiny_jepa(seed=5),
    )
    real_torch_load = torch.load

    def load_then_mutate(path, *args, **kwargs):
        state = real_torch_load(path, *args, **kwargs)
        Path(path).write_bytes(Path(path).read_bytes() + b"x")
        return state

    monkeypatch.setattr(torch, "load", load_then_mutate)

    with pytest.raises(RuntimeError, match="weights.*changed during loading"):
        load_lewm_hf(local_dir=hf_dir)


# ---------------------------------------------------------------------------
# Action-scaler handling (fail-closed)
# ---------------------------------------------------------------------------


def test_load_lewm_hf_applies_validated_persisted_action_scaler(tmp_path: Path) -> None:
    cfg = _hydra_hf_config(
        extra={
            "input_norm": True,
            "action_scaler": {"method": "zscore", "mean": [0.25, -0.5], "std": [2.0, 4.0]},
        }
    )
    hf_dir = _write_hf_dir(tmp_path / "hf_scaled", config=cfg, jepa=_build_tiny_jepa(seed=6))

    model = load_lewm_hf(local_dir=hf_dir)

    assert model.action_scaler is not None
    mean, std = model.action_scaler
    assert torch.allclose(mean.cpu(), torch.tensor([[0.25, -0.5]]))
    assert torch.allclose(std.cpu(), torch.tensor([[2.0, 4.0]]))


def test_load_lewm_hf_fails_closed_when_input_norm_true_without_stats(tmp_path: Path) -> None:
    cfg = _hydra_hf_config(extra={"input_norm": True})
    hf_dir = _write_hf_dir(tmp_path / "hf_no_stats", config=cfg, jepa=_build_tiny_jepa(seed=7))

    with pytest.raises(ValueError, match="input_norm"):
        load_lewm_hf(local_dir=hf_dir)


def test_load_lewm_hf_rejects_invalid_action_scaler_width_or_nonpositive_std(
    tmp_path: Path,
) -> None:
    bad_width = _hydra_hf_config(
        extra={"action_scaler": {"method": "zscore", "mean": [0.0], "std": [1.0]}}
    )
    hf_dir_w = _write_hf_dir(tmp_path / "hf_bad_w", config=bad_width, jepa=_build_tiny_jepa(seed=8))
    with pytest.raises(ValueError, match="width"):
        load_lewm_hf(local_dir=hf_dir_w)

    bad_std = _hydra_hf_config(
        extra={"action_scaler": {"method": "zscore", "mean": [0.0, 0.0], "std": [1.0, 0.0]}}
    )
    hf_dir_s = _write_hf_dir(tmp_path / "hf_bad_s", config=bad_std, jepa=_build_tiny_jepa(seed=9))
    with pytest.raises(ValueError, match="positive std"):
        load_lewm_hf(local_dir=hf_dir_s)


def test_load_lewm_hf_accepts_explicit_action_scaler_override(tmp_path: Path) -> None:
    cfg = _hydra_hf_config(extra={"input_norm": True})
    hf_dir = _write_hf_dir(tmp_path / "hf_override", config=cfg, jepa=_build_tiny_jepa(seed=10))
    mean = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    std = torch.tensor([[1.5, 2.5]], dtype=torch.float32)

    model = load_lewm_hf(local_dir=hf_dir, action_scaler=(mean, std))

    assert model.action_scaler is not None
    assert torch.allclose(model.action_scaler[0].cpu(), mean)
    assert torch.allclose(model.action_scaler[1].cpu(), std)


@pytest.mark.parametrize(
    ("mean_val", "std_val"),
    [
        ([True, False], [1.0, 1.0]),
        ([0.0, 0.0], [1.0, True]),
    ],
)
def test_load_lewm_hf_rejects_boolean_action_scaler_elements(
    tmp_path: Path, mean_val: list[object], std_val: list[object]
) -> None:
    cfg = _hydra_hf_config(
        extra={"action_scaler": {"method": "zscore", "mean": mean_val, "std": std_val}}
    )
    hf_dir = _write_hf_dir(tmp_path / "hf_bool_scaler", config=cfg, jepa=_build_tiny_jepa(seed=12))

    with pytest.raises(ValueError, match="bool"):
        load_lewm_hf(local_dir=hf_dir)


def test_load_lewm_hf_rejects_bool_tensor_action_scaler_override(tmp_path: Path) -> None:
    hf_dir = _write_hf_dir(
        tmp_path / "hf_bool_override",
        config=_hydra_hf_config(),
        jepa=_build_tiny_jepa(seed=13),
    )
    with pytest.raises(ValueError, match="bool"):
        load_lewm_hf(
            local_dir=hf_dir,
            action_scaler=(torch.tensor([True, False]), torch.tensor([1.0, 1.0])),
        )


# ---------------------------------------------------------------------------
# Task 2.1: Runner integration, preflight, provenance, and lewm_hf_pusht config
# ---------------------------------------------------------------------------


def test_preflight_rejects_malformed_hf_ref_before_network_or_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from worldmodel_dx.core.runner.run import run_resolved
    from worldmodel_dx.core.runner.schema import parse_run

    resolve_called = False

    def fail_resolve(*args, **kwargs):
        nonlocal resolve_called
        resolve_called = True
        raise AssertionError("resolve_model must not be called for malformed hf refs")

    monkeypatch.setattr("worldmodel_dx.core.runner.run.resolve_model", fail_resolve)

    for bad_ref in ("hf:", "hf:no-slash", "hf:owner/repo@", "hf:owner/repo@a@b", "hf:../escape"):
        spec = parse_run(
            {
                "kind": "instrument",
                "name": "bad-hf-ref",
                "why": "preflight must reject malformed hf ref",
                "instrument": "dummy/latent_norm",
                "model": bad_ref,
                "dataset": "synthetic",
            }
        )
        with pytest.raises(ValueError, match="HuggingFace|hf:"):
            run_resolved(spec, outputs_root=tmp_path)
    assert not resolve_called


def test_preflight_rejects_clip_view_statically_for_hf_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from worldmodel_dx.core.runner.resolve import static_encode_modes
    from worldmodel_dx.core.runner.run import run_resolved
    from worldmodel_dx.core.runner.schema import parse_run

    assert static_encode_modes("hf:quentinll/lewm-pusht") == ("per_frame",)
    assert static_encode_modes("hf:quentinll/lewm-pusht@abc123") == ("per_frame",)

    def fail_fetch(*args, **kwargs):
        raise AssertionError("network/fetch must not run before view preflight")

    monkeypatch.setattr(
        "worldmodel_dx.core.model.families.lewm.loading.fetch_hf_lewm_files",
        fail_fetch,
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.fetch_hf_lewm_files",
        fail_fetch,
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "bad-hf-view",
            "why": "preflight must reject clip view on hf LeWM",
            "instrument": "dummy/latent_norm",
            "model": "hf:quentinll/lewm-pusht",
            "dataset": "synthetic",
            "params": {"view": {"mode": "clip"}},
        }
    )
    with pytest.raises(ValueError, match="per_frame"):
        run_resolved(spec, outputs_root=tmp_path)


def test_resolve_model_data_frameskip_is_none_for_hf_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from worldmodel_dx.core.runner.resolve import resolve_model_data_frameskip

    def fail_fetch(*args, **kwargs):
        raise AssertionError("resolve_model_data_frameskip must not fetch from Hub")

    monkeypatch.setattr(
        "worldmodel_dx.core.model.families.lewm.loading.fetch_hf_lewm_files",
        fail_fetch,
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.fetch_hf_lewm_files",
        fail_fetch,
    )
    assert resolve_model_data_frameskip("hf:quentinll/lewm-pusht", outputs_root=tmp_path) is None


def test_e2e_runner_on_local_hf_fixture_provenance_cache_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from worldmodel_dx.core.artifacts.store import ArtifactStore
    from worldmodel_dx.core.model.families.lewm.loading import resolve_local_hf_lewm_files
    from worldmodel_dx.core.runner.resolve import resolve_model
    from worldmodel_dx.core.runner.run import load_metrics, run_resolved
    from worldmodel_dx.core.runner.schema import parse_run
    from worldmodel_dx.core.runs.index import find_run

    jepa_v1 = _build_tiny_jepa(seed=101)
    hf_dir = _write_hf_dir(
        tmp_path / "hf_local_fixture",
        config=_hydra_hf_config(),
        jepa=jepa_v1,
    )
    resolved_sha = "deadbeef1234567890"

    def fake_fetch(ref, *, config_filename="config.json", weights_filename=None):
        parsed = parse_hf_model_ref(ref) if isinstance(ref, str) else ref
        return resolve_local_hf_lewm_files(
            hf_dir,
            config_filename=config_filename,
            weights_filename=weights_filename,
            repo_id=parsed.repo_id,
            requested_revision=parsed.revision,
            resolved_revision=resolved_sha,
        )

    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.fetch_hf_lewm_files", fake_fetch)

    ref = "hf:local/tiny-lewm@rev1"
    outputs_root = tmp_path / "outputs"

    # Direct resolve_model identity and provenance check
    model, identity, scaler = resolve_model(ref, outputs_root=outputs_root)
    assert isinstance(model, LewmModel)
    assert scaler is None
    assert identity["kind"] == "lewm"
    assert identity["hf"]["repo_id"] == "local/tiny-lewm"
    assert identity["hf"]["requested_revision"] == "rev1"
    assert identity["hf"]["resolved_revision"] == resolved_sha
    expected_cfg_sha = hashlib.sha256((hf_dir / "config.json").read_bytes()).hexdigest()
    expected_w_sha = hashlib.sha256((hf_dir / "weights.pt").read_bytes()).hexdigest()
    assert identity["model_config_sha256"] == expected_cfg_sha
    assert identity["checkpoint"]["sha256"] == expected_w_sha
    assert identity["normalizer"] == {"kind": "identity"}
    assert identity["preprocessing"]["normalizer_source"]["policy"] == "identity"
    assert model.resolution_provenance["repo_id"] == "local/tiny-lewm"
    assert model.resolution_provenance["resolved_revision"] == resolved_sha
    assert model.resolution_provenance["config_sha256"] == expected_cfg_sha
    assert model.resolution_provenance["weights_sha256"] == expected_w_sha

    # E2E dummy/latent_norm run
    spec_dict = {
        "kind": "instrument",
        "name": "hf-smoke-latent-norm",
        "why": "verify end-to-end HF LeWM instrument run and provenance",
        "instrument": "dummy/latent_norm",
        "model": ref,
        "dataset": "synthetic",
        "budget": {"n_windows": 4, "n_episodes": 2, "horizons": [1, 2], "seeds": 1},
    }
    record_1 = run_resolved(parse_run(spec_dict), outputs_root=outputs_root)
    assert ref in record_1.inputs
    indexed = find_run(outputs_root, record_1.run_id)
    assert indexed is not None and ref in indexed.inputs
    artifact_inputs_1 = [item for item in record_1.inputs if item.startswith("artifact:")]
    assert len(artifact_inputs_1) == 1
    artifact_hash_1 = artifact_inputs_1[0].removeprefix("artifact:")
    artifact_1 = ArtifactStore(outputs_root).get(artifact_hash_1)
    assert artifact_1 is not None
    assert artifact_1.meta["inputs"]["model"]["hf"]["resolved_revision"] == resolved_sha

    # Second identical run reuses the exact cached artifact
    record_2 = run_resolved(parse_run(spec_dict), outputs_root=outputs_root)
    artifact_inputs_2 = [item for item in record_2.inputs if item.startswith("artifact:")]
    assert artifact_inputs_2 == artifact_inputs_1

    # Also run prediction/one_step E2E (exercises Predicts capability)
    pred_record = run_resolved(
        parse_run(
            {
                "kind": "instrument",
                "name": "hf-smoke-one-step",
                "why": "verify Predicts capability on HF LeWM",
                "instrument": "prediction/one_step",
                "model": ref,
                "dataset": "synthetic",
                "budget": {"n_windows": 4, "n_episodes": 2, "horizons": [1, 2], "seeds": 1},
            }
        ),
        outputs_root=outputs_root,
    )
    assert ref in pred_record.inputs
    pred_metrics = load_metrics(pred_record.run_id, outputs_root=outputs_root)
    assert "prediction/one_step" in pred_metrics
    assert "skipped" not in pred_metrics["prediction/one_step"]

    # Mutate weights -> must invalidate cache and produce a distinct artifact hash
    jepa_v2 = _build_tiny_jepa(seed=202)
    _write_hf_dir(hf_dir, config=_hydra_hf_config(), jepa=jepa_v2)
    record_3 = run_resolved(parse_run(spec_dict), outputs_root=outputs_root)
    artifact_inputs_3 = [item for item in record_3.inputs if item.startswith("artifact:")]
    assert artifact_inputs_3 != artifact_inputs_1


def test_resolve_model_persisted_zscore_hf_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from worldmodel_dx.core.model.families.lewm.loading import resolve_local_hf_lewm_files
    from worldmodel_dx.core.runner.resolve import resolve_model

    cfg = _hydra_hf_config(
        extra={
            "input_norm": True,
            "action_scaler": {"method": "zscore", "mean": [0.25, -0.5], "std": [2.0, 4.0]},
        }
    )
    hf_dir = _write_hf_dir(
        tmp_path / "hf_zscore_fixture",
        config=cfg,
        jepa=_build_tiny_jepa(seed=102),
    )

    def fake_fetch(ref, *, config_filename="config.json", weights_filename=None):
        parsed = parse_hf_model_ref(ref) if isinstance(ref, str) else ref
        return resolve_local_hf_lewm_files(
            hf_dir,
            config_filename=config_filename,
            weights_filename=weights_filename,
            repo_id=parsed.repo_id,
            requested_revision=parsed.revision,
            resolved_revision="deadbeef9999",
        )

    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.fetch_hf_lewm_files", fake_fetch)

    model, identity, scaler = resolve_model(
        "hf:local/scaled-lewm@rev1",
        outputs_root=tmp_path / "outputs",
    )
    assert isinstance(model, LewmModel)
    assert scaler is not None
    assert identity["normalizer"]["kind"] == "zscore"
    assert identity["preprocessing"]["input_norm"] is True
    assert identity["preprocessing"]["normalizer_source"] == {
        "policy": "persisted",
        "source": "hf:config.json",
    }


def test_hydra_composes_lewm_hf_pusht_model_config() -> None:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    configs_dir = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(configs_dir), version_base=None):
        cfg = compose(config_name="run", overrides=["model=lewm_hf_pusht", "why=test"])
    mapping = OmegaConf.to_container(cfg, resolve=True)
    assert mapping["model"] == "hf:quentinll/lewm-pusht"
    assert mapping["why"] == "test"
