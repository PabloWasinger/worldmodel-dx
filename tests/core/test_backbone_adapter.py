"""Tests for `core/model/backbones/` (backbone-adapter tasks 3.1, 3.2) and its
`core/runner/resolve.py` references (task 4.1).

Task 3.1 covers `specs/backbone-adapter/spec.md`'s "Recipes are validated before any model is
built", "Encoding shape and pooling", "Sub-block sites decompose the residual stream", and the
second scenario of "Readable-only sites cannot be steered" -- all against
`configs/backbone/vit_tiny.yaml`, built directly through `BackboneAdapter` with
`torch.manual_seed(0)`.

Task 3.2 covers "The site map derives from the recipe": `static_site_map` equals a built
adapter's own `sites()`, is buildable without weights on disk, and returns `None` for a
non-backbone reference.

Task 4.1 covers "Backbone references and identity" and the third scenario of "Recipes are
validated before any model is built": `resolve_model("backbone:<name>", ...)` and
`resolve_model("random:<seed>@backbone:<name>", ...)`, through `WMDX_CONFIGS_ROOT`.

Each test names the spec.md scenario or failure mode it covers.
"""

from __future__ import annotations

import copy
import json

import pytest
import torch
from pydantic import ValidationError

from worldmodel_dx.core.artifacts.identity import artifact_id
from worldmodel_dx.core.model.backbones import BackboneAdapter, load_recipe, static_site_map
from worldmodel_dx.core.model.protocol import capabilities_of
from worldmodel_dx.core.model.sites import capture_sites, steer_sites
from worldmodel_dx.core.runner.resolve import resolve_model, resolve_model_data_frameskip

_RECIPE_NAME = "vit_tiny"


def _adapter(*, seed: int = 0) -> BackboneAdapter:
    torch.manual_seed(seed)
    recipe = load_recipe(_RECIPE_NAME)
    return BackboneAdapter(recipe)


def _frames(*, batch: int = 2, frames: int = 3, size: int = 32) -> torch.Tensor:
    return torch.randint(0, 256, (batch, frames, 3, size, size), dtype=torch.uint8)


def _recipe_dict(**overrides: object) -> dict:
    """A `vit_tiny`-shaped recipe dict, so a scenario can mutate one field."""
    base = {
        "name": "vit_tiny",
        "architecture": {
            "skeleton": "hf_vit",
            "config": {
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "intermediate_size": 64,
                "image_size": 32,
                "patch_size": 8,
                "num_channels": 3,
            },
        },
        "tokens": {"prefix": 1, "cls": True},
        "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "encode": {"pool": "cls"},
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Recipes are validated before any model is built
# ---------------------------------------------------------------------------


def test_unknown_key_is_rejected(tmp_path):
    raw = _recipe_dict()
    raw["bogus_field"] = 1
    (tmp_path / "backbone").mkdir()
    (tmp_path / "backbone" / "bad.yaml").write_text(_dump(raw))

    with pytest.raises(ValidationError, match="bogus_field"):
        load_recipe("bad", configs_root=tmp_path)


def test_pool_cls_without_cls_token_is_rejected(tmp_path):
    raw = _recipe_dict(tokens={"prefix": 0, "cls": False})
    _write(tmp_path, "bad", raw)

    with pytest.raises(ValidationError, match="encode.pool"):
        load_recipe("bad", configs_root=tmp_path)


def test_declared_tokens_disagree_with_architecture(tmp_path):
    # hf_vit always produces one CLS token; declaring none should fail naming `tokens`.
    raw = _recipe_dict(tokens={"prefix": 0, "cls": False}, encode={"pool": "mean_patches"})
    _write(tmp_path, "bad", raw)

    with pytest.raises(ValueError, match="tokens"):
        load_recipe("bad", configs_root=tmp_path)


# ---------------------------------------------------------------------------
# Encoding shape and pooling
# ---------------------------------------------------------------------------


def test_cls_pooling_matches_captured_norm_token_zero():
    adapter = _adapter()
    pixels = _frames()

    with capture_sites(adapter, ["encoder.norm"]) as acts:
        latents = adapter.encode(pixels)

    norm = acts["encoder.norm"]
    assert latents.shape == (2, 3, 32)
    assert torch.allclose(latents.reshape(-1, 32), norm[:, 0, :], atol=1e-5)


def test_mean_pooling_skips_the_prefix(tmp_path):
    raw = _recipe_dict(encode={"pool": "mean_patches"})
    _write(tmp_path, "vit_tiny", raw)
    torch.manual_seed(0)
    recipe = load_recipe("vit_tiny", configs_root=tmp_path)
    adapter = BackboneAdapter(recipe)
    pixels = _frames()

    with capture_sites(adapter, ["encoder.norm"]) as acts:
        latents = adapter.encode(pixels)

    norm = acts["encoder.norm"]
    assert torch.allclose(latents.reshape(-1, 32), norm[:, 1:, :].mean(dim=1), atol=1e-5)


# ---------------------------------------------------------------------------
# Sub-block sites decompose the residual stream
# ---------------------------------------------------------------------------


def test_residual_decomposition_holds_at_every_block():
    adapter = _adapter()
    pixels = _frames()
    names = [
        "encoder.embed",
        "encoder.norm",
        "encoder.blocks.0.resid_post",
        "encoder.blocks.0.attn_out",
        "encoder.blocks.0.mlp_out",
        "encoder.blocks.0.resid_mid",
        "encoder.blocks.1.resid_post",
        "encoder.blocks.1.attn_out",
        "encoder.blocks.1.mlp_out",
        "encoder.blocks.1.resid_mid",
    ]

    with capture_sites(adapter, names) as acts, torch.no_grad():
        adapter.encode(pixels)

    resid_pre_0 = acts["encoder.embed"]
    assert torch.allclose(
        acts["encoder.blocks.0.resid_mid"],
        resid_pre_0 + acts["encoder.blocks.0.attn_out"],
        atol=1e-5,
    )
    assert torch.allclose(
        acts["encoder.blocks.0.resid_post"],
        resid_pre_0 + acts["encoder.blocks.0.attn_out"] + acts["encoder.blocks.0.mlp_out"],
        atol=1e-5,
    )

    resid_pre_1 = acts["encoder.blocks.0.resid_post"]
    assert torch.allclose(
        acts["encoder.blocks.1.resid_mid"],
        resid_pre_1 + acts["encoder.blocks.1.attn_out"],
        atol=1e-5,
    )
    assert torch.allclose(
        acts["encoder.blocks.1.resid_post"],
        resid_pre_1 + acts["encoder.blocks.1.attn_out"] + acts["encoder.blocks.1.mlp_out"],
        atol=1e-5,
    )


def test_capabilities_are_encodes_and_hookable_only():
    adapter = _adapter()
    assert capabilities_of(adapter) == {"Encodes", "Hookable"}


# ---------------------------------------------------------------------------
# Readable-only sites cannot be steered (second scenario: steering attn_out moves resid_mid)
# ---------------------------------------------------------------------------


def test_steering_attn_out_moves_resid_mid_by_exactly_v():
    adapter = _adapter()
    pixels = _frames()
    v = torch.randn(32)

    with capture_sites(adapter, ["encoder.blocks.0.resid_mid"]) as acts, torch.no_grad():
        adapter.encode(pixels)
    unsteered = acts["encoder.blocks.0.resid_mid"].clone()

    with (
        steer_sites(adapter, {"encoder.blocks.0.attn_out": lambda x: x + v}),
        capture_sites(adapter, ["encoder.blocks.0.resid_mid"]) as acts,
        torch.no_grad(),
    ):
        adapter.encode(pixels)
    steered = acts["encoder.blocks.0.resid_mid"]

    assert torch.allclose(steered, unsteered + v, atol=1e-5)


def test_steering_resid_mid_is_rejected_before_any_hook():
    adapter = _adapter()
    with pytest.raises(ValueError, match="encoder.blocks.0.resid_mid"):
        with steer_sites(adapter, {"encoder.blocks.0.resid_mid": lambda x: x}):
            adapter.encode(_frames())


# ---------------------------------------------------------------------------
# Determinism and purity
# ---------------------------------------------------------------------------


def test_encode_dtype_is_float32():
    adapter = _adapter()
    latents = adapter.encode(_frames())
    assert latents.dtype == torch.float32


def test_repeated_encode_is_bitwise_equal():
    adapter = _adapter()
    pixels = _frames()
    first = adapter.encode(pixels)
    second = adapter.encode(pixels)
    assert torch.equal(first, second)


def test_forward_pass_does_not_change_the_state_dict():
    adapter = _adapter()
    before = copy.deepcopy(adapter.state_dict())
    adapter.encode(_frames())
    after = adapter.state_dict()

    assert before.keys() == after.keys()
    for key in before:
        assert torch.equal(before[key], after[key]), key


# ---------------------------------------------------------------------------
# The site map derives from the recipe (task 3.2)
# ---------------------------------------------------------------------------


def test_static_site_map_equals_built_adapter_sites():
    adapter = _adapter()
    assert static_site_map(f"random:0@backbone:{_RECIPE_NAME}") == adapter.sites()
    assert static_site_map(f"backbone:{_RECIPE_NAME}") == adapter.sites()


def test_static_site_map_does_not_require_weights_on_disk(tmp_path):
    raw = _recipe_dict(weights={"local": str(tmp_path / "does_not_exist")})
    _write(tmp_path, "vit_tiny", raw)

    site_map = static_site_map(f"backbone:{_RECIPE_NAME}", configs_root=tmp_path)

    torch.manual_seed(0)
    recipe = load_recipe(_RECIPE_NAME, configs_root=tmp_path)
    adapter = BackboneAdapter(recipe)
    assert site_map == adapter.sites()
    assert not (tmp_path / "does_not_exist").exists()


@pytest.mark.parametrize("model_ref", ["run:x", "synthetic:layered"])
def test_static_site_map_is_none_for_non_backbone_references(model_ref):
    assert static_site_map(model_ref) is None


# ---------------------------------------------------------------------------
# Backbone references and identity (task 4.1)
# ---------------------------------------------------------------------------
#
# `resolve_model` reads `configs_root/backbone/<name>.yaml` through `WMDX_CONFIGS_ROOT`
# (design.md decision 7), so every scenario here sets that environment variable to a
# `tmp_path` it controls rather than touching the repository's own `configs/backbone/`.


def test_backbone_without_weights_suggests_the_random_encoder(tmp_path, monkeypatch):
    """spec.md "No weights to load": `backbone:vit_tiny` (the repository's own recipe, which
    declares no weights) fails suggesting `random:<seed>@backbone:vit_tiny` instead of
    silently building a randomly initialized model."""
    with pytest.raises(ValueError, match=f"random:<seed>@backbone:{_RECIPE_NAME}"):
        resolve_model(f"backbone:{_RECIPE_NAME}", outputs_root=tmp_path)


def test_unknown_backbone_recipe_lists_the_available_ones(tmp_path, monkeypatch):
    """Failure mode: "an unknown recipe fails without listing the available ones"."""
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    _write(tmp_path, _RECIPE_NAME, _recipe_dict())

    with pytest.raises(ValueError, match=_RECIPE_NAME):
        resolve_model("backbone:does_not_exist", outputs_root=tmp_path)


def test_seeded_construction_is_reproducible_and_seed_sensitive(tmp_path, monkeypatch):
    """spec.md "Seeded construction": two resolutions of one seed give bitwise equal latents
    and equal identities; a different seed differs from both."""
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    _write(tmp_path, _RECIPE_NAME, _recipe_dict())
    pixels = _frames()

    model_a, identity_a, _ = resolve_model(
        f"random:0@backbone:{_RECIPE_NAME}", outputs_root=tmp_path
    )
    model_b, identity_b, _ = resolve_model(
        f"random:0@backbone:{_RECIPE_NAME}", outputs_root=tmp_path
    )
    model_c, identity_c, _ = resolve_model(
        f"random:1@backbone:{_RECIPE_NAME}", outputs_root=tmp_path
    )

    with torch.no_grad():
        latents_a = model_a.encode(pixels)
        latents_b = model_b.encode(pixels)
        latents_c = model_c.encode(pixels)

    assert torch.equal(latents_a, latents_b)
    assert identity_a == identity_b
    assert identity_a["initialization"] == {"seed": 0, "algorithm": "torch.manual_seed"}
    assert not torch.equal(latents_a, latents_c)
    assert identity_a != identity_c


def _write_pretrained_backbone_weights(tmp_path, config: dict) -> object:
    """Save a tiny `ViTModel` built from `config` with `save_pretrained` -- a local weights
    directory shaped exactly like a real checkpoint (tasks.md task 4.1)."""
    from transformers import ViTConfig, ViTModel

    torch.manual_seed(0)
    model = ViTModel(ViTConfig(**config), add_pooling_layer=False)
    weights_dir = tmp_path / "weights"
    model.save_pretrained(weights_dir)
    return weights_dir


def test_weight_bytes_enter_identity(tmp_path, monkeypatch):
    """spec.md "Weight bytes enter identity": flipping one byte of a weight file changes the
    model identity, and therefore the artifact id anything hashed from it would get."""
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    config = _recipe_dict()["architecture"]["config"]
    weights_dir = _write_pretrained_backbone_weights(tmp_path, config)
    _write(tmp_path, _RECIPE_NAME, _recipe_dict(weights={"local": str(weights_dir)}))

    _model_a, identity_a, _ = resolve_model(f"backbone:{_RECIPE_NAME}", outputs_root=tmp_path)

    weight_file = next(weights_dir.glob("*.safetensors"), None) or next(weights_dir.glob("*.bin"))
    corrupted = bytearray(weight_file.read_bytes())
    corrupted[-1] ^= 0xFF  # a tensor-data byte, not the safetensors header
    weight_file.write_bytes(bytes(corrupted))

    _model_b, identity_b, _ = resolve_model(f"backbone:{_RECIPE_NAME}", outputs_root=tmp_path)

    assert identity_a != identity_b
    hash_a = artifact_id("backbone-identity-test", 0, {"model": identity_a})
    hash_b = artifact_id("backbone-identity-test", 0, {"model": identity_b})
    assert hash_a != hash_b


def test_weights_disagreeing_with_the_architecture_are_rejected(tmp_path, monkeypatch):
    """spec.md "Weights disagree with the architecture": a local `config.json` whose hidden
    size differs from the declared one fails naming that key, and no weights are loaded."""
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    config = _recipe_dict()["architecture"]["config"]
    weights_dir = _write_pretrained_backbone_weights(tmp_path, config)
    config_path = weights_dir / "config.json"
    saved = json.loads(config_path.read_text())
    saved["hidden_size"] = saved["hidden_size"] + 8
    config_path.write_text(json.dumps(saved))
    _write(tmp_path, _RECIPE_NAME, _recipe_dict(weights={"local": str(weights_dir)}))

    with pytest.raises(ValueError, match="hidden_size"):
        resolve_model(f"backbone:{_RECIPE_NAME}", outputs_root=tmp_path)


def test_resolve_model_data_frameskip_is_none_for_backbone_references(tmp_path):
    """Failure mode: "resolve_model_data_frameskip raises on a backbone reference" -- a
    backbone names no training composition to follow, the same as `synthetic:`/`random:@run:`
    references."""
    assert resolve_model_data_frameskip(f"backbone:{_RECIPE_NAME}", outputs_root=tmp_path) is None
    assert (
        resolve_model_data_frameskip(f"random:0@backbone:{_RECIPE_NAME}", outputs_root=tmp_path)
        is None
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dump(raw: dict) -> str:
    import yaml

    return yaml.safe_dump(raw)


def _write(tmp_path, name: str, raw: dict) -> None:
    backbone_dir = tmp_path / "backbone"
    backbone_dir.mkdir(exist_ok=True)
    (backbone_dir / f"{name}.yaml").write_text(_dump(raw))
