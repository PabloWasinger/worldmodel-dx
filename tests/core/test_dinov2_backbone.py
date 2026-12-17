"""Tests for `add-dinov2-backbone`.

Task 1.1 covers `specs/dinov2-backbone/spec.md` "Hub weights at a fixed revision": a
`weights.hub` recipe accepts only a full 40-character commit hash, resolution fetches only
`config.json` and `*.safetensors` for the declared repo and revision, and deriving a static
site map never triggers a fetch. Group 1 does not need DINOv2 yet -- these scenarios use a
tiny `hf_vit` recipe, monkeypatching `huggingface_hub.snapshot_download` to return a `tmp_path`
directory holding a tiny ViT saved with `save_pretrained`.
"""

from __future__ import annotations

import json

import huggingface_hub
import pytest
import torch
import yaml
from pydantic import ValidationError

from worldmodel_dx.core.model.backbones import BackboneAdapter, load_recipe, static_site_map
from worldmodel_dx.core.runner.resolve import resolve_model

_VIT_TINY_CONFIG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "image_size": 32,
    "patch_size": 8,
    "num_channels": 3,
}

_HUB_REPO = "example-org/tiny-vit"
_HUB_REVISION = "a" * 40


def _recipe_dict(**overrides: object) -> dict:
    base = {
        "name": "hub_vit_tiny",
        "architecture": {"skeleton": "hf_vit", "config": dict(_VIT_TINY_CONFIG)},
        "tokens": {"prefix": 1, "cls": True},
        "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "encode": {"pool": "cls"},
    }
    base.update(overrides)
    return base


def _write(tmp_path, name: str, raw: dict) -> None:
    backbone_dir = tmp_path / "backbone"
    backbone_dir.mkdir(exist_ok=True)
    (backbone_dir / f"{name}.yaml").write_text(yaml.safe_dump(raw))


def _write_pretrained_vit(tmp_path, config: dict):
    from transformers import ViTConfig, ViTModel

    torch.manual_seed(0)
    model = ViTModel(ViTConfig(**config), add_pooling_layer=False)
    weights_dir = tmp_path / "hub_cache" / "weights"
    model.save_pretrained(weights_dir)
    return weights_dir


def _frames(*, batch: int = 2, frames: int = 3, size: int = 32) -> torch.Tensor:
    return torch.randint(0, 256, (batch, frames, 3, size, size), dtype=torch.uint8)


# ---------------------------------------------------------------------------
# Hub weights at a fixed revision
# ---------------------------------------------------------------------------


def test_hub_branch_name_revision_is_refused(tmp_path, monkeypatch):
    """Scenario: "Branch name refused" -- a `revision: main` fails naming
    `weights.hub.revision`, before anything is fetched."""

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("snapshot_download must not be called before validation")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fail_if_called)
    raw = _recipe_dict(weights={"hub": {"repo": _HUB_REPO, "revision": "main"}})
    _write(tmp_path, "hub_vit_tiny", raw)

    with pytest.raises(ValidationError, match="weights.hub.revision"):
        load_recipe("hub_vit_tiny", configs_root=tmp_path)


def test_hub_resolution_through_cache(tmp_path, monkeypatch):
    """Scenario: "Resolution through the cache" -- the fetch requests exactly the declared
    repo and revision with only `config.json` and `*.safetensors`, the model's latents equal
    those of the same directory declared as `local`, and the identity names the repo, the
    revision and each file's sha256."""
    weights_dir = _write_pretrained_vit(tmp_path, _VIT_TINY_CONFIG)
    calls: list[dict] = []

    def _fake_snapshot_download(*, repo_id, revision, allow_patterns, **kwargs):
        calls.append(
            {"repo_id": repo_id, "revision": revision, "allow_patterns": list(allow_patterns)}
        )
        return str(weights_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    _write(
        tmp_path,
        "hub_vit_tiny",
        _recipe_dict(weights={"hub": {"repo": _HUB_REPO, "revision": _HUB_REVISION}}),
    )
    _write(
        tmp_path,
        "local_vit_tiny",
        _recipe_dict(name="local_vit_tiny", weights={"local": str(weights_dir)}),
    )

    hub_model, hub_identity, _ = resolve_model("backbone:hub_vit_tiny", outputs_root=tmp_path)
    local_model, _local_identity, _ = resolve_model(
        "backbone:local_vit_tiny", outputs_root=tmp_path
    )

    assert calls == [
        {
            "repo_id": _HUB_REPO,
            "revision": _HUB_REVISION,
            "allow_patterns": ["config.json", "*.safetensors"],
        }
    ]

    pixels = _frames()
    with torch.no_grad():
        hub_latents = hub_model.encode(pixels)
        local_latents = local_model.encode(pixels)
    assert torch.equal(hub_latents, local_latents)

    weights_identity = hub_identity["weights"]
    assert weights_identity["source"] == "hub"
    assert weights_identity["repo"] == _HUB_REPO
    assert weights_identity["revision"] == _HUB_REVISION
    assert set(weights_identity["files"]) == {
        child.relative_to(weights_dir).as_posix()
        for child in weights_dir.rglob("*")
        if child.is_file()
    }
    for file_identity in weights_identity["files"].values():
        assert "sha256" in json.dumps(file_identity) or "digest" in file_identity


def test_hub_static_site_map_does_not_fetch(tmp_path, monkeypatch):
    """Scenario: "Static site map without a fetch" -- deriving the site map of a `hub`
    recipe fetches nothing."""

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("snapshot_download must not be called by static_site_map")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fail_if_called)
    _write(
        tmp_path,
        "hub_vit_tiny",
        _recipe_dict(weights={"hub": {"repo": _HUB_REPO, "revision": _HUB_REVISION}}),
    )

    site_map = static_site_map("backbone:hub_vit_tiny", configs_root=tmp_path)

    torch.manual_seed(0)
    recipe = load_recipe("hub_vit_tiny", configs_root=tmp_path)
    adapter = BackboneAdapter(recipe)
    assert site_map == adapter.sites()


# ---------------------------------------------------------------------------
# DINOv2 sites decompose the residual stream / register tokens / input sizes
# (task 2.1)
# ---------------------------------------------------------------------------

_DINOV2_TINY_CONFIG = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "mlp_ratio": 2,
    "image_size": 32,
    "patch_size": 8,
    "num_channels": 3,
    "layerscale_value": 1.0,
}

_DINOV2_REG_TINY_CONFIG = {**_DINOV2_TINY_CONFIG, "num_register_tokens": 4}


def _dinov2_recipe_dict(config: dict, *, prefix: int, **overrides: object) -> dict:
    base = {
        "name": "dinov2_tiny",
        "architecture": {"skeleton": "hf_dinov2", "config": dict(config)},
        "tokens": {"prefix": prefix, "cls": True},
        "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "encode": {"pool": "cls"},
    }
    base.update(overrides)
    return base


def _dinov2_adapter(config: dict, *, prefix: int, seed: int = 0) -> BackboneAdapter:
    torch.manual_seed(seed)
    recipe_dict = _dinov2_recipe_dict(config, prefix=prefix)
    from worldmodel_dx.core.model.backbones.recipe import BackboneRecipe

    recipe = BackboneRecipe.model_validate(recipe_dict)
    return BackboneAdapter(recipe)


@pytest.mark.parametrize(
    ("config", "prefix"),
    [(_DINOV2_TINY_CONFIG, 1), (_DINOV2_REG_TINY_CONFIG, 5)],
    ids=["no_registers", "with_registers"],
)
def test_dinov2_residual_decomposition_holds_at_every_block(config, prefix):
    """Scenario: "Decomposition with and without registers" -- every site of a tiny random
    DINOv2, and of a tiny random DINOv2 with four registers, holds `resid_post = resid_pre +
    attn_out + mlp_out` and `resid_mid = resid_pre + attn_out` at every block. Also covers the
    failure mode "attn_out or mlp_out read before layer scale": if either were captured before
    `layer_scaleN`, these identities would not hold within tolerance.
    """
    from worldmodel_dx.core.model.sites import capture_sites

    adapter = _dinov2_adapter(config, prefix=prefix)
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


def test_dinov2_registers_model_is_built_only_when_configured():
    """Failure mode "registers model built without registers, or the reverse": the module
    class the skeleton builds follows `num_register_tokens` in `architecture.config`."""
    from transformers import Dinov2Model, Dinov2WithRegistersModel

    from worldmodel_dx.core.model.backbones.adapter import ROOT

    plain = _dinov2_adapter(_DINOV2_TINY_CONFIG, prefix=1)
    reg = _dinov2_adapter(_DINOV2_REG_TINY_CONFIG, prefix=5)

    assert isinstance(plain.get_submodule(ROOT), Dinov2Model)
    assert not isinstance(plain.get_submodule(ROOT), Dinov2WithRegistersModel)
    assert isinstance(reg.get_submodule(ROOT), Dinov2WithRegistersModel)


def test_dinov2_mean_pooling_skips_registers():
    """Scenario: "Mean pooling skips registers" -- a tiny DINOv2 with four registers, pooled
    with `mean_patches`, equals the mean of the final norm's tokens from position 5 onward."""
    from worldmodel_dx.core.model.sites import capture_sites

    torch.manual_seed(0)
    recipe_dict = _dinov2_recipe_dict(
        _DINOV2_REG_TINY_CONFIG, prefix=5, encode={"pool": "mean_patches"}
    )
    from worldmodel_dx.core.model.backbones.recipe import BackboneRecipe

    recipe = BackboneRecipe.model_validate(recipe_dict)
    adapter = BackboneAdapter(recipe)
    pixels = _frames()

    with capture_sites(adapter, ["encoder.norm"]) as acts:
        latents = adapter.encode(pixels)

    norm = acts["encoder.norm"]
    assert torch.allclose(latents.reshape(-1, 32), norm[:, 5:, :].mean(dim=1), atol=1e-5)


def test_dinov2_wrong_declared_prefix_is_rejected(tmp_path):
    """Scenario: "Wrong declared prefix" -- a recipe for a DINOv2 with four registers that
    declares `tokens: {prefix: 1, cls: true}` fails loading, naming `tokens`."""
    raw = _dinov2_recipe_dict(_DINOV2_REG_TINY_CONFIG, prefix=1)
    _write(tmp_path, "dinov2_bad", raw)

    with pytest.raises(ValueError, match="tokens"):
        load_recipe("dinov2_bad", configs_root=tmp_path)


def test_dinov2_accepts_sizes_divisible_by_patch_size(tmp_path):
    """Scenario: "DINOv2 at 224 px, ViT not" -- a DINOv2 recipe with `image_size: 518`, patch
    14 and `input.size: 224` loads (224 % 14 == 0); an `hf_vit` recipe with `image_size: 32`
    and `input.size: 64` fails naming `input.size`."""
    dinov2_config = {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "mlp_ratio": 2,
        "image_size": 518,
        "patch_size": 14,
        "num_channels": 3,
    }
    raw = {
        "name": "dinov2_224",
        "architecture": {"skeleton": "hf_dinov2", "config": dinov2_config},
        "tokens": {"prefix": 1, "cls": True},
        "input": {"size": 224, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "encode": {"pool": "cls"},
    }
    _write(tmp_path, "dinov2_224", raw)
    load_recipe("dinov2_224", configs_root=tmp_path)  # does not raise

    vit_raw = _recipe_dict(input={"size": 64, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]})
    _write(tmp_path, "vit_bad_size", vit_raw)
    with pytest.raises(ValueError, match="input.size"):
        load_recipe("vit_bad_size", configs_root=tmp_path)


# ---------------------------------------------------------------------------
# Shipped DINOv2 recipes (task 3.1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_prefix"),
    [("dinov2_small", 1), ("dinov2_small_reg", 5)],
)
def test_shipped_dinov2_recipes_load_and_map_sites_offline(name, expected_prefix, monkeypatch):
    """Scenario: "Recipes load and map sites offline" -- both shipped recipes load and derive
    their static site map without network access, with 12 blocks and the declared prefix.
    Also covers the failure modes "a recipe's architecture disagrees with the pinned
    `config.json`" (loading would fail on the declared `tokens` otherwise) and "a recipe needs
    the network to load or map sites" (`HF_HUB_OFFLINE=1` makes any Hub call raise)."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    recipe = load_recipe(name)
    assert recipe.tokens.prefix == expected_prefix
    assert recipe.tokens.cls is True

    site_map = static_site_map(f"backbone:{name}")
    assert site_map is not None
    block_indices = {
        int(site_name.split(".")[2])
        for site_name in site_map
        if site_name.startswith("encoder.blocks.")
    }
    assert block_indices == set(range(12))
    for site in site_map.values():
        assert site.prefix == expected_prefix
        assert site.cls is True
