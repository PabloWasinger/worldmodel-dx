"""Tests for `add-vjepa2-backbone` task 1.1: multi-mode skeletons as a general contract
(`specs/vjepa2-backbone/spec.md` "Skeletons declare their modes", design.md decisions 1 to 3).

`test_vit_and_dinov2_stay_per_frame_and_site_maps_unchanged` covers scenario "ViT backbones
stay per-frame": `vit_tiny` and `dinov2_small` declare only `per_frame`, with `frame_tokens`
sites unchanged by this change.

The rest build a small clip-capable test-double skeleton (`_TEST_CLIP_SKELETON`), registered
only inside this module and monkeypatched into `SKELETONS` for the duration of each test --
`hf_vjepa2` itself arrives in task 2.1. `test_static_and_runtime_agree_...` covers scenario
"Static and runtime agree". The remaining tests cover this task's other named failure modes:
`clip` pooling mixing slots or including prefix tokens in `mean_patches` (design.md decision
2), and a window length a mode cannot take reaching model loading (design.md decision 3, the
"preflight window check").
"""

from __future__ import annotations

import pytest
import torch
import yaml

from worldmodel_dx.core.model.backbones import BackboneAdapter, load_recipe, static_site_map
from worldmodel_dx.core.model.backbones.recipe import BackboneRecipe
from worldmodel_dx.core.model.backbones.skeletons import SKELETONS, Skeleton, _Role
from worldmodel_dx.core.model.sites import capture_sites
from worldmodel_dx.core.runner.preflight import validate_view_declaration
from worldmodel_dx.core.runner.resolve import static_encode_modes

# ---------------------------------------------------------------------------
# "ViT backbones stay per-frame" (spec.md, task 1.1)
# ---------------------------------------------------------------------------


def test_vit_and_dinov2_stay_per_frame_and_site_maps_unchanged(monkeypatch) -> None:
    """Scenario "ViT backbones stay per-frame": `vit_tiny` and `dinov2_small` declare only
    `per_frame`, both statically and from the built adapter, and every site keeps the
    `frame_tokens` layout with no `slot_tokens` -- the same site maps as before this change.
    Building either adapter needs no network access: `BackboneAdapter` builds a skeleton's
    architecture from `architecture.config` alone, never loading weights."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for name in ("vit_tiny", "dinov2_small"):
        torch.manual_seed(0)
        recipe = load_recipe(name)
        adapter = BackboneAdapter(recipe)
        assert adapter.encode_modes == ("per_frame",)

        static_map = static_site_map(f"backbone:{name}")
        assert static_map == adapter.sites()
        assert static_map == adapter.sites("per_frame")
        for site in static_map.values():
            assert site.layout == "frame_tokens"
            assert site.slot_tokens is None


# ---------------------------------------------------------------------------
# A clip-capable test-double skeleton, registered only inside this test module
# ---------------------------------------------------------------------------
#
# Stands in for `hf_vjepa2` (task 2.1) for the general multi-mode contract this task adds:
# `per_frame` treats each frame alone; `clip` pools each tubelet's own frames together before
# tokenizing jointly, so slot `s`'s patch tokens depend only on frames
# `s*tubelet .. s*tubelet + tubelet - 1`. `norm`'s own output is `(clip token, patch tokens)`
# in both modes -- the clip token is the mean of the frame's/slot's own patch tokens -- so
# `tokens.prefix=1, tokens.cls=True` holds for either mode (`Skeleton.tokens` never varies by
# mode, design.md decision 1).


class _ClipDoubleModule(torch.nn.Module):
    def __init__(self, hidden: int, patch: int, image_size: int, tubelet: int) -> None:
        super().__init__()
        self.patch_embed = torch.nn.Conv2d(3, hidden, kernel_size=patch, stride=patch)
        self.norm = torch.nn.LayerNorm(hidden)
        self.tubelet = tubelet
        self.num_patches = (image_size // patch) ** 2

    def _patch_tokens(self, pixels: torch.Tensor) -> torch.Tensor:
        # (N, C, H, W) -> (N, P, D)
        return self.patch_embed(pixels).flatten(2).transpose(1, 2)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.dim() == 5:
            batch, frames, channels, height, width = pixels.shape
            flat = pixels.reshape(batch * frames, channels, height, width)
            tokens = self._patch_tokens(flat)
            hidden = tokens.shape[-1]
            tokens = tokens.reshape(batch, frames, self.num_patches, hidden)
            n_slots = frames // self.tubelet
            tokens = tokens.reshape(batch, n_slots, self.tubelet, self.num_patches, hidden)
            tokens = tokens.mean(dim=2).reshape(batch, n_slots * self.num_patches, hidden)
            clip_token = tokens.mean(dim=1, keepdim=True)
            return self.norm(torch.cat([clip_token, tokens], dim=1))
        tokens = self._patch_tokens(pixels)
        cls_token = tokens.mean(dim=1, keepdim=True)
        return self.norm(torch.cat([cls_token, tokens], dim=1))


def _test_build(config: dict) -> torch.nn.Module:
    return _ClipDoubleModule(
        hidden=config["hidden_size"],
        patch=config["patch_size"],
        image_size=config["image_size"],
        tubelet=config["tubelet_size"],
    )


def _test_forward(module: torch.nn.Module, pixels: torch.Tensor) -> None:
    module(pixels)


def _test_tokens(config: dict) -> tuple[int, bool]:
    return (1, True)


def _test_n_blocks(config: dict) -> int:
    return 0


def _test_accepts_size(config: dict, size: int) -> str | None:
    patch = config["patch_size"]
    if size % patch != 0:
        return (
            f"input.size must be divisible by architecture.config.patch_size ({patch}), got {size}"
        )
    return None


def _test_prepare(pixels: torch.Tensor, mode: str) -> torch.Tensor:
    batch, frames = pixels.shape[:2]
    if mode == "per_frame":
        return pixels.reshape(batch * frames, *pixels.shape[2:])
    if mode == "clip":
        return pixels
    raise NotImplementedError(f"prepare for mode {mode!r} is not implemented")


def _test_slot_frames(config: dict, mode: str, n_frames: int) -> tuple[int, ...]:
    if mode == "per_frame":
        return tuple(range(n_frames))
    if mode == "clip":
        tubelet = config["tubelet_size"]
        if n_frames % tubelet != 0:
            raise ValueError(
                f"clip mode needs a window divisible by tubelet_size ({tubelet}), got {n_frames}"
            )
        return tuple(range(tubelet - 1, n_frames, tubelet))
    raise NotImplementedError(f"slot_frames for mode {mode!r} is not implemented")


def _test_layout(config: dict, mode: str) -> tuple[str, int | None]:
    if mode == "per_frame":
        return ("frame_tokens", None)
    if mode == "clip":
        patch = config["patch_size"]
        image_size = config["image_size"]
        return ("clip_tokens", (image_size // patch) ** 2)
    raise NotImplementedError(f"layout for mode {mode!r} is not implemented")


_TEST_CLIP_SKELETON = Skeleton(
    build=_test_build,
    forward=_test_forward,
    tokens=_test_tokens,
    n_blocks=_test_n_blocks,
    block_roles={},
    fixed_roles={
        "embed": _Role("{root}.patch_embed"),
        "norm": _Role("{root}.norm"),
    },
    accepts_size=_test_accepts_size,
    modes=("per_frame", "clip"),
    prepare=_test_prepare,
    slot_frames=_test_slot_frames,
    layout=_test_layout,
)

_TEST_CLIP_CONFIG = {
    "hidden_size": 8,
    "patch_size": 4,
    "image_size": 8,
    "tubelet_size": 2,
}


def _test_clip_recipe_dict(**overrides: object) -> dict:
    base = {
        "name": "test_clip",
        "architecture": {"skeleton": "test_clip_skeleton", "config": dict(_TEST_CLIP_CONFIG)},
        "tokens": {"prefix": 1, "cls": True},
        "input": {"size": 8, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "encode": {"pool": "mean_patches"},
    }
    base.update(overrides)
    return base


def _write(tmp_path, name: str, raw: dict) -> None:
    backbone_dir = tmp_path / "backbone"
    backbone_dir.mkdir(exist_ok=True)
    (backbone_dir / f"{name}.yaml").write_text(yaml.safe_dump(raw))


def _pixels(*, batch: int, frames: int, size: int = 8) -> torch.Tensor:
    return torch.randint(0, 256, (batch, frames, 3, size, size), dtype=torch.uint8)


# ---------------------------------------------------------------------------
# "Static and runtime agree" (spec.md, task 1.1)
# ---------------------------------------------------------------------------


def test_static_and_runtime_agree_for_a_clip_capable_skeleton(tmp_path, monkeypatch) -> None:
    """Scenario "Static and runtime agree": a tiny recipe on a clip-capable skeleton reads
    `("per_frame", "clip")` both statically (`static_encode_modes`, from the recipe alone) and
    from the built adapter (`encode_modes`); `frame_tokens` sites in `per_frame`, and
    `clip_tokens` sites, with `slot_tokens` equal to the patches per frame, in `clip` -- and
    the static site map equals the adapter's own for each mode."""
    monkeypatch.setitem(SKELETONS, "test_clip_skeleton", _TEST_CLIP_SKELETON)
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    _write(tmp_path, "test_clip", _test_clip_recipe_dict())

    assert static_encode_modes("backbone:test_clip") == ("per_frame", "clip")

    torch.manual_seed(0)
    recipe = load_recipe("test_clip", configs_root=tmp_path)
    adapter = BackboneAdapter(recipe)
    assert adapter.encode_modes == ("per_frame", "clip")

    static_per_frame = static_site_map(
        "backbone:test_clip", mode="per_frame", configs_root=tmp_path
    )
    static_clip = static_site_map("backbone:test_clip", mode="clip", configs_root=tmp_path)
    assert static_per_frame == adapter.sites("per_frame")
    assert static_clip == adapter.sites("clip")

    for site in static_per_frame.values():
        assert site.layout == "frame_tokens"
        assert site.slot_tokens is None
    num_patches = (_TEST_CLIP_CONFIG["image_size"] // _TEST_CLIP_CONFIG["patch_size"]) ** 2
    for site in static_clip.values():
        assert site.layout == "clip_tokens"
        assert site.slot_tokens == num_patches


def test_sites_without_mode_matches_sites_per_frame_for_a_multi_mode_backbone(
    tmp_path, monkeypatch
) -> None:
    """Failure mode: `sites()` (no mode) silently diverges from `sites("per_frame")` for a
    multi-mode backbone."""
    monkeypatch.setitem(SKELETONS, "test_clip_skeleton", _TEST_CLIP_SKELETON)
    torch.manual_seed(0)
    recipe = BackboneRecipe.model_validate(_test_clip_recipe_dict())
    adapter = BackboneAdapter(recipe)
    assert adapter.sites() == adapter.sites("per_frame")


# ---------------------------------------------------------------------------
# Clip pooling in BackboneAdapter (design.md decision 2)
# ---------------------------------------------------------------------------


def test_clip_mean_patches_pooling_gives_one_latent_per_tubelet_end(monkeypatch) -> None:
    """`mean_patches` in `clip` mode gives one latent per slot -- the mean of that slot's own
    patch tokens, never mixing slots or including the prefix (clip) token -- with slot frames
    at tubelet ends. Covers the failure mode "clip pooling mixes slots, or includes prefix
    tokens in mean_patches"."""
    monkeypatch.setitem(SKELETONS, "test_clip_skeleton", _TEST_CLIP_SKELETON)
    torch.manual_seed(0)
    recipe = BackboneRecipe.model_validate(_test_clip_recipe_dict())
    adapter = BackboneAdapter(recipe)
    pixels = _pixels(batch=2, frames=4)

    with capture_sites(adapter, ["encoder.norm"], mode="clip") as acts:
        latents = adapter.encode(pixels, mode="clip")
    norm = acts["encoder.norm"]  # (B, 1 + n_slots * num_patches, D)

    assert latents.shape == (2, 2, _TEST_CLIP_CONFIG["hidden_size"])
    num_patches = (_TEST_CLIP_CONFIG["image_size"] // _TEST_CLIP_CONFIG["patch_size"]) ** 2
    expected = norm[:, 1:, :].reshape(2, 2, num_patches, -1).mean(dim=2)
    assert torch.allclose(latents, expected, atol=1e-6)
    assert adapter.slot_frames("clip", 4) == (1, 3)


def test_clip_cls_pooling_gives_one_slot_at_the_last_frame(monkeypatch) -> None:
    """`cls` in `clip` mode gives one clip-level slot -- the captured tensor's own prefix
    token 0 -- and `BackboneAdapter.slot_frames("clip", n)` collapses to `(n - 1,)`, aligned
    to the last frame (design.md decision 2)."""
    monkeypatch.setitem(SKELETONS, "test_clip_skeleton", _TEST_CLIP_SKELETON)
    torch.manual_seed(0)
    recipe = BackboneRecipe.model_validate(_test_clip_recipe_dict(encode={"pool": "cls"}))
    adapter = BackboneAdapter(recipe)
    pixels = _pixels(batch=2, frames=4)

    with capture_sites(adapter, ["encoder.norm"], mode="clip") as acts:
        latents = adapter.encode(pixels, mode="clip")
    norm = acts["encoder.norm"]

    assert latents.shape == (2, 1, _TEST_CLIP_CONFIG["hidden_size"])
    assert torch.equal(latents, norm[:, :1, :])
    assert adapter.slot_frames("clip", 4) == (3,)


# ---------------------------------------------------------------------------
# Mode window check at preflight (design.md decision 3)
# ---------------------------------------------------------------------------


def test_preflight_rejects_a_window_length_clip_mode_cannot_take(tmp_path, monkeypatch) -> None:
    """Failure mode: "a window length a mode cannot take reaches model loading". A `view:
    {mode: clip}` request over a window of three frames -- odd, so the tubelet of two does not
    divide it -- fails at `validate_view_declaration`, naming the violated constraint, before
    any model loads."""
    monkeypatch.setitem(SKELETONS, "test_clip_skeleton", _TEST_CLIP_SKELETON)
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    _write(tmp_path, "test_clip", _test_clip_recipe_dict())

    requires = {
        "acts": {
            "artifact": "activations",
            "source": {"benchmark": "synthetic", "frames": 3},
        }
    }

    with pytest.raises(ValueError, match="tubelet_size"):
        validate_view_declaration(requires, view={"mode": "clip"}, model_ref="backbone:test_clip")


def test_preflight_accepts_a_window_length_clip_mode_can_take(tmp_path, monkeypatch) -> None:
    """A window a mode can take (four frames, divisible by the tubelet of two) is not
    rejected by the same check."""
    monkeypatch.setitem(SKELETONS, "test_clip_skeleton", _TEST_CLIP_SKELETON)
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    _write(tmp_path, "test_clip", _test_clip_recipe_dict())

    requires = {
        "acts": {
            "artifact": "activations",
            "source": {"benchmark": "synthetic", "frames": 4},
        }
    }

    validate_view_declaration(requires, view={"mode": "clip"}, model_ref="backbone:test_clip")


def test_preflight_leaves_per_frame_windows_unchecked_by_the_clip_constraint(
    tmp_path, monkeypatch
) -> None:
    """A window a `clip` mode would reject is not checked at all under `per_frame` (the
    default mode): the tubelet constraint is `clip`'s own, not a blanket window rule."""
    monkeypatch.setitem(SKELETONS, "test_clip_skeleton", _TEST_CLIP_SKELETON)
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(tmp_path))
    _write(tmp_path, "test_clip", _test_clip_recipe_dict())

    requires = {
        "acts": {
            "artifact": "activations",
            "source": {"benchmark": "synthetic", "frames": 3},
        }
    }

    validate_view_declaration(requires, view={"transform": "raw"}, model_ref="backbone:test_clip")


# ---------------------------------------------------------------------------
# task 2.1: the real `hf_vjepa2` skeleton
# (specs/vjepa2-backbone/spec.md "V-JEPA 2 per-frame encoding", "V-JEPA 2 clip encoding",
# "V-JEPA 2 sites decompose the residual stream", "No CLS token")
# ---------------------------------------------------------------------------

_VJEPA2_TINY_CONFIG = {
    "crop_size": 32,
    "patch_size": 8,
    "tubelet_size": 2,
    "frames_per_clip": 4,
    "hidden_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "pred_hidden_size": 96,
    "pred_num_hidden_layers": 1,
    "pred_num_attention_heads": 2,
}


def _vjepa2_recipe_dict(**overrides: object) -> dict:
    base = {
        "name": "vjepa2_tiny",
        "architecture": {"skeleton": "hf_vjepa2", "config": dict(_VJEPA2_TINY_CONFIG)},
        "tokens": {"prefix": 0, "cls": False},
        "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "encode": {"pool": "mean_patches"},
    }
    base.update(overrides)
    return base


def _vjepa2_adapter(*, seed: int = 0) -> BackboneAdapter:
    torch.manual_seed(seed)
    recipe = BackboneRecipe.model_validate(_vjepa2_recipe_dict())
    return BackboneAdapter(recipe)


def _vjepa2_pixels(*, batch: int, frames: int, size: int = 32) -> torch.Tensor:
    return torch.randint(0, 256, (batch, frames, 3, size, size), dtype=torch.uint8)


def test_vjepa2_declares_per_frame_and_clip_modes_with_no_cls_token() -> None:
    """`hf_vjepa2` declares `("per_frame", "clip")`, native mode first, and reports prefix 0
    without a CLS token (spec.md "No CLS token") -- covers the failure mode "a CLS readout is
    accepted"."""
    from worldmodel_dx.core.model.backbones.skeletons import HF_VJEPA2

    assert HF_VJEPA2.modes == ("per_frame", "clip")
    assert HF_VJEPA2.tokens(_VJEPA2_TINY_CONFIG) == (0, False)


def test_vjepa2_pool_cls_recipe_is_rejected_since_there_is_no_cls_token(tmp_path) -> None:
    """Scenario "CLS readout refused": a recipe on `hf_vjepa2` declaring `tokens: {cls: true}`
    (needed for `pool: cls`) fails to load, naming `tokens`, since the architecture produces no
    CLS token."""
    raw = _vjepa2_recipe_dict(tokens={"prefix": 0, "cls": True}, encode={"pool": "cls"})
    _write(tmp_path, "vjepa2_bad", raw)

    with pytest.raises(ValueError, match="tokens"):
        load_recipe("vjepa2_bad", configs_root=tmp_path)


def test_vjepa2_accepts_size_requires_crop_size(tmp_path) -> None:
    """`accepts_size` refuses an `input.size` other than `architecture.config.crop_size`."""
    from worldmodel_dx.core.model.backbones.skeletons import HF_VJEPA2

    assert HF_VJEPA2.accepts_size(_VJEPA2_TINY_CONFIG, 32) is None
    violation = HF_VJEPA2.accepts_size(_VJEPA2_TINY_CONFIG, 64)
    assert violation is not None
    assert "crop_size" in violation


def test_vjepa2_per_frame_frame_equals_a_still_two_frame_clip_of_itself() -> None:
    """Scenario "A frame alone equals a still clip": a window of four frames encoded in
    `per_frame` mode has its slot 2 equal to the same frame encoded in `clip` mode as a
    two-frame still clip of itself -- covers the failure mode "`per_frame` encodes
    neighbouring frames together" (if it did, this would not hold)."""
    adapter = _vjepa2_adapter()
    pixels = _vjepa2_pixels(batch=1, frames=4)

    with torch.no_grad():
        per_frame_latents = adapter.encode(pixels, mode="per_frame")

    still_clip = pixels[:, 2:3, :, :, :].repeat(1, 2, 1, 1, 1)
    with torch.no_grad():
        clip_latents = adapter.encode(still_clip, mode="clip")

    assert per_frame_latents.shape == (1, 4, 96)
    assert clip_latents.shape == (1, 1, 96)
    assert torch.allclose(per_frame_latents[:, 2, :], clip_latents[:, 0, :], atol=1e-5)


def test_vjepa2_clip_slots_are_at_tubelet_ends_and_do_not_mix_slots() -> None:
    """Scenario "Slots at tubelet ends": a window of four frames encoded in `clip` mode with
    tubelet 2 gives two slots, with slot frames `(1, 3)`, each the mean of its own slot's
    patch tokens at the final norm -- covers the failure mode "clip slot frames not at tubelet
    ends"."""
    adapter = _vjepa2_adapter()
    pixels = _vjepa2_pixels(batch=2, frames=4)

    with capture_sites(adapter, ["encoder.norm"], mode="clip") as acts:
        latents = adapter.encode(pixels, mode="clip")
    norm = acts["encoder.norm"]  # (B, n_slots * patches_per_slot, D), no prefix token

    assert adapter.slot_frames("clip", 4) == (1, 3)
    num_patches = (_VJEPA2_TINY_CONFIG["crop_size"] // _VJEPA2_TINY_CONFIG["patch_size"]) ** 2
    expected = norm.reshape(2, 2, num_patches, -1).mean(dim=2)
    assert latents.shape == (2, 2, 96)
    assert torch.allclose(latents, expected, atol=1e-6)


def test_vjepa2_clip_window_not_divisible_by_tubelet_is_rejected() -> None:
    """Scenario "Odd window": `slot_frames` raises, naming `tubelet_size`, for a window the
    tubelet does not divide -- the check `core/runner/preflight.py` calls before any model
    loads (design.md decision 3)."""
    from worldmodel_dx.core.model.backbones.skeletons import HF_VJEPA2

    with pytest.raises(ValueError, match="tubelet_size"):
        HF_VJEPA2.slot_frames(_VJEPA2_TINY_CONFIG, "clip", 3)


def test_vjepa2_clip_window_longer_than_frames_per_clip_is_rejected() -> None:
    """A window longer than `frames_per_clip` -- the depth grid RoPE assumes -- is rejected
    the same way, naming `frames_per_clip`."""
    from worldmodel_dx.core.model.backbones.skeletons import HF_VJEPA2

    with pytest.raises(ValueError, match="frames_per_clip"):
        HF_VJEPA2.slot_frames(_VJEPA2_TINY_CONFIG, "clip", 6)


@pytest.mark.parametrize("mode", ["per_frame", "clip"])
def test_vjepa2_residual_decomposition_holds_at_every_block(mode) -> None:
    """Scenario "Decomposition in both modes": every site of a tiny random V-JEPA 2 holds
    `resid_post = resid_pre + attn_out + mlp_out` and `resid_mid = resid_pre + attn_out` at
    every block, in both modes -- covers the failure mode "a tuple element other than 0 is
    read" (if `resid_post` or `attn_out` read the wrong tuple element, these identities would
    not hold)."""
    adapter = _vjepa2_adapter()
    pixels = _vjepa2_pixels(batch=2, frames=4)
    names = [
        "encoder.embed",
        "encoder.blocks.0.resid_post",
        "encoder.blocks.0.attn_out",
        "encoder.blocks.0.mlp_out",
        "encoder.blocks.0.resid_mid",
        "encoder.blocks.1.resid_post",
        "encoder.blocks.1.attn_out",
        "encoder.blocks.1.mlp_out",
        "encoder.blocks.1.resid_mid",
    ]

    with capture_sites(adapter, names, mode=mode) as acts, torch.no_grad():
        adapter.encode(pixels, mode=mode)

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


def test_vjepa2_predictor_is_not_invoked_during_encode() -> None:
    """Covers the failure mode "the predictor runs during encode": `encode` never calls
    `VJEPA2Model.predictor`'s own `forward` (`skip_predictor=True`)."""
    adapter = _vjepa2_adapter()
    predictor = adapter.get_submodule("backbone").predictor
    calls: list[int] = []
    original_forward = predictor.forward

    def _spy(*args, **kwargs):
        calls.append(1)
        return original_forward(*args, **kwargs)

    predictor.forward = _spy
    pixels = _vjepa2_pixels(batch=1, frames=4)

    with torch.no_grad():
        adapter.encode(pixels, mode="per_frame")
        adapter.encode(pixels, mode="clip")

    assert calls == []


# ---------------------------------------------------------------------------
# task 3.1: the shipped recipe (spec.md "Shipped V-JEPA 2 recipe")
# ---------------------------------------------------------------------------


def test_vjepa2_recipe_loads_and_maps_sites_offline(monkeypatch) -> None:
    """Scenario "Recipe offline": `configs/backbone/vjepa2_vitl_256.yaml` loads and its site
    maps derive for both modes with `HF_HUB_OFFLINE=1` -- no network access, since deriving a
    site map never builds a model or reads weights (`static_site_map`) -- giving 24 blocks (25
    sites each: `embed`, `norm`, and 4 roles per block), prefix 0 and 256 patch tokens per
    slot in `clip` mode. Covers the failure mode "the recipe disagrees with the pinned
    config.json or needs the network"."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    recipe = load_recipe("vjepa2_vitl_256")
    assert recipe.architecture.skeleton == "hf_vjepa2"
    assert recipe.architecture.config["crop_size"] == 256
    assert recipe.tokens.prefix == 0
    assert recipe.tokens.cls is False

    per_frame_sites = static_site_map("backbone:vjepa2_vitl_256", mode="per_frame")
    clip_sites = static_site_map("backbone:vjepa2_vitl_256", mode="clip")
    assert per_frame_sites is not None
    assert clip_sites is not None
    assert len(per_frame_sites) == len(clip_sites)

    n_blocks = 24
    # embed, norm, plus 4 roles (resid_post, attn_out, mlp_out, resid_mid) per block.
    assert len(clip_sites) == 2 + 4 * n_blocks

    for site in per_frame_sites.values():
        assert site.layout == "frame_tokens"
        assert site.slot_tokens is None
        assert site.prefix == 0
        assert site.cls is False

    num_patches = (256 // 16) ** 2
    for site in clip_sites.values():
        assert site.layout == "clip_tokens"
        assert site.slot_tokens == num_patches
        assert site.prefix == 0
        assert site.cls is False
