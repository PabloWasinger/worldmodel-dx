"""Backbone skeletons (backbone-adapter design.md decision 1): the code half of a backbone
description. A `Skeleton` builds a real `nn.Module` from a recipe's `architecture.config`,
runs its forward pass, reports the tokens its architecture actually produces, and derives its
ordered canonical site map -- so a recipe carries no raw module path (design.md "Alternatives
considered": paths written in each recipe, rejected). `hf_vit` and `hf_dinov2` are the
skeletons this change ships; `hf_vjepa2` arrives with a later change, proven by the same
residual-decomposition test (spec.md "Sub-block sites decompose the residual stream" /
dinov2-backbone spec.md "DINOv2 sites decompose the residual stream").

`Skeleton` also declares the modes it supports (`modes`, native mode first), how it turns
normalized pixels into the tensor its module receives for a mode (`prepare`), the source
frame each output slot ends at (`slot_frames`), and the site layout a mode uses (`layout`) --
vjepa2-backbone design.md decision 1. `hf_vit` and `hf_dinov2` take every default, which
declares only `"per_frame"` with the `frame_tokens` layout, so this change leaves their modes
and site maps unchanged; `hf_vjepa2` (a later change) overrides all four to add `"clip"`.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from torch import nn
from transformers import (
    Dinov2Config,
    Dinov2Model,
    Dinov2WithRegistersConfig,
    Dinov2WithRegistersModel,
    ViTConfig,
    ViTModel,
    VJEPA2Config,
    VJEPA2Model,
)

from worldmodel_dx.core.model.protocol import Site


@dataclass(frozen=True)
class Role:
    """One canonical site's module-path template (design.md decision 1: "a role is (module
    template, read, index)"). `template` is formatted with `root=` (the adapter attribute the
    skeleton was built under) and, for a per-block role, `i=` (the block index); `steer_via`,
    when set, is formatted the same way before it is attached to the `Site`.
    """

    template: str
    read: str = "output"
    index: int | None = None
    steer_via: str | None = None


# Backwards-compatible internal alias for existing tests importing `_Role`.
_Role = Role


def _default_prepare(pixels: torch.Tensor, mode: str) -> torch.Tensor:
    """`Skeleton.prepare`'s default (vjepa2-backbone design.md decision 1): only `per_frame`
    is implemented -- `pixels` `(B, T, C, H, W)` flattens to `(B*T, C, H, W)`, the tensor
    `hf_vit`/`hf_dinov2`'s own `forward` has always received. A skeleton that declares another
    mode overrides this."""
    if mode != "per_frame":
        raise NotImplementedError(f"prepare for mode {mode!r} is not implemented by this skeleton")
    batch, frames = pixels.shape[:2]
    return pixels.reshape(batch * frames, *pixels.shape[2:])


def _default_slot_frames(config: dict, mode: str, n_frames: int) -> tuple[int, ...]:
    """`Skeleton.slot_frames`'s default (vjepa2-backbone design.md decision 1): `per_frame`
    gives one slot per frame, `0..n_frames-1`; any other mode raises, naming it, since the
    default `Skeleton` declares no other mode."""
    if mode != "per_frame":
        raise NotImplementedError(
            f"slot_frames for mode {mode!r} is not implemented by this skeleton"
        )
    return tuple(range(n_frames))


def _default_layout(config: dict, mode: str) -> tuple[str, int | None]:
    """`Skeleton.layout`'s default (vjepa2-backbone design.md decision 1): every site uses the
    `frame_tokens` layout, with no `slot_tokens` -- the layout every skeleton declared before
    this change used unconditionally."""
    return ("frame_tokens", None)


@dataclass(frozen=True)
class Skeleton:
    """The code half of a backbone architecture (design.md decision 1). `build` and `forward`
    isolate the underlying library -- only this module imports `transformers` -- while `tokens`
    and `n_blocks` read `architecture.config` alone, without building anything, so
    `static_site_map` (design.md decision 6) derives a site map without loading weights.

    Attributes:
        build: `config -> nn.Module`.
        forward: `(module, pixels) -> None`, the call that fires every declared site during a
            forward pass; it returns nothing because sites, not a return value, carry the
            architecture's outputs (`BackboneAdapter.encode` reads the pooled result back out
            through `encoder.norm`, captured with `core/model/hooks.py::capture`).
        tokens: `config -> (prefix, cls)`, the token layout this architecture actually
            produces -- compared against a recipe's own declared `tokens` in `recipe.py`. Does
            not vary by mode (vjepa2-backbone design.md decision 1).
        n_blocks: `config -> int`, the number of transformer blocks this config builds.
        block_roles: Canonical site-name suffix -> `_Role`, repeated once per block
            (`site_map` fills in `{i}`).
        fixed_roles: Canonical site-name suffix -> `_Role`, once per model (`embed`, `norm`).
        accepts_size: `(config, size) -> str | None` (dinov2-backbone design.md decision 3),
            the violated rule's message when this skeleton's architecture cannot take an
            `input.size` of `size`, or `None` when it can. `load_recipe` calls this instead of
            a hardcoded check, so each skeleton states its own input-size rule.
        modes: The modes this skeleton declares, native mode first (vjepa2-backbone design.md
            decision 1). Defaults to `("per_frame",)`.
        prepare: `(pixels, mode) -> tensor` (vjepa2-backbone design.md decision 1). `pixels` is
            the normalized float `(B, T, C, H, W)` window; the return value is what `forward`
            receives. Defaults to `_default_prepare`.
        slot_frames: `(config, mode, n_frames) -> tuple[int, ...]` (vjepa2-backbone design.md
            decision 1), the source frame (`0..n_frames-1`) each output slot ends at for a
            window of `n_frames` frames under `mode`; raises `ValueError` naming the
            constraint when `mode` cannot take `n_frames` (e.g. a window a tubelet does not
            divide) -- `core/runner/preflight.py` calls this before any model loads. Defaults
            to `_default_slot_frames`.
        layout: `(config, mode) -> (layout, slot_tokens)` (vjepa2-backbone design.md decision
            1), the site layout `mode` uses -- `"frame_tokens"` with `slot_tokens=None`, or
            `"clip_tokens"` with the patch-token count per slot. Defaults to `_default_layout`.
    """

    build: Callable[[dict], nn.Module]
    forward: Callable[[nn.Module, torch.Tensor], None]
    tokens: Callable[[dict], tuple[int, bool]]
    n_blocks: Callable[[dict], int]
    block_roles: Mapping[str, _Role]
    fixed_roles: Mapping[str, _Role]
    accepts_size: Callable[[dict, int], str | None]
    modes: tuple[str, ...] = ("per_frame",)
    prepare: Callable[[torch.Tensor, str], torch.Tensor] = _default_prepare
    slot_frames: Callable[[dict, str, int], tuple[int, ...]] = _default_slot_frames
    layout: Callable[[dict, str], tuple[str, int | None]] = _default_layout

    def site_map(
        self,
        root: str,
        n_blocks: int,
        *,
        prefix: int = 1,
        cls: bool = True,
        config: dict | None = None,
        mode: str = "per_frame",
    ) -> dict[str, Site]:
        """The ordered canonical sites this skeleton declares under `root` for `n_blocks`
        blocks and `mode` (design.md decision 1; vjepa2-backbone design.md decision 1) --
        reusable by a family adapter with its own `root` (e.g. `"jepa.encoder"`), not only
        `BackboneAdapter`'s own `"backbone"`.

        `prefix`/`cls` (dinov2-backbone design.md decision 2) are this architecture's own
        token layout -- `self.tokens(config)` -- so every site carries the prefix `tokens:
        mean` and `where: patches` must skip. Default `(1, True)` matches every skeleton
        declared before `hf_dinov2`, whose prefix always is 1. `layout`/`slot_tokens` come
        from `self.layout(config, mode)`, so a mode with its own site layout (`hf_vjepa2`'s
        `clip`) is applied uniformly across every declared site.
        """
        site_layout, slot_tokens = self.layout(config, mode)
        sites: dict[str, Site] = {}
        for suffix, role in self.fixed_roles.items():
            sites[f"encoder.{suffix}"] = Site(
                role.template.format(root=root),
                "encode",
                site_layout,
                prefix=prefix,
                cls=cls,
                read=role.read,
                index=role.index,
                steer_via=role.steer_via.format(root=root) if role.steer_via else None,
                slot_tokens=slot_tokens,
            )
        for i in range(n_blocks):
            for suffix, role in self.block_roles.items():
                sites[f"encoder.blocks.{i}.{suffix}"] = Site(
                    role.template.format(root=root, i=i),
                    "encode",
                    site_layout,
                    prefix=prefix,
                    cls=cls,
                    read=role.read,
                    index=role.index,
                    steer_via=(role.steer_via.format(root=root, i=i) if role.steer_via else None),
                    slot_tokens=slot_tokens,
                )
        return sites


# ---------------------------------------------------------------------------
# hf_vit (design.md decision 2)
# ---------------------------------------------------------------------------
#
# Measured on transformers 4.57.6 (design.md "Context"): `ViTSelfOutput` (the module named
# `attention`'s own `output` submodule) projects the attention heads but does not add the
# residual, so `encoder.layer.{i}.attention`'s return value is `attn_out` on its own.
# `ViTLayer.forward` then does `hidden_states = attention_output + hidden_states` -- this sum,
# read as the *input* of `layernorm_after`, is `resid_mid`. `ViTOutput.dense`'s own output is
# the MLP's contribution before it is added back to `resid_mid` inside `ViTOutput.forward`, so
# it is `mlp_out`; `ViTOutput.forward`'s return value (`dense(...) + resid_mid`, dropout is a
# no-op in eval mode) is `resid_post`, which is also `encoder.layer.{i}`'s own return value.


def _hf_vit_build(config: dict) -> nn.Module:
    return ViTModel(ViTConfig(**config), add_pooling_layer=False)


def _hf_vit_forward(module: nn.Module, pixels: torch.Tensor) -> None:
    module(pixels)


def _hf_vit_tokens(config: dict) -> tuple[int, bool]:
    # A ViT prepends exactly one CLS token to its patch tokens, regardless of `config`.
    return (1, True)


def _hf_vit_n_blocks(config: dict) -> int:
    return config["num_hidden_layers"]


def _hf_vit_accepts_size(config: dict, size: int) -> str | None:
    # Non-goal (backbone-adapter design.md): no position-embedding resizing is implemented,
    # so `input.size` must equal the architecture's own `image_size` (dinov2-backbone
    # spec.md "Each skeleton states its input sizes").
    image_size = config["image_size"]
    if size != image_size:
        return f"input.size must equal architecture.config.image_size ({image_size}), got {size}"
    return None


_HF_VIT_BLOCK_ROLES: Mapping[str, _Role] = {
    "resid_post": _Role("{root}.encoder.layer.{i}"),
    "attn_out": _Role("{root}.encoder.layer.{i}.attention"),
    "mlp_out": _Role("{root}.encoder.layer.{i}.output.dense"),
    "resid_mid": _Role(
        "{root}.encoder.layer.{i}.layernorm_after",
        read="input",
        steer_via="encoder.blocks.{i}.attn_out",
    ),
}

_HF_VIT_FIXED_ROLES: Mapping[str, _Role] = {
    "embed": _Role("{root}.embeddings"),
    "norm": _Role("{root}.layernorm"),
}

HF_VIT = Skeleton(
    build=_hf_vit_build,
    forward=_hf_vit_forward,
    tokens=_hf_vit_tokens,
    n_blocks=_hf_vit_n_blocks,
    block_roles=_HF_VIT_BLOCK_ROLES,
    fixed_roles=_HF_VIT_FIXED_ROLES,
    accepts_size=_hf_vit_accepts_size,
)


# ---------------------------------------------------------------------------
# hf_dinov2 (dinov2-backbone design.md decision 2)
# ---------------------------------------------------------------------------
#
# Measured on transformers 4.57.6 (dinov2-backbone design.md "Context"): `Dinov2Layer.forward`
# (identical on `Dinov2WithRegistersLayer`) computes
#   self_attention_output = layer_scale1(attention(norm1(hidden_states)))
#   hidden_states = drop_path(self_attention_output) + hidden_states           # resid_mid
#   layer_output = layer_scale2(mlp(norm2(hidden_states)))
#   layer_output = drop_path(layer_output) + hidden_states                     # resid_post
# and returns `layer_output`. `drop_path` is identity in eval mode (`BackboneAdapter.__init__`
# freezes with `.eval()`), so `layer_scale1`'s own output is `attn_out`, `layer_scale2`'s own
# output is `mlp_out`, `norm2`'s own input is `resid_mid` (steered via `attn_out`, the same
# read-only pattern as `hf_vit`'s), and `encoder.layer.{i}`'s own return value is `resid_post`.
# `embeddings` prepends one CLS token, then (`Dinov2WithRegistersEmbeddings.forward`) inserts
# `num_register_tokens` register tokens right after it -- so the token prefix a recipe must
# declare is `1 + num_register_tokens`, with the CLS token still at position 0.


def _dinov2_num_register_tokens(config: dict) -> int:
    return int(config.get("num_register_tokens", 0) or 0)


def _hf_dinov2_build(config: dict) -> nn.Module:
    if _dinov2_num_register_tokens(config) > 0:
        return Dinov2WithRegistersModel(Dinov2WithRegistersConfig(**config))
    return Dinov2Model(Dinov2Config(**config))


def _hf_dinov2_forward(module: nn.Module, pixels: torch.Tensor) -> None:
    module(pixels)


def _hf_dinov2_tokens(config: dict) -> tuple[int, bool]:
    return (1 + _dinov2_num_register_tokens(config), True)


def _hf_dinov2_n_blocks(config: dict) -> int:
    return config["num_hidden_layers"]


def _hf_dinov2_accepts_size(config: dict, size: int) -> str | None:
    # No position-embedding resizing is implemented by this skeleton, but DINOv2's own
    # `interpolate_pos_encoding` (always applied) takes any input size the patch embedding
    # itself can tile exactly (dinov2-backbone spec.md "Each skeleton states its input sizes").
    patch_size = config["patch_size"]
    if size % patch_size != 0:
        return (
            f"input.size must be divisible by architecture.config.patch_size "
            f"({patch_size}), got {size}"
        )
    return None


_HF_DINOV2_BLOCK_ROLES: Mapping[str, _Role] = {
    "resid_post": _Role("{root}.encoder.layer.{i}"),
    "attn_out": _Role("{root}.encoder.layer.{i}.layer_scale1"),
    "mlp_out": _Role("{root}.encoder.layer.{i}.layer_scale2"),
    "resid_mid": _Role(
        "{root}.encoder.layer.{i}.norm2",
        read="input",
        steer_via="encoder.blocks.{i}.attn_out",
    ),
}

_HF_DINOV2_FIXED_ROLES: Mapping[str, _Role] = {
    "embed": _Role("{root}.embeddings"),
    "norm": _Role("{root}.layernorm"),
}

HF_DINOV2 = Skeleton(
    build=_hf_dinov2_build,
    forward=_hf_dinov2_forward,
    tokens=_hf_dinov2_tokens,
    n_blocks=_hf_dinov2_n_blocks,
    block_roles=_HF_DINOV2_BLOCK_ROLES,
    fixed_roles=_HF_DINOV2_FIXED_ROLES,
    accepts_size=_hf_dinov2_accepts_size,
)

# ---------------------------------------------------------------------------
# hf_vjepa2 (vjepa2-backbone design.md decision 4)
# ---------------------------------------------------------------------------
#
# Measured on transformers 4.57.6 (vjepa2-backbone design.md "Context"): `VJEPA2Model.forward`
# takes `pixel_values_videos` `(B, T, C, H, W)`; a clip shorter than `tubelet_size` is repeated
# by `VJEPA2Embeddings.forward` to fill it, so a lone frame (`T=1`) is a valid `per_frame`
# input. `forward(..., skip_predictor=True)` runs only `self.encoder`, never `self.predictor`
# ("the predictor runs during encode" is exactly the failure mode `skip_predictor=True` rules
# out). `VJEPA2Layer.forward` computes
#   residual = hidden_states
#   self_attention_output = attention(norm1(hidden_states))[0]         # attn_out
#   hidden_states = drop_path(self_attention_output) + residual        # resid_mid
#   residual = hidden_states
#   mlp_output = mlp(norm2(hidden_states))                              # mlp_out
#   hidden_states = drop_path(mlp_output) + residual                    # resid_post
# and returns `(hidden_states, *attention_probs)` -- always a tuple, so `encoder.layer.{i}`
# and its own `attention` submodule are read at index 0; `drop_path` is identity in eval mode
# (`BackboneAdapter.__init__` freezes with `.eval()`). `mlp` is a plain `VJEPA2MLP` and returns
# its tensor directly, not a tuple. There is no CLS token: `VJEPA2Embeddings` prepends nothing,
# so `tokens` reports prefix 0 (spec.md "No CLS token").
#
# `patch_embeddings` is a `Conv3d` of stride `(tubelet_size, patch_size, patch_size)`, so one
# slot's patch tokens depend only on that slot's own `tubelet_size` frames -- the source frame
# a slot ends at is the last frame of its tubelet, `tubelet_size - 1, 2 * tubelet_size - 1, ...`
# (spec.md "Slots at tubelet ends"). A window `tubelet_size` does not divide, or one longer
# than `frames_per_clip` (the depth grid RoPE assumes), is refused by `slot_frames` before any
# model loads (design.md decision 3); `accepts_size` refuses an `input.size` other than
# `crop_size`, the only size RoPE's position grid assumes.


def _hf_vjepa2_build(config: dict) -> nn.Module:
    return VJEPA2Model(VJEPA2Config(**config))


def _hf_vjepa2_forward(module: nn.Module, pixels: torch.Tensor) -> None:
    # `skip_predictor=True` runs only the encoder (vjepa2-backbone design.md decision 4) --
    # the failure mode "the predictor runs during encode" this guards against.
    module(pixels, skip_predictor=True)


def _hf_vjepa2_tokens(config: dict) -> tuple[int, bool]:
    # No CLS token (spec.md "No CLS token"): every token `hf_vjepa2` produces is a patch token.
    return (0, False)


def _hf_vjepa2_n_blocks(config: dict) -> int:
    return config["num_hidden_layers"]


def _hf_vjepa2_accepts_size(config: dict, size: int) -> str | None:
    # RoPE's position grid assumes `crop_size` (design.md risk "RoPE silently misplaces
    # positions at a different input size"); no resizing of that grid is implemented.
    crop_size = config["crop_size"]
    if size != crop_size:
        return f"input.size must equal architecture.config.crop_size ({crop_size}), got {size}"
    return None


def _hf_vjepa2_prepare(pixels: torch.Tensor, mode: str) -> torch.Tensor:
    """`per_frame` gives `(B*T, 1, C, H, W)` -- each frame its own one-frame clip, repeated by
    the module itself to fill the tubelet; `clip` gives `(B, T, C, H, W)` unchanged, the whole
    window encoded jointly (vjepa2-backbone design.md decision 4)."""
    batch, frames = pixels.shape[:2]
    if mode == "per_frame":
        flat = pixels.reshape(batch * frames, *pixels.shape[2:])
        return flat.unsqueeze(1)
    if mode == "clip":
        return pixels
    raise NotImplementedError(f"prepare for mode {mode!r} is not implemented by hf_vjepa2")


def _hf_vjepa2_slot_frames(config: dict, mode: str, n_frames: int) -> tuple[int, ...]:
    """`per_frame` gives one slot per frame, `0..n_frames-1`, so slot `t` depends only on frame
    `t`. `clip` gives one slot per tubelet, at the tubelet's own last frame -- and raises,
    naming the constraint, when `n_frames` is not divisible by `tubelet_size` or exceeds
    `frames_per_clip` (vjepa2-backbone design.md decision 3, spec.md "Odd window")."""
    if mode == "per_frame":
        return tuple(range(n_frames))
    if mode == "clip":
        tubelet = config["tubelet_size"]
        frames_per_clip = config["frames_per_clip"]
        if n_frames % tubelet != 0:
            raise ValueError(
                f"hf_vjepa2 clip mode needs a window divisible by tubelet_size "
                f"({tubelet}), got {n_frames}"
            )
        if n_frames > frames_per_clip:
            raise ValueError(
                f"hf_vjepa2 clip mode needs a window of at most frames_per_clip "
                f"({frames_per_clip}), got {n_frames}"
            )
        return tuple(range(tubelet - 1, n_frames, tubelet))
    raise NotImplementedError(f"slot_frames for mode {mode!r} is not implemented by hf_vjepa2")


def _hf_vjepa2_layout(config: dict, mode: str) -> tuple[str, int | None]:
    if mode == "per_frame":
        return ("frame_tokens", None)
    if mode == "clip":
        patch_size = config["patch_size"]
        crop_size = config["crop_size"]
        return ("clip_tokens", (crop_size // patch_size) ** 2)
    raise NotImplementedError(f"layout for mode {mode!r} is not implemented by hf_vjepa2")


_HF_VJEPA2_BLOCK_ROLES: Mapping[str, _Role] = {
    "resid_post": _Role("{root}.encoder.layer.{i}", index=0),
    "attn_out": _Role("{root}.encoder.layer.{i}.attention", index=0),
    "mlp_out": _Role("{root}.encoder.layer.{i}.mlp"),
    "resid_mid": _Role(
        "{root}.encoder.layer.{i}.norm2",
        read="input",
        steer_via="encoder.blocks.{i}.attn_out",
    ),
}

_HF_VJEPA2_FIXED_ROLES: Mapping[str, _Role] = {
    "embed": _Role("{root}.encoder.embeddings"),
    "norm": _Role("{root}.encoder.layernorm"),
}

HF_VJEPA2 = Skeleton(
    build=_hf_vjepa2_build,
    forward=_hf_vjepa2_forward,
    tokens=_hf_vjepa2_tokens,
    n_blocks=_hf_vjepa2_n_blocks,
    block_roles=_HF_VJEPA2_BLOCK_ROLES,
    fixed_roles=_HF_VJEPA2_FIXED_ROLES,
    accepts_size=_hf_vjepa2_accepts_size,
    modes=("per_frame", "clip"),
    prepare=_hf_vjepa2_prepare,
    slot_frames=_hf_vjepa2_slot_frames,
    layout=_hf_vjepa2_layout,
)

#: Built-in MIT skeletons; optional plugins register via `worldmodel_dx.backbone_skeletons`.
SKELETONS: dict[str, Skeleton] = {
    "hf_vit": HF_VIT,
    "hf_dinov2": HF_DINOV2,
    "hf_vjepa2": HF_VJEPA2,
}

#: Entry-point group for external backbone skeletons (each entry point loads a `Skeleton`).
SKELETON_ENTRY_POINT_GROUP = "worldmodel_dx.backbone_skeletons"

#: Actionable install guidance for known optional plugin skeletons (pure MIT text).
_OPTIONAL_SKELETON_HINTS: Mapping[str, str] = {
    "levjepa": (
        "skeleton 'levjepa' is provided by the optional CC BY-NC 4.0 companion package "
        "'worldmodel-dx-levjepa' (packages/worldmodel-dx-levjepa/); install it explicitly for "
        "non-commercial use"
    ),
}


def _plugin_skeleton_entry_points() -> dict[str, importlib.metadata.EntryPoint]:
    """Return validated `worldmodel_dx.backbone_skeletons` entry points by name.

    Rejects any plugin attempting to shadow a built-in skeleton in `SKELETONS` or any
    duplicate skeleton name registered by two plugins, before loading any plugin module.
    """
    discovered: dict[str, importlib.metadata.EntryPoint] = {}
    entries = sorted(
        importlib.metadata.entry_points(group=SKELETON_ENTRY_POINT_GROUP),
        key=lambda ep: (ep.name, ep.value),
    )
    for ep in entries:
        if ep.name in SKELETONS:
            raise ValueError(
                f"backbone skeleton plugin entry point {ep.name!r} ({ep.value}) cannot shadow "
                f"built-in skeleton {ep.name!r}"
            )
        if ep.name in discovered:
            first = discovered[ep.name]
            raise ValueError(
                f"duplicate backbone skeleton plugin {ep.name!r} registered by both "
                f"{first.value!r} and {ep.value!r}"
            )
        discovered[ep.name] = ep
    return discovered


def available_skeletons() -> list[str]:
    """Sorted names of all built-in and plugin-registered backbone skeletons."""
    plugin_eps = _plugin_skeleton_entry_points()
    return sorted(set(SKELETONS) | set(plugin_eps))


def get_skeleton(name: str) -> Skeleton:
    """Resolve `name` from built-in `SKELETONS` or `worldmodel_dx.backbone_skeletons`."""
    plugin_eps = _plugin_skeleton_entry_points()
    if name in SKELETONS:
        return SKELETONS[name]
    if name in plugin_eps:
        ep = plugin_eps[name]
        loaded = ep.load()
        if not isinstance(loaded, Skeleton):
            raise TypeError(
                f"backbone skeleton entry point {ep.name!r} ({ep.value}) must load a Skeleton "
                f"instance, got {type(loaded).__name__}"
            )
        return loaded
    available = sorted(set(SKELETONS) | set(plugin_eps))
    hint = _OPTIONAL_SKELETON_HINTS.get(name)
    detail = f"; {hint}" if hint else ""
    raise ValueError(f"unknown architecture.skeleton {name!r}; available: {available}{detail}")
