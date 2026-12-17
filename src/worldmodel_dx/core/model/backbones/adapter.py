"""BackboneAdapter (backbone-adapter design.md decision 1): wraps a `Skeleton`-built vision
backbone with the model protocol's `Encodes` and `Hookable`, so a new architecture enters the
encode-stage instruments by adding a recipe (or, for a new architecture, a skeleton) rather
than being reimplemented (proposal.md "Why"). Declares no other capability
(`ModelDeclaration.capabilities()` is structural, `protocol.py`'s own docstring) -- a backbone
has no `predict`, `roll_out`, `decode` or `get_cost`, so every producer or instrument that
needs them refuses it before any producer runs (spec.md "Backbones declare only what they
implement").
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from worldmodel_dx.core.model import hooks
from worldmodel_dx.core.model.backbones.recipe import BackboneRecipe
from worldmodel_dx.core.model.backbones.skeletons import get_skeleton
from worldmodel_dx.core.model.protocol import ModelDeclaration, Site

#: The attribute name `BackboneAdapter` holds its skeleton-built module under, and the module
#: path root every one of its sites is relative to (`Skeleton.site_map(root, ...)`, design.md
#: decision 1). Shared with `static_site_map` (`backbones/__init__.py`) so the static map is
#: proven identical to `BackboneAdapter.sites()` without duplicating the literal.
ROOT = "backbone"


class BackboneAdapter(ModelDeclaration, nn.Module):
    """Wraps a skeleton-built vision backbone (design.md decision 1). `latent_layout` is
    `"vector"`: `encode` pools every frame's tokens down to one latent, so a backbone's own
    output never carries a token dimension. `history` and `action_dim` are `0` -- a backbone
    has neither, and no producer that reads them runs on a model without `Predicts`. Frozen
    the same way every adapter is: `eval()` and `requires_grad_(False)` -- the residual
    decomposition (spec.md "Sub-block sites decompose the residual stream") only holds with
    dropout disabled (design.md risk "dropout ... makes attn_out or mlp_out differ from what
    is added to the residual").
    """

    latent_layout = "vector"
    history = 0
    action_dim = 0

    def __init__(self, recipe: BackboneRecipe) -> None:
        super().__init__()
        self._recipe = recipe
        self._skeleton = get_skeleton(recipe.architecture.skeleton)
        self._n_blocks = self._skeleton.n_blocks(recipe.architecture.config)
        # The skeleton's own declared modes (vjepa2-backbone design.md decision 1), native
        # mode first -- overrides `ModelDeclaration.encode_modes`'s class-level default per
        # instance, so a recipe built on a multi-mode skeleton (`hf_vjepa2`) declares both.
        self.encode_modes = self._skeleton.modes
        setattr(self, ROOT, self._skeleton.build(recipe.architecture.config))
        self.eval()
        self.requires_grad_(False)

    def _resolve_mode(self, mode: str | None) -> str:
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"BackboneAdapter does not support mode {mode!r}; choose one of {self.encode_modes}"
            )
        return mode

    def sites(self, mode: str | None = None) -> Mapping[str, Site]:
        """The skeleton's own site map for `mode` (design.md decision 6, `add-input-views`
        task 2.1; vjepa2-backbone design.md decision 1): `mode`'s layout, from
        `Skeleton.layout(config, mode)`, applies to every declared site."""
        mode = self._resolve_mode(mode)
        prefix, cls = self._skeleton.tokens(self._recipe.architecture.config)
        return self._skeleton.site_map(
            ROOT,
            self._n_blocks,
            prefix=prefix,
            cls=cls,
            config=self._recipe.architecture.config,
            mode=mode,
        )

    def slot_frames(self, mode: str, n_frames: int) -> tuple[int, ...]:
        """The source frame each output slot ends at, for `mode` and a window of `n_frames`
        frames (`ModelDeclaration.slot_frames`'s own contract; vjepa2-backbone design.md
        decision 2). Delegates to `Skeleton.slot_frames`, except that a `clip_tokens`-layout
        mode pooled with `cls` collapses to one slot at the last frame (`n_frames - 1`) --
        pooling, not the skeleton's own tubelet layout, decides how many slots a `cls`-pooled
        clip gives."""
        mode = self._resolve_mode(mode)
        config = self._recipe.architecture.config
        layout, _ = self._skeleton.layout(config, mode)
        if layout == "clip_tokens" and self._recipe.encode.pool == "cls":
            return (n_frames - 1,)
        return self._skeleton.slot_frames(config, mode, n_frames)

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """`(B, T, C, H, W)` pixels, uint8 or float32 in uint8/255 units, under `mode`
        (`add-input-views` design.md decisions 3, 5) -> `(B, S, D)` float32 latents (spec.md
        "Encoding shape and pooling"; vjepa2-backbone design.md decision 2), `S` the number of
        slots `mode`'s layout gives. Converts to float in `[0, 1]` (dividing by 255 only for a
        uint8 input -- a float input already carries uint8/255-unit values), resizes to
        `input.size` and normalizes with `input.mean`/`input.std`, one frame at a time, then
        hands the normalized `(B, T, C, H, W)` window to `Skeleton.prepare(pixels, mode)` --
        the tensor `forward` actually receives -- and runs the backbone once, with
        `encoder.norm`'s own forward hook installed via `core/model/hooks.py::capture`.

        Pooling follows `mode`'s own site layout (`Skeleton.layout`): `frame_tokens` pools
        each frame's tokens down to one latent per frame, `cls` reading token 0 or
        `mean_patches` averaging tokens from the site's own `prefix` onward (honoring a
        recipe whose `tokens.prefix` differs from the default); `clip_tokens` pools the joint
        `(B, prefix + S*P, D)` tensor per slot -- `mean_patches` gives one latent per slot
        (the mean of that slot's own `P` patch tokens), `cls` gives one clip-level slot, the
        captured tensor's own prefix token 0.
        """
        mode = self._resolve_mode(mode)
        recipe = self._recipe
        config = recipe.architecture.config
        norm_site = self.sites(mode)["encoder.norm"]
        batch, frames = pixels.shape[:2]

        # A caller (a producer honoring `resolve.py::_select_device`) may hand pixels on a
        # device other than the one the skeleton's own parameters live on -- moved here, the
        # same contract `families/lewm/adapter.py::encode` documents, rather than left to the
        # caller (tasks.md 4.2: the runner records this reference among run inputs and must
        # be able to run `dummy/latent_norm` on it end to end).
        pixels = pixels.to(next(self.parameters()).device)
        flat = pixels.reshape(batch * frames, *pixels.shape[2:])
        flat = (
            flat.to(torch.float32) / 255.0 if flat.dtype == torch.uint8 else flat.to(torch.float32)
        )
        if flat.shape[-2:] != (recipe.input.size, recipe.input.size):
            # `input.interpolation` (dinov2-backbone design.md decision 4) selects the resize
            # mode; `antialias=True` for `bicubic` only matters when downsizing, and is
            # otherwise a no-op, so it is always passed for that mode rather than computed
            # per call.
            flat = F.interpolate(
                flat,
                size=(recipe.input.size, recipe.input.size),
                mode=recipe.input.interpolation,
                align_corners=False,
                antialias=recipe.input.interpolation == "bicubic",
            )
        mean = torch.tensor(recipe.input.mean, dtype=flat.dtype, device=flat.device)
        std = torch.tensor(recipe.input.std, dtype=flat.dtype, device=flat.device)
        flat = (flat - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
        normalized = flat.reshape(batch, frames, *flat.shape[1:])
        prepared = self._skeleton.prepare(normalized, mode)

        with torch.no_grad(), hooks.capture(self, [norm_site.module]) as activations:
            self._skeleton.forward(self.get_submodule(ROOT), prepared)
        tokens = activations[norm_site.module]

        layout, slot_tokens = self._skeleton.layout(config, mode)
        if layout == "frame_tokens":
            if recipe.encode.pool == "cls":
                pooled = tokens[:, 0, :]
            else:
                pooled = tokens[:, norm_site.prefix :, :].mean(dim=1)
            return pooled.reshape(batch, frames, -1)
        if layout == "clip_tokens":
            if recipe.encode.pool == "cls":
                return tokens[:, :1, :]
            n_slots = (tokens.shape[1] - norm_site.prefix) // slot_tokens
            patches = tokens[:, norm_site.prefix :, :].reshape(
                tokens.shape[0], n_slots, slot_tokens, -1
            )
            return patches.mean(dim=2)
        raise ValueError(f"unknown site layout {layout!r} for mode {mode!r}")
