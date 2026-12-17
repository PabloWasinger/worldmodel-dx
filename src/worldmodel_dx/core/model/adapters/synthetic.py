"""The synthetic fixture's adapter to the model protocol (design "Contracts", decision 8).

Implements `SyntheticModelAdapter(model)` over `worldmodel_dx.synthetic.model.SyntheticModel`,
declaring `Encodes`, `Predicts`, `RollsOut` and `Costable` (`protocol.py`), never `Decodes`.
`roll_out` is derived from `predict` by feeding each prediction back with the next action.
Populated by the change `add-model-protocol`.

`LayeredSyntheticModelAdapter(model)`, over `worldmodel_dx.synthetic.layered
.LayeredSyntheticModel`, additionally declares `Hookable` (`add-model-sites` design.md
decision 5): its `sites()` names that model's own `nn.Identity` hook points, as module paths
relative to this adapter's own `model` attribute -- the only synthetic adapter to do so, so
every other synthetic preset's adapter correctly reports no `Hookable` capability (spec.md
"Hookable declaration is honest").

`LinearSyntheticModelAdapter(model)`, over `worldmodel_dx.synthetic.linear
.LinearSyntheticModel`, is the second `Hookable` synthetic adapter (`add-jacobian-lens`
design.md decision 7): its `sites()` mirrors `LayeredSyntheticModelAdapter.sites()`'s own
name/layout map exactly, but declares only `"per_frame"` (`ModelDeclaration.encode_modes`'s
own default) -- it never fits a `clip`-mode lens (design.md "Non-Goals": "lenses for `clip`
encode mode"), so it needs no `mode` argument at all.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from worldmodel_dx.core.model.protocol import ModelDeclaration, Site
from worldmodel_dx.synthetic.layered import LayeredSyntheticModel
from worldmodel_dx.synthetic.linear import LinearSyntheticModel
from worldmodel_dx.synthetic.model import SyntheticModel


class SyntheticModelAdapter(ModelDeclaration, nn.Module):
    """Wraps a `SyntheticModel` with the model protocol's `roll_out` and `ModelDeclaration`
    (design "Contracts", decision 8) -- `SyntheticModel` itself implements `encode`, `predict`
    and `get_cost` as plain methods, without any Protocol (`synthetic/model.py`'s own
    docstring, design decision 6), since `Encodes`/`Predicts`/`Costable` arrive with this
    change. Frozen: `eval()` and `requires_grad_(False)` (design decision 7) -- the fixture
    has no learnable parameters, but every adapter freezes the same way.
    """

    def __init__(self, model: SyntheticModel) -> None:
        super().__init__()
        self.model = model
        self.latent_layout = model.latent_layout
        self.history = model.history
        self.action_dim = model.action_dim
        self.eval()
        self.requires_grad_(False)

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """`(B, T, C, H, W)` pixels, uint8 or float32 in uint8/255 units, under `mode`
        (`add-input-views` design.md decisions 3, 5) -> `(B, T, D)` latents -- this fixture
        declares only `per_frame` (`ModelDeclaration.encode_modes`'s own default), so `mode`
        (once resolved from `None`) must be `"per_frame"`."""
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"SyntheticModelAdapter does not support mode {mode!r}; "
                f"choose one of {self.encode_modes}"
            )
        return self.model.encode(pixels)

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.model.predict(latent_history, actions).unsqueeze(1)

    def roll_out(self, latent_history: torch.Tensor, action_sequence: torch.Tensor) -> torch.Tensor:
        """Feed each prediction back with the next action (design decision 8): at each of
        the `H` steps of `action_sequence`, predict the next latent from the current
        `self.history`-long latent window and a matching action window, then slide both
        windows forward by one. The action window's entries before the first real action
        are zero placeholders -- harmless, since `SyntheticModel.predict` only ever reads
        the window's last frame (`synthetic/model.py`'s own docstring: "the world's
        dynamics is Markovian in state").
        """
        batch = latent_history.shape[0]
        latents = latent_history
        actions = torch.zeros(
            batch,
            self.history,
            action_sequence.shape[-1],
            dtype=action_sequence.dtype,
            device=action_sequence.device,
        )
        steps = []
        for step in range(action_sequence.shape[1]):
            actions = torch.cat([actions[:, 1:], action_sequence[:, step : step + 1]], dim=1)
            next_latent = self.predict(latents[:, -self.history :], actions)
            steps.append(next_latent)
            latents = torch.cat([latents, next_latent], dim=1)
        return torch.cat(steps, dim=1)

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        return self.model.get_cost(info_dict, action_candidates)


class LayeredSyntheticModelAdapter(ModelDeclaration, nn.Module):
    """Wraps a `LayeredSyntheticModel` (module docstring; `add-model-sites` design.md decision
    5) with the model protocol's `roll_out`, `ModelDeclaration` and `Hookable.sites()`. Frozen
    the same way `SyntheticModelAdapter` is: the fixture has no learnable parameters, but every
    adapter freezes the same way.

    The only synthetic adapter that also declares `"clip"` (`add-input-views` design.md
    decision 3, task 2.1): `encode_modes = ("per_frame", "clip")`, native mode first, so it is
    the test subject for the clip-mode contract (`specs/input-views/spec.md` "Clip mode on the
    layered fixture").
    """

    #: This fixture also supports `clip` (`add-input-views` design.md decision 3): every other
    #: adapter in this change declares only `("per_frame",)` (`ModelDeclaration`'s own default).
    encode_modes: tuple[str, ...] = ("per_frame", "clip")

    def __init__(self, model: LayeredSyntheticModel) -> None:
        super().__init__()
        self.model = model
        self.latent_layout = model.latent_layout
        self.history = model.history
        self.action_dim = model.action_dim
        self.eval()
        self.requires_grad_(False)

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """`(B, T, C, H, W)` pixels, uint8 or float32 in uint8/255 units, under `mode`
        (`add-input-views` design.md decisions 3, 5, 7) -> `(B, S, D)` latents -- `per_frame`
        (`S = T`) or `clip` (`S = T`, causal mean of the per-frame latents, task 2.1)."""
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"LayeredSyntheticModelAdapter does not support mode {mode!r}; "
                f"choose one of {self.encode_modes}"
            )
        return self.model.encode(pixels, mode=mode)

    def slot_frames(self, mode: str, n_frames: int) -> tuple[int, ...]:
        """`per_frame` and `clip` both give one slot per frame, `0..n_frames-1`
        (`add-input-views` design.md decision 7: clip slot `s` is the causal mean of frames
        `0..s`, so it is *of* frame `s`) -- overrides `ModelDeclaration.slot_frames`, which
        only implements `per_frame`."""
        if mode not in self.encode_modes:
            raise ValueError(
                f"LayeredSyntheticModelAdapter does not support mode {mode!r}; "
                f"choose one of {self.encode_modes}"
            )
        return tuple(range(n_frames))

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.model.predict(latent_history, actions).unsqueeze(1)

    def roll_out(self, latent_history: torch.Tensor, action_sequence: torch.Tensor) -> torch.Tensor:
        """Feeds each prediction back with the next action -- identical recurrence to
        `SyntheticModelAdapter.roll_out` (its own docstring), over this adapter's own
        `predict`."""
        batch = latent_history.shape[0]
        latents = latent_history
        actions = torch.zeros(
            batch,
            self.history,
            action_sequence.shape[-1],
            dtype=action_sequence.dtype,
            device=action_sequence.device,
        )
        steps = []
        for step in range(action_sequence.shape[1]):
            actions = torch.cat([actions[:, 1:], action_sequence[:, step : step + 1]], dim=1)
            next_latent = self.predict(latents[:, -self.history :], actions)
            steps.append(next_latent)
            latents = torch.cat([latents, next_latent], dim=1)
        return torch.cat(steps, dim=1)

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        return self.model.get_cost(info_dict, action_candidates)

    def sites(self, mode: str | None = None) -> Mapping[str, Site]:
        """The layered fixture's own site map (`synthetic/layered.py`'s own module docstring,
        design.md decision 5): module paths relative to this adapter's own `model` attribute,
        so `core/model/sites.py::capture_sites`/`steer_sites` resolve them with
        `self.get_submodule(...)`. Names are the same in `per_frame` and `clip` (design.md
        decision 6): only the encoder blocks' own `layout` and `slot_tokens` change -- `clip`
        reports `clip_tokens` (`(B, 1 + T*3, D)`, 3 patch tokens per slot, `synthetic/layered
        .py`'s own module docstring), `per_frame` keeps `frame_tokens`."""
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"LayeredSyntheticModelAdapter does not support mode {mode!r}; "
                f"choose one of {self.encode_modes}"
            )
        if mode == "clip":
            encoder_layout = "clip_tokens"
            encoder_kwargs: dict[str, object] = {"slot_tokens": 3}
        else:
            encoder_layout = "frame_tokens"
            encoder_kwargs = {}
        return {
            "encoder.blocks.0.resid_post": Site(
                "model.encoder.blocks.0", "encode", encoder_layout, **encoder_kwargs
            ),
            "encoder.blocks.1.resid_post": Site(
                "model.encoder.blocks.1", "encode", encoder_layout, **encoder_kwargs
            ),
            "projector.out": Site("model.projector", "encode", "frame"),
            "predictor.blocks.0.resid_post": Site(
                "model.predictor.blocks.0", "predict", "sequence"
            ),
            "predictor.out": Site("model.predictor_out", "predict", "sequence_flat"),
        }


class LinearSyntheticModelAdapter(ModelDeclaration, nn.Module):
    """Wraps a `LinearSyntheticModel` (`synthetic/linear.py`'s own module docstring;
    `add-jacobian-lens` design.md decision 7) with the model protocol's `Hookable.sites()`.
    Frozen the same way `SyntheticModelAdapter`/`LayeredSyntheticModelAdapter` are: the fixture
    has no learnable parameters (every matrix is a fixed buffer), but every adapter freezes the
    same way. Declares only `Encodes`, `Predicts` and `Hookable` -- no `RollsOut`, no
    `Costable`: `synthetic/linear.py`'s own module docstring explains why a planning cost has
    no fixture invariant to check here, and this change never rolls this fixture out.
    """

    def __init__(self, model: LinearSyntheticModel) -> None:
        super().__init__()
        self.model = model
        self.latent_layout = model.latent_layout
        self.history = model.history
        self.action_dim = model.action_dim
        self.eval()
        self.requires_grad_(False)

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """`(B, T, C, H, W)` pixels, uint8 or float32 in uint8/255 units, under `mode`
        -- this fixture declares only `per_frame` (`ModelDeclaration.encode_modes`'s own
        default) -> `(B, T, D)` latents."""
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"LinearSyntheticModelAdapter does not support mode {mode!r}; "
                f"choose one of {self.encode_modes}"
            )
        return self.model.encode(pixels, mode=mode)

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.model.predict(latent_history, actions).unsqueeze(1)

    def sites(self, mode: str | None = None) -> Mapping[str, Site]:
        """This fixture's own site map -- the same name/layout convention
        `LayeredSyntheticModelAdapter.sites()` uses (that method's own docstring), restricted
        to `frame_tokens`/`per_frame`: this fixture declares no `clip` mode."""
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"LinearSyntheticModelAdapter does not support mode {mode!r}; "
                f"choose one of {self.encode_modes}"
            )
        return {
            "encoder.blocks.0.resid_post": Site("model.encoder.blocks.0", "encode", "frame_tokens"),
            "encoder.blocks.1.resid_post": Site("model.encoder.blocks.1", "encode", "frame_tokens"),
            "projector.out": Site("model.projector", "encode", "frame"),
            "predictor.blocks.0.resid_post": Site(
                "model.predictor.blocks.0", "predict", "sequence"
            ),
            "predictor.out": Site("model.predictor_out", "predict", "sequence_flat"),
        }
