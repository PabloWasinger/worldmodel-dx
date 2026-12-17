"""The model protocol (design "Contracts"; ADR-0019, ADR-0010).

Implements the capability protocols every latent world model is checked against:
`Encodes.encode(pixels) -> latents`, `Predicts.predict(latent_history, actions) ->
next_latent (B, 1, D)`, `RollsOut.roll_out(latent_history, action_sequence) -> latents
(B, H, D)`, `Decodes.decode(latents) -> pixels`, stable-worldmodel's
`Costable.get_cost(info_dict, action_candidates) -> (B, N)`, and `Hookable.sites() ->
Mapping[str, Site]` (named points inside a model a producer can capture or steer without
knowing its module paths, `add-model-sites` design decision 1 -- `capture_sites`/`steer_sites`
live in `sites.py`, not here); the `ModelDeclaration` mixin (`latent_layout`, `history`,
`action_dim`, `capabilities()`); and `capabilities_of(model)`, which computes the declared set
from `isinstance` checks against the protocols above. Populated by the change
`add-model-protocol`; `Hookable` and `Site` by `add-model-sites`. `Encodes.encode`'s `mode`
parameter and `ModelDeclaration.encode_modes`/`slot_frames` are added by `add-input-views`
design.md decisions 1 and 3 -- a model declares the modes it supports (native mode first)
and the slot frames a window gives under each, without running a forward pass;
`core/model/views.py::encode_view` is the one caller that resolves them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

#: `Site.stage`'s allowed values (design.md decision 2): the model call that fires the site.
_SITE_STAGES = ("encode", "predict")

#: `Site.layout`'s allowed values (design.md decision 2): the shape convention a captured or
#: steered tensor follows, so a producer can reshape it without model-specific code.
#: `clip_tokens` (`add-input-views` design.md decision 6) is `(B, prefix + S*P, F)`: a clip's
#: own prefix tokens followed by `S` slots of `P` patch tokens each -- only a mode a model
#: declares (`ModelDeclaration.encode_modes`) may report a site with this layout.
_SITE_LAYOUTS = ("frame_tokens", "frame", "sequence", "sequence_flat", "clip_tokens")


#: `Site.read`'s allowed values (backbone-adapter design.md decision 3): whether the site
#: hooks a submodule's output (the default) or its first positional input.
_SITE_READS = ("output", "input")


@dataclass(frozen=True)
class Site:
    """One named point inside a `Hookable` model (design.md decision 2; token and read-mode
    fields added by backbone-adapter design.md decision 3).

    Attributes:
        module: Dotted path to the submodule this site hooks, relative to the adapter that
            declares it (never a raw path into the caller's own frame of reference).
        stage: The model call whose forward pass fires this site -- `"encode"` or `"predict"`.
        layout: The tensor-shape convention the site's captured or steered value follows --
            `"frame_tokens"` (`(B*T, K, F)`, token 0 is CLS), `"frame"` (`(B*T, F)`),
            `"sequence"` (`(B, C, F)`), or `"sequence_flat"` (`(B*C, F)`).
        prefix: For a `"frame_tokens"` site, the number of leading tokens (e.g. a CLS token)
            that `tokens: mean` and `where: patches` skip. Defaults to `1`, matching every site
            declared before this field existed.
        cls: Whether token 0 is a CLS token that `tokens: cls` and `where: cls` may read.
            Defaults to `True`, matching every site declared before this field existed.
        read: `"output"` (the default) hooks the submodule's output; `"input"` hooks its first
            positional input -- honest for a site like `resid_mid`, which is a norm's input,
            not any submodule's own output.
        index: For a submodule whose output is a tuple, the element this site reads. Only valid
            with `read="output"`.
        steer_via: The canonical name of a steerable site that carries the same edit as this
            one, named in the refusal when this site (necessarily `read="input"`) is steered.
        slot_tokens: For a `clip_tokens` site, the number of patch tokens per slot (`P`) --
            required exactly when `layout == "clip_tokens"` (`add-input-views` design.md
            decision 6).
    """

    module: str
    stage: str
    layout: str
    prefix: int = 1
    cls: bool = True
    read: str = "output"
    index: int | None = None
    steer_via: str | None = None
    slot_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.stage not in _SITE_STAGES:
            raise ValueError(f"Site.stage must be one of {_SITE_STAGES}, got {self.stage!r}")
        if self.layout not in _SITE_LAYOUTS:
            raise ValueError(f"Site.layout must be one of {_SITE_LAYOUTS}, got {self.layout!r}")
        if self.read not in _SITE_READS:
            raise ValueError(f"Site.read must be one of {_SITE_READS}, got {self.read!r}")
        if self.prefix < 0:
            raise ValueError(f"Site.prefix must be >= 0, got {self.prefix!r}")
        if self.cls and self.prefix == 0:
            raise ValueError(
                "Site.cls requires a non-zero Site.prefix (a CLS token occupies one of the "
                f"prefix tokens), got prefix={self.prefix!r}"
            )
        if self.index is not None and self.read == "input":
            raise ValueError("Site.index is only valid with read='output', got read='input'")
        if self.layout == "clip_tokens" and self.slot_tokens is None:
            raise ValueError("Site.slot_tokens is required when Site.layout == 'clip_tokens'")
        if self.layout != "clip_tokens" and self.slot_tokens is not None:
            raise ValueError("Site.slot_tokens is only valid with layout='clip_tokens'")


@runtime_checkable
class Encodes(Protocol):
    """A model that encodes pixel histories into latents."""

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """`(B, T, C, H, W)` pixels, uint8 or float32 in uint8/255 units, under `mode` (one of
        `ModelDeclaration.encode_modes`, defaulting to `None` -- the model's own native mode)
        -> `(B, S, D)` float32 latents, `S` the number of slots that mode gives for `T`
        frames (`add-input-views` design.md decisions 3, 5)."""
        ...


@runtime_checkable
class Predicts(Protocol):
    """A model that predicts the next latent from a latent history and actions."""

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """`(B, history, D)` latents and `(B, history, A)` actions -> `(B, 1, D)`."""
        ...


@runtime_checkable
class RollsOut(Protocol):
    """A model that rolls a latent history forward over a sequence of future actions."""

    def roll_out(self, latent_history: torch.Tensor, action_sequence: torch.Tensor) -> torch.Tensor:
        """`(B, history, D)` latents and `(B, H, A)` actions -> `(B, H, D)`."""
        ...


@runtime_checkable
class Decodes(Protocol):
    """A model that decodes latents back to pixels.

    Declared but not yet implemented by any adapter of this change (proposal.md
    "What Changes"; design.md "Out of scope") -- no adapter's `capabilities()` includes it.
    """

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """`(B, T, D)` latents -> `(B, T, C, H, W)` pixels."""
        ...


@runtime_checkable
class Costable(Protocol):
    """A model that scores action candidates against a goal (stable-worldmodel's signature)."""

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        """`info_dict` (at least `pixels`, `goal`) and `(B, N, H, A)` candidates -> `(B, N)`."""
        ...


@runtime_checkable
class Hookable(Protocol):
    """A model that declares named sites a producer can capture or steer without knowing its
    module paths (`add-model-sites` design.md decision 1). `capabilities_of` picks this up
    structurally: an adapter is `Hookable` exactly when it implements `sites()`, never by a
    hand-set flag (spec.md "Hookable declaration is honest") -- so an adapter that has not
    declared any site (every synthetic preset but `layered`, until a family adds its own map)
    correctly reports no `Hookable` capability.
    """

    def sites(self, mode: str | None = None) -> Mapping[str, Site]:
        """The adapter's own named sites for `mode` (one of `ModelDeclaration.encode_modes`,
        defaulting to the model's own native mode), ordered, keyed by canonical name. Names
        are the same across modes; layout, `prefix` and `cls` may differ (`add-input-views`
        design.md decision 6)."""
        ...


#: Every capability protocol `capabilities_of` checks a model against, in the order the spec
#: lists them (spec.md "Capability protocols with honest declarations").
_CAPABILITY_PROTOCOLS: tuple[type, ...] = (
    Encodes,
    Predicts,
    RollsOut,
    Decodes,
    Costable,
    Hookable,
)


def capabilities_of(model: object) -> frozenset[str]:
    """The capability protocols `model` satisfies, by name -- computed structurally from
    `isinstance` checks against `_CAPABILITY_PROTOCOLS` (design decision 1), never read off a
    hand-set attribute. `ModelDeclaration.capabilities()` is defined in terms of this, so a
    model's declaration cannot drift from what it actually implements.
    """
    return frozenset(
        protocol.__name__ for protocol in _CAPABILITY_PROTOCOLS if isinstance(model, protocol)
    )


def model_device(model: object) -> torch.device:
    """The device `model`'s own parameters or buffers live on (`add-lens-goals` design.md
    decision 2/3 fix, 2026-09-27): a task-window producer moves its own start context,
    action history and demonstrated actions here before calling `model.encode`/`model.predict`
    -- the same "adapter is the one place every caller is covered from" convention
    `families/lewm/adapter.py::LewmModel.device` already documents for its own family, made
    generic here so a producer never special-cases which model family it is talking to.

    Tries `torch.nn.Parameter`s first, falling back to buffers: a fixture such as
    `synthetic/linear.py::LinearSyntheticModel` registers every one of its fixed matrices as a
    buffer (`register_buffer`), never a `Parameter` (it has none to freeze), so a parameters-
    only search would raise `StopIteration` on it. Defaults to CPU for a model with neither --
    never expected in practice, but total rather than raising.
    """
    if isinstance(model, torch.nn.Module):
        parameter = next(model.parameters(), None)
        if parameter is not None:
            return parameter.device
        buffer = next(model.buffers(), None)
        if buffer is not None:
            return buffer.device
    return torch.device("cpu")


class ModelDeclaration:
    """The declarations every model-protocol adapter carries (design.md "Contracts").

    `latent_layout`, `history` and `action_dim` are set by the adapter's own `__init__` (this
    mixin only declares that they exist, as class-level type annotations -- it does not
    default them, since there is no sensible repository-wide default). `capabilities()` needs
    no such per-adapter work: it reports `capabilities_of(self)`, so it can never claim a
    capability the adapter does not actually implement, or omit one it does (design decision
    1; spec.md "Declaration matches implementation").
    """

    latent_layout: str
    history: int
    action_dim: int

    #: The modes this model's `encode` accepts, native mode first (`add-input-views` design.md
    #: decision 3). Every adapter of this change declares only `("per_frame",)`; a model that
    #: also supports `clip` (the layered fixture, `add-input-views` task 2.1) overrides this.
    encode_modes: tuple[str, ...] = ("per_frame",)

    def capabilities(self) -> frozenset[str]:
        return capabilities_of(self)

    def slot_frames(self, mode: str, n_frames: int) -> tuple[int, ...]:
        """The source frame (`0..n_frames-1`) each output slot ends at, for `mode` and a
        window of `n_frames` frames -- computed without running the model (design decision
        3). The default, `per_frame`, gives one slot per frame: `0..n_frames-1`. Raises if
        `mode` is not one of `self.encode_modes`, naming them; a mode other than `per_frame`
        needs its own override (the layered fixture's `clip`, task 2.1)."""
        if mode not in self.encode_modes:
            raise ValueError(
                f"{type(self).__name__} does not support mode {mode!r}; "
                f"choose one of {self.encode_modes}"
            )
        if mode == "per_frame":
            return tuple(range(n_frames))
        raise NotImplementedError(
            f"{type(self).__name__} does not implement slot_frames for mode {mode!r}"
        )
