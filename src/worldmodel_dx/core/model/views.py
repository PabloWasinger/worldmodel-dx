"""Input views: a run-declared pixel transform and temporal mode (proposal.md "What
Changes"; design.md decisions 1, 2, 4).

A **view** (`View(transform, mode)`) says what a model receives, instead of the model
fixing it: `transform` is a pure function over the pixel window, drawn from `TRANSFORMS`
(`raw`, the identity, and `diff`, frame differences); `mode` is how the model consumes time
(`per_frame` or, on models that declare it, `clip`), defaulting to `None`, meaning the
model's own native mode.

`canonical_view(view, encode_modes)` resolves a `View` (or the run-parameter mapping it
came from) against a model's declared `encode_modes`, and collapses the default view --
`raw` transform, native mode -- to `None`, so a default request carries no view in artifact
identity (design decision 1; the same pattern `core/model/interventions.py` uses for an
empty `interventions` sequence).

`encode_view(model, pixels, view)` is the one place every encode-stage producer calls
instead of `model.encode` directly (design decision 4): it applies the transform, calls
`model.encode` under the resolved mode, and returns `(latents, slot_frames)` -- the source
frame each output slot has seen, composed from the transform's own `source_frames` and the
model's own `slot_frames` declaration, without ever running the model to find out.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Transform:
    """A pure function over a pixel window `(B, T, C, H, W)` (design decision 2).

    Attributes:
        apply: `(B, T, C, H, W)` pixels -> `(B, T', C, H, W)` pixels, uint8 or float32 (float
            in uint8/255 units when the transform's output can be signed, such as `diff`).
        source_frames: For a window of `T` frames, the source frame (`0..T-1`) each of the
            transform's own `T'` output frames ends at.
        min_frames: The fewest input frames `apply` needs; fewer fails at preflight before any
            model loads, naming this transform and this minimum.
    """

    apply: Callable[[torch.Tensor], torch.Tensor]
    source_frames: Callable[[int], tuple[int, ...]]
    min_frames: int


def _raw_apply(pixels: torch.Tensor) -> torch.Tensor:
    """The identity transform: bitwise unchanged, dtype unchanged (uint8 stays uint8), so the
    default view's path is bitwise today's (design decision 2)."""
    return pixels


def _raw_source_frames(n_frames: int) -> tuple[int, ...]:
    return tuple(range(n_frames))


def _diff_apply(pixels: torch.Tensor) -> torch.Tensor:
    """`x[:, 1:] - x[:, :-1]`, float32 in uint8/255 units. Divides by 255 only when `pixels`
    is uint8 (design decision 2): a float input already carries uint8/255-unit values, so
    subtracting it directly (no second division) is the correct signed difference."""
    if pixels.dtype == torch.uint8:
        diff = pixels[:, 1:].to(torch.float32) - pixels[:, :-1].to(torch.float32)
        return diff / 255.0
    diff = pixels[:, 1:].to(torch.float32) - pixels[:, :-1].to(torch.float32)
    return diff


def _diff_source_frames(n_frames: int) -> tuple[int, ...]:
    return tuple(range(1, n_frames))


#: The transform registry (design decision 2): `raw` (identity) and `diff` (frame
#: differences). A run's `view.transform` names a key here; an unknown name fails at
#: preflight before any model loads.
TRANSFORMS: dict[str, Transform] = {
    "raw": Transform(apply=_raw_apply, source_frames=_raw_source_frames, min_frames=1),
    "diff": Transform(apply=_diff_apply, source_frames=_diff_source_frames, min_frames=2),
}


@dataclass(frozen=True)
class View:
    """A run's declared input view (design decision 1). `transform` names a `TRANSFORMS`
    entry; `mode` is a mode the model declares, or `None` for the model's own native mode
    (its `encode_modes[0]`)."""

    transform: str = "raw"
    mode: str | None = None

    def __post_init__(self) -> None:
        if self.transform not in TRANSFORMS:
            raise ValueError(
                f"unknown view transform {self.transform!r}; choose one of {tuple(TRANSFORMS)}"
            )


def _as_view(view: View | Mapping[str, object] | None) -> View:
    """`view` as a `View`: `None` becomes the default, a mapping (a run's own `view: {...}`
    parameter) is unpacked into `View`'s fields."""
    if view is None:
        return View()
    if isinstance(view, View):
        return view
    return View(**view)


def canonical_view(
    view: View | Mapping[str, object] | None, encode_modes: tuple[str, ...]
) -> dict[str, str] | None:
    """Resolve `view` against a model's declared `encode_modes` (native mode first):
    `view.mode`'s `None` becomes `encode_modes[0]`, and the resolved mode must be one of
    `encode_modes` -- otherwise raises, naming the model's own modes, before any model loads
    (design decision 1). Returns `None` when the result is the default view (`raw` transform,
    the native mode), so a default request's identity carries no view; otherwise a plain
    `{"transform": ..., "mode": ...}` mapping, with `mode` always resolved (never `None`).
    """
    resolved = _as_view(view)
    mode = resolved.mode if resolved.mode is not None else encode_modes[0]
    if mode not in encode_modes:
        raise ValueError(f"model does not support mode {mode!r}; choose one of {encode_modes}")
    if resolved.transform == "raw" and mode == encode_modes[0]:
        return None
    return {"transform": resolved.transform, "mode": mode}


def encode_view(
    model: object, pixels: torch.Tensor, view: View | Mapping[str, object] | None
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Apply `view`'s transform to `pixels`, call `model.encode` under its resolved mode, and
    return `(latents (B, S, D), slot_frames)` -- the source frame (`0..T-1`, `T` the window's
    own frame count) each of the `S` returned slots has seen (design decision 4). Composes
    the transform's own `source_frames(T)` with the model's own `slot_frames(mode, T')`,
    `T'` the transform's own output frame count -- never runs the model to discover this.
    """
    resolved = _as_view(view)
    transform = TRANSFORMS[resolved.transform]
    n_frames = pixels.shape[1]
    if n_frames < transform.min_frames:
        raise ValueError(
            f"view {resolved.transform!r} needs at least {transform.min_frames} frames, "
            f"got {n_frames}"
        )

    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    mode = resolved.mode if resolved.mode is not None else encode_modes[0]
    if mode not in encode_modes:
        raise ValueError(f"model does not support mode {mode!r}; choose one of {encode_modes}")

    transformed = transform.apply(pixels)
    latents = model.encode(transformed, mode=mode)

    source_frames = transform.source_frames(n_frames)
    slot_indices = model.slot_frames(mode, transformed.shape[1])
    slot_frames = tuple(source_frames[index] for index in slot_indices)
    return latents, slot_frames
