"""Violation registry: `Window`, the `Violation` protocol, `register`, `available`, `get`,
and the four violations -- freeze, time reversal, target teleport (within episode), and
cross-episode -- ported from the previous repository's PR #40 `voe-first-try` branch,
`src/jepa_interp/voe/violations.py`, math and seeds unchanged (design "Contracts":
instruments/_common/violations.py; decision 1: "Violations are pure transforms registered
by name, ported as the PR wrote them; the producer applies them and calls the model once
per violation").

Pure over window tensors (proposal "What Changes": "the violation registry and the four
violations ported from the PR, pure over window tensors"): no model, no environment, no
Hydra -- `core/artifacts/surprise.py`'s producer is the
only caller that applies a registered violation and hands its output to a model.

Implemented by task 2.2, against `tests/instruments/_common/test_violations.py` (task 2.1):
the PR's own tests of `violations.py`, ported from `origin/voe-first-try` in
`$WMDX_LEGACY_REPO`, plus each violation's determinism under its own seed and that it
leaves the window's history frames unchanged.

A *violation* takes a real window (the model's expectation is computed from its real
history) and returns a counterpart with the **same history** and an **altered target
frame**. The surprise is how far the model's prediction of the next latent falls from
that substituted outcome. This mirrors the Violation-of-Expectation (VoE) paradigm:
predict in representation space and measure the distance to the observed outcome.

Tier 0 (here) are the generic violations: they need only ``(pixels, action)`` and run
today over any dataset. They alter the target by reusing a real frame selected by the
producer. State-aware (tier 1) and simulator-rendered (tier 2) violations are out of
scope for this change (design "Decisions" 4; proposal "Non-goals").

One rename from the origin: `TargetTeleportWithinEpViolation.name` was
`target_teleport_within_ep`; design.md's `requires.yaml` fixes the ported registry's name
as `target_teleport`. The transform itself (math) is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import torch


@dataclass
class Window:
    """A batch of transition windows.

    Shapes follow the training/eval convention: ``pixels`` ``(B, T, C, H, W)``,
    ``action`` ``(B, T, A)``. The predictor is causal, so within a window of ``T`` frames
    the last transition predicts frame ``T-1`` (the *target*) from the preceding history.
    A violation rewrites that target frame.

    ``state`` (``(B, T, S)`` ground truth) is optional and only consumed by state-aware
    violations (tier 1); when present it is kept consistent with the rewritten pixels so
    downstream probes read a coherent window. ``episode`` (``(B,)`` episode id) is
    optional and used by cross-episode violations and by the episode-clustered bootstrap.
    The producer may attach an explicit target partner payload. It is consumed row-wise by
    ``cross_episode`` and keeps partner selection independent of model batching.
    """

    pixels: torch.Tensor
    action: torch.Tensor
    state: torch.Tensor | None = None
    episode: torch.Tensor | None = None
    partner_pixels: torch.Tensor | None = None
    partner_state: torch.Tensor | None = None
    partner_episode: torch.Tensor | None = None
    # Internal provenance for the archived batch-local cross-episode fallback.  This is
    # populated only by that sampler; explicit producer payloads already carry identities
    # outside the pure transform.
    partner_rows: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.pixels.ndim != 5:
            raise ValueError(f"Expected pixels shaped (B,T,C,H,W), got {tuple(self.pixels.shape)}")
        if self.action.ndim != 3:
            raise ValueError(f"Expected action shaped (B,T,A), got {tuple(self.action.shape)}")
        if self.pixels.shape[:2] != self.action.shape[:2]:
            raise ValueError(
                "pixels and action must share (B, T): "
                f"{tuple(self.pixels.shape[:2])} vs {tuple(self.action.shape[:2])}"
            )
        if self.state is not None and self.state.shape[:2] != self.pixels.shape[:2]:
            raise ValueError(
                "state must share (B, T) with pixels: "
                f"{tuple(self.state.shape[:2])} vs {tuple(self.pixels.shape[:2])}"
            )
        if self.episode is not None and self.episode.shape != (self.pixels.shape[0],):
            raise ValueError(
                f"episode must be (B,)={self.pixels.shape[0]}, got {tuple(self.episode.shape)}"
            )

        if self.partner_pixels is not None:
            if self.partner_pixels.ndim not in (4, 5):
                raise ValueError(
                    "partner_pixels must be (B,C,H,W) or (B,T,C,H,W), got "
                    f"{tuple(self.partner_pixels.shape)}"
                )
            if self.partner_pixels.shape[0] != self.pixels.shape[0]:
                raise ValueError(
                    "partner_pixels must have the recipient batch size: "
                    f"{self.pixels.shape[0]}, got {tuple(self.partner_pixels.shape)}"
                )
            if self.partner_pixels.ndim == 5 and self.partner_pixels.shape[1] != self.num_frames:
                raise ValueError(
                    "partner_pixels must share the recipient frame count: "
                    f"{self.num_frames}, got {tuple(self.partner_pixels.shape)}"
                )
            if (
                self.partner_pixels.ndim == 5
                and self.partner_pixels.shape[2:] != self.pixels.shape[2:]
            ):
                raise ValueError(
                    "partner_pixels must share frame shape with pixels: "
                    f"{tuple(self.pixels.shape[2:])} vs {tuple(self.partner_pixels.shape[2:])}"
                )
            if (
                self.partner_pixels.ndim == 4
                and self.partner_pixels.shape[1:] != self.pixels.shape[2:]
            ):
                raise ValueError(
                    "partner_pixels target must share frame shape with pixels: "
                    f"{tuple(self.pixels.shape[2:])} vs {tuple(self.partner_pixels.shape[1:])}"
                )
        if self.partner_state is not None:
            if self.partner_state.ndim not in (2, 3):
                raise ValueError(
                    f"partner_state must be (B,S) or (B,T,S), got {tuple(self.partner_state.shape)}"
                )
            if self.partner_state.shape[0] != self.pixels.shape[0]:
                raise ValueError(
                    "partner_state must have the recipient batch size: "
                    f"{self.pixels.shape[0]}, got {tuple(self.partner_state.shape)}"
                )
            if self.partner_state.ndim == 3 and self.partner_state.shape[1] != self.num_frames:
                raise ValueError(
                    "partner_state must share the recipient frame count: "
                    f"{self.num_frames}, got {tuple(self.partner_state.shape)}"
                )
            if self.state is not None and self.partner_state.shape[-1] != self.state.shape[-1]:
                raise ValueError(
                    "partner_state must share the state feature shape: "
                    f"{tuple(self.state.shape[-1:])} vs {tuple(self.partner_state.shape[-1:])}"
                )
        if self.partner_episode is not None and self.partner_episode.shape != (
            self.pixels.shape[0],
        ):
            raise ValueError(
                "partner_episode must be (B,)="
                f"{self.pixels.shape[0]}, got {tuple(self.partner_episode.shape)}"
            )
        if self.partner_rows is not None and self.partner_rows.shape != (self.pixels.shape[0],):
            raise ValueError(
                "partner_rows must be (B,)="
                f"{self.pixels.shape[0]}, got {tuple(self.partner_rows.shape)}"
            )

    @property
    def batch_size(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def num_frames(self) -> int:
        return int(self.pixels.shape[1])


@runtime_checkable
class Violation(Protocol):
    """Maps a real window to a substituted-target window (same history, altered target).

    ``magnitude`` (0..1) and ``rng`` are part of the contract so a protocol runner can
    drive every violation uniformly; tier-0 swaps are discrete, so ``magnitude`` is a
    no-op for them (dose-response is a tier-2 affair) and ``rng`` is only used where a
    random partner is picked.
    """

    name: str
    tier: int
    requires: tuple[str, ...]

    def __call__(
        self, real: Window, *, magnitude: float = 1.0, rng: torch.Generator | None = None
    ) -> Window: ...


REGISTRY: dict[str, Violation] = {}


def register(violation: Violation) -> Violation:
    """Register a violation instance under its ``name`` (idempotent per name)."""
    if violation.name in REGISTRY:
        raise ValueError(f"Violation {violation.name!r} is already registered")
    REGISTRY[violation.name] = violation
    return violation


def available() -> list[str]:
    """Registered violation names, sorted."""
    return sorted(REGISTRY)


def get(name: str) -> Violation:
    if name not in REGISTRY:
        raise KeyError(f"Unknown violation {name!r}; available: {available()}")
    return REGISTRY[name]


# --- helpers ----------------------------------------------------------------


def _replace_target(
    real: Window, last_pixels: torch.Tensor, last_state: torch.Tensor | None
) -> Window:
    """A copy of ``real`` whose final frame (the target) is overwritten.

    History (frames ``:-1``) and the whole action sequence are left untouched -- the
    model's expectation is built from the *real* history and the *real* action it took;
    only the outcome it is compared against is substituted.
    """
    pixels = real.pixels.clone()
    pixels[:, -1] = last_pixels
    state = real.state
    if state is not None and last_state is not None:
        state = state.clone()
        state[:, -1] = last_state
    return replace(real, pixels=pixels, state=state)


def _partner_target_pixels(real: Window) -> torch.Tensor:
    """Return the explicit partner's target frame from either accepted payload shape."""
    if real.partner_pixels is None:
        raise ValueError("cross_episode has no explicit partner_pixels payload")
    return real.partner_pixels if real.partner_pixels.ndim == 4 else real.partner_pixels[:, -1]


def _partner_target_state(real: Window) -> torch.Tensor | None:
    """Return the explicit partner's target state from either accepted payload shape."""
    if real.partner_state is None:
        return None
    return real.partner_state if real.partner_state.ndim == 2 else real.partner_state[:, -1]


def _require_frames(real: Window, minimum: int, name: str) -> None:
    if real.num_frames < minimum:
        raise ValueError(
            f"Violation {name!r} needs at least {minimum} frames, got {real.num_frames}"
        )


def _cross_partner(real: Window, rng: torch.Generator | None) -> torch.Tensor:
    """A permutation of batch indices with ``perm[i] != i`` and, when episode ids are
    present, ``episode[perm[i]] != episode[i]`` -- so every sample's target is swapped for
    a *different episode*'s target. Returns a CPU LongTensor (the caller moves it to the
    data device)."""
    batch_size = real.batch_size
    if batch_size < 2:
        raise ValueError("cross_episode needs a batch of at least 2 windows")
    episode = None if real.episode is None else real.episode.tolist()
    perm = torch.empty(batch_size, dtype=torch.long)
    for i in range(batch_size):
        if episode is None:
            candidates = [j for j in range(batch_size) if j != i]
        else:
            candidates = [j for j in range(batch_size) if j != i and episode[j] != episode[i]]
        if not candidates:
            raise ValueError(
                "cross_episode found no different-episode partner for a window; "
                "the batch is a single episode -- shuffle windows or enlarge the batch"
            )
        choice = int(torch.randint(len(candidates), (1,), generator=rng).item())
        perm[i] = candidates[choice]
    return perm


# --- tier 0: generic violations (need only pixels; run over any dataset) -----


@dataclass
class FreezeViolation:
    """Outcome = the last *history* frame: nothing moved despite the action.

    The world is frozen -- inertia/agency violated. Equivalent to the ``copy_last``
    baseline, kept here as a named violation for symmetry.
    """

    name: str = "freeze"
    tier: int = 0
    requires: tuple[str, ...] = ("pixels",)

    def __call__(
        self, real: Window, *, magnitude: float = 1.0, rng: torch.Generator | None = None
    ) -> Window:
        _require_frames(real, 2, self.name)
        last_state = None if real.state is None else real.state[:, -2]
        return _replace_target(real, real.pixels[:, -2], last_state)


@dataclass
class TimeReversalViolation:
    """Outcome = the frame *before* the last history frame: dynamics run backward.

    The model expects the trajectory to step forward; it observes it step back.
    """

    name: str = "time_reversal"
    tier: int = 0
    requires: tuple[str, ...] = ("pixels",)

    def __call__(
        self, real: Window, *, magnitude: float = 1.0, rng: torch.Generator | None = None
    ) -> Window:
        _require_frames(real, 3, self.name)
        last_state = None if real.state is None else real.state[:, -3]
        return _replace_target(real, real.pixels[:, -3], last_state)


@dataclass
class TargetTeleportViolation:
    """Outcome = the earliest frame of the *same* window: a within-episode jump.

    A real configuration of this episode, but several frameskip steps away, placed as the
    one-step outcome -- a teleport. Tier 0 reaches only as far as the window's own frames;
    a true far-across-the-episode teleport (an episode frame pool) is out of scope for
    this change.

    Renamed from the origin's ``target_teleport_within_ep`` to ``target_teleport``
    (design.md's ``requires.yaml`` fixes the ported registry's name); the transform is
    unchanged.
    """

    name: str = "target_teleport"
    tier: int = 0
    requires: tuple[str, ...] = ("pixels",)

    def __call__(
        self, real: Window, *, magnitude: float = 1.0, rng: torch.Generator | None = None
    ) -> Window:
        _require_frames(real, 2, self.name)
        last_state = None if real.state is None else real.state[:, 0]
        return _replace_target(real, real.pixels[:, 0], last_state)


@dataclass
class CrossEpisodeViolation:
    """Outcome = another (different-episode) window's target frame.

    The producer can supply a target payload from another episode. Direct callers may omit
    it and use the historical batch-local sampler; producer paths use explicit payloads so
    partner identity is independent of batching.
    """

    name: str = "cross_episode"
    tier: int = 0
    requires: tuple[str, ...] = ("pixels",)

    def __call__(
        self, real: Window, *, magnitude: float = 1.0, rng: torch.Generator | None = None
    ) -> Window:
        _require_frames(real, 2, self.name)
        if real.partner_pixels is not None or real.partner_episode is not None:
            if real.partner_pixels is None or real.partner_episode is None:
                raise ValueError(
                    "cross_episode explicit payload requires partner_pixels and partner_episode"
                )
            if real.episode is None:
                raise ValueError("cross_episode explicit payload requires recipient episode")
            if torch.any(real.partner_episode == real.episode):
                raise ValueError(
                    "cross_episode explicit partners must come from a different episode"
                )
            return _replace_target(real, _partner_target_pixels(real), _partner_target_state(real))
        perm = _cross_partner(real, rng).to(real.pixels.device)
        last_state = None if real.state is None else real.state[perm, -1]
        return replace(
            _replace_target(real, real.pixels[perm, -1], last_state),
            partner_rows=perm,
        )


register(FreezeViolation())
register(TimeReversalViolation())
register(TargetTeleportViolation())
register(CrossEpisodeViolation())
