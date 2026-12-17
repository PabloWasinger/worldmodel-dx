"""Shared validation at the predictive producer/model boundary."""

from __future__ import annotations

import torch


def declared_action_dim(model: object) -> int | None:
    """Return a model's declared action width, or ``None`` for a structural test double."""
    value = getattr(model, "action_dim", None)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"model action_dim must be a positive integer, got {value!r}")
    return value


def validate_actions(
    actions: torch.Tensor,
    *,
    batch_size: int,
    steps: int,
    action_dim: int | None,
) -> None:
    """Reject non-finite, unaligned, or wrong-width actions before model prediction."""
    if not isinstance(actions, torch.Tensor) or actions.ndim != 3:
        shape = getattr(actions, "shape", None)
        raise ValueError(f"actions must have shape (B,T,A), got {shape}")
    expected = (batch_size, steps)
    if tuple(actions.shape[:2]) != expected:
        raise ValueError(
            f"actions are not aligned with the prediction context: "
            f"expected batch/time {expected}, got {tuple(actions.shape[:2])}"
        )
    if action_dim is not None and actions.shape[-1] != action_dim:
        raise ValueError(
            f"actions have width {actions.shape[-1]}, expected model action width {action_dim}"
        )
    if not torch.isfinite(actions).all():
        raise ValueError("actions must be finite before prediction")


def validate_predict_inputs(
    latent_history: torch.Tensor,
    actions: torch.Tensor,
    *,
    action_dim: int | None,
) -> None:
    """Validate the aligned latent/action tensors passed to ``model.predict``."""
    if not isinstance(latent_history, torch.Tensor) or latent_history.ndim != 3:
        shape = getattr(latent_history, "shape", None)
        raise ValueError(f"prediction context must have shape (B,T,D), got {shape}")
    validate_actions(
        actions,
        batch_size=latent_history.shape[0],
        steps=latent_history.shape[1],
        action_dim=action_dim,
    )
