"""`measure(train_latents, train_targets_state, predicted, real, rollouts_targets_state,
rollouts_window_episodes=None, *, window_episodes=None, history=None, angle_dims=None,
exclude_dims=(), alpha, scale_targets, seed=0, params=None) -> {"per_horizon": [{"horizon",
"total", "floor", "drift", "angle_err_deg"}],
"valid_dims", "dim_names"}` (design "Contracts": `instruments/probing/frozen_rollout_probe/
measure.py`; `unify-probes` design.md decision 5: "`frozen_rollout_probe` fits with the
head's fit"): a linear probe fit once on train latents with `core/artifacts/linear_fit.py::
fit_ridge` -- the same closed-form solver a `linear` head's own `kind: linear` path calls --
and frozen, applied unchanged to decode both the `rollouts` artifact's `predicted` and `real`
arrays at every horizon -- a pure function over arrays that imports no model, no environment
and no Hydra.

First version, rejected during implementation: a `readout` head alias fixed at
`projector.out`. That requires `Hookable`, which the fixture presets (`synthetic:perfect`,
`copy`) do not declare, by design ("Hookable declaration is honest"); the runner-integration
suite showed the instrument skipping there, breaking the "Copy preset" scenario. Reading the
`latents` artifact and fitting `fit_ridge` directly keeps this instrument model-agnostic:
there is still one probe implementation (the same fit a `linear` head uses), the decoder is
simply not stored as a head artifact (`unify-probes` design.md decision 5).

Ports `src/jepa_interp/probing/rollout_probe.py` (`WMDX_LEGACY_REPO` at commit 2e5abcb,
port-module skill "Provenance"): `total` decodes `predicted` against the truth at the
horizon offset, `floor` decodes `real` against that same truth, `drift` compares decoded
`predicted` against decoded `real` (design decision 5, the origin's `total = drift + floor`
identity on the errors). Angle dimensions expand to sin/cos before scoring and shift
`exclude_dims` accordingly (decision 6); per-dimension R² stays over `valid_dims`, with
angle error in degrees reported beside it.

The runner passes the producing rollout's history in
`params["meta"]["rollouts"]["rollout_history"]`; a direct-array caller without that
provenance must provide `history` explicitly. When both are available they must agree. The
target index is `history - 1 + horizon`; the target window may be longer than `history + H`,
so history is never inferred from its shape. The rollout episode ids use the alias-qualified
`rollouts_window_episodes` name because the train latents and rollouts can both store a
`window_episodes` array. Direct callers may retain the legacy `window_episodes` keyword;
when both names are supplied their validated vectors must agree exactly.

`train_latents`/`train_targets_state` accept either an already-reduced `(N, D)` array or a
raw `(N, T, D)` window (task 4.2 fix): `instruments._common.probes.last_observed_step`
reduces the latter to the last observed step before fitting the frozen probe, mirroring
`generalize-runner-dispatch` decision 4 ("the runner never slices; an instrument that wants
the last frame slices") -- the `predicted`/`real`/`rollouts_targets_state` arrays are never
sliced this way, since their own time axis (rollout horizon / long-window offset) is what
this instrument reads.

`history`'s own keyword parameter and the `(N, D)`/`(N, T, D)` tolerance implemented by task
4.2 of the change that ported this instrument; the closed-form `fit_ridge` decoder by
`unify-probes` task 3.1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from worldmodel_dx.core.artifacts.linear_fit import fit_ridge
from worldmodel_dx.instruments._common.probes import (
    circular_error_deg,
    degenerate_dims,
    last_observed_step,
    mean_valid,
    target_dim_names,
)

#: The single target key this adapter decodes (matching `static_probe._TARGET_KEY`): every
#: probing instrument in this change reads the `latents`/`rollouts` artifacts' `targets_state`
#: array (proposal "What Changes").
_TARGET_KEY = "state"

_COMPARISONS = ("total", "floor", "drift")

_HISTORY_UNSET = object()


def measure(
    train_latents: np.ndarray,
    train_targets_state: np.ndarray,
    predicted: np.ndarray,
    real: np.ndarray,
    rollouts_targets_state: np.ndarray,
    rollouts_window_episodes: np.ndarray | None = None,
    *,
    window_episodes: np.ndarray | None = None,
    history: Any = _HISTORY_UNSET,
    angle_dims: tuple[int, int] | None = None,
    exclude_dims: Sequence[int] = (),
    alpha: float,
    scale_targets: bool,
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a linear probe once on `(train_latents, train_targets_state)` with
    `core/artifacts/linear_fit.py::fit_ridge` -- the same closed-form solver a `linear`
    head's own `kind: linear` path calls (`unify-probes` design.md decision 5: "fits its
    decoder with `linear_fit.fit_ridge`, the same function a `linear` head uses") -- freeze
    it, and decode the `rollouts` artifact's `predicted`/`real` arrays at every horizon with
    `LinearFit.predict` -- a pure function over arrays that imports no model, no environment
    and no Hydra.

    `predicted`/`real` are `(N, H, latent_dim)`; `rollouts_targets_state` is `(N, history +
    H, target_dim)`, the *long* window `produce_rollouts(..., targets=...)` stores (design
    decision 1) -- the truth at horizon `h` (1-indexed) sits at
    `rollouts_targets_state[:, history - 1 + h, :]`, the same offset `rollout_latents`
    (`core/artifacts/rollouts.py`) uses to pick `real` out of the encoded window
    (`latents[:, history - 1 + h]`).

    `angle_dims` is a `(sin_index, cos_index)` pair into the ALREADY-DECODED target space
    (the origin's own `_angle_error_deg` convention, `rollout_probe.py`), not the
    pre-expansion single-angle index `run_probe_battery.exclude_dims` uses -- by the time it
    reaches this adapter, `rollouts_targets_state` is already in
    whatever space the caller chose (angle expansion, if any, happens upstream of `measure`,
    decision 6). `exclude_dims` is likewise post-expansion: a plain sequence of dimension
    indices to force out of `valid_dims` regardless of statistical degeneracy.

    Every R² is normalized by `Var(truth)`, including `drift` (ported unchanged from
    `rollout_probe.py`'s module docstring: "Every R^2 uses Var(s_{t+h}) as its denominator,
    including drift, whose reference is P(z_{t+h})" -- a textbook R² for drift, normalized
    by `Var(decode(real))`, would sit on a different scale from `total`/`floor` and break
    the identity `total_error = drift_error + floor_error` the origin's docstring states).
    """
    predicted = np.asarray(predicted)
    real = np.asarray(real)
    if predicted.ndim != 3 or real.ndim != 3:
        raise ValueError(
            f"Expected predicted/real shaped (N, H, D), got {predicted.shape}/{real.shape}"
        )
    if predicted.shape != real.shape:
        raise ValueError(
            f"predicted and real must have identical shape, got {predicted.shape}/{real.shape}"
        )
    n_horizons = predicted.shape[1]
    if n_horizons == 0:
        raise ValueError("No horizons to score; the rollout produced nothing")
    targets = np.asarray(rollouts_targets_state)
    if targets.ndim != 3:
        raise ValueError(f"Expected rollouts_targets_state shaped (N, T, D), got {targets.shape}")
    n_rows = predicted.shape[0]
    if targets.shape[0] != n_rows:
        raise ValueError(
            "rollouts_targets_state must be row-aligned with predicted and real rollout rows"
        )
    episodes = _rollout_episode_ids(
        rollouts_window_episodes,
        window_episodes,
        row_count=n_rows,
    )

    explicit_history = (
        None if history is _HISTORY_UNSET else _positive_integral_history(history, label="history")
    )
    producer_history = _producer_history(params)
    if explicit_history is not None and producer_history is not None:
        if explicit_history != producer_history:
            raise ValueError("explicit history conflicts with producer rollout_history")
        resolved_history = explicit_history
    elif producer_history is not None:
        resolved_history = producer_history
    elif explicit_history is not None:
        resolved_history = explicit_history
    else:
        raise ValueError(
            "target alignment is unavailable: provide explicit history or rollout producer metadata"
        )

    if resolved_history < 1 or resolved_history - 1 + n_horizons >= targets.shape[1]:
        raise ValueError(
            f"rollouts_targets_state has {targets.shape[1]} frames for {n_horizons} horizons; "
            f"history {resolved_history} does not provide every requested target frame"
        )

    fit = fit_ridge(
        last_observed_step(np.asarray(train_latents, dtype=np.float64)),
        last_observed_step(np.asarray(train_targets_state, dtype=np.float64)),
        alpha=alpha,
        scale_targets=scale_targets,
    )

    def decode(latents: np.ndarray) -> np.ndarray:
        return fit.predict(latents)

    n_dims = fit.weight.shape[0]
    truths = [
        np.asarray(targets[:, resolved_history - 1 + h, :], dtype=np.float64)
        for h in range(1, n_horizons + 1)
    ]
    degenerate = set(degenerate_dims(np.concatenate(truths, axis=0)))
    excluded = {int(d) for d in exclude_dims}
    valid_dims = [i for i in range(n_dims) if i not in degenerate and i not in excluded]

    per_horizon: list[dict[str, Any]] = []
    for index, h in enumerate(range(1, n_horizons + 1)):
        truth = truths[index]
        decoded_predicted = decode(predicted[:, index, :])
        decoded_real = decode(real[:, index, :])

        sides = {
            "total": (decoded_predicted, truth),
            "floor": (decoded_real, truth),
            "drift": (decoded_predicted, decoded_real),
        }
        entry: dict[str, Any] = {"horizon": h}
        for name in _COMPARISONS:
            left, right = sides[name]
            per_dim = _r2_per_dim_against_truth(left, right, truth)
            entry[name] = {
                "r2_per_dim": [float(v) for v in per_dim],
                "r2_valid_dims": mean_valid(list(per_dim), valid_dims),
            }
        entry["angle_err_deg"] = _angle_error_deg(decoded_predicted, decoded_real, angle_dims)
        per_horizon.append(entry)

    return {
        "per_horizon": per_horizon,
        "valid_dims": valid_dims,
        "dim_names": list(target_dim_names(_TARGET_KEY, n_dims)),
        "degenerate_dims": sorted(degenerate),
        "excluded_dims": sorted(excluded),
        "n_test_windows": int(len(episodes)),
        "n_test_episodes": int(len(np.unique(episodes))) if len(episodes) else 0,
    }


def _producer_history(params: Mapping[str, Any] | None) -> int | None:
    """Return the rollout producer's recorded history, when runner provenance is present."""
    if params is None:
        return None
    if not isinstance(params, Mapping):
        raise ValueError("rollout producer metadata must be a mapping")
    if "meta" not in params:
        return None
    meta = params["meta"]
    if not isinstance(meta, Mapping):
        raise ValueError("rollout producer metadata must be a mapping")
    if "rollouts" not in meta:
        return None
    rollouts = meta["rollouts"]
    if not isinstance(rollouts, Mapping) or "rollout_history" not in rollouts:
        raise ValueError("rollout producer metadata does not provide rollout_history")
    return _positive_integral_history(
        rollouts["rollout_history"],
        label="producer rollout_history",
    )


def _positive_integral_history(value: Any, *, label: str) -> int:
    """Validate an exact positive integer provenance value without lossy coercion."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{label} must be a positive integer")
    return result


def _rollout_episode_ids(
    rollouts_window_episodes: np.ndarray | None,
    window_episodes: np.ndarray | None,
    *,
    row_count: int,
) -> np.ndarray:
    """Resolve and validate runner-qualified or legacy direct rollout identity vectors."""
    qualified = _validate_rollout_episode_ids(
        rollouts_window_episodes,
        row_count=row_count,
    )
    direct = _validate_rollout_episode_ids(window_episodes, row_count=row_count)
    if qualified is None and direct is None:
        raise ValueError("rollout episode identities are unavailable")
    if qualified is not None and direct is not None:
        if not np.array_equal(qualified, direct):
            raise ValueError("conflicting rollout episode identities")
        return qualified
    return qualified if qualified is not None else direct


def _validate_rollout_episode_ids(
    episode_ids: np.ndarray | None,
    *,
    row_count: int,
) -> np.ndarray | None:
    """Return one row-aligned integral rollout identity vector, when supplied."""
    if episode_ids is None:
        return None
    ids = np.asarray(episode_ids)
    if ids.ndim != 1:
        raise ValueError("rollout episode identities must be one-dimensional")
    if len(ids) != row_count:
        raise ValueError("rollout episode identities must be row-aligned with rollout rows")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("rollout episode identities must be integer ids")
    return ids


def _r2_per_dim_against_truth(left: np.ndarray, right: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """`1 - MSE(left, right) / Var(truth)` per dimension: the origin's own denominator
    (`rollout_probe.py::_r2_per_dim`, ported unchanged), shared by all three comparisons so
    they stay subtractable (module docstring above)."""
    mse = ((left - right) ** 2).mean(axis=0)
    variance = truth.var(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(variance > 0.0, 1.0 - mse / variance, np.nan)


def _angle_error_deg(
    left: np.ndarray, right: np.ndarray, angle_dims: tuple[int, int] | None
) -> float | None:
    """Mean absolute angular error in degrees between `left`/`right`'s `(sin, cos)` columns
    at `angle_dims`, wrapped to `[0, 180]`. The math itself (`atan2` reconstruction plus the
    wraparound so 359° vs. 1° reads as 2°, not 358°) now lives in `instruments._common.
    probes.circular_error_deg` (change `add-derived-targets`, task 1.1, design decision 2);
    this adapter only slices out the `(sin, cos)` pair at `angle_dims` and averages the
    per-row result into the single float this module's `entry["angle_err_deg"]` reports."""
    if angle_dims is None:
        return None
    i_sin, i_cos = angle_dims
    left_pair = left[:, [i_sin, i_cos]]
    right_pair = right[:, [i_sin, i_cos]]
    return float(circular_error_deg(left_pair, right_pair).mean())
