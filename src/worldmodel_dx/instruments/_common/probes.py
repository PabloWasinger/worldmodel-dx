"""instruments._common.probes: shared probe helpers behind the three probing instruments
(design "Contracts": `instruments/_common/probes.py`; decisions 2, 3, 6).

Ports, math unchanged (port-module skill, "Port": "Keep the math byte for byte, change only
the interface"), from `WMDX_LEGACY_REPO` at commit 2e5abcb:

- `src/jepa_interp/probing/state_probe.py`: `run_heldout_probe`, `flatten_time`,
  `target_dim_names`, `fit_ridge_pipeline`, `unscale_ridge_coefficients`,
  `normalize_hidden_layers` (`run_ridge_probe`, `fit_ridge_weights`, `fit_probe` and
  `linear_probe_as_affine` were also ported here; `unify-probes` design.md decision 6
  removed them once the `linear` head's own closed-form fit,
  `core/artifacts/linear_fit.py::fit_ridge`, left them with no remaining caller).
- `src/jepa_interp/probing/battery.py`: `run_probe_battery`, `expand_angle_dims`,
  `degenerate_dims`, `shift_dims_after_angle_expansion`, `expand_std_for_angle_dims`,
  `expand_dim_names_for_angle_dims` (`intra_world_recovery` was also ported here;
  `unify-probes` design.md decision 6 removed it, with no remaining caller) -- plus the
  module's private `_r2_per_dim`/`_r2_valid`/`_mean_valid`, renamed here to the public
  `r2_per_dim`/`r2_valid`/`mean_valid` design.md's Contracts section names, since every
  probing instrument (task 3.2) calls them directly instead of only `run_probe_battery`
  itself.
- `src/jepa_interp/probing/mdl.py`: the whole module (`online_code_mdl`).
- `src/jepa_interp/probing/gate.py`: `check_h1_gate`, renamed here to `check_gate` per
  design.md's Contracts line -- the verdict math (pass/marginal/fail against a selectivity
  threshold) is untouched; only the H1-specific name moves, since this module now backs
  every probing instrument, not only the static probe's H1 gate.

`src/jepa_interp/probing/bootstrap.py`'s `clustered_bootstrap_ci` (`run_probe_battery` needs
it for the R2 confidence interval, design decision 7, "the shared bootstrap") used to be
inlined here too; `unify-probes` design.md decision 6 made `_common/bootstrap.py`'s own copy
the only bootstrap on the probe path, so this module now imports it from there instead.

Every probe instrument (`static_probe`, `mdl`, `frozen_rollout_probe`) is a thin adapter from
artifact arrays to these functions' arguments (decision 3: "the battery is ported, not
rewritten"); ADR-0020 applies to every number this module produces. `degenerate_dims` and
`r2_valid` are why every probe reports `valid_dims` instead of a raw mean R² (proposal "Why":
"R² of a constant dimension is 1 for free").

`last_observed_step` is not a port (no `WMDX_LEGACY_REPO` equivalent exists -- the origin's
`extract_features` already handed `run_probe_battery` pre-reduced `(N, D)` arrays, design
"Context"): it is the shared `(N, T, D) -> (N, D)` reduction `static_probe`, `mdl` and
`frozen_rollout_probe` each apply to a `train`/`test` `latents`/`targets_state` window the
runner hands them raw (`generalize-runner-dispatch` decision 4: "the runner never slices;
an instrument that wants the last frame slices"), added by task 4.2.

Implemented by task 2.2; `last_observed_step` by task 4.2.
"""

from __future__ import annotations

import logging
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from worldmodel_dx.instruments._common.bootstrap import clustered_bootstrap_ci

logger = logging.getLogger(__name__)

# =====================================================================================
# ported from state_probe.py: linear/MLP probes for decoding ground-truth state from
# embeddings.
# =====================================================================================

TimestepMode = Literal["last", "all"]

# Known field order per ``(world, target key)``. Keyed by world so a 7-dim ``state`` in
# a different world is NOT silently labelled with PushT's field names; callers that
# can't resolve the world (or hit an unlisted one) fall back to the generic
# "{key}_{i}".
TARGET_DIM_NAMES: dict[tuple[str, str], tuple[str, ...]] = {
    ("pusht", "state"): (
        "agent_x",
        "agent_y",
        "block_x",
        "block_y",
        "block_angle",
        "agent_vx",
        "agent_vy",
    ),
}


def target_dim_names(key: str, n_dims: int, *, world: str | None = None) -> tuple[str, ...]:
    """Dimension names for a ``(world, target key)``, falling back to generic
    ``{key}_{i}`` when the world is unknown or the listed names don't match
    ``n_dims`` (a different world, or a schema change)."""
    names = TARGET_DIM_NAMES.get((world, key), ()) if world is not None else ()
    if len(names) != n_dims:
        return tuple(f"{key}_{i}" for i in range(n_dims))
    return names


def last_observed_step(array: np.ndarray) -> np.ndarray:
    """`(N, T, D) -> (N, D)`, the last observed step of a raw runner-supplied window; a
    `(N, D)` array (already reduced -- a direct caller's own arrays, e.g. this module's own
    tests) passes through unchanged (task 4.2: `generalize-runner-dispatch` decision 4, "the
    runner never slices; an instrument that wants the last frame slices" -- `static_probe`,
    `mdl` and `frozen_rollout_probe` each reduce their `train`/`test` `latents` and
    `targets_state` windows this way before probing them, the same slice
    `state_probe.flatten_time(..., timestep="last")` selects for the torch-tensor path
    above). Not a port: no `WMDX_LEGACY_REPO` equivalent exists, since the origin's
    `extract_features` (design "Context") already handed `run_probe_battery` pre-reduced
    `(N, D)` arrays."""
    array = np.asarray(array)
    if array.ndim == 3:
        return array[:, -1, :]
    if array.ndim == 2:
        return array
    raise ValueError(f"Expected a (N, D) or (N, T, D) array, got shape {array.shape}")


def flatten_time(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    *,
    timestep: TimestepMode,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align embeddings and targets either at the final step or all sequence steps."""
    if embeddings.ndim != 3:
        raise ValueError(f"Expected embeddings shape (B,T,D), got {tuple(embeddings.shape)}")
    if targets.ndim != 3:
        raise ValueError(f"Expected targets shape (B,T,Y), got {tuple(targets.shape)}")
    if embeddings.shape[:2] != targets.shape[:2]:
        raise ValueError(
            "Embeddings and targets must share batch/time dimensions, "
            f"got {tuple(embeddings.shape[:2])} and {tuple(targets.shape[:2])}"
        )

    if timestep == "last":
        return embeddings[:, -1].detach().cpu(), targets[:, -1].detach().cpu()
    if timestep == "all":
        emb = embeddings.reshape(-1, embeddings.shape[-1])
        tgt = targets.reshape(-1, targets.shape[-1])
        return emb.detach().cpu(), tgt.detach().cpu()
    raise ValueError(f"Unsupported timestep mode {timestep!r}")


@dataclass(frozen=True)
class HeldOutProbeResult:
    r2: float
    r2_shuffled_control: float
    selectivity: float
    n_train: int
    n_test: int
    # Per-dimension R2 of the shuffled-label control fit -- the real fit's
    # per-dim R2 is already derivable by the caller from the returned
    # predictions, but the control fit's predictions were never returned, so
    # a per-dim `selectivity` needs this exposed explicitly.
    r2_shuffled_control_per_dim: tuple[float, ...] = ()


def run_heldout_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    kind: Literal["linear", "mlp"] = "linear",
    alpha: float = 1.0,
    hidden: int | tuple[int, ...] | list[int] = 256,
    max_iter: int = 300,
    mlp_alpha: float = 1e-3,
    early_stopping: bool = True,
    scale_targets: bool = False,
    seed: int = 0,
) -> tuple[HeldOutProbeResult, np.ndarray]:
    """Fit a probe on a caller-provided split and score it on held-out data.

    The caller decides the split (rather than a random one, which would be leaky for
    citable numbers), so the eval suite can train on manifest train episodes and test on
    manifest test episodes. Returns the result plus the test predictions, so confidence
    intervals can be bootstrapped without refitting.

    The MLP probe regularizes primarily via ``early_stopping`` (a validation
    slice is carved out of ``x_train`` — never the test set — so it adapts model
    capacity per call without an outer search) plus a mild ``mlp_alpha`` L2.
    This keeps the MLP a fair superset of the linear probe, so the nonlinearity
    gap (MLP − linear) is meaningful instead of an underfit/overfit artifact.
    """
    for name, array in (("x_train", x_train), ("y_train", y_train)):
        if array.ndim != 2:
            raise ValueError(f"Expected {name} shape (N,D), got {array.shape}")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Feature/target length mismatch between x and y arrays")
    if len(x_train) < 5:
        raise ValueError("Need at least five training samples to fit a probe.")

    # early_stopping needs a non-degenerate validation slice; on tiny data
    # (smoke runs) fall back to no early stopping so the fit doesn't error.
    safe_early_stopping = bool(early_stopping) and len(x_train) >= 30
    probe_kwargs = dict(
        alpha=alpha,
        hidden=hidden,
        max_iter=max_iter,
        seed=seed,
        mlp_alpha=mlp_alpha,
        early_stopping=safe_early_stopping,
        scale_targets=scale_targets,
    )
    probe = _make_probe(kind, **probe_kwargs)
    probe.fit(x_train, y_train)
    y_pred = np.asarray(probe.predict(x_test)).reshape(len(x_test), -1)
    r2 = _r2(y_test, y_pred)

    rng = np.random.default_rng(seed)
    y_control = y_train[rng.permutation(len(y_train))]
    control = _make_probe(kind, **probe_kwargs)
    control.fit(x_train, y_control)
    y_control_pred = np.asarray(control.predict(x_test)).reshape(len(x_test), -1)
    r2_control = _r2(y_test, y_control_pred)

    result = HeldOutProbeResult(
        r2=r2,
        r2_shuffled_control=r2_control,
        selectivity=r2 - r2_control,
        n_train=len(x_train),
        n_test=len(x_test),
        r2_shuffled_control_per_dim=tuple(r2_per_dim(y_test, y_control_pred)),
    )
    return result, y_pred


def fit_ridge_pipeline(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    alpha: float = 1.0,
):
    """Fit and return the ``StandardScaler + Ridge`` pipeline itself, so a caller can both
    extract a raw-space steering direction (``unscale_ridge_coefficients``) and reuse the
    *same* fit as a readout probe (``pipeline.predict``) -- one fit serves both purposes
    instead of fitting Ridge twice on the same data.
    """
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    pipeline.fit(features, targets)
    return pipeline


def unscale_ridge_coefficients(pipeline) -> np.ndarray:
    """Map a fitted pipeline's ``coef_`` back to raw (pre-``StandardScaler``)
    feature space.

    ``Ridge.coef_`` is fit on standardized features ``z = (x - mean) /
    scale``, so ``y = coef_ @ z = (coef_ / scale) @ x + const``: the raw-space
    direction is ``coef_`` divided elementwise by the scaler's per-feature
    ``scale_``. Without this correction, adding ``coef_`` straight to a raw
    embedding mixes weights from differently-scaled latent dimensions.
    """
    scaler = pipeline.named_steps["standardscaler"]
    coef = np.atleast_2d(pipeline.named_steps["ridge"].coef_)
    return coef / scaler.scale_[np.newaxis, :]


def _make_probe(
    kind: str,
    *,
    alpha: float,
    hidden: int | tuple[int, ...] | list[int],
    max_iter: int,
    seed: int,
    mlp_alpha: float = 1e-3,
    early_stopping: bool = True,
    scale_targets: bool = False,
):
    def maybe_scale_target(estimator):
        if not scale_targets:
            return estimator
        return TransformedTargetRegressor(
            regressor=estimator,
            transformer=StandardScaler(),
        )

    if kind == "linear":
        return maybe_scale_target(make_pipeline(StandardScaler(), Ridge(alpha=alpha)))
    if kind == "mlp":
        from sklearn.neural_network import MLPRegressor

        mlp_kwargs: dict = dict(
            hidden_layer_sizes=normalize_hidden_layers(hidden),
            alpha=mlp_alpha,
            max_iter=max_iter,
            random_state=seed,
        )
        if early_stopping:
            # Carve a validation slice out of x_train (NOT the test set) and stop
            # at its plateau: adaptive capacity control per fit, no outer search.
            mlp_kwargs.update(early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
        return maybe_scale_target(make_pipeline(StandardScaler(), MLPRegressor(**mlp_kwargs)))
    raise ValueError(f"Unsupported probe kind {kind!r}; expected 'linear' or 'mlp'")


def normalize_hidden_layers(hidden: int | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Return sklearn's canonical hidden-layer tuple."""
    if isinstance(hidden, int):
        return (hidden,)
    return tuple(int(v) for v in hidden)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred, multioutput="uniform_average"))


# =====================================================================================
# ported from battery.py: the probe battery (H1, `protocolo_experimental.md` §3) --
# linear + MLP probes, Hewitt-Liang control task, the baseline trio (random encoder,
# raw pixels, nonlinearity gap), plus the optional MDL reinforcement. Pure functions
# over already-extracted arrays -- no dataset/Hydra/model knowledge.
# =====================================================================================


def run_probe_battery(
    *,
    train_features: np.ndarray,
    test_features: np.ndarray,
    train_targets: dict[str, np.ndarray],
    test_targets: dict[str, np.ndarray],
    train_pixels: np.ndarray,
    test_pixels: np.ndarray,
    random_encoder_features: Sequence[tuple[np.ndarray, np.ndarray]],
    test_window_episodes: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 1.0,
    mlp_hidden: int | tuple[int, ...] | list[int] = (256, 128),
    mlp_max_iter: int = 300,
    mlp_alpha: float = 1e-3,
    mlp_early_stopping: bool = True,
    scale_targets: bool = False,
    control_gate: float = 0.05,
    seed: int = 0,
    n_bootstrap_resamples: int = 1000,
    bootstrap_confidence: float = 0.95,
    run_mdl: bool = False,
    history_targets: frozenset[str] = frozenset(),
    train_history_features: np.ndarray | None = None,
    test_history_features: np.ndarray | None = None,
    exclude_dims: Mapping[str, Sequence[int]] = types.MappingProxyType({}),
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """One battery per target key in ``train_targets``/``test_targets``.

    Returns ``(results, arrays)``. ``results[key]`` has linear/mlp r2 (plus
    per-dimension r2, so one badly-decoded variable is visible instead of
    averaged away), selectivity, the baseline trio, the nonlinearity gap
    (gated on the MLP clearing its own shuffled-label control), and — if
    ``run_mdl`` — the MDL codelength. ``arrays`` holds the held-out
    predictions for downstream figures.

    ``exclude_dims`` (``{target_key: [dim, ...]}``) forces dimensions OUT of
    ``*_valid_dims`` regardless of whether they are statistically degenerate
    -- e.g. a velocity dim that is real (not constant) but structurally
    unrecoverable from a single static frame in every world, not just the one
    where it happens to sit at zero. Indices are in the SAME space as
    ``angle_dims`` (pre sin/cos-expansion); the caller is responsible for
    shifting them if it also expands an angle
    (:func:`shift_dims_after_angle_expansion`). Reported separately from the
    auto-detected ``degenerate_dims`` so the two reasons for exclusion stay
    distinguishable in the output.
    """
    mlp_hidden = normalize_hidden_layers(mlp_hidden)
    results: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for key in train_targets:
        y_train, y_test = train_targets[key], test_targets[key]
        linear, linear_pred = run_heldout_probe(
            train_features,
            y_train,
            test_features,
            y_test,
            kind="linear",
            alpha=alpha,
            scale_targets=scale_targets,
            seed=seed,
        )
        mlp, mlp_pred = run_heldout_probe(
            train_features,
            y_train,
            test_features,
            y_test,
            kind="mlp",
            hidden=mlp_hidden,
            max_iter=mlp_max_iter,
            mlp_alpha=mlp_alpha,
            early_stopping=mlp_early_stopping,
            scale_targets=scale_targets,
            seed=seed,
        )
        pixels, pixels_pred = run_heldout_probe(
            train_pixels,
            y_train,
            test_pixels,
            y_test,
            kind="linear",
            alpha=alpha,
            scale_targets=scale_targets,
            seed=seed,
        )
        random_fits = [
            run_heldout_probe(
                r_train,
                y_train,
                r_test,
                y_test,
                kind="linear",
                alpha=alpha,
                scale_targets=scale_targets,
                seed=seed,
            )
            for r_train, r_test in random_encoder_features
        ]
        random_r2 = [fit.r2 for fit, _ in random_fits]
        # A target dimension that is constant on the held-out set makes R2
        # undefined; scoring it anyway hands every probe AND every baseline a
        # free 1.0/0.0. Report which dimensions those are and re-aggregate over
        # the rest, for the probes and the baselines alike, so the comparison
        # "encoder vs raw pixels" is made on the same, well-defined dimensions.
        n_dims = y_test.reshape(len(y_test), -1).shape[1]
        degenerate = degenerate_dims(y_test)
        excluded = sorted(set(exclude_dims.get(key, ())) & set(range(n_dims)))
        valid = [i for i in range(n_dims) if i not in degenerate and i not in excluded]
        if degenerate:
            logger.warning(
                "Target=%s: dimensions %s are constant on the held-out set -> their R2 is "
                "undefined and NOT interpretable. Report `r2_valid_dims` (mean over %d of "
                "%d dimensions), not `r2`.",
                key,
                degenerate,
                len(valid),
                n_dims,
            )
        if excluded:
            logger.info(
                "Target=%s: dimensions %s manually excluded from *_valid_dims via "
                "`exclude_dims` (not necessarily degenerate -- e.g. a velocity dim that is "
                "real but unrecoverable from a single static frame).",
                key,
                excluded,
            )
        r2_ci = clustered_bootstrap_ci(
            lambda indices, y_test=y_test, linear_pred=linear_pred: _r2(
                y_test[indices], linear_pred[indices]
            ),
            test_window_episodes,
            n_resamples=n_bootstrap_resamples,
            confidence=bootstrap_confidence,
            rng=rng,
        )
        # The MLP must clear its own control to be a trustworthy nonlinearity
        # probe: a |shuffled-control R2| above the gate means it overfit (it
        # memorized random labels), so MLP < linear says nothing about the
        # representation. Gate the gap's validity on it.
        control_ok = abs(mlp.r2_shuffled_control) <= control_gate
        if not control_ok:
            logger.warning(
                "Target=%s: MLP shuffled-control R2=%.3f exceeds gate %.3f -> the "
                "probe overfits; nonlinearity_gap is NOT interpretable.",
                key,
                mlp.r2_shuffled_control,
                control_gate,
            )
        random_valid = [r2_valid(y_test, pred, valid) for _, pred in random_fits]
        # Per-dim decompositions of `selectivity` and `nonlinearity_gap`, and
        # their degenerate-dim-excluded averages -- same fix as `r2_valid_dims`
        # (#1), applied to the two derived quantities that used to be
        # aggregated over ALL dims (including constant ones) with no way to
        # see which dimension drove them.
        linear_r2_per_dim = r2_per_dim(y_test, linear_pred)
        mlp_r2_per_dim = r2_per_dim(y_test, mlp_pred)
        selectivity_per_dim = [
            real - control
            for real, control in zip(
                linear_r2_per_dim, linear.r2_shuffled_control_per_dim, strict=True
            )
        ]
        nonlinearity_gap_per_dim = [
            mlp_d - linear_d
            for mlp_d, linear_d in zip(mlp_r2_per_dim, linear_r2_per_dim, strict=True)
        ]
        target_result: dict[str, Any] = {
            "target_scaled": scale_targets,
            "mlp_hidden": list(mlp_hidden),
            # Dimensions whose R2 is undefined (constant target), and the
            # dimensions the `*_valid_dims` aggregates are averaged over.
            "degenerate_dims": degenerate,
            "excluded_dims": excluded,
            "valid_dims": valid,
            "linear": {
                "r2": linear.r2,
                "r2_valid_dims": r2_valid(y_test, linear_pred, valid),
                "r2_ci": list(r2_ci),
                "r2_per_dim": linear_r2_per_dim,
                "r2_shuffled_control": linear.r2_shuffled_control,
                "r2_shuffled_control_per_dim": list(linear.r2_shuffled_control_per_dim),
                "selectivity": linear.selectivity,
                "selectivity_per_dim": selectivity_per_dim,
                "selectivity_valid_dims": mean_valid(selectivity_per_dim, valid),
            },
            "mlp": {
                "r2": mlp.r2,
                "r2_valid_dims": r2_valid(y_test, mlp_pred, valid),
                "r2_per_dim": mlp_r2_per_dim,
                "r2_shuffled_control": mlp.r2_shuffled_control,
                "control_ok": control_ok,
            },
            "nonlinearity_gap": mlp.r2 - linear.r2,
            "nonlinearity_gap_valid": control_ok,
            "nonlinearity_gap_per_dim": nonlinearity_gap_per_dim,
            "nonlinearity_gap_valid_dims": mean_valid(nonlinearity_gap_per_dim, valid),
            "baselines": {
                "random_encoder": {
                    "r2_per_seed": random_r2,
                    "r2_mean": float(np.mean(random_r2)) if random_r2 else None,
                    "r2_per_dim_per_seed": [r2_per_dim(y_test, pred) for _, pred in random_fits],
                    "r2_valid_dims_per_seed": random_valid,
                    "r2_valid_dims_mean": (
                        float(np.mean([v for v in random_valid if v is not None]))
                        if any(v is not None for v in random_valid)
                        else None
                    ),
                },
                "raw_pixels": {
                    "r2": pixels.r2,
                    "r2_valid_dims": r2_valid(y_test, pixels_pred, valid),
                    "r2_per_dim": r2_per_dim(y_test, pixels_pred),
                },
            },
        }
        if run_mdl:
            real_mdl = online_code_mdl(train_features, y_train, alpha=alpha, seed=seed)
            shuffled_y = y_train[np.random.default_rng(seed).permutation(len(y_train))]
            control_mdl = online_code_mdl(train_features, shuffled_y, alpha=alpha, seed=seed)
            target_result["mdl"] = {
                "codelength_bits": real_mdl.codelength_bits,
                "uniform_codelength_bits": real_mdl.uniform_codelength_bits,
                "compression": real_mdl.compression,
                "compression_shuffled_control": control_mdl.compression,
            }
        if key in history_targets:
            if train_history_features is None or test_history_features is None:
                raise ValueError(
                    f"Target {key!r} is in history_targets but no history features "
                    "were extracted (dynamic quantities such as velocity need them)."
                )
            history_linear, history_pred = run_heldout_probe(
                train_history_features,
                y_train,
                test_history_features,
                y_test,
                kind="linear",
                alpha=alpha,
                scale_targets=scale_targets,
                seed=seed,
            )
            history_ci = clustered_bootstrap_ci(
                lambda indices, y_test=y_test, history_pred=history_pred: _r2(
                    y_test[indices], history_pred[indices]
                ),
                test_window_episodes,
                n_resamples=n_bootstrap_resamples,
                confidence=bootstrap_confidence,
                rng=rng,
            )
            target_result["history_linear"] = {
                "r2": history_linear.r2,
                "r2_ci": list(history_ci),
                "r2_per_dim": r2_per_dim(y_test, history_pred),
                "r2_shuffled_control": history_linear.r2_shuffled_control,
                "selectivity": history_linear.selectivity,
            }
            arrays[f"probe_{key}_history_linear_pred"] = history_pred
        results[key] = target_result
        arrays[f"probe_{key}_y_true"] = y_test
        arrays[f"probe_{key}_linear_pred"] = linear_pred
        arrays[f"probe_{key}_mlp_pred"] = mlp_pred
    return results, arrays


def degenerate_dims(y_true: np.ndarray, *, tol: float = 1e-8) -> list[int]:
    """Indices of target dimensions that are constant on the held-out set.

    R2 is undefined for a constant target (its denominator is the target's
    variance, which is zero). sklearn does not error: it returns 1.0 when the
    prediction happens to be exact and 0.0 otherwise, so a constant dimension
    silently contributes a free 1.0 (or a free 0.0) to the ``uniform_average``
    R2. That is a scoring artifact, never evidence about the representation.

    This bites in practice: in the PushT ``square`` variant ``agent_vx`` and
    ``agent_vy`` are identically zero for the whole dataset, so the linear
    probe scored 1.0 on both and its 7-dim mean read 0.912 while the mean over
    the 5 real dimensions is 0.876 (`experiments/2026-08-17_h4_probe_matrix.md`).
    """
    y = y_true.reshape(len(y_true), -1)
    return [i for i in range(y.shape[1]) if float(np.std(y[:, i])) <= tol]


def expand_angle_dims(
    y: np.ndarray,
    dims: Sequence[int],
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Replace each z-scored angle dimension with ``[sin(theta), cos(theta)]``.

    A raw angle (e.g. PushT's ``block_angle % 2*pi``) has a wraparound
    discontinuity at ``0 == 2*pi`` that no linear probe can represent, which
    silently caps its R2 well below what is actually recoverable: on the
    source PushT world, decoding ``[sin, cos]`` instead of theta raises R2
    from 0.778 to 0.913 (`informe/informe.tex`, table ``tab:h1``). ``y`` is
    z-scored (the probe pipeline's dataset targets always are); ``mean``/
    ``std`` are the per-dimension stats used to normalize it, so the angle is
    denormalized before taking sin/cos and the other dimensions are passed
    through untouched. Downstream fitting re-standardizes per column
    (``scale_targets``), so the mixed scale of the expanded array is fine.

    ``dims`` are indices into the ORIGINAL (pre-expansion) dimension count;
    each replaced dimension shifts every later index by +1 in the output.
    """
    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    std = np.asarray(std, dtype=np.float64).reshape(-1)
    dims = sorted(set(int(d) for d in dims))
    columns = []
    for i in range(y.shape[1]):
        if i in dims:
            raw = y[:, i] * std[i] + mean[i]
            columns.append(np.sin(raw))
            columns.append(np.cos(raw))
        else:
            columns.append(y[:, i])
    return np.stack(columns, axis=1).astype(np.float32)


def shift_dims_after_angle_expansion(dims: Sequence[int], angle_dims: Sequence[int]) -> list[int]:
    """Remap indices (e.g. for ``exclude_dims``) from the ORIGINAL, pre-
    expansion dimension space into the space :func:`expand_angle_dims`
    produces: each angle dim before ``i`` replaces one column with two, so
    every later index shifts by +1. A ``dims`` entry that IS an angle dim has
    no single post-expansion index (it becomes two columns) and is dropped
    with a warning -- excluding an angle wholesale is not this function's job.
    """
    angle_sorted = sorted(set(int(a) for a in angle_dims))
    shifted = []
    for i in dims:
        i = int(i)
        if i in angle_sorted:
            logger.warning(
                "shift_dims_after_angle_expansion: dim %d is itself an angle_dims entry -- "
                "it expands to two columns (sin, cos), not one; dropping it from the shifted "
                "list. Exclude the sin/cos columns explicitly if that is the intent.",
                i,
            )
            continue
        shifted.append(i + sum(1 for a in angle_sorted if a < i))
    return shifted


def expand_std_for_angle_dims(std: np.ndarray, angle_dims: Sequence[int]) -> np.ndarray:
    """Per-dimension std remapped from the ORIGINAL space into the one
    :func:`expand_angle_dims` produces.

    ``column_stats_by_key`` holds the z-score stats of the RAW target columns,
    but probe targets live in the post-expansion space, so converting a
    z-scored error back to physical units needs the std lined up with the
    latter. Each expanded angle column carries ``1.0``: ``expand_angle_dims``
    denormalizes theta before taking sin/cos, so those two columns are already
    in raw units and must not be rescaled again.
    """
    std = np.asarray(std, dtype=np.float64).reshape(-1)
    angle_sorted = sorted(set(int(a) for a in angle_dims))
    out: list[float] = []
    for i in range(len(std)):
        if i in angle_sorted:
            out.extend((1.0, 1.0))
        else:
            out.append(float(std[i]))
    return np.asarray(out, dtype=np.float64)


def expand_dim_names_for_angle_dims(names: Sequence[str], angle_dims: Sequence[int]) -> list[str]:
    """Dimension names remapped from the ORIGINAL space into the one
    :func:`expand_angle_dims` produces.

    ``target_dim_names`` knows the RAW schema (PushT's ``state`` is 7
    columns, one of them ``block_angle``), so names must be resolved at the
    raw width and expanded here -- asking for names at the post-expansion width
    silently falls through to the generic ``{key}_{i}`` fallback, which is the
    only column-index map a persisted artifact carries.

    Each angle column becomes ``sin_<name>`` / ``cos_<name>``, matching
    :func:`expand_angle_dims`'s column order. Names stay in the raw target's
    vocabulary, so a generic ``state_5`` keeps referring to RAW dim 5 even
    after an earlier angle shifted it to column 6.
    """
    angle_sorted = sorted(set(int(a) for a in angle_dims))
    out: list[str] = []
    for i, name in enumerate(names):
        if i in angle_sorted:
            out.extend((f"sin_{name}", f"cos_{name}"))
        else:
            out.append(str(name))
    return out


def r2_valid(y_true: np.ndarray, y_pred: np.ndarray, valid: list[int]) -> float | None:
    """``uniform_average`` R2 restricted to non-degenerate dimensions."""
    if not valid:
        return None
    y_t = y_true.reshape(len(y_true), -1)
    y_p = y_pred.reshape(len(y_pred), -1)
    return _r2(y_t[:, valid], y_p[:, valid])


def mean_valid(values_per_dim: Sequence[float], valid: list[int]) -> float | None:
    """Mean of a per-dimension quantity restricted to non-degenerate dims.

    ``uniform_average`` R2 is itself the unweighted mean of per-dim R2, so this
    is exactly ``r2_valid`` for any quantity built by subtracting two R2
    arrays (selectivity, nonlinearity_gap) -- no need for the underlying
    predictions, only the already-computed per-dim values.
    """
    if not valid:
        return None
    return float(np.mean([values_per_dim[i] for i in valid]))


def r2_per_dim(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    """Per-target-dimension R2 (raw_values), so a single badly-decoded
    variable (e.g. block angle) is visible instead of averaged away by the
    scalar R2."""
    per_dim = r2_score(y_true, y_pred, multioutput="raw_values")
    return [float(v) for v in np.atleast_1d(per_dim)]


def circular_error_deg(pred_sin_cos: np.ndarray, true_sin_cos: np.ndarray) -> np.ndarray:
    """Per-row angular error in degrees between two `(N, 2)` `(sin, cos)` arrays, wrapped
    to `[0, 180]` (change `add-derived-targets`, task 1.1; design decision 2 -- moved,
    math unchanged, from `probing/frozen_rollout_probe/measure.py::_angle_error_deg`, itself
    ported from the origin's `rollout_probe.py`). `atan2` reconstructs each angle from a
    possibly off-unit-circle `(sin, cos)` prediction; the difference is wrapped through
    `atan2(sin(delta), cos(delta))` so 359 degrees against 1 degree reads as 2 degrees, not
    358 (spec.md `derived-targets/spec.md`, scenario "Wraparound"). Both `frozen_rollout_
    probe` (a single mean float, `angle_dims is None` short-circuiting to `None`) and the
    head `derived` benchmark (per-window values, for its own bootstrap) call this."""
    pred = np.asarray(pred_sin_cos, dtype=np.float64)
    true = np.asarray(true_sin_cos, dtype=np.float64)
    pred_angle = np.arctan2(pred[:, 0], pred[:, 1])
    true_angle = np.arctan2(true[:, 0], true[:, 1])
    delta = pred_angle - true_angle
    wrapped = np.arctan2(np.sin(delta), np.cos(delta))
    return np.degrees(np.abs(wrapped))


# =====================================================================================
# ported from mdl.py (Voita & Titov, arXiv:2003.12298): online-code description length.
# =====================================================================================

_MIN_STD = 1e-6
_LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class MDLResult:
    codelength_bits: float
    uniform_codelength_bits: float
    compression: float
    n_blocks: int


def online_code_mdl(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    alpha: float = 1.0,
    seed: int = 0,
    fractions: Sequence[float] = (0.1, 0.2, 0.4, 0.8, 1.0),
) -> MDLResult:
    """Online-code MDL: reveal training data in growing blocks, refit after
    each, and sum the Gaussian negative log-likelihood of each new block
    under the model fit on the data revealed so far. The first block has no
    model yet, so it is coded under the global (x-free) Gaussian — the
    "uniform code" baseline, also reported in full over the whole set for
    comparison.

    Reinforces the control-task selectivity check against "the probe learns
    from noise": a probe that merely memorizes idiosyncrasies of the training
    set should need close to the full *uniform* codelength to transmit the
    labels, while a probe that recovers real structure compresses them
    substantially. Adapted to continuous regression targets (the original
    paper is about classification): each block's labels are coded under a
    Gaussian noise model fit from the previous blocks' residuals, so
    codelength is a negative log-likelihood in nats, converted to bits.
    """
    if x_train.ndim != 2 or y_train.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got x={x_train.shape}, y={y_train.shape}")
    if len(x_train) != len(y_train):
        raise ValueError(f"Length mismatch: {len(x_train)} != {len(y_train)}")
    n = len(x_train)
    if n < 10:
        raise ValueError("Need at least ten samples for online-code MDL.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    x, y = x_train[order], y_train[order]

    edges = sorted({max(1, min(n, round(f * n))) for f in fractions})
    if edges[-1] != n:
        edges.append(n)

    total_nats = 0.0
    start = 0
    for end in edges:
        if start == 0:
            sigma = np.maximum(y.std(axis=0), _MIN_STD)
            mean = y.mean(axis=0)
            block_pred = np.broadcast_to(mean, (end - start, y.shape[1]))
        else:
            probe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            probe.fit(x[:start], y[:start])
            train_pred = np.asarray(probe.predict(x[:start])).reshape(start, -1)
            sigma = np.maximum((y[:start] - train_pred).std(axis=0), _MIN_STD)
            block_pred = np.asarray(probe.predict(x[start:end])).reshape(end - start, -1)
        total_nats += _gaussian_nll_nats(y[start:end], block_pred, sigma)
        start = end

    uniform_sigma = np.maximum(y.std(axis=0), _MIN_STD)
    uniform_pred = np.broadcast_to(y.mean(axis=0), y.shape)
    uniform_nats = _gaussian_nll_nats(y, uniform_pred, uniform_sigma)

    bits_per_nat = 1.0 / np.log(2.0)
    codelength_bits = total_nats * bits_per_nat
    uniform_codelength_bits = uniform_nats * bits_per_nat
    return MDLResult(
        codelength_bits=float(codelength_bits),
        uniform_codelength_bits=float(uniform_codelength_bits),
        compression=float(uniform_codelength_bits - codelength_bits),
        n_blocks=len(edges),
    )


def _gaussian_nll_nats(y: np.ndarray, pred: np.ndarray, sigma: np.ndarray) -> float:
    residual = (y - pred) / sigma
    per_sample = 0.5 * (_LOG_2PI + 2.0 * np.log(sigma) + residual**2)
    return float(per_sample.sum())


# =====================================================================================
# ported from gate.py: the H1 falsification gate (`protocolo_experimental.md` §0) --
# "H1 se falsa si el probe lineal de las variables cinemáticas básicas no supera al
# baseline de control (...) con selectivity > umbral, en el régimen in-regime." This
# only reports the verdict -- it never soft-fails a run; a "fail" is information about
# the encoder, not a bug to hide. Renamed from `check_h1_gate` to `check_gate` (design
# "Contracts"): this module now backs every probing instrument, not only the static
# probe's H1 gate; the verdict math is unchanged.
# =====================================================================================

Verdict = Literal["pass", "marginal", "fail"]


@dataclass(frozen=True)
class GateResult:
    verdict: Verdict
    selectivity: float
    threshold: float


def check_gate(
    selectivity_per_target: dict[str, float], *, threshold: float
) -> dict[str, GateResult]:
    """One verdict per target: `pass` if selectivity clears the threshold,
    `marginal` if it is positive but under it, `fail` if the probe does not
    even beat its shuffled-label control."""
    results = {}
    for target, selectivity in selectivity_per_target.items():
        if selectivity >= threshold:
            verdict: Verdict = "pass"
        elif selectivity > 0:
            verdict = "marginal"
        else:
            verdict = "fail"
        results[target] = GateResult(verdict=verdict, selectivity=selectivity, threshold=threshold)
    return results
