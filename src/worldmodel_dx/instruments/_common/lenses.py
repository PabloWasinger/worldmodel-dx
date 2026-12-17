"""instruments._common.lenses: the transport-agnostic reading shared by `probing/logit_lens`,
`probing/jacobian_lens` and `probing/tuned_lens`. A pure function module over arrays -- no model, no
environment, no Hydra.

Each of the three instruments differs only in *how* it turns a source site's raw activation
into an estimate of the target site's raw activation (its own "transport"); this module holds
everything downstream of that estimate:

- the three transports themselves (`logit_transport`, `jacobian_transport`,
  `fit_tuned_transport`/`tuned_transport`), each centered on the train means (design decision
  4: "all centered on the train means");
- the `head` readout (`linear_head_from_arrays`, `apply_linear_head`, `head_readout_metrics`):
  a linear `head` artifact's own raw-unit weight/bias, folded from its stored
  `param.vector`/`standardization.{mean,std}` arrays -- never its metadata, since an
  instrument receives only arrays (`add-jacobian-lens` design.md decision 10) -- and applied
  to the transported source. `fidelity` compares against the head's own `test_pred` (its
  reading of the *actual* target activation -- no labels needed); `truth` and `target` compare
  against `test_target`, the target being the ceiling every lens is measured against (the
  head's own accuracy, since `test_pred` is already the head's raw-unit reading of the actual
  target activation the head's own site *is* the lens target -- design decision 4's own "site
  equal to the target");
- the `prediction_loss` readout (`prediction_loss_readout_metrics`, task 4.3): target
  `predictor.out` only, no head at all -- the readout is the squared error between an estimate
  of the predicted latent and the actual latent of the predicted frame
  (`projector.out` at the window's last frame), and fidelity is how well the *transported*
  source's own loss estimate matches the actual loss, per window;
- the `planning_cost` readout (`planning_cost_readout_metrics`, `add-lens-goals` design.md
  decision 4, task 3.1): target `predictor.out` only, no head at all -- reads exactly the
  planner's own cost (`plans/cost.py::LatentMSECost`) rather than a second implementation of
  it. The actual cost per window is `|rollout_latent - goal_latent|^2` (task 2.1's own "the
  stored cost is the planner's cost", `rollout_latent`/`goal_latent` being `activations`'/
  `jacobian_lens`'s own task-window arrays); the lens cost is `|z_lens - goal_latent|^2`, `z_lens`
  the transported estimate of `rollout_latent` built from this source's own raw activation.
  Fidelity is reported as both R2 and Spearman rank correlation across windows -- Spearman
  because the planner only ranks candidate costs, so a monotone-but-miscalibrated transport
  should still score well by rank even where R2 penalizes its scale (spec.md "Planning-cost
  readout": "Spearman is there because the planner only ranks costs.");
- the random-transport control (`random_transport`): a seeded Gaussian matrix of equal
  Frobenius norm, substituted for the real transport matrix (spec.md "Random transport
  control").

None of the three instruments' own `measure.py` fits a readout at the source site (spec.md
"Three lenses, one reading": "None of them SHALL fit a readout at the source site").
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from scipy.stats import spearmanr

from worldmodel_dx.core.artifacts.linear_fit import fit_ridge
from worldmodel_dx.instruments._common.probes import (
    clustered_bootstrap_ci,
    degenerate_dims,
    r2_per_dim,
    r2_valid,
)

Task = Literal["regression", "classification"]

#: The extra activation site the `prediction_loss` readout needs beside the lens's own sources
#: and target (task 4.3; `add-jacobian-lens` design.md decision 4: "the lens projection adds
#: `projector.out` to activation sites") -- never itself one of the lens's own sources.
_PREDICTION_LOSS_LATENT_SITE = "projector.out"


def split_sources_and_target(site_names: list[str]) -> tuple[list[str], str]:
    """`(sources, target)` from one lens instrument's own `train_act`/`test_act` key order
    (the only order `measure` can read -- `sites` never reaches it, `_PRODUCER_ONLY_PARAM_KEYS`
    -- the same convention `probing/layerwise/measure.py`'s own module docstring states): the
    run's `lens` projection (`core/runner/preflight.py::with_lens_entry_params`) always builds
    the requested `sites` as `[*sources, target]`, with `projector.out` (task 4.3's own extra
    site) inserted *before* `target` when present, so `target` is always the last key and
    `projector.out` is never mistaken for a source to transport."""
    if len(site_names) < 2:
        raise ValueError(
            f"a lens needs at least one source site besides the target, got {site_names!r}"
        )
    target = site_names[-1]
    sources = [name for name in site_names[:-1] if name != _PREDICTION_LOSS_LATENT_SITE]
    if not sources:
        raise ValueError(
            f"a lens needs at least one source site besides the target, got {site_names!r}"
        )
    return sources, target


# =====================================================================================
# Transports (design decision 4)
# =====================================================================================


def logit_transport(
    source: np.ndarray, *, source_mean: np.ndarray, target_mean: np.ndarray
) -> np.ndarray:
    """`mean_target + (h - mean_source)` (spec.md "Three lenses, one reading": "logit").
    Raises naming both widths when the source and target sites have different widths (spec.md
    "Logit lens needs one basis")."""
    source = np.asarray(source, dtype=np.float64)
    source_mean = np.asarray(source_mean, dtype=np.float64)
    target_mean = np.asarray(target_mean, dtype=np.float64)
    if source.shape[-1] != target_mean.shape[-1]:
        raise ValueError(
            "logit lens needs equal widths between source and target: source has "
            f"{source.shape[-1]}, target has {target_mean.shape[-1]}"
        )
    return target_mean + (source - source_mean)


def jacobian_transport(
    source: np.ndarray,
    *,
    jacobian: np.ndarray,
    source_mean: np.ndarray,
    target_mean: np.ndarray,
) -> np.ndarray:
    """`mean_target + J (h - mean_source)` (spec.md "Three lenses, one reading": "jacobian"),
    `J` the `jacobian_lens` artifact's own `(d_target, d_source)` matrix for this source."""
    source = np.asarray(source, dtype=np.float64)
    source_mean = np.asarray(source_mean, dtype=np.float64)
    target_mean = np.asarray(target_mean, dtype=np.float64)
    jacobian = np.asarray(jacobian, dtype=np.float64)
    return target_mean + (source - source_mean) @ jacobian.T


def fit_tuned_transport(
    train_source: np.ndarray, train_target: np.ndarray, *, alpha: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """A label-free ridge affine map `(weight, bias)` from the source's train activations to
    the target's train activations (spec.md "Three lenses, one reading": "tuned" -- "an affine
    map fitted by ridge from the source's train activations to the target's train activations,
    without labels"). Fit through `core/artifacts/linear_fit.py::fit_ridge`, the same
    `StandardScaler + Ridge` solver the `linear` head uses (`unify-probes` design.md decision
    1, task 1.2: `core` does not import from `instruments` for fitting, so this transport --
    the one fit `core` does not itself need a consumer for -- imports the fit from `core`
    instead of the other way around), `alpha` defaulting the same `1.0` every other ridge probe
    here defaults to -- never a closed-form ridge on raw, unscaled features (review fix,
    2026-09-27): regularizing unscaled features penalizes a small-scale source dimension far
    more than a large-scale one relative to its own variance, crushing its recovered weight
    toward zero. `weight` is `(d_target, d_source)` in raw (pre-`StandardScaler`) feature
    space, `bias` is `(d_target,)`, so `tuned_transport` applies them exactly like
    `jacobian_transport` applies `(jacobian, bias)`; `weight @ mean + bias == intercept` is
    `fit_ridge`'s own standardized-space fit unfolded to raw feature space (the same fold
    `linear_head_from_arrays` applies to a stored head's `param.vector`), the least-squares
    analogue of `jacobian_transport`'s train-mean centering."""
    x = np.asarray(train_source, dtype=np.float64)
    y = np.asarray(train_target, dtype=np.float64)
    fit = fit_ridge(x, y, alpha=alpha)
    weight = fit.weight / fit.std[np.newaxis, :]  # (d_target, d_source), raw feature space
    bias = fit.bias - weight @ fit.mean
    return weight, bias


def tuned_transport(source: np.ndarray, *, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """`source @ weight.T + bias` -- the fitted tuned-lens affine map, applied the same way
    `jacobian_transport` applies `(jacobian, target_mean - jacobian @ source_mean)`."""
    source = np.asarray(source, dtype=np.float64)
    return source @ np.asarray(weight, dtype=np.float64).T + np.asarray(bias, dtype=np.float64)


def random_transport(shape: tuple[int, int], *, frobenius_norm: float, seed: int) -> np.ndarray:
    """A seeded Gaussian matrix of `shape`, rescaled to `frobenius_norm` (spec.md "Random
    transport control": "a seeded Gaussian matrix of equal Frobenius norm")."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=shape)
    current_norm = float(np.linalg.norm(matrix))
    if current_norm <= 0.0:
        return matrix
    return matrix * (frobenius_norm / current_norm)


def transport_with_matrix(
    source: np.ndarray, matrix: np.ndarray, *, source_mean: np.ndarray, target_mean: np.ndarray
) -> np.ndarray:
    """`source @ matrix.T + (target_mean - matrix @ source_mean)` -- every one of the three real
    transports above is exactly this, for its own matrix (`logit_transport`: `matrix = I`;
    `jacobian_transport`: `matrix = J`; `tuned_transport`: `matrix = weight`, since ridge's own
    intercept `y_mean - weight @ x_mean` *is* this same bias). The random-transport control
    (spec.md "Random transport control") substitutes a `random_transport` matrix here in place
    of the real one, keeping the same train-mean centering."""
    source = np.asarray(source, dtype=np.float64)
    source_mean = np.asarray(source_mean, dtype=np.float64)
    target_mean = np.asarray(target_mean, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    bias = target_mean - matrix @ source_mean
    return source @ matrix.T + bias


# =====================================================================================
# Shared driver: one reading per source site (task 4.2/4.3)
# =====================================================================================


def read_sources(
    sources: list[str],
    transported: Mapping[str, np.ndarray],
    *,
    readout_weight: np.ndarray | None = None,
    readout_bias: np.ndarray | None = None,
    readout_test_pred: np.ndarray | None = None,
    readout_test_target: np.ndarray | None = None,
    readout_test_clusters: np.ndarray | None = None,
    predictor_out: np.ndarray | None = None,
    projector_out_last: np.ndarray | None = None,
    goal_latent: np.ndarray | None = None,
    rollout_latent: np.ndarray | None = None,
    task: Task = "regression",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """One result per source in `sources`, in order (the only order a lens instrument's own
    `measure` can read, matching `probing/layerwise`'s own convention): the `head` readout
    (`head_readout_metrics`) when `readout_weight`/`readout_bias` are given; else the
    `planning_cost` readout (`planning_cost_readout_metrics`, task 3.1) when `goal_latent`/
    `rollout_latent` are given; else the `prediction_loss` readout
    (`prediction_loss_readout_metrics`, task 4.3: "measure takes the head arrays as
    optional") -- exactly one of the three ever applies, since a run's own `lens.readout`
    projection (`with_lens_entry_params`) only ever supplies one set of these arrays."""
    head_mode = readout_weight is not None and readout_bias is not None
    planning_cost_mode = goal_latent is not None and rollout_latent is not None
    results: dict[str, Any] = {}
    for name in sources:
        h = transported[name]
        if head_mode:
            results[name] = head_readout_metrics(
                h,
                weight=readout_weight,
                bias=readout_bias,
                test_pred=readout_test_pred,
                test_target=readout_test_target,
                test_clusters=readout_test_clusters,
                task=task,
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed,
            )
        elif planning_cost_mode:
            results[name] = planning_cost_readout_metrics(
                h, goal_latent=goal_latent, rollout_latent=rollout_latent
            )
        else:
            results[name] = prediction_loss_readout_metrics(
                h, predictor_out=predictor_out, projector_out_last=projector_out_last
            )
    return results


# =====================================================================================
# Head readout (design decision 4; `add-jacobian-lens` design.md decision 10)
# =====================================================================================


def linear_head_from_arrays(
    param_vector: np.ndarray,
    *,
    mean: np.ndarray,
    std: np.ndarray,
    in_dim: int,
    out_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """`(weight', bias')` of a linear head, folded to apply directly to the site's raw,
    unstandardized activations (`core/model/interventions.py::_linear_head_weight_bias`'s own
    sibling, but reading only the arrays a `head` artifact stores -- `param.vector`,
    `standardization.mean`/`standardization.std` -- never its metadata, since an instrument
    receives only arrays). `param.vector` is `named_parameters` order (`nn.Linear`'s own
    `weight` then `bias`): `weight' = weight / std` (column-wise), `bias' = bias - weight' @
    mean`, exactly the fold `heads.py::produce_head`'s own standardization inverts."""
    vector = np.asarray(param_vector, dtype=np.float64)
    n_weight = out_dim * in_dim
    if vector.shape[0] != n_weight + out_dim:
        raise ValueError(
            f"linear head param.vector has {vector.shape[0]} entries; expected "
            f"{n_weight + out_dim} for in_dim={in_dim}, out_dim={out_dim}"
        )
    weight = vector[:n_weight].reshape(out_dim, in_dim)
    bias = vector[n_weight:]
    std = np.asarray(std, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    weight_prime = weight / std[np.newaxis, :]
    bias_prime = bias - weight_prime @ mean
    return weight_prime, bias_prime


def apply_linear_head(x: np.ndarray, *, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """`x @ weight.T + bias` -- the raw-unit linear head, applied to `x`."""
    x = np.asarray(x, dtype=np.float64)
    return x @ np.asarray(weight, dtype=np.float64).T + np.asarray(bias, dtype=np.float64)


def head_readout_metrics(
    transported: np.ndarray,
    *,
    weight: np.ndarray,
    bias: np.ndarray,
    test_pred: np.ndarray,
    test_target: np.ndarray,
    test_clusters: np.ndarray,
    task: Task = "regression",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """`fidelity`/`truth`/`target` for one source's transported reading, through a linear
    `head` (spec.md "Head readout"):

    - `fidelity`: agreement between the head applied to `transported` and `test_pred` (the
      head's own reading of the *actual* target activation) -- no labels needed;
    - `truth`: the head applied to `transported` against `test_target`, over valid dimensions
      for regression (`degenerate_dims`, the same helper every probing instrument uses) or
      accuracy for classification, with an episode-clustered bootstrap interval
      (`test_clusters`);
    - `target`: the same truth metric computed from `test_pred` itself against `test_target`
      -- the lens's ceiling, since the head's own site *is* the lens target (design decision
      4's own "site equal to the target" preflight requirement).
    """
    predicted = apply_linear_head(transported, weight=weight, bias=bias)
    test_pred = np.asarray(test_pred, dtype=np.float64)
    test_target = np.asarray(test_target, dtype=np.float64)
    test_clusters = np.asarray(test_clusters)
    rng = np.random.default_rng(seed)

    if task == "classification":
        predicted_prob = 1.0 / (1.0 + np.exp(-predicted))
        predicted_label = (predicted_prob.reshape(-1) >= 0.5).astype(np.float64)
        actual_label = (test_pred.reshape(-1) >= 0.5).astype(np.float64)
        target_label = (test_target.reshape(-1) >= 0.5).astype(np.float64)

        fidelity = float(np.mean(predicted_label == actual_label))

        def _truth_stat(indices: np.ndarray) -> float:
            return float(np.mean(predicted_label[indices] == target_label[indices]))

        def _target_stat(indices: np.ndarray) -> float:
            return float(np.mean(actual_label[indices] == target_label[indices]))

        truth = _truth_stat(np.arange(len(target_label)))
        target = _target_stat(np.arange(len(target_label)))
        truth_ci: list[float] | None = None
        target_ci: list[float] | None = None
        if len(np.unique(test_clusters)) >= 2:
            truth_ci = list(
                clustered_bootstrap_ci(
                    _truth_stat,
                    test_clusters,
                    n_resamples=n_resamples,
                    confidence=confidence,
                    rng=rng,
                )
            )
            target_ci = list(
                clustered_bootstrap_ci(
                    _target_stat,
                    test_clusters,
                    n_resamples=n_resamples,
                    confidence=confidence,
                    rng=rng,
                )
            )
        return {
            "fidelity": fidelity,
            "truth": truth,
            "truth_ci": truth_ci,
            "target": target,
            "target_ci": target_ci,
        }

    n_dims = test_target.reshape(len(test_target), -1).shape[1]
    degenerate = degenerate_dims(test_target)
    valid_dims = [d for d in range(n_dims) if d not in degenerate]

    # `fidelity`'s own reference is `test_pred` (the head's reading of the actual target
    # activation), never `test_target` -- so its valid dims come from `test_pred`'s own
    # degenerate dims (review fix, 2026-09-27), the same `degenerate_dims`/`r2_valid` convention
    # every probe in this repository uses (`instruments/_common/probes.py`), not a private
    # pooled sum-of-squares across dimensions of very different scale.
    fidelity_degenerate = degenerate_dims(test_pred)
    fidelity_valid_dims = [d for d in range(n_dims) if d not in fidelity_degenerate]
    fidelity = r2_valid(test_pred, predicted, fidelity_valid_dims)
    fidelity_per_dim = r2_per_dim(test_pred, predicted)
    truth = r2_valid(test_target, predicted, valid_dims)
    truth_per_dim = r2_per_dim(test_target, predicted)
    target = r2_valid(test_target, test_pred, valid_dims)
    target_per_dim = r2_per_dim(test_target, test_pred)

    def _truth_stat(indices: np.ndarray) -> float:
        value = r2_valid(test_target[indices], predicted[indices], valid_dims)
        return float("nan") if value is None else value

    def _target_stat(indices: np.ndarray) -> float:
        value = r2_valid(test_target[indices], test_pred[indices], valid_dims)
        return float("nan") if value is None else value

    truth_ci = None
    target_ci = None
    if valid_dims and len(np.unique(test_clusters)) >= 2:
        truth_ci = list(
            clustered_bootstrap_ci(
                _truth_stat, test_clusters, n_resamples=n_resamples, confidence=confidence, rng=rng
            )
        )
        target_ci = list(
            clustered_bootstrap_ci(
                _target_stat,
                test_clusters,
                n_resamples=n_resamples,
                confidence=confidence,
                rng=rng,
            )
        )
    return {
        "fidelity": fidelity,
        "fidelity_per_dim": fidelity_per_dim,
        "truth": truth,
        "truth_per_dim": truth_per_dim,
        "truth_ci": truth_ci,
        "target": target,
        "target_per_dim": target_per_dim,
        "target_ci": target_ci,
        "valid_dims": valid_dims,
        "degenerate_dims": degenerate,
    }


# =====================================================================================
# Prediction-loss readout (task 4.3; spec.md "Prediction loss readout")
# =====================================================================================


def prediction_loss_readout_metrics(
    transported: np.ndarray,
    *,
    predictor_out: np.ndarray,
    projector_out_last: np.ndarray,
) -> dict[str, Any]:
    """The `readout: prediction_loss` fidelity (task 4.3; spec.md "Prediction loss readout"):
    the squared error between an estimate of the predicted latent (`transported`, this
    source's own transport of the actual predictor context into `predictor.out`'s space) and
    the actual latent of the predicted frame (`projector_out_last`), compared against the
    *actual* squared error (`predictor_out` -- the model's own real prediction -- against the
    same actual latent), per window: `fidelity` is the R2 between the two loss vectors. No
    head is trained or read (`readout: prediction_loss` removes the head alias entirely, at
    the runner projection level)."""
    transported = np.asarray(transported, dtype=np.float64)
    predictor_out = np.asarray(predictor_out, dtype=np.float64)
    projector_out_last = np.asarray(projector_out_last, dtype=np.float64)

    actual_loss = np.sum((predictor_out - projector_out_last) ** 2, axis=-1)
    transported_loss = np.sum((transported - projector_out_last) ** 2, axis=-1)
    # `actual_loss` is already scalar per window (one reduced quantity, not a multi-dimensional
    # readout), so the shared `degenerate_dims`/`r2_valid` convention reduces to plain R2 here
    # unless the loss itself is constant on this data (review fix, 2026-09-27: never the private
    # pooled `_r2`).
    valid_dims = [] if degenerate_dims(actual_loss) else [0]
    fidelity = r2_valid(actual_loss, transported_loss, valid_dims)
    return {"fidelity": fidelity}


# =====================================================================================
# Planning-cost readout (task 3.1; spec.md "Planning-cost readout")
# =====================================================================================


def planning_cost_readout_metrics(
    transported: np.ndarray,
    *,
    goal_latent: np.ndarray,
    rollout_latent: np.ndarray,
) -> dict[str, Any]:
    """The `readout: planning_cost` fidelity (task 3.1; spec.md "Planning-cost readout"): the
    actual cost per window is `|rollout_latent - goal_latent|^2` -- exactly the planner's own
    `LatentMSECost` on the same start, goal and demonstrated actions (task 2.1's own "the
    stored cost is the planner's cost"), never a second implementation of it. The lens cost is
    `|transported - goal_latent|^2`, `transported` this source's own transport of the actual
    predictor context into `predictor.out`'s space (the same estimate `prediction_loss_
    readout_metrics` calls `transported`, here scored against the goal instead of the
    predicted frame). Reported as both `fidelity_r2` (the shared `degenerate_dims`/`r2_valid`
    convention every readout in this module uses, reduced to plain R2 since both costs are
    already scalar per window) and `fidelity_spearman` (rank correlation across windows --
    spec.md: "Spearman is there because the planner only ranks costs", so a monotone-but-
    miscalibrated transport should still read well by rank where R2 penalizes its scale). No
    head is trained or read (`readout: planning_cost` removes the head alias entirely, at the
    runner projection level, the same way `prediction_loss` does)."""
    transported = np.asarray(transported, dtype=np.float64)
    goal_latent = np.asarray(goal_latent, dtype=np.float64)
    rollout_latent = np.asarray(rollout_latent, dtype=np.float64)

    actual_cost = np.sum((rollout_latent - goal_latent) ** 2, axis=-1)
    lens_cost = np.sum((transported - goal_latent) ** 2, axis=-1)

    # `actual_cost` is already scalar per window, the same reduction `prediction_loss_
    # readout_metrics` relies on above -- degenerate only when every window's actual cost is
    # identical (never the private pooled `_r2`).
    valid_dims = [] if degenerate_dims(actual_cost) else [0]
    fidelity_r2 = r2_valid(actual_cost, lens_cost, valid_dims)
    fidelity_spearman = (
        None if not valid_dims else float(spearmanr(actual_cost, lens_cost).statistic)
    )
    return {"fidelity_r2": fidelity_r2, "fidelity_spearman": fidelity_spearman}
