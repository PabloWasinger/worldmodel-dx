"""Known-answer tests for the review fixes to `instruments/_common/lenses.py` (code review on
`add-jacobian-lens`, 2026-09-27): `fidelity`/`prediction_loss` must use the repository's shared
`degenerate_dims`/`r2_valid`/`r2_per_dim` convention (`instruments/_common/probes.py`) instead
of a private pooled-sum-of-squares `_r2`, and `fit_tuned_transport` must fit through the shared
`fit_ridge_pipeline`/`unscale_ridge_coefficients` (standardized features) instead of hand-rolled
ridge on raw, unscaled features.

Each test names the failure mode it covers; `tests/instruments/test_lenses_e2e.py`'s own
known-answer thresholds are the integration-level check that these fixes don't regress the
three lenses' own behavior.
"""

from __future__ import annotations

import numpy as np

from worldmodel_dx.instruments._common.lenses import (
    fit_tuned_transport,
    head_readout_metrics,
    prediction_loss_readout_metrics,
    tuned_transport,
)


def test_fidelity_excludes_a_dimension_degenerate_in_the_readouts_own_test_pred() -> None:
    """Failure mode "fidelity pools sums of squares across dimensions of very different scale
    instead of averaging per-dimension R2 over valid dims": `test_pred`'s own second dimension
    is constant (degenerate) while its first dimension has ten times the first's scale, so a
    pooled sum-of-squares fidelity is dominated by the high-variance dimension and gives the
    constant dimension's mismatch almost no weight (would score ~0.96, not 1.0, for a lens that
    is otherwise exact on the varying dimension); the shared, per-dimension convention
    (`degenerate_dims`/`r2_valid`, `instruments/_common/probes.py`) excludes the degenerate
    dimension from `fidelity` entirely, scoring the otherwise-exact lens 1.0."""
    # `weight = I`, `bias = 0`: `apply_linear_head(transported) == transported`, so `predicted`
    # is exactly `transported` -- the test controls `predicted` directly through `transported`.
    weight = np.eye(2)
    bias = np.zeros(2)
    test_pred = np.array([[0.0, 1.0], [10.0, 1.0], [0.0, 1.0], [10.0, 1.0]])
    # Exact match on the high-variance dimension 0; off by one on the degenerate dimension 1.
    transported = np.array([[0.0, 2.0], [10.0, 2.0], [0.0, 2.0], [10.0, 2.0]])
    test_target = test_pred.copy()  # irrelevant to `fidelity`; keeps `truth`/`target` defined
    test_clusters = np.array([0, 0, 1, 1])

    result = head_readout_metrics(
        transported,
        weight=weight,
        bias=bias,
        test_pred=test_pred,
        test_target=test_target,
        test_clusters=test_clusters,
        n_resamples=10,
        seed=0,
    )

    assert result["fidelity"] == 1.0


def test_prediction_loss_fidelity_is_r2_valid_not_pooled() -> None:
    """Failure mode "prediction_loss's own fidelity is a private pooled R2, not the shared
    `r2_valid`": with `predictor_out`/`projector_out_last` chosen so the actual per-window loss
    is a plain non-degenerate vector and the transported loss matches it exactly, fidelity must
    be exactly `1.0` -- `r2_valid` and the old pooled `_r2` agree on this simple, non-degenerate
    case, so this is a basic sanity check that the swap didn't change the answer for the
    ordinary case (the degenerate case is `test_fidelity_excludes_a_dimension_degenerate...`
    above, for the head readout; `prediction_loss`'s own loss vector has no natural dimension
    axis to plant a degenerate one in, since it is already reduced to a scalar per window)."""
    predictor_out = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    projector_out_last = np.zeros_like(predictor_out)
    transported = predictor_out.copy()

    result = prediction_loss_readout_metrics(
        transported, predictor_out=predictor_out, projector_out_last=projector_out_last
    )

    assert result["fidelity"] == 1.0


def test_fit_tuned_transport_uses_the_shared_ridge_pipeline() -> None:
    """Failure mode "`fit_tuned_transport` hand-rolls ridge on raw, unscaled features instead of
    the shared standardized `fit_ridge_pipeline`/`unscale_ridge_coefficients`": with two source
    features on very different scales (one ~100, one ~0.01) and a noiseless linear target, a
    ridge fit on the RAW features regularizes the two columns unequally -- `alpha=1.0` is tiny
    relative to the large-scale column's own variance but dwarfs the small-scale column's,
    crushing its recovered weight toward zero (`[-3, 5]` recovered as roughly `[-0.13, 0.21]`);
    a ridge fit on STANDARDIZED features (the shared `fit_ridge_pipeline`) regularizes both
    columns comparably, recovering the true weight closely."""
    rng = np.random.default_rng(0)
    n = 500
    x = np.stack([rng.normal(size=n) * 100.0, rng.normal(size=n) * 0.01], axis=1)
    true_weight = np.array([[2.0, -3.0], [1.0, 5.0]])
    true_bias = np.array([1.0, -1.0])
    y = x @ true_weight.T + true_bias  # noiseless: any recovery gap is from regularization scale

    weight, bias = fit_tuned_transport(x, y, alpha=1.0)

    np.testing.assert_allclose(weight, true_weight, atol=0.5)
    np.testing.assert_allclose(bias, true_bias, atol=0.1)
    predicted = tuned_transport(x, weight=weight, bias=bias)
    np.testing.assert_allclose(predicted, y, rtol=0.05, atol=2.0)
