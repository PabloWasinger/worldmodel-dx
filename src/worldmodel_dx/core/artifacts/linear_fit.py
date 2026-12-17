"""core/artifacts/linear_fit.py: the closed-form fit behind a `linear` head (`unify-probes`
design.md decision 1; `specs/site-heads/spec.md` "A linear head is a regularized linear model
with a deterministic fit").

`fit_ridge` and `fit_logistic` are the two solvers `core/artifacts/heads.py`'s `kind: linear`
path calls: `StandardScaler + Ridge(alpha)` for regression (`TransformedTargetRegressor`
around it when `scale_targets`), and `StandardScaler + LogisticRegression(C=1/alpha)` for
classification (binomial for two classes, multinomial otherwise -- sklearn's own default
handling for `lbfgs`). Both return a `LinearFit`: `weight`/`bias` already folded into
standardized-feature space, with any target scaling folded back in for ridge (design
decision 1's own algebra, `W = C * sigma_y`, `b = d * sigma_y + mu_y`) -- exactly the pair
`heads.py` concatenates into `param.vector` (`weight (out, in)` row-major, then `bias
(out,)`, the same `named_parameters` order `_head_parameter_vector` gives an `nn.Linear`,
matched here without a torch module). `mean`/`std` are the feature scaler's own fitted
statistics, including its zero-variance handling (`scale_ = 1`), so a consumer's fold
(`core/model/units.py::_linear_head_weight_bias`, `_common/lenses.py::linear_head_from_arrays`)
is exact.

`core` does not import from `instruments` for fitting (design decision 1): this module is
the fit's home, and `instruments/_common/lenses.py::fit_tuned_transport` (task 1.2) points
here too instead of `instruments/_common/probes.py::fit_ridge_pipeline`.

Implemented by task 1.1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class LinearFit:
    """A closed-form linear fit's raw contract: `weight` `(out, in)` and `bias` `(out,)`
    already live in standardized-feature space (target scaling folded in for ridge);
    `mean`/`std` `(in,)` are the feature scaler's own fitted statistics. `predict` applies
    the fold to *raw* (unstandardized) features, reproducing the fitted estimator's own
    predictions (target unscaling included) up to floating-point precision -- for
    classification this is a logit, not a probability; the caller applies sigmoid/softmax."""

    weight: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return z @ self.weight.T + self.bias


def fit_ridge(
    x: np.ndarray, y: np.ndarray, *, alpha: float, scale_targets: bool = False
) -> LinearFit:
    """`StandardScaler + Ridge(alpha)` (`TransformedTargetRegressor` around it when
    `scale_targets`, spec.md: "With `scale_targets: true`, it SHALL standardize the targets
    inside the fit and fold that scaling back into its stored weights and bias"), fit on
    `x`/`y`. Folding the target's own scaler into the ridge coefficients (`weight = coef_ *
    sigma_y`, `bias = intercept_ * sigma_y + mu_y`) makes `LinearFit.predict` on raw
    features reproduce the fitted estimator's predictions -- including any target
    unscaling -- directly, with no separate un-scaling step at read time."""
    x = np.asarray(x)
    y2 = np.asarray(y, dtype=np.float64).reshape(len(y), -1)
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
    estimator = (
        TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
        if scale_targets
        else pipeline
    )
    estimator.fit(x, y2)

    inner = estimator.regressor_ if scale_targets else estimator
    scaler = inner.named_steps["standardscaler"]
    ridge = inner.named_steps["ridge"]
    coef = np.atleast_2d(np.asarray(ridge.coef_, dtype=np.float64))
    intercept = np.atleast_1d(np.asarray(ridge.intercept_, dtype=np.float64))

    if scale_targets:
        target_scaler = estimator.transformer_
        target_scale = np.asarray(target_scaler.scale_, dtype=np.float64).reshape(-1)
        target_mean = np.asarray(target_scaler.mean_, dtype=np.float64).reshape(-1)
        weight = coef * target_scale[:, np.newaxis]
        bias = intercept * target_scale + target_mean
    else:
        weight = coef
        bias = intercept

    return LinearFit(
        weight=weight,
        bias=bias,
        mean=np.asarray(scaler.mean_, dtype=np.float64),
        std=np.asarray(scaler.scale_, dtype=np.float64),
    )


def fit_logistic(x: np.ndarray, y: np.ndarray, *, alpha: float) -> LinearFit:
    """`StandardScaler + LogisticRegression(C=1/alpha)` -- binomial for two classes,
    multinomial otherwise (sklearn's own default behavior for `solver='lbfgs'`) -- fit on
    `x`/`y`. `weight`/`bias` are the fitted `coef_`/`intercept_` unchanged (standardized
    feature space; classification has no target scaling to fold in). `LinearFit.predict`
    returns logits: the caller applies sigmoid (binomial) or softmax (multinomial) to get
    the probabilities a head's `test_pred` stores (spec.md: "its stored weights read
    logits")."""
    x = np.asarray(x)
    y1d = np.asarray(y).reshape(-1)
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0 / float(alpha), solver="lbfgs", max_iter=1000),
    )
    pipeline.fit(x, y1d)
    scaler = pipeline.named_steps["standardscaler"]
    logistic = pipeline.named_steps["logisticregression"]
    weight = np.atleast_2d(np.asarray(logistic.coef_, dtype=np.float64))
    bias = np.atleast_1d(np.asarray(logistic.intercept_, dtype=np.float64))
    return LinearFit(
        weight=weight,
        bias=bias,
        mean=np.asarray(scaler.mean_, dtype=np.float64),
        std=np.asarray(scaler.scale_, dtype=np.float64),
    )
