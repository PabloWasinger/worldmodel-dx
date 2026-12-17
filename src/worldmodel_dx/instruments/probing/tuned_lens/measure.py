"""`measure(train_act, test_act, test_window_episodes, *, readout_param=None,
readout_standardization=None, readout_test_pred=None, readout_test_target=None,
readout_test_clusters=None, task="regression", ..., random_control=False, ridge_alpha=1.0) ->
{site: {...}, ...}`.

Fits, per source, a label-free ridge affine map from that source's own train activations to
the target's train activations (`instruments._common.lenses.fit_tuned_transport`) and applies
it to the source's raw test activation (`transport_with_matrix`, matrix `weight` -- ridge's own
intercept `y_mean - weight @ x_mean` is exactly `transport_with_matrix`'s own train-mean
centering, so the two agree bit for bit). Never refits a readout at the source site: the ridge
target is the target *site's own activation*, never `state` or any other label. `train_act`/
`test_act` carry `[*sources, target]` in that order
(`instruments._common.lenses.split_sources_and_target`'s own docstring), with `projector.out`
inserted before `target` when `readout: prediction_loss` (task 4.3) added it.

The `readout_*` arrays are optional (task 4.3: "measure takes the head arrays as optional"):
see `probing/jacobian_lens/measure.py`'s own docstring for the head-vs-prediction_loss-vs-
planning_cost fallback, identical here. `test_goal_latent`/`test_rollout_latent` (task 3.1;
`add-lens-goals` design.md decision 4) are the `test` `activations` alias's own task-window
arrays, present only under `readout: planning_cost` (`_common/lenses.py::
planning_cost_readout_metrics`) -- absent otherwise, the same optionality `readout_*` has.

`random_control` (`controls.py::random_transport`) substitutes a seeded Gaussian matrix of the
fitted `weight`'s own Frobenius norm, per source (spec.md "Random transport control").
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from worldmodel_dx.instruments._common.lenses import (
    fit_tuned_transport,
    linear_head_from_arrays,
    random_transport,
    read_sources,
    split_sources_and_target,
    transport_with_matrix,
)
from worldmodel_dx.instruments._common.probes import last_observed_step


def measure(
    train_act: Mapping[str, np.ndarray],
    test_act: Mapping[str, np.ndarray],
    test_window_episodes: np.ndarray | None = None,
    *,
    readout_param: Mapping[str, np.ndarray] | None = None,
    readout_standardization: Mapping[str, np.ndarray] | None = None,
    readout_test_pred: np.ndarray | None = None,
    readout_test_target: np.ndarray | None = None,
    readout_test_clusters: np.ndarray | None = None,
    test_goal_latent: np.ndarray | None = None,
    test_rollout_latent: np.ndarray | None = None,
    task: Literal["regression", "classification"] = "regression",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    random_control: bool = False,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    if not train_act or not test_act:
        raise ValueError("probing/tuned_lens needs a source and a target site")
    if list(train_act) != list(test_act):
        raise ValueError(
            f"train and test activations name different sites: {list(train_act)!r} != "
            f"{list(test_act)!r}"
        )
    sources, target = split_sources_and_target(list(train_act))

    target_train = last_observed_step(np.asarray(train_act[target], dtype=np.float64))
    target_mean = target_train.mean(axis=0)
    target_dim = int(target_mean.shape[-1])

    transported: dict[str, np.ndarray] = {}
    for name in sources:
        train_source = last_observed_step(np.asarray(train_act[name], dtype=np.float64))
        source_mean = train_source.mean(axis=0)
        test_source = last_observed_step(np.asarray(test_act[name], dtype=np.float64))
        weight, _bias = fit_tuned_transport(train_source, target_train, alpha=float(ridge_alpha))
        matrix = weight
        if random_control:
            matrix = random_transport(
                weight.shape, frobenius_norm=float(np.linalg.norm(weight)), seed=seed
            )
        transported[name] = transport_with_matrix(
            test_source, matrix, source_mean=source_mean, target_mean=target_mean
        )

    readout_weight = readout_bias = None
    if (
        readout_param is not None
        and readout_standardization is not None
        and readout_test_pred is not None
    ):
        out_dim = int(np.asarray(readout_test_pred).shape[-1])
        readout_weight, readout_bias = linear_head_from_arrays(
            readout_param["vector"],
            mean=readout_standardization["mean"],
            std=readout_standardization["std"],
            in_dim=target_dim,
            out_dim=out_dim,
        )

    predictor_out = projector_out_last = None
    if readout_weight is None and test_goal_latent is None:
        predictor_out = last_observed_step(np.asarray(test_act[target], dtype=np.float64))
        projector_out_last = last_observed_step(
            np.asarray(test_act["projector.out"], dtype=np.float64)
        )

    return read_sources(
        sources,
        transported,
        readout_weight=readout_weight,
        readout_bias=readout_bias,
        readout_test_pred=readout_test_pred,
        readout_test_target=readout_test_target,
        readout_test_clusters=readout_test_clusters,
        predictor_out=predictor_out,
        projector_out_last=projector_out_last,
        goal_latent=test_goal_latent,
        rollout_latent=test_rollout_latent,
        task=task,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
