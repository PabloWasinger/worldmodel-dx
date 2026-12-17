"""`measure(train_act, test_act, lens_jacobian, test_window_episodes, *, readout_param=None,
readout_standardization=None, readout_test_pred=None, readout_test_target=None,
readout_test_clusters=None, task="regression", ..., random_control=False) -> {site: {...},
...}`.

Transports each source's raw test activation into the target's own raw-activation space
through the `jacobian_lens` artifact's own average Jacobian, centered on its own train means
(`instruments._common.lenses.transport_with_matrix`, matrix `J`) -- never refits a readout at
the source site. `train_act`/`test_act` carry `[*sources, target]` in that order
(`instruments._common.lenses.split_sources_and_target`'s own docstring: the projection's own
`lens` convention), with `projector.out` inserted before `target` when `readout:
prediction_loss` (task 4.3) added it for the prediction-loss readout's own ground truth.

The `readout_*` arrays are optional (task 4.3: "measure takes the head arrays as optional"):
present under the default `readout: head` (a linear `head` artifact on the target, folded to
raw units from its own `param.vector`/`standardization.{mean,std}` arrays -- never its
metadata, `add-jacobian-lens` design.md decision 10), absent when the run's `lens.readout` is
`prediction_loss` or `planning_cost` -- the runner projection removes the `readout` alias
entirely then, so this function falls back to `predictor.out`/`projector.out`'s own raw test
activations (`prediction_loss`) or to `test_goal_latent`/`test_rollout_latent` (`planning_cost`,
task 3.1; `add-lens-goals` design.md decision 4): the `test` `activations` alias's own
task-window arrays, read by `_common/lenses.py::planning_cost_readout_metrics` against this
source's own transport of `predictor.out`.

`random_control`
substitutes a seeded Gaussian matrix of the Jacobian's own Frobenius norm for `J`, per source
(spec.md "Random transport control").
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from worldmodel_dx.instruments._common.lenses import (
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
    lens_jacobian: Mapping[str, np.ndarray],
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
) -> dict[str, Any]:
    if not train_act or not test_act:
        raise ValueError("probing/jacobian_lens needs a source and a target site")
    if list(train_act) != list(test_act):
        raise ValueError(
            f"train and test activations name different sites: {list(train_act)!r} != "
            f"{list(test_act)!r}"
        )
    sources, target = split_sources_and_target(list(train_act))

    target_train = last_observed_step(np.asarray(train_act[target], dtype=np.float64))
    target_mean = target_train.mean(axis=0)

    transported: dict[str, np.ndarray] = {}
    for name in sources:
        train_source = last_observed_step(np.asarray(train_act[name], dtype=np.float64))
        source_mean = train_source.mean(axis=0)
        test_source = last_observed_step(np.asarray(test_act[name], dtype=np.float64))
        jacobian = np.asarray(lens_jacobian[name], dtype=np.float64)
        matrix = jacobian
        if random_control:
            matrix = random_transport(
                jacobian.shape, frobenius_norm=float(np.linalg.norm(jacobian)), seed=seed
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
        in_dim = int(target_mean.shape[-1])
        readout_weight, readout_bias = linear_head_from_arrays(
            readout_param["vector"],
            mean=readout_standardization["mean"],
            std=readout_standardization["std"],
            in_dim=in_dim,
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
