"""`measure(head_test_pred, head_test_target, head_test_clusters, *, task,
control_test_pred=None, control_test_target=None, control_test_clusters=None, n_resamples=1000,
confidence=0.95, seed=0) -> {"task", "score", "score_ci", "n_test", ...}` (design.md
"Contracts": `instruments/heads/benchmark/measure.py`; decision 6; `specs/site-heads/spec.md`
"Shuffled-label control", "Frame-order benchmark"): a pure function over the `head`
producer's `test_pred`/`test_target`/`test_clusters` arrays that imports no model, no
environment and no Hydra.

Scores the `head` alias's test predictions with the benchmark's own task kind (design
decision 3): R2 over non-degenerate target dimensions (`instruments._common.probes.
degenerate_dims`/`r2_valid`, the same helper every probing instrument uses -- "the metric
ignores valid dimensions" is exactly the failure mode this guards, tasks.md 3.1) for
`regression`, accuracy and AUROC for `classification`. The interval around the score is a
percentile bootstrap resampling whole clusters (episodes, for window sources) with a seeded
numpy generator, the same technique `planning/certified_success/measure.py::
_clustered_bootstrap_ci` already uses.

`control_test_pred`/`control_test_target`/`control_test_clusters` (the `control` alias's own
arrays, a head trained on labels permuted across training windows -- design decision 6) are
optional so a caller that has not resolved the `control` alias can still score the primary
head; when given, their own score lands under `control_score` (and `control_auroc` for
classification), scored from the `control` alias's *own* predictions and targets, never the
primary head's ("the control shares the primary head's labels" is exactly the failure mode
this guards, tasks.md 3.1). `control_score` is a literal reference `requires.yaml`'s
`control_results: {control: [control_score]}` resolves, the same way `certified_success`
declares `oracle: [oracle_success_rate]`.

`task` is not inferred from the arrays: a regression target and a binary classification
target both look like an `(N, 1)` float array, so "classification is scored as regression"
(tasks.md 3.1's third failure mode) is guarded by requiring the caller -- a suite entry's own
`params.task`, matching the benchmark's own kind -- to name it explicitly.

`add-derived-targets` (design decision 5; spec.md "Circular head scoring"): a `derived`
head's own metadata (`circular`, `n_excluded`) reaches this function through the runner's
`params["meta"]["head"]`/`params["meta"]["control"]` (`core/runner/run.py::
_instrument_params`), the same way `probing/frozen_rollout_probe` already reads a
producer's metadata -- never re-derived here. `n_excluded` is reported whenever the head's
metadata carries it (every task); `circular` adds `circular_mae_deg`/`circular_mae_deg_ci`
(a cluster bootstrap over `circular_error_deg`, `instruments._common.probes`) for the head
and, when the `control` alias's arrays are given, the same for it -- from the control's own
predictions, never the head's -- plus the analytic chance of 90 degrees. A linear (`norm`)
derived target reports no circular fields at all (scenario "Linear targets").

Implemented by task 3.1.

`unify-probes` design.md decisions 3, 4 (task 2.1): a run-level `head` mapping's `sites`
expands `head`/`control` into one `head[<site>]`/`control[<site>]` alias per site
(`core/runner/preflight.py::with_head_entry_params`), so `_named_arrays` (`core/runner/
run.py`) hands this function `head[<site>]_test_pred`/... keys instead of the flat
`head_test_pred`/.... `measure` accepts both shapes through `**kwargs`: with no bracketed
key present, it scores the one primary/control pair exactly as before (a single `site` keeps
today's flat result); with bracketed keys present, it scores every site independently --
sharing `task`/`n_resamples`/`confidence`/`seed`, since a run's own `head` mapping declares
one `benchmark`/task for every site it lists -- and returns `{site: result}` in `sites`' own
request order (read from `params["meta"]`'s own alias keys, `head[<site>]`, in the order the
runner resolved them, which is the order `with_head_entry_params` expanded them in).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
from sklearn.metrics import roc_auc_score

from worldmodel_dx.instruments._common.bootstrap import (
    clustered_bootstrap_ci as _shared_clustered_bootstrap_ci,
)
from worldmodel_dx.instruments._common.probes import circular_error_deg, degenerate_dims, r2_valid

#: `task` values this instrument accepts (design decision 3's own two benchmark task kinds).
_TASKS: tuple[str, ...] = ("regression", "classification")

#: `unify-probes` design.md decision 3: a bracketed alias name (`head[<site>]`,
#: `control[<site>]`) `with_head_entry_params` produces when the run's own `head` mapping
#: declares `sites`. Matches the alias part of a `_named_arrays`-produced kwarg key, e.g.
#: `"head[encoder.blocks.1.resid_post]_test_pred"` -> `prefix="head"`,
#: `site="encoder.blocks.1.resid_post"`, `array="test_pred"`.
_SITE_ALIAS_RE = re.compile(r"^(?P<prefix>head|control)\[(?P<site>.+)\]_(?P<array>[A-Za-z_]+)$")

#: The circular target's chance level: a uniform angle error averages to 90 degrees
#: (spec.md "Circular targets are scored by circular error").
_CIRCULAR_CHANCE_DEG = 90.0


def _clustered_bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    cluster_ids: np.ndarray,
    *,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> list[float] | None:
    """Percentile bootstrap over whole clusters (episodes, for window sources), delegating
    the actual resampling to `_common/bootstrap.py::clustered_bootstrap_ci` (`unify-probes`
    design.md decision 6: "the only bootstrap on the probe path"; that module's own
    `planning/certified_success/measure.py::_clustered_bootstrap_ci` port, unchanged math).
    This wrapper keeps this module's own `list | None` return (`None` for an empty
    `cluster_ids`, never reached by a caller that already guards `len(unique) < 2` before
    calling, `_score_block`/`_circular_mae_block` below) where the shared function's own
    `tuple[float, float]` return has no such guard."""
    if len(np.unique(cluster_ids)) == 0:
        return None
    low, high = _shared_clustered_bootstrap_ci(
        stat_fn, cluster_ids, n_resamples=n_resamples, confidence=confidence, rng=rng
    )
    return [low, high]


def _regression_score(
    pred: np.ndarray, target: np.ndarray, *, valid_dims: list[int]
) -> float | None:
    return r2_valid(target, pred, valid_dims)


def _classification_score(pred: np.ndarray, target: np.ndarray) -> tuple[float, float | None]:
    target_flat = np.asarray(target, dtype=np.float64).reshape(-1)
    pred_flat = np.asarray(pred, dtype=np.float64).reshape(-1)
    predicted = (pred_flat >= 0.5).astype(np.float64)
    accuracy = float(np.mean(predicted == target_flat))
    try:
        auroc = float(roc_auc_score(target_flat, pred_flat))
    except ValueError:
        # A constant target (every window fell on one side, e.g. a tiny test split) leaves
        # AUROC undefined -- sklearn raises rather than silently returning a placebo value.
        auroc = None
    return accuracy, auroc


def _score_block(
    pred: np.ndarray,
    target: np.ndarray,
    clusters: np.ndarray,
    *,
    task: str,
    valid_dims: list[int] | None,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    pred = np.asarray(pred)
    target = np.asarray(target)
    clusters = np.asarray(clusters)
    n = len(target)

    if task == "regression":
        assert valid_dims is not None
        score = _regression_score(pred, target, valid_dims=valid_dims)

        def _stat(indices: np.ndarray) -> float:
            value = _regression_score(pred[indices], target[indices], valid_dims=valid_dims)
            return float("nan") if value is None else value

        auroc = None
    else:
        score, auroc = _classification_score(pred, target)

        def _stat(indices: np.ndarray) -> float:
            return _classification_score(pred[indices], target[indices])[0]

    score_ci: list[float] | None = None
    score_ci_reason: str | None = None
    if n and score is not None:
        # `specs/benchmark-contract/spec.md` "Uncertainty clustered by benchmark group": a
        # bootstrap over fewer than two groups cannot express uncertainty (every resample
        # would redraw the same one or zero groups), so the point is still reported but the
        # interval is null, with a stated reason -- never a degenerate point interval.
        if len(np.unique(clusters)) < 2:
            score_ci_reason = "fewer than two groups are available"
        else:
            score_ci = _clustered_bootstrap_ci(
                _stat, clusters, n_resamples=n_resamples, confidence=confidence, rng=rng
            )

    block: dict[str, Any] = {"score": score, "score_ci": score_ci, "n_test": n}
    if score_ci_reason is not None:
        block["score_ci_reason"] = score_ci_reason
    if task == "classification":
        block["auroc"] = auroc
    return block


def _circular_mae_block(
    pred: np.ndarray,
    target: np.ndarray,
    clusters: np.ndarray,
    *,
    n_resamples: int,
    confidence: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Circular MAE in degrees (`instruments._common.probes.circular_error_deg`) over
    `pred`/`target`'s own `(N, 2)` `(sin, cos)` pairs, with the same clustered bootstrap
    interval `_score_block` uses -- `add-derived-targets` design decision 5, spec.md
    "Circular targets are scored by circular error"."""
    clusters = np.asarray(clusters)
    errors = circular_error_deg(np.asarray(pred), np.asarray(target))
    n = len(errors)
    mae = float(np.mean(errors)) if n else None

    def _stat(indices: np.ndarray) -> float:
        return float(np.mean(errors[indices]))

    mae_ci: list[float] | None = None
    if n and len(np.unique(clusters)) >= 2:
        mae_ci = _clustered_bootstrap_ci(
            _stat, clusters, n_resamples=n_resamples, confidence=confidence, rng=rng
        )
    return {"circular_mae_deg": mae, "circular_mae_deg_ci": mae_ci}


def _score_one(
    head_test_pred: np.ndarray,
    head_test_target: np.ndarray,
    head_test_clusters: np.ndarray,
    *,
    task: Literal["regression", "classification"],
    control_test_pred: np.ndarray | None,
    control_test_target: np.ndarray | None,
    control_test_clusters: np.ndarray | None,
    n_resamples: int,
    confidence: float,
    seed: int,
    head_meta: Mapping[str, Any],
    control_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """One site's own result (design "Contracts"): `score` is R2 over `valid_dims` for
    `regression`, accuracy for `classification` (plus `auroc` beside it); `score_ci` is a
    cluster bootstrap interval over `head_test_clusters`. When the `control` alias's arrays
    are given, `control_score` (and `control_auroc`) score *them*, from their own predictions
    and targets, never the primary head's.

    `head_meta`/`control_meta` (each alias's own producer metadata, `measure`'s own
    `params["meta"]`, keyed `"head"`/`"control"` for a single site or `f"head[{site}]"`/
    `f"control[{site}]"` for several -- `core/runner/run.py::_instrument_params`) add, when
    present, `n_excluded` (`add-derived-targets` design decision 5's window counts, for any
    task) and, when `head_meta`'s `circular` flag is set, `circular_mae_deg`/
    `circular_mae_deg_ci` for the head, `circular_chance_deg` (90 degrees, the analytic
    chance), and -- when the control's arrays and `control_meta` are given --
    `control_circular_mae_deg`, from the control's own predictions, never the head's."""
    if task not in _TASKS:
        raise ValueError(f"task must be one of {_TASKS}, got {task!r}")

    head_test_target = np.asarray(head_test_target)

    valid_dims: list[int] | None = None
    degenerate: list[int] | None = None
    if task == "regression":
        n_dims = head_test_target.reshape(len(head_test_target), -1).shape[1]
        degenerate = degenerate_dims(head_test_target)
        valid_dims = [d for d in range(n_dims) if d not in degenerate]

    rng = np.random.default_rng(seed)
    primary = _score_block(
        head_test_pred,
        head_test_target,
        head_test_clusters,
        task=task,
        valid_dims=valid_dims,
        n_resamples=n_resamples,
        confidence=confidence,
        rng=rng,
    )

    result: dict[str, Any] = {"task": task, **primary}
    if task == "regression":
        result["valid_dims"] = valid_dims
        result["degenerate_dims"] = degenerate

    has_control = (
        control_test_pred is not None
        and control_test_target is not None
        and control_test_clusters is not None
    )
    if has_control:
        control = _score_block(
            control_test_pred,
            control_test_target,
            control_test_clusters,
            task=task,
            valid_dims=valid_dims,
            n_resamples=n_resamples,
            confidence=confidence,
            rng=rng,
        )
        result["control_score"] = control["score"]
        result["control_score_ci"] = control["score_ci"]
        if task == "classification":
            result["control_auroc"] = control.get("auroc")

    n_excluded = head_meta.get("n_excluded")
    if n_excluded is not None:
        result["n_excluded"] = n_excluded
    if head_meta.get("circular"):
        result.update(
            _circular_mae_block(
                head_test_pred,
                head_test_target,
                head_test_clusters,
                n_resamples=n_resamples,
                confidence=confidence,
                rng=rng,
            )
        )
        result["circular_chance_deg"] = _CIRCULAR_CHANCE_DEG
        if has_control:
            control_block = _circular_mae_block(
                control_test_pred,
                control_test_target,
                control_test_clusters,
                n_resamples=n_resamples,
                confidence=confidence,
                rng=rng,
            )
            result["control_circular_mae_deg"] = control_block["circular_mae_deg"]
            result["control_circular_mae_deg_ci"] = control_block["circular_mae_deg_ci"]

    return result


def _grouped_by_site(kwargs: Mapping[str, Any]) -> dict[str, dict[str, str]] | None:
    """`{prefix: {site: {array: key}}}` for every bracketed kwarg key `_SITE_ALIAS_RE`
    matches (`unify-probes` design.md decision 3), in the order each site first appears --
    `None` when no key matches, the single-site request's own shape."""
    groups: dict[str, dict[str, dict[str, str]]] = {}
    for key in kwargs:
        match = _SITE_ALIAS_RE.match(key)
        if match is None:
            continue
        prefix, site, array = match["prefix"], match["site"], match["array"]
        groups.setdefault(prefix, {}).setdefault(site, {})[array] = key
    if not groups:
        return None
    return groups


def measure(
    *,
    task: Literal["regression", "classification"] | None = None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    params: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Score the `head` alias's test predictions, or every site's when the run's own `head`
    mapping declared `sites` (`unify-probes` design.md decisions 3, 4, task 2.1; module
    docstring): with a bare `head_test_pred`/`head_test_target`/`head_test_clusters` (a
    single `site`, `with_head_entry_params`'s own unexpanded shape), returns one flat result
    exactly as before this change; with bracketed `head[<site>]_test_pred`/... keys instead
    (several `sites`), returns `{site: result}` in `sites`' own request order, each scored
    against its own `control[<site>]` when present, sharing `task`/`n_resamples`/
    `confidence`/`seed` across every site -- a run's own `head` mapping declares one
    `benchmark` for every site it lists."""
    meta = (params or {}).get("meta") or {}
    grouped = _grouped_by_site(kwargs)
    if grouped is None:
        if task is None:
            raise ValueError("measure requires 'task'")
        missing = [
            name
            for name in ("head_test_pred", "head_test_target", "head_test_clusters")
            if name not in kwargs
        ]
        if missing:
            raise ValueError(f"measure requires array(s): {', '.join(missing)}")
        return _score_one(
            kwargs["head_test_pred"],
            kwargs["head_test_target"],
            kwargs["head_test_clusters"],
            task=task,
            control_test_pred=kwargs.get("control_test_pred"),
            control_test_target=kwargs.get("control_test_target"),
            control_test_clusters=kwargs.get("control_test_clusters"),
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
            head_meta=meta.get("head") or {},
            control_meta=meta.get("control") or {},
        )

    if task is None:
        raise ValueError("measure requires 'task'")
    head_sites = grouped.get("head") or {}
    control_sites = grouped.get("control") or {}
    result: dict[str, Any] = {}
    for site, arrays in head_sites.items():
        control_arrays = control_sites.get(site, {})
        result[site] = _score_one(
            kwargs[arrays["test_pred"]],
            kwargs[arrays["test_target"]],
            kwargs[arrays["test_clusters"]],
            task=task,
            control_test_pred=kwargs.get(control_arrays.get("test_pred", "")),
            control_test_target=kwargs.get(control_arrays.get("test_target", "")),
            control_test_clusters=kwargs.get(control_arrays.get("test_clusters", "")),
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
            head_meta=meta.get(f"head[{site}]") or {},
            control_meta=meta.get(f"control[{site}]") or {},
        )
    return result
