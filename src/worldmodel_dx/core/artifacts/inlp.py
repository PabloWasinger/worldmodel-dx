"""core/artifacts/inlp.py: the pure orthogonal-probe-sequence loop behind the `inlp` producer.

`run_inlp_sequence` fits, at each round, the same closed-form model a `linear` head fits for
the benchmark's task (`core/artifacts/linear_fit.py::fit_ridge`/`fit_logistic`, `alpha` meaning
the same here as in any head), scores it held out, and removes its weight rows -- folded into
raw activation units and orthogonalized against the accumulated basis -- from both splits. It
never touches a model or an environment; the producer contract (`produce_inlp`, task 2.2) supplies
the
features this module operates on.

Decision 2's algebra (why the stored probe reads raw activations exactly as it read the
projected features it was fit on): each round's fit returns weight/bias in a *standardized*
space (`LinearFit.predict`: `((x - mean) / std) @ weight.T + bias`). Folding the scaler in
gives a raw-projected-space probe `w = weight / std`, `b_raw = bias - (mean / std) @ weight.T`.
Because the projected training features have zero component along the accumulated basis `Q`,
`w`'s own component along `Q` is unconstrained noise; subtracting it (`w_perp = w - (w @ Q) @
Q.T`) does not change any prediction on already-projected features, but it does make the
stored probe well-defined on *raw* features `x` that have not yet had `Q` removed. The bias
must absorb exactly the term the orthogonalization would otherwise drop:
`(x - mean) - ((x - mean) @ Q) @ Q.T` is the projected form of `x`, so
`w @ x_proj = w_perp @ x + (w @ Q) @ (mean @ Q).T`, hence `b' = b_raw + (w @ Q) @ (mean @ Q).T`.

The random-removal control needs a probe refit after every random removal, so it stays a mode
of this same loop (design decision 5) rather than a separate function: it still fits and
scores a fresh probe each round, but removes seeded random orthonormal directions instead of
the fitted ones.

Task 2.2 adds the producer itself: `produce_inlp` turns a `sites`/`benchmark` request into raw
train/test features (`heads.py::build_benchmark_data`, task 1.1's shared benchmark-data
builder), resolves the benchmark's task the same way `produce_head` does (regression, circular
derived, or binary classification -- multiclass is refused, design.md non-goals), and calls
`run_inlp_sequence` once per requested site, sharing one forward pass across all of them the
same way `produce_head`'s own `sites` parameter does. `output_schema` declares `score.<site>`,
`rank.<site>`, `basis.<site>`, `weight.<site>`, `bias.<site>` and `mean.<site>` per site, the
same per-site-prefix convention `activations.output_schema` uses for `act.<site>`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from worldmodel_dx.core.artifacts.heads import (
    EXTERNAL_BENCHMARK,
    _external_task_info,
    _reduce_last_position,
    _resolve_benchmark,
    _resolve_site,
    build_benchmark_data,
)
from worldmodel_dx.core.artifacts.identity import artifact_id, dataset_identity_of
from worldmodel_dx.core.artifacts.linear_fit import LinearFit, fit_logistic, fit_ridge
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.targets import DerivedTarget
from worldmodel_dx.core.benchmarks.protocol import BenchmarkAdapter
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.views import View, canonical_view
from worldmodel_dx.instruments._common.probes import circular_error_deg, degenerate_dims, r2_valid

#: The three task kinds a round's probe fits (design decision 4's table). `circular` is a
#: regression on a `(sin, cos)` pair with a fixed rank of 2 and an extra metric; ordinary
#: `regression` removes one direction per non-degenerate target dimension.
InlpTask = Literal["regression", "circular", "classification"]

#: Per-task metric names, in the order `score.<site>`'s columns carry them (design decision 4).
_METRICS: dict[InlpTask, tuple[str, ...]] = {
    "regression": ("r2",),
    "circular": ("r2", "circular_mae_deg"),
    "classification": ("accuracy", "auroc"),
}


@dataclass(frozen=True)
class InlpSequenceResult:
    """The whole sequence's pure-loop output (design decision 1's arrays, before the producer
    wraps them with metadata). `scores` is `(R + 1, len(metric_names))`: round 0's held-out
    score, then one row per completed removal. `ranks` is `(R,)`, one entry per completed
    removal. `basis` is `(F, sum(ranks))`, orthonormal. `weight`/`bias` are `(sum(ranks), F)`/
    `(sum(ranks),)`, raw units, each row already orthogonalized against every basis column that
    existed when it was fit (design decision 2) -- a stored row reads a raw activation exactly
    as its round's probe read that round's projected features. `mean` is the fixed `(F,)` train
    mean removal centers on. `k_star` is the number of directions removed before the round that
    first crossed the stopping rule, or `None` when `reached` is `False`."""

    metric_names: tuple[str, ...]
    scores: np.ndarray
    ranks: np.ndarray
    basis: np.ndarray
    weight: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    k_star: int | None
    reached: bool


def project_out(x: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """`x - ((x - mean) @ basis) @ basis.T` (design decision 1's removal, decision 2's `x_proj`):
    the raw-unit projection every round's fit and every later round's removal reads. `basis`
    with zero columns (round 0, nothing removed yet) leaves `x` unchanged."""
    x = np.asarray(x, dtype=np.float64)
    if basis.shape[1] == 0:
        return x
    mean = np.asarray(mean, dtype=np.float64)
    coords = (x - mean) @ basis
    return x - coords @ basis.T


def _fold_raw(fit: LinearFit) -> tuple[np.ndarray, np.ndarray]:
    """`w = weight / std`, `b_raw = bias - (mean / std) @ weight.T` (design decision 2): the
    fit's standardized-space `(weight, bias)` folded into the raw-projected-feature space
    `fit.predict` itself reads, with no basis orthogonalization applied yet."""
    w = fit.weight / fit.std[np.newaxis, :]
    b_raw = fit.bias - (fit.mean / fit.std) @ fit.weight.T
    return w, b_raw


def _orthogonalize(
    w: np.ndarray, b_raw: np.ndarray, mean: np.ndarray, basis: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`w_perp = w - (w @ basis) @ basis.T`, `b' = b_raw + (w @ basis) @ (mean @ basis).T`
    (design decision 2's algebra, this module's own docstring): the raw-unit probe that reads a
    raw activation exactly as `w`/`b_raw` read that activation's projection onto `basis`'s
    orthogonal complement."""
    if basis.shape[1] == 0:
        return w, b_raw
    w_along = w @ basis  # (out, K)
    mean_along = mean @ basis  # (K,)
    w_perp = w - w_along @ basis.T
    b_prime = b_raw + w_along @ mean_along
    return w_perp, b_prime


def _orthonormal_columns(vectors: np.ndarray, existing_basis: np.ndarray) -> np.ndarray:
    """`(out, F)` row vectors, already orthogonal to `existing_basis`'s columns, reduced to an
    `(F, out)` orthonormal basis for their own span via QR (design decision 1: "orthonormalized,
    from both splits"). Used for the fitted-direction removal (`removal="probe"`)."""
    q, _ = np.linalg.qr(vectors.T)
    return q[:, : vectors.shape[0]]


def _random_orthonormal_columns(
    n_features: int, rank: int, rng: np.random.Generator, existing_basis: np.ndarray
) -> np.ndarray:
    """`rank` seeded random directions of `n_features` dimensions, orthogonal to
    `existing_basis`'s columns and to each other (design decision 5's `removal: random`
    control): a random Gaussian matrix, projected off `existing_basis`, then QR-orthonormalized."""
    m = rng.normal(size=(n_features, rank))
    if existing_basis.shape[1] > 0:
        m = m - existing_basis @ (existing_basis.T @ m)
    q, _ = np.linalg.qr(m)
    return q[:, :rank]


def _stop_crossed(value: float, stop: Mapping[str, float | str]) -> bool:
    """`stop: {metric, below}` crosses when the held-out value drops below the threshold
    (`r2`, `accuracy`, `auroc`); `stop: {metric, above}` crosses when it rises above it
    (`circular_mae_deg`, spec.md's Requirement "Declared stopping rule")."""
    if "below" in stop:
        return value < float(stop["below"])
    return value > float(stop["above"])


def _fit_round(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    task: InlpTask,
    alpha: float,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Fit the `linear` head's model on `x_train`/`y_train` (already projected), score it on
    `x_test`/`y_test` (design decision 3: held out), and return `(metrics, weight_raw,
    bias_raw)` in the projected feature's own raw units (design decision 2, before
    orthogonalization). `y_train`/`y_test` already carry only the round's non-degenerate target
    columns; the caller (`run_inlp_sequence`) selects them once per sequence."""
    if task == "classification":
        fit = fit_logistic(x_train, y_train, alpha=alpha)
        logits = fit.predict(x_test).reshape(-1)
        pred_label = (logits > 0).astype(np.int64)
        true = np.asarray(y_test).reshape(-1)
        accuracy = float(np.mean(pred_label == true))
        prob = 1.0 / (1.0 + np.exp(-logits))
        try:
            auroc = float(roc_auc_score(true, prob))
        except ValueError:
            # A single-class held-out split (design decision 4's imbalance risk): AUROC is
            # undefined, so it reports chance rather than raising mid-sequence.
            auroc = 0.5
        metrics = {"accuracy": accuracy, "auroc": auroc}
    else:
        fit = fit_ridge(x_train, y_train, alpha=alpha)
        pred = fit.predict(x_test)
        n_dims = np.asarray(y_train).reshape(len(y_train), -1).shape[1]
        r2 = r2_valid(y_test, pred, valid=list(range(n_dims)))
        metrics = {"r2": float(r2) if r2 is not None else 0.0}
        if task == "circular":
            metrics["circular_mae_deg"] = float(
                np.mean(circular_error_deg(pred, np.asarray(y_test)))
            )
    w, b_raw = _fold_raw(fit)
    return metrics, w, b_raw


def run_inlp_sequence(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    *,
    task: InlpTask,
    alpha: float,
    stop: Mapping[str, float | str],
    max_rounds: int,
    removal: Literal["probe", "random"] = "probe",
    removal_seed: int = 0,
    label_shuffle_seed: int | None = None,
) -> InlpSequenceResult:
    """The whole orthogonal probe sequence (design decisions 2 to 5), pure over hand-built
    `train_features`/`train_labels`/`test_features`/`test_labels` arrays.

    `task="regression"` fits/scores `train_labels`'s non-degenerate columns (`degenerate_dims`,
    spec.md "a `column` target removes one direction per valid dimension"); `task="circular"`
    always removes rank 2 on a `(N, 2)` `(sin, cos)` pair; `task="classification"` always
    removes rank 1 on a binary `(N,)` label.

    With `label_shuffle_seed`, `train_labels` is permuted once before round 0 (design decision
    5's first control); `test_labels` is untouched, so a real signal still shows up as a real
    score if the permutation happened to leave it decodable, matching a head's own shuffle
    control. With `removal="random"`, each round still fits and scores a fresh probe on the
    actually-projected features, but the columns removed from both splits are seeded random
    orthonormal directions instead of the probe's own (design decision 5's second control).

    The loop stops at the first round whose held-out score crosses `stop` (`{metric, below}` or
    `{metric, above}`), at `max_rounds`, or when the remaining feature dimension is smaller than
    the next round's rank -- whichever comes first (spec.md's Requirement "Declared stopping
    rule"). `k_star` is the number of directions already removed when the threshold was first
    crossed; it is `None` when the loop ends any other way (`reached=False`)."""
    x_train = np.asarray(train_features, dtype=np.float64)
    x_test = np.asarray(test_features, dtype=np.float64)
    n_features = x_train.shape[1]
    mean = x_train.mean(axis=0)

    y_train_full = np.asarray(train_labels, dtype=np.float64)
    y_test_full = np.asarray(test_labels, dtype=np.float64)
    if label_shuffle_seed is not None:
        perm = np.random.default_rng(label_shuffle_seed).permutation(len(y_train_full))
        y_train_full = y_train_full[perm]

    if task == "regression":
        y2 = y_train_full.reshape(len(y_train_full), -1)
        valid = [i for i in range(y2.shape[1]) if i not in degenerate_dims(y2)]
        if not valid:
            valid = list(range(y2.shape[1]))
        y_train = y2[:, valid]
        y_test = y_test_full.reshape(len(y_test_full), -1)[:, valid]
        rank = len(valid)
    elif task == "circular":
        y_train = y_train_full.reshape(len(y_train_full), 2)
        y_test = y_test_full.reshape(len(y_test_full), 2)
        rank = 2
    else:
        y_train = y_train_full.reshape(-1)
        y_test = y_test_full.reshape(-1)
        rank = 1

    metric_names = _METRICS[task]
    rng = np.random.default_rng(removal_seed)

    basis = np.zeros((n_features, 0), dtype=np.float64)
    all_scores: list[list[float]] = []
    ranks: list[int] = []
    weight_rows: list[np.ndarray] = []
    bias_rows: list[float] = []
    k_star: int | None = None
    reached = False

    round_index = 0
    while True:
        xp_train = project_out(x_train, mean, basis)
        xp_test = project_out(x_test, mean, basis)
        metrics, w, b_raw = _fit_round(xp_train, y_train, xp_test, y_test, task=task, alpha=alpha)
        all_scores.append([metrics[name] for name in metric_names])

        stop_value = metrics[str(stop["metric"])]
        if _stop_crossed(stop_value, stop):
            k_star = sum(ranks)
            reached = True
            break

        if round_index >= max_rounds or rank > n_features - basis.shape[1]:
            reached = False
            k_star = None
            break

        w_perp, b_prime = _orthogonalize(w, b_raw, mean, basis)
        if removal == "random":
            new_columns = _random_orthonormal_columns(n_features, rank, rng, basis)
        else:
            new_columns = _orthonormal_columns(w_perp, basis)
        basis = np.concatenate([basis, new_columns], axis=1)
        ranks.append(rank)
        for row in range(rank):
            weight_rows.append(w_perp[row])
            bias_rows.append(float(b_prime[row]))
        round_index += 1

    weight = (
        np.stack(weight_rows, axis=0)
        if weight_rows
        else np.zeros((0, n_features), dtype=np.float64)
    )
    bias = np.asarray(bias_rows, dtype=np.float64)
    return InlpSequenceResult(
        metric_names=metric_names,
        scores=np.asarray(all_scores, dtype=np.float64),
        ranks=np.asarray(ranks, dtype=np.int64),
        basis=basis,
        weight=weight,
        bias=bias,
        mean=mean,
        k_star=k_star,
        reached=reached,
    )


# =====================================================================================
# The producer (task 2.2)
# =====================================================================================

#: `artifact_id`'s producer version for `produce_inlp` (design decision 1).
_VERSION = 1

#: Default ridge/logistic regularization -- matches a `linear` head's own default
#: (`heads.py::_DEFAULT_ALPHA`); `alpha` means the same here as in any head (decision 2).
_DEFAULT_ALPHA = 1.0


def output_schema(*, sites: Sequence[str], benchmark: str | None = None) -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_inlp`` call (design decision 1):
    ``score.<site>``, ``rank.<site>``, ``basis.<site>``, ``weight.<site>``, ``bias.<site>`` and
    ``mean.<site>`` per requested site, in request order -- the same per-site-prefix convention
    `activations.output_schema` uses for ``act.<site>``, so the runner groups them by prefix
    into ``{site: array}``.

    ``benchmark``, when given, is validated the same static way `heads.output_schema`
    validates it (`_resolve_benchmark`): an unknown benchmark name, or ``column``/``derived``
    without their parameter, raises before any model or dataset loads. It is optional here only
    because a bound ``produce_inlp`` call always supplies it; the runner's own static
    declaration path may not yet have projected the run's ``inlp`` mapping into a well-formed
    alias, the same boundary `heads.output_schema`'s own docstring explains."""
    if isinstance(sites, (str, bytes)) or not isinstance(sites, Sequence) or not sites:
        raise ValueError("inlp sites must be a non-empty sequence of site names")
    for site in sites:
        if not isinstance(site, str) or not site.strip():
            raise ValueError("inlp site names must be non-empty strings")
    if benchmark is not None:
        _resolve_benchmark(benchmark)
    names: list[str] = []
    for site in sites:
        names.extend(
            (
                f"score.{site}",
                f"rank.{site}",
                f"basis.{site}",
                f"weight.{site}",
                f"bias.{site}",
                f"mean.{site}",
            )
        )
    return OutputSchema.from_names(names)


def _resolve_inlp_task(
    *,
    bench_spec: Any,
    is_external: bool,
    is_derived: bool,
    derived_target: DerivedTarget | None,
    benchmark_adapter: BenchmarkAdapter | None,
) -> tuple[Literal["regression", "classification"], InlpTask, bool, int | None]:
    """`(task, inlp_task, is_circular, external_n_classes)`, resolved from the benchmark's own
    task kind with no forward pass (ADR-0031: "sites resolved before any forward pass"). `task`
    is the plain regression/classification kind `build_benchmark_data` itself needs (matching
    `produce_head`'s own resolution); `inlp_task` additionally distinguishes a circular derived
    target (design decision 4's table). A multiclass external benchmark is refused here --
    design.md's own non-goal ("Multiclass targets") -- before `build_benchmark_data` ever calls
    `produce_activations`."""
    is_circular = is_derived and derived_target is not None and derived_target.op != "norm"
    if is_external:
        task, external_n_classes = _external_task_info(benchmark_adapter)  # type: ignore[arg-type]
    else:
        task = bench_spec.task
        external_n_classes = None
    if task == "classification":
        if external_n_classes is not None and external_n_classes > 2:
            raise ValueError(
                "inlp does not support multiclass benchmarks (design.md non-goals: "
                f"'Multiclass targets'); benchmark has {external_n_classes} classes"
            )
        return task, "classification", False, external_n_classes
    if is_circular:
        return task, "circular", True, external_n_classes
    return task, "regression", False, external_n_classes


def _check_stop_metric(stop: Mapping[str, Any], task: InlpTask) -> None:
    """A metric that does not apply to `task` fails before any model loads (spec.md
    "Declared stopping rule": "A metric that does not apply to the benchmark's task SHALL fail
    before any model loads."). `stop` also needs exactly one of `below`/`above` -- the side
    `_stop_crossed` reads."""
    if not isinstance(stop, Mapping) or "metric" not in stop:
        raise ValueError("inlp 'stop' must be a mapping with a 'metric'")
    if ("below" in stop) == ("above" in stop):
        raise ValueError("inlp 'stop' needs exactly one of 'below' or 'above'")
    metric = stop["metric"]
    if metric not in _METRICS[task]:
        raise ValueError(
            f"inlp stop metric {metric!r} does not apply to task {task!r}; expected one of "
            f"{_METRICS[task]}"
        )


def produce_inlp(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    limit: int | None,
    seed: int,
    device: torch.device,
    sites: Sequence[str],
    benchmark: str,
    tokens: str = "cls",
    alpha: float = _DEFAULT_ALPHA,
    stop: Mapping[str, Any],
    max_rounds: int,
    removal: Literal["probe", "random"] = "probe",
    removal_seed: int = 0,
    label_shuffle_seed: int | None = None,
    selected_train_windows: Sequence[int] | None = None,
    selected_test_windows: Sequence[int] | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
    benchmark_adapter: BenchmarkAdapter | None = None,
    frames: int | None = None,
    view: View | Mapping[str, Any] | None = None,
    derived_target: DerivedTarget | None = None,
) -> Artifact:
    """The `inlp` artifact for `sites`/`benchmark`, produced or reused through `store` (design
    decision 1). One call runs the whole orthogonal probe sequence (`run_inlp_sequence`) once
    per site in `sites`, sharing one forward pass across them through
    `heads.py::build_benchmark_data`'s own `sites` parameter -- exactly `produce_head`'s own
    sibling-sharing (`unify-probes` design.md decisions 3, 4), so N `inlp` sites over the same
    split cost one forward pass, not N.

    `benchmark` is resolved through the head producer's own registry (`heads.py::
    _resolve_benchmark`, task 1.1's shared benchmark-data builder): `column:<key>`,
    `derived:<name>` (needs `derived_target`, the run's own resolved target -- reaches this
    producer exactly as it reaches a `head`), `frame_order` or `external` (needs
    `benchmark_adapter`/`frames`, `add-benchmarks` design.md decision 5). The benchmark's task
    resolves the round's probe/rank/metrics (design decision 4's table): plain regression for
    `column`/a linear derived target, a circular `(sin, cos)` regression for a circular derived
    target, binary classification for `frame_order`/`external`. A multiclass `external`
    benchmark and a `stop` metric that does not fit the resolved task both fail here, before any
    forward pass (spec.md "Multiclass refused", "Wrong metric for the task") -- `_resolve_inlp_
    task`/`_check_stop_metric`, the same ADR-0031 boundary `produce_head`'s own eager checks
    keep.

    Each site's raw (last-position-reduced) train/test features feed `run_inlp_sequence`
    unchanged; `tokens`/`selected_train_windows`/`selected_test_windows`/`interventions`/`view`
    are forwarded to `build_benchmark_data` exactly as `produce_head` forwards them, so an
    `inlp` sequence trained under an intervention or a view reads those same edited/viewed
    activations, and its identity already reaches through the activation artifacts' own hashes
    below (no separate identity entry needed for either, mirroring `produce_head`).

    Identity (spec.md "Identity") includes the model, `sites`, `tokens`, `benchmark` (with the
    resolved derived target when there is one), `alpha`, the stopping rule, `max_rounds`, the
    removal mode and its seed, `label_shuffle_seed` (when given), and the identities of the
    activations every site read -- so two requests differing only in the stopping rule get
    different ids (spec.md scenario "Stopping rule changes the id")."""
    output_schema(sites=sites, benchmark=benchmark)  # validates sites/benchmark eagerly

    bench_spec, bench_param = _resolve_benchmark(benchmark)
    is_external = benchmark == EXTERNAL_BENCHMARK
    is_derived = benchmark.split(":", 1)[0] == "derived"

    if is_derived:
        if derived_target is None:
            raise ValueError("inlp benchmark 'derived' requires derived_target")
        if derived_target.name != bench_param:
            raise ValueError(
                f"inlp benchmark {benchmark!r} names {bench_param!r} but derived_target is "
                f"{derived_target.name!r}"
            )
    if is_external:
        if benchmark_adapter is None:
            raise ValueError("inlp benchmark 'external' requires benchmark_adapter")
        if frames is None:
            raise ValueError("inlp benchmark 'external' requires frames")

    task, inlp_task, is_circular, external_n_classes = _resolve_inlp_task(
        bench_spec=bench_spec,
        is_external=is_external,
        is_derived=is_derived,
        derived_target=derived_target,
        benchmark_adapter=benchmark_adapter,
    )
    _check_stop_metric(stop, inlp_task)

    if bench_spec.needs_context_order:
        history = int(model.history)  # type: ignore[attr-defined]
        if history < 2:
            raise ValueError(
                f"frame_order needs a predictor context of at least 2 positions, got {history}"
            )

    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))
    canonical = canonical_view(view, encode_modes)
    view_mode = canonical["mode"] if canonical is not None else None
    for site in sites:
        _resolve_site(model, site, view_mode)  # validates every site before any forward pass

    stop_normalized: dict[str, Any] = {"metric": str(stop["metric"])}
    if "below" in stop:
        stop_normalized["below"] = float(stop["below"])
    else:
        stop_normalized["above"] = float(stop["above"])

    inputs: dict[str, Any] = {
        "model": model_identity,
        "sites": list(sites),
        "tokens": tokens,
        "benchmark": benchmark,
        "alpha": float(alpha),
        "stop": stop_normalized,
        "max_rounds": int(max_rounds),
        "removal": removal,
        "removal_seed": int(removal_seed),
        "seed": seed,
        "device": str(device),
    }
    if label_shuffle_seed is not None:
        inputs["label_shuffle_seed"] = label_shuffle_seed
    if selected_train_windows is not None:
        inputs["selected_train_windows"] = [int(w) for w in selected_train_windows]
    if selected_test_windows is not None:
        inputs["selected_test_windows"] = [int(w) for w in selected_test_windows]
    if limit is not None:
        inputs["limit"] = limit
    if is_external:
        inputs["frames"] = frames
    else:
        inputs["dataset"] = dataset_identity_of(dataset, spec)
    if is_derived:
        inputs["derived_target"] = {
            "name": derived_target.name,  # type: ignore[union-attr]
            "op": derived_target.op,  # type: ignore[union-attr]
            "columns": list(derived_target.columns),  # type: ignore[union-attr]
            "min_norm": derived_target.min_norm,  # type: ignore[union-attr]
        }

    contexts = {
        site: build_benchmark_data(
            store,
            model,
            model_identity,
            dataset,
            spec,
            limit=limit,
            seed=seed,
            device=device,
            site=site,
            benchmark=benchmark,
            bench_spec=bench_spec,
            bench_param=bench_param,
            is_external=is_external,
            is_derived=is_derived,
            task=task,
            external_n_classes=external_n_classes,
            tokens=tokens,
            selected_train_windows=selected_train_windows,
            selected_test_windows=selected_test_windows,
            interventions=interventions,
            benchmark_adapter=benchmark_adapter,
            frames=frames,
            view=view,
            derived_target=derived_target,
            sites=sites,
        )
        for site in sites
    }
    inputs["activations"] = {site: contexts[site].activation_hashes for site in sites}

    artifact_hash = artifact_id("inlp", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        arrays: dict[str, np.ndarray] = {}
        site_meta: dict[str, Any] = {}
        for site in sites:
            data = contexts[site].data
            train_features = _reduce_last_position(data.train_features)
            test_features = _reduce_last_position(data.test_features)
            result = run_inlp_sequence(
                train_features,
                data.train_labels,
                test_features,
                data.test_labels,
                task=inlp_task,
                alpha=alpha,
                stop=stop_normalized,
                max_rounds=max_rounds,
                removal=removal,
                removal_seed=removal_seed,
                label_shuffle_seed=label_shuffle_seed,
            )
            arrays[f"score.{site}"] = result.scores.astype(np.float32)
            arrays[f"rank.{site}"] = result.ranks.astype(np.int64)
            arrays[f"basis.{site}"] = result.basis.astype(np.float32)
            arrays[f"weight.{site}"] = result.weight.astype(np.float32)
            arrays[f"bias.{site}"] = result.bias.astype(np.float32)
            arrays[f"mean.{site}"] = result.mean.astype(np.float32)

            test_majority_rate: float | None = None
            if inlp_task == "classification":
                test_labels_flat = np.asarray(data.test_labels, dtype=np.float64).reshape(-1)
                positive_rate = float(np.mean(test_labels_flat))
                test_majority_rate = max(positive_rate, 1.0 - positive_rate)

            site_meta[site] = {
                "reached": result.reached,
                "k_star": result.k_star,
                "task": inlp_task,
                "circular": is_circular,
                "n_excluded": contexts[site].n_excluded,
                "test_majority_rate": test_majority_rate,
                "metrics": list(result.metric_names),
            }

        metadata: dict[str, Any] = {"inputs": inputs, "sites": site_meta}
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
