"""Head producer: trained readouts on any model site, for a declared benchmark (design
"Contracts": `add-site-heads` design.md decisions 1 to 4; `specs/site-heads/spec.md`).

`produce_head` trains one head (`linear`, `mlp` or `attentive`) on one site's activations
for one benchmark (`column:<key>` or `frame_order`) and stores the head's test predictions,
its selection curves and (for `attentive`) its test-set attention weights. It calls
`produce_activations` itself -- train split with `targets` (or with both `context_order`
values for `frame_order`), test split the same way -- so one run parameter set determines
the whole chain and the head's identity embeds the activation artifact ids it trained on
(decision 1).

Hyperparameters (learning rate, weight decay) are selected on clusters (episodes, for window
sources) held out of the train split -- never on test windows: `_split_fit_val` partitions the
train split's unique episodes 90/10, `_grid_search` trains one head per grid point on the fit
episodes only and scores it on the validation episodes only, and the winning configuration is
retrained on fit+validation before it ever sees a test window (decision 4; spec.md "Model
selection never sees the test split").

Head kinds (decision 2): `linear` (`Linear(F, out)`), `mlp` (`Linear -> GELU -> ... ->
Linear`), `attentive` (one learned query, `nn.MultiheadAttention` over the site's token or
context positions, then `Linear`). Linear and MLP heads read the site's last position
(`_reduce_last_position`); the attentive head reads every position of the last frame or every
context position (`_reduce_positions`) and requires one of those position axes to exist
(`_require_positions`) -- rejected with `ValueError` at production otherwise.

The benchmark registry (decision 3) maps a benchmark name to a `_BenchmarkSpec`: a label
builder, a task kind (`regression` | `classification`), a loss and a validation metric. A new
benchmark is one registry entry. `column:{key}` regresses a dataset column at the window's
last frame (already standardized by `activations`); `frame_order` classifies a window's
natural (label 0) versus shuffled (label 1) predictor context, over the same windows via
`activations`' `context_order` (this change's `specs/activations-artifact/spec.md`).

Implemented by task 2.1.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from worldmodel_dx.core.artifacts.activations import (
    activation_identity,
    produce_activations,
    produce_benchmark_activations,
)
from worldmodel_dx.core.artifacts.identity import (
    artifact_id,
    dataset_identity_of,
)
from worldmodel_dx.core.artifacts.linear_fit import LinearFit, fit_logistic, fit_ridge
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.targets import DerivedTarget, derive
from worldmodel_dx.core.benchmarks.protocol import BenchmarkAdapter
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.protocol import Site
from worldmodel_dx.core.model.views import View, canonical_view
from worldmodel_dx.instruments._common.probes import r2_valid

#: `kind` values `produce_head` accepts (design decision 2).
HEAD_KINDS: tuple[str, ...] = ("linear", "mlp", "attentive")

#: `positions` values `produce_head` accepts (design decision 11): `last` is the default and
#: today's behavior; `frames` makes the head read every sampled frame of an encode-stage site.
HEAD_POSITIONS: tuple[str, ...] = ("last", "frames")

#: `artifact_id`'s producer version for `produce_head`. `3` (`unify-probes` design.md decision
#: 2): `linear` heads are now a closed-form ridge/logistic fit (`alpha`/`alpha_grid`/
#: `scale_targets`, `core/artifacts/linear_fit.py`) instead of an AdamW-trained `nn.Linear`;
#: `grid`/`epochs` are refused for `linear`. MLP and attentive heads are unchanged.
_VERSION = 3

#: Default MLP hidden sizes (design decision 2: "hidden sizes declared (default `[256]`)").
_DEFAULT_HIDDEN: tuple[int, ...] = (256,)

#: Default epoch counts per head kind (design decision 4): enough for full-batch AdamW to
#: reach the closed-form Ridge optimum on the standardized, small-sample fits this producer
#: trains (`tests/core/test_heads.py`'s own known-answer thresholds).
_DEFAULT_EPOCHS: dict[str, int] = {"linear": 300, "mlp": 400, "attentive": 400}

#: Default grid: lr {0.03, 0.01} x weight decay {0.01, 0.1} (design decision 4).
_DEFAULT_GRID: tuple[dict[str, float], ...] = tuple(
    {"lr": lr, "weight_decay": wd} for lr in (0.03, 0.01) for wd in (0.01, 0.1)
)

#: Fraction of train-split episodes kept for fitting; the rest hold out validation (decision 4).
_FIT_FRACTION = 0.9

#: Default ridge/logistic regularization for a `linear` head (`unify-probes` design.md
#: decision 1): "the value every ridge probe here uses".
_DEFAULT_ALPHA = 1.0

#: Batch size for gradient training (design decision 4: "batch 512").
_BATCH_SIZE = 512

#: `context_order` values `frame_order` needs from `activations` (this change's
#: `specs/activations-artifact/spec.md`).
_CONTEXT_ORDERS = ("natural", "shuffled")


def output_schema(*, kind: str, benchmark: str | None = None) -> OutputSchema:
    """Declare the exact arrays for one bound ``produce_head`` call (design decision 1):
    ``param.vector`` (the head's flattened parameters), the selection curves, the grid trace,
    the test predictions/targets/clusters, the fit-split feature standardization
    (``standardization.mean``/``standardization.std``, `add-jacobian-lens` design.md decision
    10: "Head standardization as arrays" -- what lets an instrument fold a head onto raw
    activations without the artifact's own metadata copy), and -- for ``attentive`` heads only
    -- ``test_attention``.

    ``benchmark``, when given, is validated the same static way ``kind`` already is (design
    decision 7's "known kind, known benchmark"): an unknown benchmark name, or ``column``
    without its column key, raises before any model or dataset loads -- the same boundary
    `add-model-sites`' `activations.output_schema` already gives `sites`/`tokens`, reached
    through the same generic ``_output_schema_for_producer`` call. It is optional here only
    because a bound ``produce_head`` call always supplies it; the runner's own static
    declaration path may not yet have projected the run's ``head`` mapping into an alias that
    otherwise looks well-formed."""
    if kind not in HEAD_KINDS:
        raise ValueError(f"head kind must be one of {HEAD_KINDS}, got {kind!r}")
    if benchmark is not None:
        _resolve_benchmark(benchmark)
    names = [
        "param.vector",
        "curve.train_loss",
        "curve.val_metric",
        "grid.val_metric",
        "test_pred",
        "test_target",
        "test_clusters",
        "standardization.mean",
        "standardization.std",
    ]
    if kind == "attentive":
        names.append("test_attention")
    return OutputSchema.from_names(names)


# =====================================================================================
# Head modules (design decision 2)
# =====================================================================================


class _LinearHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        dims = [in_dim, *hidden, out_dim]
        modules: list[nn.Module] = []
        for i in range(len(dims) - 1):
            modules.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                modules.append(nn.GELU())
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _AttentiveHead(nn.Module):
    """One learned query attending over the site's token or context positions, then a linear
    readout (design decision 2): a per-position score (one `Linear(D, 1)`, shared across
    positions -- the query/key dot product of a single global query) plus a learned
    per-position bias, softmax-normalized into attention weights, pooling the positions'
    *raw* features before the readout. ``forward`` returns ``(prediction,
    attention_weights)``; ``attention_weights`` is ``(N, K)``.

    ``init_bias`` (one float per position, optional) warm-starts the per-position bias from a
    content-based diagnostic computed on fit-split data only (`_position_relevance`): plain
    softmax-attention pooling trained from scratch on a "needle in a haystack" signal (one
    informative position among uninformative ones, this change's own known-answer fixture)
    can converge to a diffuse local optimum instead of the sharp one the fixture's planted
    signal makes reachable; a fit-only warm start breaks that symmetry without touching
    validation or test data.

    This single-query pooling is a convex combination of the positions' own individually
    projected values (`Linear(sum_i weight_i * position_i) = sum_i weight_i *
    Linear(position_i)`), bounded by their min and max; it therefore cannot express a *signed
    comparison* between two positions (e.g. "did the last sampled frame's value exceed the
    first's"). `add-benchmarks` design.md decision 11 records this limitation rather than
    working around it: a temporal/order label such as the benchmark's `direction` needs
    `linear`/`mlp` with `positions: frames` instead.
    """

    def __init__(
        self, in_dim: int, out_dim: int, n_positions: int, *, init_bias: np.ndarray | None = None
    ) -> None:
        super().__init__()
        self.score = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        bias = (
            torch.zeros(n_positions)
            if init_bias is None
            else torch.as_tensor(init_bias, dtype=torch.float32)
        )
        self.position_bias = nn.Parameter(bias)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.score(positions).squeeze(-1) + self.position_bias  # (N, K)
        weights = torch.softmax(logits, dim=-1)
        pooled = (weights.unsqueeze(-1) * positions).sum(dim=1)
        return self.linear(pooled), weights


#: Scale of the attentive head's fit-only warm-start bias (`_AttentiveHead`'s own docstring):
#: `scale * (relevance - relevance.max())` so the most relevant position starts at bias 0 and
#: every other position starts suppressed in proportion to how much less relevant it is.
_ATTENTIVE_INIT_SCALE = 6.0


def _position_relevance(positions: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-position closed-form linear R2 of `labels` from that position's own raw features
    alone (`np.linalg.lstsq`, an intercept column appended) -- the attentive head's fit-only
    warm-start diagnostic (`_AttentiveHead`'s own docstring). `positions` is `(N, K, D)`,
    `labels` is `(N, S)`; returns one score per position, `(K,)`. Uses only the rows it is
    given -- callers pass fit-split data, never validation or test."""
    n, k, _d = positions.shape
    y = labels.reshape(n, -1).astype(np.float64)
    y_var = np.sum((y - y.mean(axis=0, keepdims=True)) ** 2)
    scores = np.zeros(k, dtype=np.float64)
    for i in range(k):
        x = np.concatenate([positions[:, i, :].astype(np.float64), np.ones((n, 1))], axis=1)
        weights, *_ = np.linalg.lstsq(x, y, rcond=None)
        residual = np.sum((y - x @ weights) ** 2)
        scores[i] = 1.0 - residual / y_var if y_var > 0 else 0.0
    return scores


def _attentive_init_bias(positions: np.ndarray, labels: np.ndarray) -> np.ndarray:
    relevance = _position_relevance(positions, labels)
    return _ATTENTIVE_INIT_SCALE * (relevance - relevance.max())


def _make_head(
    kind: str,
    in_dim: int,
    out_dim: int,
    hidden: Sequence[int],
    *,
    n_positions: int = 0,
    init_bias: np.ndarray | None = None,
) -> nn.Module:
    if kind == "linear":
        return _LinearHead(in_dim, out_dim)
    if kind == "mlp":
        return _MLPHead(in_dim, out_dim, hidden)
    if kind == "attentive":
        return _AttentiveHead(in_dim, out_dim, n_positions, init_bias=init_bias)
    raise ValueError(f"head kind must be one of {HEAD_KINDS}, got {kind!r}")


def _head_parameter_vector(head: nn.Module) -> np.ndarray:
    """Flatten every parameter of ``head``, in ``named_parameters`` order, into one float32
    vector -- the array ``param.vector`` stores (design decision 1: "the head's state dict,
    float32")."""
    parts = [
        p.detach().cpu().to(torch.float32).reshape(-1).numpy() for _, p in head.named_parameters()
    ]
    if not parts:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(parts)


# =====================================================================================
# Position handling (design decision 2)
# =====================================================================================


def _require_positions(resolved_site: Site, tokens: str, positions: str = "last") -> None:
    """Reject an ``attentive`` head at a site with no position axis to attend over. With
    ``positions: last`` (design decision 2): "It requires a position axis: `frame_tokens` with
    `tokens: all`, or a predict-stage `sequence` site. Otherwise the request is rejected ... at
    production." With ``positions: frames`` (design decision 11), any encode-stage per-frame
    layout (``frame_tokens`` or ``frame``) has a position to attend over per sampled frame --
    ``frames * K`` positions with ``tokens: all``, or ``frames`` positions with ``tokens: cls``
    or ``mean`` -- regardless of ``tokens``; a predict-stage site is rejected earlier, before
    this check ever runs, since it carries no frame axis at all (design decision 11: "rejected
    ... for predict-stage sites, which already expose their context positions")."""
    if positions == "frames":
        has_positions = resolved_site.layout in ("frame_tokens", "frame")
    else:
        has_positions = (resolved_site.layout == "frame_tokens" and tokens == "all") or (
            resolved_site.layout == "sequence"
        )
    if not has_positions:
        raise ValueError(
            "attentive head requires a position axis: with positions='last', a "
            "'frame_tokens' site with tokens='all', or a predict-stage 'sequence' site; with "
            "positions='frames', an encode-stage 'frame_tokens' or 'frame' site; got layout="
            f"{resolved_site.layout!r} stage={resolved_site.stage!r} tokens={tokens!r} "
            f"positions={positions!r}"
        )


def _reduce_last_position(raw: np.ndarray) -> np.ndarray:
    """Linear/MLP heads read the site's last position (design decision 2): the last frame for
    an encode-stage ``(N, T, D)`` array, the last context position for a predict-stage
    ``(N, C, D)`` array. A raw array with a token axis still present (``(N, T, K, D)``, e.g.
    `tokens: all`) has no single last position and is rejected."""
    if raw.ndim != 3:
        raise ValueError(
            "linear/mlp heads need a site reduced to (N, T, D): use tokens='cls' or 'mean', "
            f"or an attentive head for tokens='all'; got shape {raw.shape}"
        )
    return raw[:, -1, :]


def _reduce_frames_position(raw: np.ndarray) -> np.ndarray:
    """Linear/MLP heads' ``positions: frames`` reduction (design decision 11: "read the
    concatenation of the frames' features"): every sampled frame's own single-vector position
    (CLS or the ``tokens`` reduction), concatenated in ``frame_indices`` order --
    ``(N, T, D) -> (N, T * D)``, frame-major (frame 0's ``D`` features, then frame 1's, ...), so
    the order matches the array's own frame axis, which is already ``frame_indices`` order. A
    raw array with a token axis still present (``(N, T, K, D)``, e.g. `tokens: all`) has no
    single vector per frame and is rejected, exactly as `_reduce_last_position` rejects it."""
    if raw.ndim != 3:
        raise ValueError(
            "linear/mlp heads with positions='frames' need a site reduced to (N, T, D): use "
            f"tokens='cls' or 'mean'; got shape {raw.shape}"
        )
    n, t, d = raw.shape
    return raw.reshape(n, t * d)


def _reduce_positions(raw: np.ndarray, *, resolved_site: Site) -> np.ndarray:
    """The attentive head's ``(N, K, D)`` positions for ``positions: last``: every token of the
    last frame for a ``frame_tokens`` site (``(N, T, K, D) -> (N, K, D)``), or every context
    position for a predict-stage ``sequence`` site (``(N, C, D)``, already positions --
    design decision 2)."""
    if resolved_site.layout == "frame_tokens":
        if raw.ndim != 4:
            raise ValueError(f"expected a (N, T, K, D) frame_tokens array, got shape {raw.shape}")
        return raw[:, -1, :, :]
    if resolved_site.layout == "sequence":
        if raw.ndim != 3:
            raise ValueError(f"expected a (N, C, D) sequence array, got shape {raw.shape}")
        return raw
    raise ValueError(f"site layout {resolved_site.layout!r} has no position axis")


def _reduce_frames_positions(raw: np.ndarray, *, resolved_site: Site) -> np.ndarray:
    """The attentive head's ``(N, P, D)`` positions for ``positions: frames`` (design decision
    11): every sampled frame's own token positions, flattened frame-major/token-minor --
    ``(N, T, K, D) -> (N, T * K, D)`` for a ``frame_tokens`` site with ``tokens: all`` (frame
    0's ``K`` tokens, then frame 1's, ... -- `frame_indices` order for the frame axis, the
    site's own token order within each frame); a ``frame_tokens`` site with ``tokens: cls`` or
    ``mean`` is already ``(N, T, D)`` (one position per frame) and is returned unchanged, as is
    a plain ``frame`` site's own ``(N, T, D)``."""
    if resolved_site.layout == "frame_tokens":
        if raw.ndim == 4:
            n, t, k, d = raw.shape
            return raw.reshape(n, t * k, d)
        if raw.ndim == 3:
            return raw
        raise ValueError(
            f"expected a (N, T, K, D) or (N, T, D) frame_tokens array, got shape {raw.shape}"
        )
    if resolved_site.layout == "frame":
        if raw.ndim != 3:
            raise ValueError(f"expected a (N, T, D) frame array, got shape {raw.shape}")
        return raw
    raise ValueError(
        f"site layout {resolved_site.layout!r} has no position axis for positions='frames'"
    )


# =====================================================================================
# Benchmark registry (design decision 3)
# =====================================================================================


@dataclass(frozen=True)
class _BenchmarkData:
    train_features: np.ndarray
    train_labels: np.ndarray
    train_clusters: np.ndarray
    test_features: np.ndarray
    test_labels: np.ndarray
    test_clusters: np.ndarray
    out_dim: int
    #: True for a classification task with more than two classes (`external` only, design
    #: decision 5: "BCE for 2 classes, cross-entropy otherwise"). `column` and `frame_order`
    #: are always binary, so this stays False for them.
    is_multiclass: bool = False


@dataclass(frozen=True)
class _BenchmarkSpec:
    task: Literal["regression", "classification"]
    needs_context_order: bool
    build: Callable[..., _BenchmarkData]
    metric: Callable[[np.ndarray, np.ndarray], float]


def _r2_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(len(y_true), -1)
    y_pred = y_pred.reshape(len(y_pred), -1)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot <= 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _accuracy_metric(y_true: np.ndarray, y_pred_prob: np.ndarray) -> float:
    y_true = y_true.reshape(-1)
    predicted = (y_pred_prob.reshape(-1) >= 0.5).astype(np.float64)
    return float(np.mean(predicted == y_true.astype(np.float64)))


def _build_column(
    *, train_activations: Artifact, test_activations: Artifact, site: str, key: str
) -> _BenchmarkData:
    train_x = train_activations.arrays[f"act.{site}"]
    test_x = test_activations.arrays[f"act.{site}"]
    train_y = train_activations.arrays[f"targets_{key}"][:, -1, :]
    test_y = test_activations.arrays[f"targets_{key}"][:, -1, :]
    return _BenchmarkData(
        train_features=train_x,
        train_labels=train_y,
        train_clusters=train_activations.arrays["window_episodes"],
        test_features=test_x,
        test_labels=test_y,
        test_clusters=test_activations.arrays["window_episodes"],
        out_dim=train_y.shape[-1],
    )


def _build_frame_order(
    *,
    site: str,
    train_natural: Artifact,
    train_shuffled: Artifact,
    test_natural: Artifact,
    test_shuffled: Artifact,
) -> _BenchmarkData:
    def _stack(natural: Artifact, shuffled: Artifact) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.concatenate([natural.arrays[f"act.{site}"], shuffled.arrays[f"act.{site}"]], axis=0)
        n_natural = len(natural.arrays["window_episodes"])
        n_shuffled = len(shuffled.arrays["window_episodes"])
        y = np.concatenate(
            [
                np.zeros((n_natural, 1), dtype=np.float32),
                np.ones((n_shuffled, 1), dtype=np.float32),
            ],
            axis=0,
        )
        clusters = np.concatenate(
            [natural.arrays["window_episodes"], shuffled.arrays["window_episodes"]]
        )
        return x, y, clusters

    train_x, train_y, train_clusters = _stack(train_natural, train_shuffled)
    test_x, test_y, test_clusters = _stack(test_natural, test_shuffled)
    return _BenchmarkData(
        train_features=train_x,
        train_labels=train_y,
        train_clusters=train_clusters,
        test_features=test_x,
        test_labels=test_y,
        test_clusters=test_clusters,
        out_dim=1,
    )


def _external_task_info(
    adapter: BenchmarkAdapter,
) -> tuple[Literal["regression", "classification"], int | None]:
    """The task kind and (for classification) class count read from the benchmark's own label
    schema (`adapter.manifest().label`, `add-benchmarks` design.md decision 5): one registry
    entry (`external`) serves every registered benchmark, so its task is resolved per request
    instead of being fixed in the registry the way `column`/`frame_order` are."""
    label = adapter.manifest().label
    kind = label.get("kind")
    if kind == "classification":
        return "classification", int(label["n_classes"])
    if kind == "regression":
        return "regression", None
    raise ValueError(f"benchmark label kind must be 'classification' or 'regression', got {kind!r}")


def _build_external(
    *,
    train_activations: Artifact,
    test_activations: Artifact,
    site: str,
    task: Literal["regression", "classification"],
    n_classes: int | None,
) -> _BenchmarkData:
    """`benchmark: external`'s label builder (`add-benchmarks` design.md decision 5): reads
    `labels`/`groups` straight from `produce_benchmark_activations`'s own arrays -- the
    benchmark's official per-clip labels and groups, never a dataset column. Classification
    uses BCE (`out_dim=1`, a `(N, 1)` float target) for 2 classes and cross-entropy
    (`out_dim=n_classes`, an `(N,)` int64 target) otherwise; regression keeps the label's own
    dimensionality as `out_dim`, standardized later in `produce_head`'s own closure with
    fit-split statistics (design decision 5's "standardized with fit-split statistics")."""
    train_x = train_activations.arrays[f"act.{site}"]
    test_x = test_activations.arrays[f"act.{site}"]
    train_labels_raw = train_activations.arrays["labels"]
    test_labels_raw = test_activations.arrays["labels"]

    if task == "classification":
        is_multiclass = n_classes is not None and n_classes > 2
        if is_multiclass:
            train_y = train_labels_raw.astype(np.int64)
            test_y = test_labels_raw.astype(np.int64)
            out_dim = int(n_classes)  # type: ignore[arg-type]
        else:
            train_y = train_labels_raw.reshape(-1, 1).astype(np.float32)
            test_y = test_labels_raw.reshape(-1, 1).astype(np.float32)
            out_dim = 1
    else:  # "regression"
        is_multiclass = False
        train_y = train_labels_raw.reshape(len(train_labels_raw), -1).astype(np.float32)
        test_y = test_labels_raw.reshape(len(test_labels_raw), -1).astype(np.float32)
        out_dim = train_y.shape[-1]

    return _BenchmarkData(
        train_features=train_x,
        train_labels=train_y,
        train_clusters=train_activations.arrays["groups"],
        test_features=test_x,
        test_labels=test_y,
        test_clusters=test_activations.arrays["groups"],
        out_dim=out_dim,
        is_multiclass=is_multiclass,
    )


#: `direction`'s masked-window floor (`add-derived-targets` design decision 4; spec.md
#: "Undefined direction is masked and counted": "Fewer than five valid windows in a split is
#: an error, so a score is never computed on a handful.").
_MIN_VALID_WINDOWS = 5


def _invert_state(artifact: Artifact, *, key: str = "state") -> np.ndarray:
    """The raw (unstandardized) last-frame state an activation artifact carries under
    `targets_{key}`, inverting the `target_stats[key]` standardization it recorded
    (`add-derived-targets` design decision 5; spec.md "Derived from raw values": "never from
    the standardized values"). Raises naming the artifact's `key` when `target_stats` is
    absent -- an activation artifact produced before `fix-probe-target-scaling` (design.md
    Risks: "such artifacts are not reused anyway")."""
    stats = (artifact.meta.get("target_stats") or {}).get(key)
    if stats is None:
        raise ValueError(
            f"activation artifact has no target_stats for {key!r}; a derived target needs "
            "the standardization recorded by 'fix-probe-target-scaling', which this "
            "artifact predates"
        )
    standardized = artifact.arrays[f"targets_{key}"][:, -1, :].astype(np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    return standardized * std + mean


def _build_derived(
    *, train_activations: Artifact, test_activations: Artifact, site: str, target: DerivedTarget
) -> tuple[_BenchmarkData, dict[str, int]]:
    """`benchmark: derived:<name>`'s label builder (`add-derived-targets` design decision 5):
    inverts each split's own recorded standardization (`_invert_state`) before calling
    `derive`, then drops every window `derive` marks invalid from features, labels and
    clusters alike -- before this head's fit/validation split, its grid search or its test
    predictions ever see them (spec.md "Undefined direction is masked and counted": "masked
    windows never reach fitting, selection, test predictions or the bootstrap"). Raises
    naming `target.name`, `target.min_norm` and the split when fewer than
    `_MIN_VALID_WINDOWS` windows survive (scenario "Everything masked"). Returns the built
    data together with `{"train": n_excluded, "test": n_excluded}` (scenario "Partial
    mask")."""
    train_raw_state = _invert_state(train_activations)
    test_raw_state = _invert_state(test_activations)
    train_derived = derive(train_raw_state, target)
    test_derived = derive(test_raw_state, target)

    n_excluded: dict[str, int] = {}
    for split_name, values in (("train", train_derived), ("test", test_derived)):
        n_valid = int(values.valid.sum())
        n_excluded[split_name] = int((~values.valid).sum())
        if n_valid < _MIN_VALID_WINDOWS:
            raise ValueError(
                f"derived target {target.name!r} (min_norm={target.min_norm}) leaves only "
                f"{n_valid} valid windows in the {split_name} split; need at least "
                f"{_MIN_VALID_WINDOWS}"
            )

    train_mask = train_derived.valid
    test_mask = test_derived.valid
    data = _BenchmarkData(
        train_features=train_activations.arrays[f"act.{site}"][train_mask],
        train_labels=train_derived.values[train_mask],
        train_clusters=train_activations.arrays["window_episodes"][train_mask],
        test_features=test_activations.arrays[f"act.{site}"][test_mask],
        test_labels=test_derived.values[test_mask],
        test_clusters=test_activations.arrays["window_episodes"][test_mask],
        out_dim=train_derived.values.shape[-1],
    )
    return data, n_excluded


#: `{name: _BenchmarkSpec}` (design decision 3: "A new benchmark is one registry entry: label
#: builder, loss and metric.").
_BENCHMARKS: dict[str, _BenchmarkSpec] = {
    "column": _BenchmarkSpec(
        task="regression", needs_context_order=False, build=_build_column, metric=_r2_metric
    ),
    "frame_order": _BenchmarkSpec(
        task="classification",
        needs_context_order=True,
        build=_build_frame_order,
        metric=_accuracy_metric,
    ),
    "external": _BenchmarkSpec(
        # `external`'s actual task is resolved per request from the benchmark's own label
        # schema (`_external_task_info`), never from this static entry -- `produce_head` never
        # reads `.task` off this spec for `external`. `.metric` (`_accuracy_metric`) *is* read,
        # but only for external binary classification, where it is already the right metric;
        # `produce_head` overrides it locally for regression (R2 over fit-split valid dims)
        # and multi-class classification (argmax accuracy).
        task="classification",
        needs_context_order=False,
        build=_build_external,
        metric=_accuracy_metric,
    ),
    "derived": _BenchmarkSpec(
        # `derived:<name>` names a run-declared `DerivedTarget` (`add-derived-targets` design
        # decision 5), resolved by the caller (the runner at preflight, or a direct test) and
        # passed in as `derived_target` -- `produce_head` calls `_build_derived` itself
        # (never through this entry's `.build`, exactly as `column`/`frame_order`/`external`
        # already do), and reads `.metric` (`_r2_metric`, matching `column`'s own regression
        # metric: both a linear and a circular target regress `(sin, cos)`/`norm`, so plain
        # R2 over every dimension already selects sensibly for the internal grid search --
        # `heads/benchmark` reports the circular MAE separately, from the head's own stored
        # predictions, never from this selection metric).
        task="regression",
        needs_context_order=False,
        build=_build_derived,
        metric=_r2_metric,
    ),
}

#: The registry name `benchmark: external` selects (design decision 5): a run parameter, not a
#: `column`/`frame_order` benchmark, so it never takes a `:<param>` suffix.
EXTERNAL_BENCHMARK = "external"


def _parse_benchmark(benchmark: str) -> tuple[str, str | None]:
    """``"column:state" -> ("column", "state")``, ``"frame_order" -> ("frame_order", None)``."""
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise ValueError("head benchmark must be a non-empty string")
    if ":" in benchmark:
        name, _, param = benchmark.partition(":")
        if not param:
            raise ValueError(f"head benchmark {benchmark!r} has an empty parameter")
        return name, param
    return benchmark, None


def _resolve_benchmark(benchmark: str) -> tuple[_BenchmarkSpec, str | None]:
    name, param = _parse_benchmark(benchmark)
    if name not in _BENCHMARKS:
        raise ValueError(f"unknown head benchmark {name!r}; expected one of {sorted(_BENCHMARKS)}")
    spec = _BENCHMARKS[name]
    if name == "column" and param is None:
        raise ValueError("head benchmark 'column' needs a column key, e.g. 'column:state'")
    if name == "derived" and param is None:
        raise ValueError(
            "head benchmark 'derived' needs a target name, e.g. 'derived:agent_heading'"
        )
    if name == EXTERNAL_BENCHMARK and param is not None:
        raise ValueError("head benchmark 'external' takes no parameter")
    return spec, param


@dataclass(frozen=True)
class BenchmarkContext:
    """Features, labels, clusters, activation hashes and excluded-window counts for one head
    benchmark request -- the result of `build_benchmark_data` (`add-inlp` design decision 1)."""

    data: _BenchmarkData
    activation_hashes: dict[str, str]
    n_excluded: dict[str, int]


def build_benchmark_data(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    limit: int | None,
    seed: int,
    device: torch.device,
    site: str,
    benchmark: str,
    bench_spec: _BenchmarkSpec,
    bench_param: str | None,
    is_external: bool,
    is_derived: bool,
    task: Literal["regression", "classification"],
    external_n_classes: int | None,
    tokens: str = "cls",
    selected_train_windows: Sequence[int] | None = None,
    selected_test_windows: Sequence[int] | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
    benchmark_adapter: BenchmarkAdapter | None = None,
    frames: int | None = None,
    view: View | Mapping[str, Any] | None = None,
    derived_target: DerivedTarget | None = None,
    sites: Sequence[str] | None = None,
) -> BenchmarkContext:
    """Turns one head benchmark request into train/test features, labels and clusters, calling
    `produce_activations`/`produce_benchmark_activations` itself (design decision 1: "the code
    in `produce_head` that turns a benchmark into features, labels, clusters and activation
    hashes moves to one function in `heads.py`, called by both producers"). `produce_head`
    resolves `benchmark` (`_resolve_benchmark`), `is_external`/`is_derived`/`task`/
    `external_n_classes` and validates `frame_order`'s context requirement itself, before ever
    calling this function, so that validation -- and the position/grid checks that follow it --
    still runs before any activation is produced; this function only performs the (potentially
    expensive) benchmark-to-data build once every cheap check has passed. Head ids are
    unaffected by this move (`tests/core/test_heads.py`, including `add-derived-targets`'
    "Other benchmarks keep their ids")."""
    if sites is not None:
        if site not in sites:
            raise ValueError(
                f"produce_head site {site!r} must be one of its own sites {list(sites)!r}"
            )
        all_sites = tuple(sites)
    else:
        all_sites = (site,)

    def _activations(
        split: str, *, selected, context_order: str, order_seed: int, targets: tuple[str, ...]
    ) -> tuple[Artifact, str]:
        """The shared multi-site `activations` artifact for `all_sites` (one forward pass per
        split, design decision 3), paired with the sibling-independent identity `site` alone
        would have (design decision 4) -- callers cite the latter in `activation_hashes`,
        never `artifact.hash`, so this head's own id never depends on its siblings."""
        shared_kwargs: dict[str, Any] = {
            "store": store,
            "model": model,
            "model_identity": model_identity,
            "dataset": dataset,
            "spec": spec,
            "split": split,
            "limit": limit if selected is None else None,
            "seed": seed,
            "device": device,
            "tokens": tokens,
            "targets": targets,
            "selected_windows": selected,
            "context_order": context_order,
            "order_seed": order_seed,
            "interventions": interventions,
            "view": view,
        }
        artifact = produce_activations(sites=list(all_sites), **shared_kwargs)
        site_hash = activation_identity(sites=[site], **shared_kwargs)
        return artifact, site_hash

    targets: tuple[str, ...] = (
        (bench_param,)
        if (not is_external and not is_derived and bench_spec.task == "regression")
        else ()
    )

    n_excluded: dict[str, int] = {}

    if is_external:
        train_activations = produce_benchmark_activations(
            store=store,
            model=model,
            model_identity=model_identity,
            adapter=benchmark_adapter,
            split="train",
            frames=frames,
            limit=limit,
            seed=seed,
            device=device,
            sites=[site],
            tokens=tokens,
            interventions=interventions,
            view=view,
        )
        test_activations = produce_benchmark_activations(
            store=store,
            model=model,
            model_identity=model_identity,
            adapter=benchmark_adapter,
            split="test",
            frames=frames,
            limit=limit,
            seed=seed,
            device=device,
            sites=[site],
            tokens=tokens,
            interventions=interventions,
            view=view,
        )
        data = _build_external(
            train_activations=train_activations,
            test_activations=test_activations,
            site=site,
            task=task,
            n_classes=external_n_classes,
        )
        activation_hashes = {
            "train": train_activations.hash,
            "test": test_activations.hash,
        }
    elif bench_spec.needs_context_order:
        train_natural, train_natural_hash = _activations(
            "train",
            selected=selected_train_windows,
            context_order="natural",
            order_seed=seed,
            targets=(),
        )
        train_shuffled, train_shuffled_hash = _activations(
            "train",
            selected=selected_train_windows,
            context_order="shuffled",
            order_seed=seed,
            targets=(),
        )
        test_natural, test_natural_hash = _activations(
            "test",
            selected=selected_test_windows,
            context_order="natural",
            order_seed=seed,
            targets=(),
        )
        test_shuffled, test_shuffled_hash = _activations(
            "test",
            selected=selected_test_windows,
            context_order="shuffled",
            order_seed=seed,
            targets=(),
        )
        data = _build_frame_order(
            site=site,
            train_natural=train_natural,
            train_shuffled=train_shuffled,
            test_natural=test_natural,
            test_shuffled=test_shuffled,
        )
        activation_hashes = {
            "train_natural": train_natural_hash,
            "train_shuffled": train_shuffled_hash,
            "test_natural": test_natural_hash,
            "test_shuffled": test_shuffled_hash,
        }
    elif is_derived:
        train_activations, train_hash = _activations(
            "train",
            selected=selected_train_windows,
            context_order="natural",
            order_seed=0,
            targets=("state",),
        )
        test_activations, test_hash = _activations(
            "test",
            selected=selected_test_windows,
            context_order="natural",
            order_seed=0,
            targets=("state",),
        )
        data, n_excluded = _build_derived(
            train_activations=train_activations,
            test_activations=test_activations,
            site=site,
            target=derived_target,  # type: ignore[arg-type]
        )
        activation_hashes = {
            "train": train_hash,
            "test": test_hash,
        }
    else:
        train_activations, train_hash = _activations(
            "train",
            selected=selected_train_windows,
            context_order="natural",
            order_seed=0,
            targets=targets,
        )
        test_activations, test_hash = _activations(
            "test",
            selected=selected_test_windows,
            context_order="natural",
            order_seed=0,
            targets=targets,
        )
        data = _build_column(
            train_activations=train_activations,
            test_activations=test_activations,
            site=site,
            key=bench_param,  # type: ignore[arg-type]
        )
        activation_hashes = {
            "train": train_hash,
            "test": test_hash,
        }

    return BenchmarkContext(data=data, activation_hashes=activation_hashes, n_excluded=n_excluded)


# =====================================================================================
# Selection and training (design decision 4)
# =====================================================================================


def _split_fit_val(
    episodes: np.ndarray, *, seed: int, fit_fraction: float = _FIT_FRACTION
) -> tuple[set[int], set[int]]:
    """Partition the train split's unique episodes 90/10 into fit and validation clusters
    (design decision 4), both non-empty whenever at least two episodes are available."""
    unique = np.unique(np.asarray(episodes))
    if len(unique) < 2:
        raise ValueError(
            "need at least two train-split episodes to hold out a validation cluster, "
            f"got {len(unique)}"
        )
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_fit = max(1, min(len(shuffled) - 1, round(fit_fraction * len(shuffled))))
    fit = {int(e) for e in shuffled[:n_fit]}
    val = {int(e) for e in shuffled[n_fit:]}
    return fit, val


def _standardize_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def _standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def _standardize_label_stats(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Fit-split mean/std for standardizing an `external` regression label (`add-benchmarks`
    design.md decision 5: "standardized with fit-split statistics"). Unlike `_standardize_stats`
    (features, which fold a degenerate dimension's std to 1.0 and keep it), this also returns
    `valid_dims`: the indices whose *raw* fit-split standard deviation is strictly positive
    (decision 5: "Valid dimensions are those with positive fit-split standard deviation"),
    computed from `y` alone -- callers pass fit-split rows only, never validation or test."""
    flat = y.reshape(len(y), -1).astype(np.float64)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    valid_dims = [i for i in range(len(std)) if std[i] > 0]
    std_safe = np.where(std > 0, std, 1.0)
    return mean.astype(np.float32), std_safe.astype(np.float32), valid_dims


def _forward(head: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = head(x)
    if isinstance(out, tuple):
        return out[0]
    return out


def _train_head(
    kind: str,
    *,
    in_dim: int,
    out_dim: int,
    hidden: Sequence[int],
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_val: torch.Tensor | None,
    y_val: torch.Tensor | None,
    loss_fn: nn.Module,
    pred_fn: Callable[[torch.Tensor], torch.Tensor],
    metric: Callable[[np.ndarray, np.ndarray], float],
    lr: float,
    weight_decay: float,
    epochs: int,
    seed: int,
    batch_size: int = _BATCH_SIZE,
    attentive_init_bias: np.ndarray | None = None,
) -> tuple[nn.Module, list[float], list[float]]:
    """Train one head configuration; returns ``(head, train_loss_per_epoch,
    val_metric_per_epoch)`` -- ``val_metric_per_epoch`` is empty when ``x_val`` is ``None``
    (the final fit+validation retrain, design decision 4). ``metric`` is the benchmark's own
    validation metric (`_BenchmarkSpec.metric`, design decision 3, or the metric `produce_head`
    resolves for `benchmark: external` from the benchmark's own label schema) -- the single
    source of truth for selection. ``loss_fn``/``pred_fn`` are the caller's own loss module and
    logit-to-prediction transform (MSE/identity for regression, BCE/sigmoid for binary
    classification, cross-entropy/softmax for multi-class `external` classification, design
    decision 5: "BCE for 2 classes, cross-entropy otherwise") -- resolved once by the caller
    instead of re-derived here from a ``task`` string, so `external`'s dynamic task/class count
    need no branch in this function. ``attentive_init_bias`` warm-starts an ``attentive`` head's
    per-position bias (`_AttentiveHead`'s own docstring); ignored for other kinds."""
    torch.manual_seed(seed)
    head = _make_head(
        kind,
        in_dim,
        out_dim,
        hidden,
        n_positions=x_fit.shape[1] if kind == "attentive" else 0,
        init_bias=attentive_init_bias,
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    n = x_fit.shape[0]
    generator = torch.Generator().manual_seed(seed)
    train_losses: list[float] = []
    val_metrics: list[float] = []
    for _epoch in range(epochs):
        head.train()
        permutation = torch.randperm(n, generator=generator)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = permutation[start : start + batch_size]
            xb, yb = x_fit[idx], y_fit[idx]
            optimizer.zero_grad()
            pred = _forward(head, xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(idx)
        train_losses.append(epoch_loss / n)

        if x_val is not None and y_val is not None:
            head.eval()
            with torch.no_grad():
                val_pred = pred_fn(_forward(head, x_val))
                val_metric = metric(y_val.numpy(), val_pred.numpy())
            val_metrics.append(float(val_metric))
    return head, train_losses, val_metrics


def _grid_search(
    kind: str,
    *,
    in_dim: int,
    out_dim: int,
    hidden: Sequence[int],
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    loss_fn: nn.Module,
    pred_fn: Callable[[torch.Tensor], torch.Tensor],
    metric: Callable[[np.ndarray, np.ndarray], float],
    grid: Sequence[Mapping[str, float]],
    epochs: int,
    seed: int,
    attentive_init_bias: np.ndarray | None = None,
) -> tuple[Mapping[str, float], list[float], list[float], list[float]]:
    """One training run per grid point on fit/val only; returns the winning config (by its
    final-epoch validation metric), that config's per-epoch curves, and the grid's own final
    validation metric per point, in request order (design decision 4). ``metric``/``loss_fn``/
    ``pred_fn`` are the caller's own resolved benchmark metric, loss module and prediction
    transform (`_train_head`'s own docstring), threaded through unchanged for every grid
    point."""
    grid_val_metrics: list[float] = []
    best_config: Mapping[str, float] | None = None
    best_score = -math.inf
    best_train_loss: list[float] = []
    best_val_metric: list[float] = []
    for point in grid:
        _head, train_loss, val_metric = _train_head(
            kind,
            in_dim=in_dim,
            out_dim=out_dim,
            hidden=hidden,
            x_fit=x_fit,
            y_fit=y_fit,
            x_val=x_val,
            y_val=y_val,
            loss_fn=loss_fn,
            pred_fn=pred_fn,
            metric=metric,
            lr=float(point["lr"]),
            weight_decay=float(point["weight_decay"]),
            epochs=epochs,
            seed=seed,
            attentive_init_bias=attentive_init_bias,
        )
        final_score = val_metric[-1] if val_metric else -math.inf
        grid_val_metrics.append(final_score)
        if final_score > best_score:
            best_score = final_score
            best_config = point
            best_train_loss = train_loss
            best_val_metric = val_metric
    assert best_config is not None
    return best_config, best_train_loss, best_val_metric, grid_val_metrics


# =====================================================================================
# Producer
# =====================================================================================


def _resolve_site(model: object, site: str, mode: str | None = None) -> Site:
    """`model.sites(mode)[site]` -- `mode` (`add-input-views` design.md decision 6, task 3.1)
    resolves the site against the view's own mode (e.g. `clip_tokens` layout in clip mode),
    defaulting to the model's native mode. `mode is None` calls ``model.sites()`` with no
    argument at all, so a `Hookable` double whose `sites()` takes no mode parameter still
    works when no view is requested."""
    site_map = model.sites(mode) if mode is not None else model.sites()  # type: ignore[attr-defined]
    if site not in site_map:
        raise ValueError(
            f"model does not declare site {site!r}; declared sites: {sorted(site_map)}"
        )
    return site_map[site]


def produce_head(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    limit: int | None,
    seed: int,
    device: torch.device,
    site: str,
    benchmark: str,
    kind: str,
    tokens: str = "cls",
    positions: str = "last",
    hidden: Sequence[int] = _DEFAULT_HIDDEN,
    grid: Sequence[Mapping[str, float]] | None = None,
    epochs: int | None = None,
    alpha: float = _DEFAULT_ALPHA,
    alpha_grid: Sequence[float] | None = None,
    scale_targets: bool = False,
    label_shuffle_seed: int | None = None,
    selected_train_windows: Sequence[int] | None = None,
    selected_test_windows: Sequence[int] | None = None,
    interventions: Sequence[Mapping[str, Any]] = (),
    benchmark_adapter: BenchmarkAdapter | None = None,
    frames: int | None = None,
    view: View | Mapping[str, Any] | None = None,
    derived_target: DerivedTarget | None = None,
    sites: Sequence[str] | None = None,
) -> Artifact:
    """The head artifact for `site`/`benchmark`/`kind`, produced or reused through `store`
    (design decision 1). Calls `produce_activations` itself for the train and test splits
    (both `context_order` values when `benchmark == "frame_order"`), so the head's identity
    embeds the activation artifacts it trained on. Hyperparameters are selected on train-split
    clusters held out of fit (design decision 4: `specs/site-heads/spec.md` "Model selection
    never sees the test split"); the winning configuration is retrained on fit+validation and
    predicts the test split. `interventions` (`add-interventions` design decision 5) is
    forwarded to every `produce_activations` call, so a head trained under an intervention
    reads edited activations; its own identity already flows through `activation_hashes`
    below, so it needs no separate entry here.

    `sites` (`unify-probes` design.md decisions 3, 4; default `None`, this head's own `site`
    alone) names every sibling site sharing this head's forward pass: when given, `site` must
    be one of them, and every `produce_activations` call below requests the *full* `sites`
    list -- one multi-site artifact per split (and per `context_order`), so N heads over the
    same split share one forward pass instead of each running its own. This head's own
    `activation_hashes` still cite `activations.activation_identity`'s result for `sites=
    [site]` alone, never the shared artifact's real hash (decision 4: "the identity the
    request would have with `sites=[site]` ... computed through the activations identity
    function, never produced"), so this function's own artifact id -- and therefore its
    arrays -- is exactly the same whether `site` is produced alone or as one of several
    `sites` (scenario "Alone or with siblings"). `sites` never joins `inputs` itself: only
    `site`'s own per-site identity does, which is already unaffected by its siblings.

    `benchmark_adapter`/`frames` (`add-benchmarks` design.md decision 5) are required only for
    `benchmark: external`: `produce_head` calls `produce_benchmark_activations` itself for the
    train and test splits (`interventions` forwarded to both), reads `labels`/`groups` and the
    label schema off them, and trains against the benchmark's own official split -- `dataset`/
    `spec` are accepted but unused on this path, kept only so every existing call site's
    signature stays valid. Every other `benchmark` value keeps its exact prior behavior and
    artifact id; `benchmark_adapter`/`frames` enter identity only through the benchmark
    activation artifacts' own hashes (`activation_hashes` below), which already change with the
    adapter's content hash and `frames` -- this function adds no separate entry for them.

    `positions` (`add-benchmarks` design.md decision 11, default `"last"`) selects how a head
    reads a multi-frame encode-stage site: `"last"` is today's behavior (the site's last
    sampled position), unchanged; `"frames"` makes the head read every sampled frame --
    `linear`/`mlp` concatenate the frames' own features (`_reduce_frames_position`), `attentive`
    attends over every frame's positions (`_reduce_frames_positions`). Rejected for a
    predict-stage site, which already exposes its context positions rather than a frame axis.
    `positions` enters identity only when it is `"frames"`, so a request that omits it, or
    names `"last"` explicitly, keeps the artifact id it had before this parameter existed.

    `view` (`add-input-views` design decisions 4, 6, 9, task 3.1) is forwarded to every
    `produce_activations`/`produce_benchmark_activations` call, so a head trained under a view
    reads that view's own activations (a clip-mode `tokens: cls` site's own last -- and only --
    slot, aligned to `slot_frames`, for `_reduce_last_position`'s own "last position" reading;
    failure mode "`head` reads a slot other than the last"); its own identity already flows
    through `activation_hashes` below, so it needs no separate entry here, exactly as
    `interventions` needs none.

    `derived_target` (`add-derived-targets` design decision 5) is required for, and only for,
    `benchmark: derived:<name>`: the run's own resolved `DerivedTarget` (`core/artifacts/
    targets.py::resolve_derived_targets`, projected by the runner at preflight, or passed
    directly here). Its `.name` must equal the benchmark's `<name>`. `_build_derived` masks
    windows below `min_norm` out of both splits before this head ever fits or scores them;
    a linear target (`op == "norm"`) is standardized with fit-split statistics exactly as
    `external` regression is, a circular one (`direction`/`angle`) is kept raw so its stored
    predictions decode with `atan2`. The head's identity gains a `derived_target` entry
    (name, op, columns, `min_norm`) only for this benchmark, so `column`/`frame_order`/
    `external` heads keep the artifact id they had before this parameter existed; its
    metadata also records `circular` and `n_excluded` (spec.md "Undefined direction is
    masked and counted"), which `heads/benchmark` reads through `params["meta"]`."""
    output_schema(kind=kind)  # validates kind eagerly
    if kind not in HEAD_KINDS:
        raise ValueError(f"head kind must be one of {HEAD_KINDS}, got {kind!r}")
    if positions not in HEAD_POSITIONS:
        raise ValueError(f"head positions must be one of {HEAD_POSITIONS}, got {positions!r}")
    if kind == "linear":
        # `unify-probes` design.md decision 2: "no longer `grid` or `epochs`, which
        # preflight refuses for `linear`" -- `produce_head`'s own defense, the same
        # boundary `positions='frames'` at a predict-stage site already gets above.
        if grid is not None:
            raise ValueError(
                f"head kind 'linear' does not accept 'grid' (got {grid!r}); a linear head "
                "selects its regularization through 'alpha'/'alpha_grid' instead"
            )
        if epochs is not None:
            raise ValueError(
                f"head kind 'linear' does not accept 'epochs' (got {epochs!r}); a linear "
                "head has no training epochs, its fit is closed-form"
            )

    bench_spec, bench_param = _resolve_benchmark(benchmark)
    is_external = benchmark == EXTERNAL_BENCHMARK
    is_derived = benchmark.split(":", 1)[0] == "derived"

    if is_derived:
        if derived_target is None:
            raise ValueError("head benchmark 'derived' requires derived_target")
        if derived_target.name != bench_param:
            raise ValueError(
                f"head benchmark {benchmark!r} names {bench_param!r} but derived_target is "
                f"{derived_target.name!r}"
            )
    is_circular = is_derived and derived_target.op != "norm"  # type: ignore[union-attr]

    if is_external:
        if benchmark_adapter is None:
            raise ValueError("head benchmark 'external' requires benchmark_adapter")
        if frames is None:
            raise ValueError("head benchmark 'external' requires frames")
        task, external_n_classes = _external_task_info(benchmark_adapter)
    else:
        task = bench_spec.task
        external_n_classes = None

    if bench_spec.needs_context_order:
        history = int(model.history)
        if history < 2:
            raise ValueError(
                f"frame_order needs a predictor context of at least 2 positions, got {history}"
            )

    encode_modes: tuple[str, ...] = getattr(model, "encode_modes", ("per_frame",))

    canonical = canonical_view(view, encode_modes)
    # `None` (not the resolved mode string) for the default view, exactly as
    # `activations.py::produce_activations` does: a `Hookable` double without a `mode`
    # parameter -- valid before this change added one -- still works when no view is
    # requested, and only a genuinely non-default view (e.g. clip) requires `sites(mode)`.
    view_mode = canonical["mode"] if canonical is not None else None

    resolved_site = _resolve_site(model, site, view_mode)
    if positions == "frames" and resolved_site.stage == "predict":
        raise ValueError(
            f"head positions='frames' requires an encode-stage site; site {site!r} is "
            "predict-stage, which already exposes its context positions "
            "(design decision 11)"
        )
    if kind == "attentive":
        _require_positions(resolved_site, tokens, positions)

    if kind != "linear":
        grid = tuple(grid) if grid is not None else _DEFAULT_GRID
        for point in grid:
            if "lr" not in point or "weight_decay" not in point:
                raise ValueError("every grid point needs 'lr' and 'weight_decay'")
        epochs = int(epochs) if epochs is not None else _DEFAULT_EPOCHS[kind]
    hidden = tuple(int(h) for h in hidden)
    if alpha_grid is not None:
        alpha_grid = tuple(float(a) for a in alpha_grid)

    context = build_benchmark_data(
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
    data = context.data
    activation_hashes = context.activation_hashes
    n_excluded = context.n_excluded

    inputs: dict[str, Any] = {
        "model": model_identity,
        "site": site,
        "tokens": tokens,
        "benchmark": benchmark,
        "kind": kind,
        "hidden": list(hidden),
        "seed": seed,
        "activations": activation_hashes,
        "device": str(device),
    }
    if kind == "linear":
        # `unify-probes` design.md decision 2: "`linear` identities drop `grid` and
        # `epochs` and gain `alpha`, `alpha_grid` and `scale_targets`".
        inputs["alpha"] = float(alpha)
        if alpha_grid is not None:
            inputs["alpha_grid"] = list(alpha_grid)
        if scale_targets:
            inputs["scale_targets"] = True
    else:
        inputs["grid"] = [
            {"lr": float(g["lr"]), "weight_decay": float(g["weight_decay"])} for g in grid
        ]
        inputs["epochs"] = epochs
    if selected_train_windows is not None:
        inputs["selected_train_windows"] = list(int(w) for w in selected_train_windows)
    if selected_test_windows is not None:
        inputs["selected_test_windows"] = list(int(w) for w in selected_test_windows)
    if limit is not None:
        inputs["limit"] = limit
    if label_shuffle_seed is not None:
        inputs["label_shuffle_seed"] = label_shuffle_seed
    if is_external:
        inputs["frames"] = frames
    else:
        # `dataset`/`spec` are accepted but unused on the `external` path (module docstring):
        # a dataset-free run passes `dataset=None`/`spec=None` there (`add-benchmarks` design.md
        # decision 6), so the identity omits them entirely instead of depending on values the
        # request never reads -- the benchmark's own identity already reaches this artifact
        # through `activation_hashes` above.
        inputs["dataset"] = dataset_identity_of(dataset, spec)
    if positions != "last":
        inputs["positions"] = positions
    if is_derived:
        inputs["derived_target"] = {
            "name": derived_target.name,  # type: ignore[union-attr]
            "op": derived_target.op,  # type: ignore[union-attr]
            "columns": list(derived_target.columns),  # type: ignore[union-attr]
            "min_norm": derived_target.min_norm,  # type: ignore[union-attr]
        }

    artifact_hash = artifact_id("head", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        train_labels = data.train_labels
        if label_shuffle_seed is not None:
            rng = np.random.default_rng(label_shuffle_seed)
            train_labels = train_labels[rng.permutation(len(train_labels))]

        fit_clusters, val_clusters = _split_fit_val(data.train_clusters, seed=seed)
        fit_mask = np.isin(data.train_clusters, list(fit_clusters))
        val_mask = np.isin(data.train_clusters, list(val_clusters))

        # `external` regression standardizes with fit-split statistics, stored in metadata
        # (design decision 5) -- unlike `column`, whose targets are already standardized
        # dataset-wide by `produce_activations`. A linear derived target (`op == "norm"`)
        # standardizes the same way; a circular one is kept raw (`add-derived-targets`
        # design decision 5: "circular pairs are kept raw so predictions decode with
        # atan2") -- both before this fit/val split even exists.
        test_labels = data.test_labels
        label_valid_dims: list[int] | None = None
        label_stats: dict[str, list[float]] | None = None
        if (is_external or (is_derived and not is_circular)) and task == "regression":
            label_mean, label_std, label_valid_dims = _standardize_label_stats(
                train_labels[fit_mask]
            )
            train_labels = _standardize(train_labels.astype(np.float32), label_mean, label_std)
            test_labels = _standardize(test_labels.astype(np.float32), label_mean, label_std)
            label_stats = {"mean": label_mean.tolist(), "std": label_std.tolist()}

        train_raw = data.train_features
        if positions == "frames":
            if kind == "attentive":
                fit_positions = _reduce_frames_positions(
                    train_raw[fit_mask], resolved_site=resolved_site
                )
                val_positions = _reduce_frames_positions(
                    train_raw[val_mask], resolved_site=resolved_site
                )
                test_positions = _reduce_frames_positions(
                    data.test_features, resolved_site=resolved_site
                )
            else:
                fit_positions = _reduce_frames_position(train_raw[fit_mask])
                val_positions = _reduce_frames_position(train_raw[val_mask])
                test_positions = _reduce_frames_position(data.test_features)
        elif kind == "attentive":
            fit_positions = _reduce_positions(train_raw[fit_mask], resolved_site=resolved_site)
            val_positions = _reduce_positions(train_raw[val_mask], resolved_site=resolved_site)
            test_positions = _reduce_positions(data.test_features, resolved_site=resolved_site)
        else:
            fit_positions = _reduce_last_position(train_raw[fit_mask])
            val_positions = _reduce_last_position(train_raw[val_mask])
            test_positions = _reduce_last_position(data.test_features)

        mean, std = _standardize_stats(np.concatenate([fit_positions, val_positions], axis=0))
        fit_x = _standardize(fit_positions.astype(np.float32), mean, std)
        val_x = _standardize(val_positions.astype(np.float32), mean, std)
        test_x = _standardize(test_positions.astype(np.float32), mean, std)

        # Multi-class `external` classification (design decision 5: "cross-entropy otherwise")
        # needs `(N,)` int64 class-index targets for `nn.CrossEntropyLoss`; every other task
        # (regression, and binary classification for every benchmark) keeps the `(N, out_dim)`
        # float32 target `nn.MSELoss`/`nn.BCEWithLogitsLoss` expect.
        is_multiclass = data.is_multiclass
        if is_multiclass:
            fit_y = train_labels[fit_mask].astype(np.int64).reshape(-1)
            val_y = train_labels[val_mask].astype(np.int64).reshape(-1)
            test_y = test_labels.astype(np.int64).reshape(-1)
        else:
            fit_y = train_labels[fit_mask].astype(np.float32)
            val_y = train_labels[val_mask].astype(np.float32)
            test_y = test_labels.astype(np.float32)

        fit_x_t = torch.from_numpy(fit_x)
        fit_y_t = torch.from_numpy(fit_y)
        val_x_t = torch.from_numpy(val_x)
        val_y_t = torch.from_numpy(val_y)
        test_x_t = torch.from_numpy(test_x)

        in_dim = fit_x.shape[-1]

        # Loss module and logit-to-prediction transform, resolved once from `task`/
        # `is_multiclass` rather than re-derived inside `_train_head` (design decision 5: "BCE
        # for 2 classes, cross-entropy otherwise").
        loss_fn: nn.Module
        pred_fn: Callable[[torch.Tensor], torch.Tensor]
        if task == "regression":
            loss_fn = nn.MSELoss()

            def pred_fn(x: torch.Tensor) -> torch.Tensor:
                return x
        elif is_multiclass:
            loss_fn = nn.CrossEntropyLoss()

            def pred_fn(x: torch.Tensor) -> torch.Tensor:
                return torch.softmax(x, dim=-1)
        else:
            loss_fn = nn.BCEWithLogitsLoss()

            def pred_fn(x: torch.Tensor) -> torch.Tensor:
                return torch.sigmoid(x)

        # Validation metric: `external` regression restricts R2 to the fit-split's valid
        # dimensions with the same helper the probes use (design decision 5); `external`
        # multi-class classification scores argmax accuracy; every other benchmark keeps its
        # own registered metric (`_r2_metric`/`_accuracy_metric`) unchanged.
        metric: Callable[[np.ndarray, np.ndarray], float]
        if is_external and task == "regression":
            valid = label_valid_dims or []

            def metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
                value = r2_valid(y_true, y_pred, valid)
                return value if value is not None else -math.inf
        elif is_multiclass:

            def metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
                predicted = np.argmax(y_pred, axis=-1)
                return float(np.mean(predicted == y_true.reshape(-1)))
        else:
            metric = bench_spec.metric

        attention: np.ndarray | None = None

        if kind == "linear":
            # Closed-form fit (`unify-probes` design.md decision 1): no gradient-descent
            # loop, no (lr, weight_decay) grid -- `alpha`/`alpha_grid` select the ridge's
            # or logistic regression's own regularization on the same fit/validation split
            # every other kind uses. Without `alpha_grid`, the declared `alpha` fits
            # directly on the fit+validation union (every train-split window), exactly the
            # sklearn probe's own fit set (decision 1: "it equals the head's fit plus
            # validation union").
            fit_val_positions_raw = np.concatenate([fit_positions, val_positions], axis=0)
            fit_val_y_raw = np.concatenate([fit_y, val_y], axis=0)

            def _closed_fit(
                x_raw: np.ndarray, y_raw: np.ndarray, *, alpha_value: float
            ) -> LinearFit:
                if task == "regression":
                    return fit_ridge(x_raw, y_raw, alpha=alpha_value, scale_targets=scale_targets)
                return fit_logistic(x_raw, y_raw, alpha=alpha_value)

            if task == "regression":

                def _predict_from_logits(logits: np.ndarray) -> np.ndarray:
                    return logits
            elif is_multiclass:

                def _predict_from_logits(logits: np.ndarray) -> np.ndarray:
                    shifted = logits - logits.max(axis=-1, keepdims=True)
                    exp = np.exp(shifted)
                    return exp / exp.sum(axis=-1, keepdims=True)
            else:

                def _predict_from_logits(logits: np.ndarray) -> np.ndarray:
                    return 1.0 / (1.0 + np.exp(-logits))

            grid_val_metric: list[float] = []
            if alpha_grid is not None:
                # "Alpha selected on validation only" (spec.md): every candidate fits on
                # the fit-only rows and scores on the validation-only rows, never on test.
                best_alpha = alpha_grid[0]
                best_val_score = -math.inf
                for candidate in alpha_grid:
                    candidate_fit = _closed_fit(fit_positions, fit_y, alpha_value=candidate)
                    candidate_pred = _predict_from_logits(candidate_fit.predict(val_positions))
                    score = metric(val_y, candidate_pred)
                    grid_val_metric.append(float(score))
                    if score > best_val_score:
                        best_val_score = score
                        best_alpha = candidate
                selected_alpha = best_alpha
                curve_val_metric = [float(best_val_score)]
            else:
                selected_alpha = alpha
                curve_val_metric = []

            linear_fit = _closed_fit(
                fit_val_positions_raw, fit_val_y_raw, alpha_value=selected_alpha
            )
            test_pred = _predict_from_logits(linear_fit.predict(test_positions)).astype(np.float32)
            param_vector = np.concatenate([linear_fit.weight.reshape(-1), linear_fit.bias]).astype(
                np.float32
            )
            mean = linear_fit.mean.astype(np.float32)
            std = linear_fit.std.astype(np.float32)
            curve_train_loss: list[float] = []
            selected_hyperparameters: dict[str, float] = {"alpha": float(selected_alpha)}
        else:
            attentive_init_bias = (
                _attentive_init_bias(fit_positions.astype(np.float64), fit_y.astype(np.float64))
                if kind == "attentive"
                else None
            )

            best_config, curve_train_loss, curve_val_metric, grid_val_metric = _grid_search(
                kind,
                in_dim=in_dim,
                out_dim=data.out_dim,
                hidden=hidden,
                x_fit=fit_x_t,
                y_fit=fit_y_t,
                x_val=val_x_t,
                y_val=val_y_t,
                loss_fn=loss_fn,
                pred_fn=pred_fn,
                metric=metric,
                grid=grid,
                epochs=epochs,
                seed=seed,
                attentive_init_bias=attentive_init_bias,
            )

            fit_val_x = torch.cat([fit_x_t, val_x_t], dim=0)
            fit_val_y = torch.cat([fit_y_t, val_y_t], dim=0)
            fit_val_positions = np.concatenate([fit_positions, val_positions], axis=0)
            fit_val_init_bias = (
                _attentive_init_bias(
                    fit_val_positions.astype(np.float64),
                    np.concatenate([fit_y, val_y]).astype(np.float64),
                )
                if kind == "attentive"
                else None
            )
            final_head, _final_train_loss, _final_val_metric = _train_head(
                kind,
                in_dim=in_dim,
                out_dim=data.out_dim,
                hidden=hidden,
                x_fit=fit_val_x,
                y_fit=fit_val_y,
                x_val=None,
                y_val=None,
                loss_fn=loss_fn,
                pred_fn=pred_fn,
                metric=metric,
                lr=float(best_config["lr"]),
                weight_decay=float(best_config["weight_decay"]),
                epochs=epochs,
                seed=seed,
                attentive_init_bias=fit_val_init_bias,
            )

            final_head.eval()
            with torch.no_grad():
                test_out = final_head(test_x_t)
                if isinstance(test_out, tuple):
                    test_pred_t, attention_t = test_out
                    attention = attention_t.numpy()
                else:
                    test_pred_t = test_out
                test_pred_t = pred_fn(test_pred_t)
                test_pred = test_pred_t.numpy()

            param_vector = _head_parameter_vector(final_head)
            selected_hyperparameters = {
                "lr": float(best_config["lr"]),
                "weight_decay": float(best_config["weight_decay"]),
            }

        arrays: dict[str, np.ndarray] = {
            "param.vector": param_vector,
            "curve.train_loss": np.asarray(curve_train_loss, dtype=np.float32),
            "curve.val_metric": np.asarray(curve_val_metric, dtype=np.float32),
            "grid.val_metric": np.asarray(grid_val_metric, dtype=np.float32),
            "test_pred": test_pred.astype(np.float32),
            "test_target": test_y.astype(np.float32),
            "test_clusters": np.asarray(data.test_clusters),
            # `add-jacobian-lens` design.md decision 10: the same fit-split feature
            # standardization already recorded in `metadata["standardization"]` below, also as
            # arrays -- an instrument receives only arrays,
            # never an artifact's own metadata.
            "standardization.mean": mean,
            "standardization.std": std,
        }
        if attention is not None:
            arrays["test_attention"] = attention.astype(np.float32)

        metadata: dict[str, Any] = {
            "inputs": inputs,
            "selected_hyperparameters": selected_hyperparameters,
            "fit_clusters": sorted(fit_clusters),
            "val_clusters": sorted(val_clusters),
            "standardization": {"mean": mean.tolist(), "std": std.tolist()},
        }
        if label_stats is not None:
            metadata["label_standardization"] = {**label_stats, "valid_dims": label_valid_dims}
        if label_shuffle_seed is not None:
            metadata["label_shuffle_seed"] = label_shuffle_seed
        if is_derived:
            # `heads/benchmark` reads `circular`/`n_excluded` through `params["meta"]`
            # (`add-derived-targets` design decision 5) to add circular scoring without
            # re-deriving anything itself.
            metadata["derived_target"] = inputs["derived_target"]
            metadata["circular"] = is_circular
            metadata["n_excluded"] = n_excluded
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
