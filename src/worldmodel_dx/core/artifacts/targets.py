"""Target standardization shared by every producer that extracts `targets.*`.

The origin's data loader z-scored every non-pixel column before any consumer saw it
(`training/transforms.py::column_stats`/`ZScoreNormalizer`/`attach_input_transform` at
`2e5abcb`), so probing and geometry instruments always read standardized targets, never raw
ones. `column_stats` ports the origin's function verbatim: NaN-drop a row entirely if any of
its dimensions is NaN, before the mean/std are taken; `torch.Tensor.std`'s default
`correction=1` (sample std, ddof=1); `clamp_min(1e-8)` so a near-constant column never divides
by ~0. `train_split_stats` computes it, per requested target key, over the *composition's*
train-split episodes -- never the split a producer happens to be filling (the origin's own
deviation from the upstream reference: no val/test statistics leak into the normalizer,
whatever split is read through it). `standardize` applies `(raw - mean) / std`, matching
`ZScoreNormalizer.__call__`; `target_stats_metadata` turns the stats into the JSON-safe shape
an artifact's metadata records them in (spec.md "Standardization is recorded in the
artifact").

Change `add-derived-targets` (task 1.1) adds `DerivedTarget`/`DerivedValues`,
`resolve_derived_targets` and `derive` below: probe targets computed from a world's raw
state by a declared operation. They are pure functions over arrays and
a state layout -- the caller (the runner at preflight, the head producer) inverts a stored
`target_stats` standardization before calling `derive`; this module never standardizes or
reads an artifact.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from worldmodel_dx.core.data.composition import CombinedDataset

#: Floor on the standard deviation (ported from `training/transforms.py::column_stats`).
_STD_EPSILON = 1e-8

#: Declared operations for a derived target (proposal "What Changes"; spec.md "Declared by
#: name over the state layout").
_OPS = ("norm", "direction", "angle")


@dataclass(frozen=True)
class DerivedTarget:
    """A resolved derived target: `op` over `columns` (state-layout names) at `indices`
    (their positions in the raw state vector), plus `direction`'s required `min_norm` (raw
    units; `None` for `norm`/`angle`). Produced by `resolve_derived_targets`, consumed by
    `derive`."""

    name: str
    op: str
    columns: tuple[str, ...]
    indices: tuple[int, ...]
    min_norm: float | None = None


@dataclass(frozen=True)
class DerivedValues:
    """`derive`'s result: `values` shaped `(N, d)` (`d = 1` for `norm`; `d = 2` -- `(sin,
    cos)`, in that order -- for `direction`/`angle`), `valid` shaped `(N,)` bool (a
    `direction` window whose raw norm is below `min_norm` is `False`; every other op is all
    `True`), and `circular` (`direction`/`angle` are circular; `norm` is not -- spec.md
    "Circular targets are scored by circular error", scenario "Linear targets")."""

    values: np.ndarray
    valid: np.ndarray
    circular: bool


def resolve_derived_targets(
    spec: Mapping[str, Mapping[str, object]],
    state_layout: Sequence[str],
) -> tuple[DerivedTarget, ...]:
    """Validate and resolve a run's `derived_targets` mapping against `state_layout`, in
    order sorted by name -- so the resolved tuple's identity never depends on the mapping's
    own key order (spec.md's implicit requirement behind "Declared by name over the state
    layout"; every scenario below fails before any model loads).

    - Every `of` column must be declared by `state_layout` (scenario "Unknown column"):
      the error names the target, the offending column, and every declared column.
    - `norm` needs two or more columns, `direction` exactly two, `angle` exactly one.
    - `direction` requires `min_norm` (scenario "Missing threshold"): the error names the
      target.
    """
    layout = tuple(state_layout)
    resolved: list[DerivedTarget] = []
    for name in sorted(spec):
        cfg = spec[name]
        op = cfg["op"]
        if op not in _OPS:
            raise ValueError(
                f"Derived target {name!r} has unknown op {op!r}; expected one of {_OPS}"
            )
        of = cfg["of"]
        columns = (of,) if isinstance(of, str) else tuple(of)
        indices: list[int] = []
        for column in columns:
            if column not in layout:
                raise ValueError(
                    f"Derived target {name!r} names column {column!r}, which the state "
                    f"layout does not declare; declared columns are {layout}"
                )
            indices.append(layout.index(column))

        if op == "norm" and len(columns) < 2:
            raise ValueError(
                f"Derived target {name!r} (op 'norm') needs two or more columns, got {columns}"
            )
        if op == "direction" and len(columns) != 2:
            raise ValueError(
                f"Derived target {name!r} (op 'direction') needs exactly two columns, got {columns}"
            )
        if op == "angle" and len(columns) != 1:
            raise ValueError(
                f"Derived target {name!r} (op 'angle') needs exactly one column, got {columns}"
            )

        min_norm = cfg.get("min_norm")
        if op == "direction" and min_norm is None:
            raise ValueError(f"Derived target {name!r} (op 'direction') requires min_norm")

        resolved.append(
            DerivedTarget(
                name=name,
                op=op,
                columns=columns,
                indices=tuple(indices),
                min_norm=float(min_norm) if min_norm is not None else None,
            )
        )
    return tuple(resolved)


def derive(raw_state: np.ndarray, target: DerivedTarget) -> DerivedValues:
    """Compute `target` over `raw_state` (`(N, S)`, raw units -- the caller has already
    inverted any recorded standardization; spec.md "Derived from raw values").

    `norm`: the Euclidean norm of `target`'s columns, `d = 1`, never masked.
    `direction`: `(sin, cos)` of `atan2(raw[..., 1], raw[..., 0])` over the exactly two
    named columns (in the declared order, matching the proposal's `[agent_vx, agent_vy]`
    example), masked where the raw norm of that pair is below `target.min_norm` (spec.md
    "Undefined direction is masked and counted").
    `angle`: `(sin, cos)` of the single named column, taken as already being an angle in
    radians, never masked.
    """
    raw = np.asarray(raw_state, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"Expected raw_state shaped (N, S), got {raw.shape}")
    columns = raw[:, target.indices]
    n = raw.shape[0]

    if target.op == "norm":
        values = np.linalg.norm(columns, axis=1, keepdims=True)
        valid = np.ones(n, dtype=bool)
        circular = False
    elif target.op == "direction":
        vx, vy = columns[:, 0], columns[:, 1]
        norm = np.hypot(vx, vy)
        angle = np.arctan2(vy, vx)
        values = np.stack([np.sin(angle), np.cos(angle)], axis=1)
        valid = norm >= target.min_norm
        circular = True
    else:  # angle
        angle = columns[:, 0]
        values = np.stack([np.sin(angle), np.cos(angle)], axis=1)
        valid = np.ones(n, dtype=bool)
        circular = True

    return DerivedValues(
        values=values.astype(np.float32),
        valid=valid,
        circular=circular,
    )


def column_stats(
    dataset: CombinedDataset,
    column: str,
    *,
    episodes: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension `(mean, std)`, each shaped `(1, S)`, of `column`'s rows restricted to
    `episodes` (`dataset.lengths` gives each row's episode). NaN-safe: a row is dropped
    entirely when any of its dimensions is NaN, before mean/std are computed (ported from
    `training/transforms.py::column_stats` at `2e5abcb`)."""
    data = torch.from_numpy(np.asarray(dataset.get_col_data(column)))
    lengths = np.asarray(dataset.lengths)
    if int(lengths.sum()) != len(data):
        raise ValueError(
            f"Column {column!r} has {len(data)} rows but episode lengths sum to "
            f"{int(lengths.sum())}; cannot filter by episode"
        )
    row_episode = np.repeat(np.arange(len(lengths)), lengths)
    data = data[torch.from_numpy(np.isin(row_episode, list(episodes)))]
    data = data[~torch.isnan(data).any(dim=1)]
    if not len(data):
        raise ValueError(f"Column {column!r} has no valid (non-NaN) rows to compute stats")
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clamp_min(_STD_EPSILON).clone()
    return mean, std


def train_split_stats(
    dataset: CombinedDataset, target_keys: Sequence[str]
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """`{key: (mean, std)}` for every key in `target_keys`, computed over `dataset`'s
    train-split episodes (`CombinedDataset.split_episode_indices("train")`) -- empty when
    `target_keys` is empty, so a producer that extracts no targets never touches the train
    split for this."""
    if not target_keys:
        return {}
    episodes = dataset.split_episode_indices("train")
    return {key: column_stats(dataset, key, episodes=episodes) for key in target_keys}


def standardize(raw: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """`(raw - mean) / std`, cast to float32 (matches `ZScoreNormalizer.__call__`). `mean`
    and `std` are `(1, S)`; `raw` may be `(T, S)` or `(B, T, S)` -- ordinary broadcasting
    (trailing dims aligned) covers either window layout a producer extracts targets in."""
    return ((raw - mean) / std).to(torch.float32)


def target_stats_metadata(
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, dict[str, list[float]]]:
    """JSON-safe `{key: {"mean": [...], "std": [...]}}` for an artifact's metadata, so a
    consumer inverts `raw = standardized * std + mean` (spec.md "Standardization is recorded
    in the artifact")."""
    return {
        key: {
            "mean": [float(v) for v in mean.reshape(-1).tolist()],
            "std": [float(v) for v in std.reshape(-1).tolist()],
        }
        for key, (mean, std) in stats.items()
    }
