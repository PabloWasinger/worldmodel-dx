"""instruments._common.contracts: the plans-artifact accessor design.md decision 1 names --
"instruments read the plans artifact, native or imported, through one accessor" -- shared by
the planning instruments over `episodes` arrays, ported from `mpc/metrics.py` at `2e5abcb`
(WMDX_LEGACY_REPO).

`check_contract` is the refusal decision 1 names: an instrument refuses arrays produced under
a contract with another `protocol` or `goal_offset` than its own parameters.
`threshold_units` reads `best_criterion_distance` off an `episodes` array when present,
degrading to `None` otherwise -- see its own docstring for why.

Round-3 review finding: both were duplicated near-verbatim between
`certified_success/measure.py` and `control_resolution/measure.py`; task 3.2's
`selection_availability` and `calibration_gap` are expected to reuse `check_contract` for the
same protocol/goal_offset refusal over their own arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def check_contract(
    params: dict[str, Any] | None,
    *,
    protocol: str | None,
    goal_offset: int | None,
    instrument_name: str,
    artifact_alias: str = "plans",
) -> None:
    """Design decision 1: "an instrument refuses arrays produced under a contract with
    another `protocol` or `goal_offset` than its parameters name." No check when either the
    caller names no expectation or the artifact carries no contract metadata.
    `instrument_name` names the calling instrument in the error message (e.g.
    `"certified_success"`). The runner keys `params["meta"]` by artifact alias
    (`core/runner/run.py::_instrument_params`), so the contract is read at
    `params["meta"][artifact_alias]["contract"]`; `artifact_alias` is the key the instrument's
    `requires.yaml` uses for the plans artifact.
    """
    if params is None:
        return
    contract = ((params.get("meta") or {}).get(artifact_alias) or {}).get("contract")
    if contract is None:
        return
    if protocol is not None and contract.get("protocol") != protocol:
        raise ValueError(
            f"{instrument_name} expects protocol={protocol!r}, artifact contract has "
            f"protocol={contract.get('protocol')!r}"
        )
    if goal_offset is not None:
        artifact_goal_offset = (contract.get("task") or {}).get("goal_offset")
        if artifact_goal_offset != goal_offset:
            raise ValueError(
                f"{instrument_name} expects goal_offset={goal_offset!r}, artifact contract "
                f"has task.goal_offset={artifact_goal_offset!r}"
            )


def state_semantics(
    params: dict[str, Any] | None, *, artifact_alias: str = "plans"
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Return validated per-dimension names and kinds, or None when legacy metadata lacks them.

    A missing `state_kinds` record is not permission to assume linear dimensions. State
    semantics are available only when both aligned records are present.
    """
    artifact_meta = ((params or {}).get("meta") or {}).get(artifact_alias) or {}
    layout = artifact_meta.get("state_layout")
    kinds = artifact_meta.get("state_kinds")
    if layout is None or kinds is None:
        return None
    if (
        isinstance(layout, (str, bytes))
        or isinstance(kinds, (str, bytes))
        or not isinstance(layout, Sequence)
        or not isinstance(kinds, Sequence)
    ):
        raise ValueError("state_layout and state_kinds must be sequences")
    layout_tuple = tuple(layout)
    kinds_tuple = tuple(kinds)
    if (
        not layout_tuple
        or len(layout_tuple) != len(kinds_tuple)
        or any(not isinstance(name, str) or not name for name in layout_tuple)
        or len(set(layout_tuple)) != len(layout_tuple)
    ):
        raise ValueError("state_layout and state_kinds must be nonempty, unique, and aligned")
    if any(not isinstance(kind, str) or kind not in {"linear", "angle"} for kind in kinds_tuple):
        raise ValueError("state_kinds must contain only 'linear' or 'angle'")
    return layout_tuple, kinds_tuple


def finite_candidate_matrix(values: Any, *, name: str) -> np.ndarray:
    """Return a finite numeric E-by-C matrix without silently sorting malformed costs."""
    raw = np.asarray(values)
    if (
        raw.ndim != 2
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.bool_)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be a two-dimensional numeric candidate matrix")
    result = np.asarray(raw, dtype=np.float64)
    if result.shape[1] < 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite costs for at least one candidate")
    return result


def validate_candidate_ids(values: Any, *, shape: tuple[int, int]) -> np.ndarray:
    """Require each row's IDs to be the intact zero-based candidate-axis permutation."""
    candidate_ids = np.asarray(values)
    if (
        candidate_ids.shape != shape
        or candidate_ids.ndim != 2
        or not np.issubdtype(candidate_ids.dtype, np.integer)
        or np.issubdtype(candidate_ids.dtype, np.bool_)
    ):
        raise ValueError("candidate_ids must be an aligned integer candidate matrix")
    expected = np.broadcast_to(np.arange(shape[1]), shape)
    if not np.array_equal(candidate_ids, expected):
        raise ValueError("candidate_ids must preserve the canonical candidate identity order")
    return candidate_ids


def boolean_candidate_matrix(values: Any, *, name: str, shape: tuple[int, int]) -> np.ndarray:
    """Require an E-by-C boolean success mask, rejecting numeric truthy coercions."""
    result = np.asarray(values)
    if result.shape != shape or result.dtype != np.dtype(bool):
        raise ValueError(f"{name} must be an aligned boolean candidate matrix")
    return result


def boolean_episode_vector(values: Any, *, name: str, length: int) -> np.ndarray:
    """Require an E-element boolean vector."""
    result = np.asarray(values)
    if result.shape != (length,) or result.dtype != np.dtype(bool):
        raise ValueError(f"{name} must be a boolean episode vector")
    return result


def finite_episode_vector(values: Any, *, name: str, length: int) -> np.ndarray:
    """Require an E-element finite real vector."""
    raw = np.asarray(values)
    if (
        raw.shape != (length,)
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.bool_)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must be a numeric episode vector")
    result = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def episode_distance(episodes: dict[str, np.ndarray], field: str) -> np.ndarray | None:
    """Read an aligned finite nonnegative criterion-distance vector (native or legacy)."""
    plural, singular = f"{field}s", field
    present = [key for key in (plural, singular) if key in episodes]
    if not present:
        return None
    vectors = []
    for key in present:
        raw = np.asarray(episodes[key])
        if (
            raw.ndim != 1
            or not np.issubdtype(raw.dtype, np.number)
            or np.issubdtype(raw.dtype, np.bool_)
            or np.issubdtype(raw.dtype, np.complexfloating)
        ):
            raise ValueError(f"{key} must be a numeric episode vector")
        vector = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(vector)) or np.any(vector < 0):
            raise ValueError(f"{key} must contain finite nonnegative values")
        vectors.append(vector)
    if len(vectors) == 2 and not np.array_equal(vectors[0], vectors[1]):
        raise ValueError(f"conflicting native and legacy {field} arrays")
    if len(vectors) == 2 and vectors[0].shape != vectors[1].shape:
        raise ValueError(f"native and legacy {field} arrays must align by episode")
    return vectors[0]


def threshold_units(episodes: dict[str, np.ndarray]) -> np.ndarray | None:
    """Best criterion distance in threshold units, when the episodes array carries it."""
    return episode_distance(episodes, "best_criterion_distance")
