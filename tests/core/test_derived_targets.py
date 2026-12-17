"""Tests for `core/artifacts/targets.py`'s derived targets.

Known-answer tests at the function level for `resolve_derived_targets` and `derive`, plus
`circular_error_deg` (moved from `instruments/probing/frozen_rollout_probe/measure.py` into
`instruments/_common/probes.py`, design decision 2). Each test states the failure mode it
catches:

- "Direction of standardized components": `derive` must read raw state, not standardized
  values -- built by inverting a standardization in the test itself, so a `derive` that
  (wrongly) consumed the standardized array would fail.
- "Angle column": `(sin, cos)` in that order, not swapped.
- "Wraparound": `circular_error_deg` wraps 359 vs 1 to 2 degrees, not 358.
- "Partial mask": `direction` masks windows whose raw norm is below `min_norm`, counted
  exactly.
- Identity independence from mapping key order: `resolve_derived_targets` orders by name.
- Resolution failures: unknown column, wrong arity, missing `min_norm`.
"""

from __future__ import annotations

import numpy as np
import pytest

from worldmodel_dx.core.artifacts.targets import DerivedTarget, derive, resolve_derived_targets
from worldmodel_dx.instruments._common.probes import circular_error_deg

_LAYOUT = ("agent_vx", "agent_vy", "block_angle", "object_x")


# ---------------------------------------------------------------------------
# resolve_derived_targets: identity independence from key order
# ---------------------------------------------------------------------------


def test_resolve_derived_targets_orders_by_name_independent_of_mapping_key_order() -> None:
    spec_a = {
        "agent_speed": {"op": "norm", "of": ["agent_vx", "agent_vy"]},
        "block_angle_t": {"op": "angle", "of": "block_angle"},
    }
    spec_b = {
        "block_angle_t": {"op": "angle", "of": "block_angle"},
        "agent_speed": {"op": "norm", "of": ["agent_vx", "agent_vy"]},
    }

    resolved_a = resolve_derived_targets(spec_a, _LAYOUT)
    resolved_b = resolve_derived_targets(spec_b, _LAYOUT)

    assert resolved_a == resolved_b
    assert [t.name for t in resolved_a] == ["agent_speed", "block_angle_t"]


def test_resolve_derived_targets_direction_resolves_indices_in_declared_order() -> None:
    spec = {"agent_heading": {"op": "direction", "of": ["agent_vx", "agent_vy"], "min_norm": 10.0}}

    (resolved,) = resolve_derived_targets(spec, _LAYOUT)

    assert resolved == DerivedTarget(
        name="agent_heading",
        op="direction",
        columns=("agent_vx", "agent_vy"),
        indices=(0, 1),
        min_norm=10.0,
    )


# ---------------------------------------------------------------------------
# resolve_derived_targets: resolution failures (all before any model loads)
# ---------------------------------------------------------------------------


def test_resolve_derived_targets_unknown_column_names_target_column_and_declared_columns() -> None:
    spec = {"agent_speed": {"op": "norm", "of": ["agent_vx", "agent_vz"]}}

    with pytest.raises(ValueError) as excinfo:
        resolve_derived_targets(spec, _LAYOUT)

    message = str(excinfo.value)
    assert "agent_speed" in message
    assert "agent_vz" in message
    for column in _LAYOUT:
        assert column in message


def test_resolve_derived_targets_direction_missing_min_norm_names_target() -> None:
    spec = {"agent_heading": {"op": "direction", "of": ["agent_vx", "agent_vy"]}}

    with pytest.raises(ValueError) as excinfo:
        resolve_derived_targets(spec, _LAYOUT)

    assert "agent_heading" in str(excinfo.value)


@pytest.mark.parametrize(
    "cfg",
    [
        {"op": "norm", "of": ["agent_vx"]},
        {"op": "direction", "of": ["agent_vx", "agent_vy", "block_angle"], "min_norm": 1.0},
        {"op": "angle", "of": ["agent_vx", "agent_vy"]},
    ],
)
def test_resolve_derived_targets_rejects_wrong_arity(cfg: dict) -> None:
    spec = {"bad_target": cfg}

    with pytest.raises(ValueError) as excinfo:
        resolve_derived_targets(spec, _LAYOUT)

    assert "bad_target" in str(excinfo.value)


def test_resolve_derived_targets_rejects_unknown_op() -> None:
    spec = {"bad_target": {"op": "unknown_op", "of": "agent_vx"}}

    with pytest.raises(ValueError):
        resolve_derived_targets(spec, _LAYOUT)


# ---------------------------------------------------------------------------
# derive: Direction of standardized components (spec.md scenario)
# ---------------------------------------------------------------------------


def test_derive_direction_and_norm_use_raw_values_not_standardized() -> None:
    """Builds a standardized array from known raw values with distinct per-dimension mean
    and std, inverts it as the consumer would (`raw = z * std + mean`), and checks `derive`
    against the ORIGINAL raw values -- a `derive` that (by mistake) read the standardized
    array directly, or that applied `atan2`/`norm` before the caller's inversion, would not
    match this within tolerance because the standardized array has a different mean/scale."""
    rng = np.random.default_rng(0)
    n = 50
    raw_vx = rng.uniform(-5, 5, size=n)
    raw_vy = rng.uniform(-5, 5, size=n)
    raw_angle_col = rng.uniform(0, 3, size=n)
    raw_object_x = rng.uniform(-1, 1, size=n)
    raw = np.stack([raw_vx, raw_vy, raw_angle_col, raw_object_x], axis=1)

    mean = raw.mean(axis=0, keepdims=True)
    std = raw.std(axis=0, keepdims=True) + 1.0  # distinct, non-trivial scale
    standardized = (raw - mean) / std

    # The consumer's inversion (design decision 1): raw = z * std + mean.
    recovered_raw = standardized * std + mean
    np.testing.assert_allclose(recovered_raw, raw, atol=1e-10)

    spec = {
        "agent_speed": {"op": "norm", "of": ["agent_vx", "agent_vy"]},
        "agent_heading": {"op": "direction", "of": ["agent_vx", "agent_vy"], "min_norm": 0.0},
    }
    # resolve_derived_targets orders by name: "agent_heading" sorts before "agent_speed".
    heading_target, speed_target = resolve_derived_targets(spec, _LAYOUT)

    speed = derive(recovered_raw, speed_target)
    heading = derive(recovered_raw, heading_target)

    expected_norm = np.hypot(raw_vx, raw_vy)
    np.testing.assert_allclose(speed.values[:, 0], expected_norm, rtol=1e-4)

    expected_angle = np.arctan2(raw_vy, raw_vx)
    np.testing.assert_allclose(heading.values[:, 0], np.sin(expected_angle), atol=1e-5)
    np.testing.assert_allclose(heading.values[:, 1], np.cos(expected_angle), atol=1e-5)
    assert heading.circular is True
    assert speed.circular is False

    # The rejected implementation -- deriving straight from the standardized array -- lands
    # nowhere near the raw answer, since mean/std here are non-trivial.
    wrong_norm = np.hypot(standardized[:, 0], standardized[:, 1])
    assert not np.allclose(wrong_norm, expected_norm, rtol=1e-2)


# ---------------------------------------------------------------------------
# derive: Angle column (spec.md scenario), (sin, cos) not swapped
# ---------------------------------------------------------------------------


def test_derive_angle_emits_sin_then_cos_in_that_order() -> None:
    raw_angle = np.array([np.deg2rad(30.0), np.deg2rad(60.0)])
    raw = np.stack(
        [np.zeros_like(raw_angle), np.zeros_like(raw_angle), raw_angle, np.zeros_like(raw_angle)],
        axis=1,
    )
    (target,) = resolve_derived_targets(
        {"block_angle_t": {"op": "angle", "of": "block_angle"}}, _LAYOUT
    )

    result = derive(raw, target)

    np.testing.assert_allclose(result.values[:, 0], np.sin(raw_angle), atol=1e-6)
    np.testing.assert_allclose(result.values[:, 1], np.cos(raw_angle), atol=1e-6)
    # A swapped (cos, sin) implementation would fail the above: at 30 degrees sin != cos.
    assert not np.allclose(result.values[:, 0], np.cos(raw_angle), atol=1e-6)
    assert result.circular is True
    assert np.all(result.valid)


# ---------------------------------------------------------------------------
# derive: Partial mask (spec.md scenario), direction below min_norm
# ---------------------------------------------------------------------------


def test_derive_direction_masks_windows_below_min_norm_and_counts_them() -> None:
    # 5 rows below min_norm=10 (norm ~ 1..5), 5 rows above (norm ~ 50).
    vx_below = np.arange(1.0, 6.0)
    vy_below = np.zeros(5)
    vx_above = np.full(5, 50.0)
    vy_above = np.zeros(5)
    raw_vx = np.concatenate([vx_below, vx_above])
    raw_vy = np.concatenate([vy_below, vy_above])
    raw = np.stack([raw_vx, raw_vy, np.zeros(10), np.zeros(10)], axis=1)

    (target,) = resolve_derived_targets(
        {"agent_heading": {"op": "direction", "of": ["agent_vx", "agent_vy"], "min_norm": 10.0}},
        _LAYOUT,
    )

    result = derive(raw, target)

    expected_valid = np.array([False] * 5 + [True] * 5)
    np.testing.assert_array_equal(result.valid, expected_valid)
    n_excluded = int((~result.valid).sum())
    assert n_excluded == 5


def test_derive_direction_boundary_window_at_exactly_min_norm_is_valid() -> None:
    """A window below `min_norm` must not be reported valid (failure mode); a window exactly
    AT the threshold is not below it, so it stays valid."""
    raw = np.array([[10.0, 0.0, 0.0, 0.0]])
    (target,) = resolve_derived_targets(
        {"agent_heading": {"op": "direction", "of": ["agent_vx", "agent_vy"], "min_norm": 10.0}},
        _LAYOUT,
    )

    result = derive(raw, target)

    assert bool(result.valid[0]) is True


def test_derive_norm_has_no_mask_and_no_circular_flag() -> None:
    raw = np.zeros((3, 4))
    (target,) = resolve_derived_targets(
        {"agent_speed": {"op": "norm", "of": ["agent_vx", "agent_vy"]}}, _LAYOUT
    )

    result = derive(raw, target)

    assert result.circular is False
    assert np.all(result.valid)


# ---------------------------------------------------------------------------
# circular_error_deg: Wraparound (spec.md scenario), moved from frozen_rollout_probe
# ---------------------------------------------------------------------------


def test_circular_error_deg_wraps_359_vs_1_to_2_degrees() -> None:
    pred = np.array([[np.sin(np.deg2rad(359.0)), np.cos(np.deg2rad(359.0))]])
    true = np.array([[np.sin(np.deg2rad(1.0)), np.cos(np.deg2rad(1.0))]])

    error = circular_error_deg(pred, true)

    np.testing.assert_allclose(error, [2.0], atol=1e-2)
    # An implementation that failed to wrap would report ~358, not 2.
    assert not np.allclose(error, [358.0], atol=1.0)


def test_circular_error_deg_is_per_row() -> None:
    pred = np.array([[0.0, 1.0], [1.0, 0.0]])  # 0 degrees, 90 degrees
    true = np.array([[0.0, 1.0], [0.0, 1.0]])  # 0 degrees, 0 degrees

    error = circular_error_deg(pred, true)

    np.testing.assert_allclose(error, [0.0, 90.0], atol=1e-6)
