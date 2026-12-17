"""Known-answer tests of `symmetry/state_support` (change `add-equivariance-state-support`,
task 2.1), on hand-built samples with a PushT-like state layout.

Failure modes this file captures (tasks.md 2.1):

- velocities binned as positions: "Symmetric sample" checks the groups found;
- the angle binned over the data's range instead of `[0, 2π)`: "Angles that never turn";
- bins fitted separately to each sample, which hides a shift: "One-quadrant sample" (the
  mutation check in progress.md);
- a divergence in nats or unnormalized: every divergence must lie in [0, 1];
- non-finite actions counted, or dropped silently: "Symmetric sample" plants NaN actions;
- a floor computed on smaller samples than the measurement, which biases it upward (Pablo's
  review of #136: the ratio read 0.49 on a symmetric sample): "Symmetric sample" now requires a
  ratio near 1, and "Floor of a sample against itself" checks the halves;
- a non-finite state emptying the histogram and reading as perfect coverage: "Non-finite
  states";
- a missing turn or missing states passing silently: "Missing turns".
"""

from __future__ import annotations

import numpy as np
import pytest

from worldmodel_dx.instruments.symmetry.state_support import controls, measure, report

_CENTER = np.array([256.0, 256.0])
_LAYOUT = ["agent_x", "agent_y", "block_x", "block_y", "block_angle", "agent_vx", "agent_vy"]
_KINDS = ["linear", "linear", "linear", "linear", "angle", "linear", "linear"]
_TURNS = (1, 2, 3)
_ROT = {
    1: np.array([[0.0, -1.0], [1.0, 0.0]]),
    2: np.array([[-1.0, 0.0], [0.0, -1.0]]),
    3: np.array([[0.0, 1.0], [-1.0, 0.0]]),
}
_STATE_GROUPS = ("agent", "block", "block_angle")


def _disc(rng: np.random.Generator, n: int, radius: float, center: np.ndarray) -> np.ndarray:
    r = radius * np.sqrt(rng.random(n))
    theta = 2 * np.pi * rng.random(n)
    return center + np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)


def _turn_state(states: np.ndarray, k: int) -> np.ndarray:
    out = states.copy()
    for xy in (slice(0, 2), slice(2, 4), slice(5, 7)):
        centre = _CENTER if xy.start < 5 else 0.0
        out[:, xy] = (states[:, xy] - centre) @ _ROT[k].T + centre
    out[:, 4] = (states[:, 4] + k * np.pi / 2) % (2 * np.pi)
    return out


def _sample(
    n: int = 20000,
    *,
    seed: int = 0,
    quadrant: bool = False,
    narrow_angle: bool = False,
    one_sided_actions: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    if quadrant:
        agent = _CENTER + rng.random((n, 2)) * 200.0
        block = _CENTER + rng.random((n, 2)) * 200.0
    else:
        agent = _disc(rng, n, 200.0, _CENTER)
        block = _disc(rng, n, 200.0, _CENTER)
    angle = rng.random(n) * (np.pi / 2 if narrow_angle else 2 * np.pi)
    velocity = rng.normal(size=(n, 2)) + 5.0  # one-sided on purpose: must never be binned
    states = np.column_stack([agent, block, angle, velocity])
    if one_sided_actions:
        raw = rng.random((n, 5, 2)) * 10.0
    else:
        raw = _disc(rng, n * 5, 10.0, np.zeros(2)).reshape(n, 5, 2)
    return {
        "support_states": states,
        "support_states_turns": np.stack([_turn_state(states, k) for k in _TURNS]),
        "support_actions": raw,
        "support_actions_turns": np.stack([raw @ _ROT[k].T for k in _TURNS]),
        "support_window_episodes": np.arange(n),
    }


def _params(turns=_TURNS, layout=_LAYOUT, kinds=_KINDS) -> dict:
    meta = {"turns": list(turns)}
    if layout is not None:
        meta["state_layout"] = list(layout)
        meta["state_kinds"] = list(kinds)
    return {"meta": {"support": meta}}


def _measure(arrays: dict[str, np.ndarray], **kwargs) -> dict:
    return measure.measure(**arrays, params=_params(), **kwargs)


def _floor(arrays: dict[str, np.ndarray]) -> dict:
    return _measure({**arrays, **controls.split_half(**arrays)})


def _ratios(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    metrics, floor = _measure(arrays), _floor(arrays)
    for group, per_turn in metrics["js"].items():
        for value in per_turn.values():
            assert 0.0 <= value <= 1.0, (group, value)
    return {
        group: {k: metrics["js"][group][k] / floor["js"][group][k] for k in per_turn}
        for group, per_turn in metrics["js"].items()
    }


# Scenario: Symmetric sample


def test_symmetric_sample_reads_near_its_floor() -> None:
    arrays = _sample()
    arrays["support_actions"][:7, 0] = np.nan
    arrays["support_actions_turns"][:, :7, 0] = np.nan
    metrics = _measure(arrays)
    assert tuple(metrics["groups"]["states"]) == _STATE_GROUPS
    assert metrics["n_actions_dropped"] == 7
    assert metrics["n_actions"] == 20000 * 5 - 7
    assert metrics["n_states_dropped"] == 0
    for group, per_turn in _ratios(arrays).items():
        for k, ratio in per_turn.items():
            assert 0.6 < ratio < 1.6, (group, k, ratio)


# Scenario: One-quadrant sample


def test_one_quadrant_sample_exceeds_ten_times_the_floor() -> None:
    ratios = _ratios(_sample(quadrant=True))
    for group in ("agent", "block"):
        for k, ratio in ratios[group].items():
            assert ratio > 10.0, (group, k, ratio)


# Scenario: Angles that never turn


def test_angles_that_never_turn_flag_only_the_angle() -> None:
    ratios = _ratios(_sample(narrow_angle=True))
    assert all(ratio > 10.0 for ratio in ratios["block_angle"].values())
    for group in ("agent", "block", "action"):
        assert all(ratio < 2.0 for ratio in ratios[group].values()), group


# Scenario: One-sided actions


def test_one_sided_actions_flag_only_the_actions() -> None:
    ratios = _ratios(_sample(one_sided_actions=True))
    assert all(ratio > 10.0 for ratio in ratios["action"].values())
    for group in _STATE_GROUPS:
        assert all(ratio < 2.0 for ratio in ratios[group].values()), group


# Scenario: Missing turns


def test_missing_turns_are_refused() -> None:
    arrays = _sample(n=500)
    arrays["support_states_turns"] = arrays["support_states_turns"][[0, 2]]
    arrays["support_actions_turns"] = arrays["support_actions_turns"][[0, 2]]
    with pytest.raises(ValueError, match="turns"):
        measure.measure(**arrays, params=_params(turns=(1, 3)))


def test_missing_states_are_refused() -> None:
    with pytest.raises(ValueError, match="state"):
        measure.measure(**_sample(n=500), params=_params(layout=None))


# Scenario: Floor of a sample against itself


def test_floor_is_non_negative_and_shrinks_with_the_sample() -> None:
    small = _floor(_sample(n=1000))
    large = _floor(_sample(n=100000))
    for group in (*_STATE_GROUPS, "action"):
        assert min(small["js"][group].values()) >= 0.0
        assert large["js"][group]["1"] < small["js"][group]["1"], group


def test_split_half_replaces_every_turn_with_the_originals() -> None:
    """The measurement compares even-episode originals with odd-episode turns; `split_half`
    leaves the turns unturned, so the same code compares two independent halves of one sample,
    of the same sizes as the measurement."""
    arrays = _sample(n=1000)
    halves = controls.split_half(**arrays)
    for j in range(3):
        np.testing.assert_array_equal(halves["support_states_turns"][j], arrays["support_states"])
        np.testing.assert_array_equal(halves["support_actions_turns"][j], arrays["support_actions"])


def test_halves_follow_episodes_not_rows() -> None:
    arrays = _sample(n=2000)
    arrays["support_window_episodes"] = np.repeat(np.arange(1000), 2)
    metrics = _measure(arrays)
    assert metrics["n_states_by_half"] == [1000, 1000]
    arrays["support_window_episodes"] = np.zeros(2000, dtype=int)
    with pytest.raises(ValueError, match="episodes"):
        _measure(arrays)


# Scenario: Non-finite states


def test_non_finite_states_are_dropped_and_counted_never_read_as_coverage() -> None:
    arrays = _sample(quadrant=True)
    arrays["support_states"][:5, 0] = np.nan
    arrays["support_states_turns"][:, :5, 0] = np.nan
    arrays["support_states_turns"][1, 5:9, 2] = np.inf
    metrics = _measure(arrays)
    assert metrics["n_states_dropped"] == 9
    assert metrics["n_states"] == 20000 - 9
    ratios = _ratios(arrays)
    assert all(ratio > 10.0 for ratio in ratios["agent"].values())


def test_report_shows_the_ratio_to_the_floor() -> None:
    arrays = _sample(n=2000)
    metrics = _measure(arrays)
    metrics["controls"] = {"split_half": _floor(arrays)}
    table = report.report(metrics)
    assert "ratio" in table
    assert "block_angle" in table
