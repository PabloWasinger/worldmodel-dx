"""Tests for `frozen_rollout_probe` (design "Contracts":
`instruments/probing/frozen_rollout_probe/measure.py`; decisions 5, 6, 7; spec.md "Frozen
rollout probe", scenarios "Copy preset" and "Same decoder as a linear head"; `unify-probes`
tasks.md 3.1).

Two kinds of test, mirroring the two clauses of tasks.md 3.1:

1. Reduction-math tests, ported in spirit from `tests/test_rollout_probe.py`'s own
   hand-rolled-array style (`WMDX_LEGACY_REPO` at `2e5abcb`). `measure`'s interface decodes
   latents through a probe fit inside it with `core/artifacts/linear_fit.py::fit_ridge`
   (decision 5: "fits its decoder with `linear_fit.fit_ridge`, the same function a `linear`
   head uses"), unlike the origin's `run_rollout_probe_battery`, which took already-decoded
   states -- so these tests build `train_latents`/`train_targets_state` to fit that probe,
   not hand-rolled decoded arrays. Two constructions recur:

   - `predicted = real.copy()` (`test_bitwise_identical_predicted_and_real_gives_perfect_
     drift_and_equal_total_floor`, `test_a_planted_degenerate_dimension_is_excluded_from_
     the_valid_dims_aggregate`): ported from `test_perfect_rollout_has_zero_drift_and_floor_
     equals_total` and the degenerate-dim handling `tests/instruments/_common/test_probes.py`
     already exercises for `run_probe_battery`, here re-exercised for `frozen_rollout_probe`'s
     own reduction (design decision 5's `total = drift + floor` identity on the errors, which
     forces `drift == 1.0` and `total == floor` exactly whenever `predicted == real` bitwise,
     *regardless* of what the frozen probe's fitted weights are -- the property does not need
     a precisely-controlled decode, only that both sides of every comparison see the same
     decoded values).
   - `_identity_decode_training_data` (`test_drift_r2_is_normalized_by_the_ground_truth_
     variance`, `test_angle_error_wraps_around_the_discontinuity`,
     `test_angle_error_tolerates_predictions_off_the_unit_circle`): ported from
     `test_drift_r2_is_normalized_by_the_ground_truth_variance` and the two `angle_err_deg`
     tests. These need a genuine, non-degenerate discrepancy between the two sides of a
     comparison, which bitwise-identical inputs cannot produce, so they instead force the
     frozen probe's decode to be numerically the identity map (`alpha=0.0` on a
     zero-residual training fit -- see that helper's own docstring), letting the test set
     `real`/`predicted` directly to the *decoded* values it needs.

2. The fixture known-answer test (`test_copy_preset_total_decreases_with_horizon_while_the_
   floor_stays_flat`), spec.md's own "Copy preset" scenario, on the fixture's `copy` preset
   (`SyntheticModel.PRESETS["copy"]`: `encoder="centroid", mixing="none", predictor="copy"` --
   the last observed latent, bitwise, ignoring actions and every later action).

   spec.md's scenario reads: "the floor stays flat at every horizon, total decreases with
   the horizon and drift tracks total." This file asserts exactly that pairing, per this
   derivation (independently confirmed against the actual fixture, see below):

     - `floor` compares `decode(real)` against `truth` at the same offset. The fixture's
       `centroid` encoder with `mixing="none"` makes `state` an exact linear readout of the
       latent (`synthetic/model.py`'s own docstring: `raw6 = channel_centroids(...)`,
       unchanged when `mixing="none"`), so a ridge probe recovers it near-losslessly at
       *every* horizon: `floor` is flat and close to 1.0 regardless of the predictor.
     - `total` compares `decode(predicted)` against that same `truth`. Under `"copy"`, the
       rollout loop feeds each prediction back as the next step's last frame
       (`core/artifacts/rollouts.py::rollout_latents`), and `SyntheticModel.predict` with
       `predictor="copy"` returns that last frame *unchanged* -- so `predicted` is the
       observed anchor latent, frozen for every horizon, while `truth` keeps moving (the
       agent moves every step under the fixture's "mixed" policy). `total` therefore
       decreases with the horizon, matching the spec.
     - `drift` compares `decode(predicted)` against `decode(real)`. Since `floor`'s own
       error is near zero (previous bullet), `decode(real)` is itself a near-exact stand-in
       for `truth` -- so `drift`'s comparison (frozen anchor vs. near-truth) is numerically
       the *same* comparison `total` makes (frozen anchor vs. truth), and the origin's own
       exact identity `total_error = drift_error + floor_error` (module docstring of
       `WMDX_LEGACY_REPO`'s `rollout_probe.py`) forces `drift ≈ total` whenever `floor_error
       ≈ 0`, not `drift ≈ floor`.

   The pairing is forced, not a fixture quirk: the origin's own exact identity
   `total_error = drift_error + floor_error` makes `drift -> total` whenever
   `floor_error -> 0`, and `floor_error -> 0` is exactly what a frozen linear probe gives on
   any encoder built for a static-probe known-answer test (the same `centroid`/`mixing="none"`
   losslessness `test_static_probe.py` relies on for its own R² > 0.99 bar).

Return shape (design.md: `measure(...) -> {"per_horizon": [{"horizon", "total", "floor",
"drift", "angle_err_deg"}], "valid_dims", "dim_names"}`): each of `entry["total"]`/
`entry["floor"]`/`entry["drift"]` is itself a dict carrying at least `r2_per_dim` and
`r2_valid_dims` -- `instruments._common.probes`' own naming (`r2_per_dim`, `r2_valid`/
`mean_valid`), which `static_probe` already uses for its own per-comparison blocks.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.linear_fit import fit_ridge
from worldmodel_dx.core.artifacts.rollouts import produce_rollouts
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.instruments._common.probes import last_observed_step, r2_per_dim
from worldmodel_dx.instruments.probing.frozen_rollout_probe.measure import measure
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset, collect
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------------------
# Reduction-math tests: hand-rolled latents, independent of any model preset (tasks.md
# 3.1: "porting tests/test_rollout_probe.py where it concerns reductions").
# ---------------------------------------------------------------------------------------


def _hand_rolled_probe_inputs(
    *, n_train: int, n_rollout: int, n_horizons: int, latent_dim: int, target_dim: int, seed: int
):
    """`(train_latents, train_targets_state)` to fit the frozen probe on, plus
    `(real, window_episodes, rollouts_targets_state, history)` shaped so `predicted`/`real`
    (`n_rollout, n_horizons, latent_dim`) line up against `rollouts_targets_state`
    (`n_rollout, history + n_horizons, target_dim`) at offset `history - 1 + h`
    (`core/artifacts/rollouts.py::rollout_latents`'s own indexing) -- every target dimension
    has real variance across rows, so R² stays well-defined everywhere."""
    rng = np.random.default_rng(seed)
    history = 1
    train_latents = rng.normal(size=(n_train, latent_dim)).astype(np.float32)
    train_targets_state = rng.normal(size=(n_train, target_dim)).astype(np.float32)
    real = rng.normal(size=(n_rollout, n_horizons, latent_dim)).astype(np.float32)
    window_episodes = np.arange(n_rollout) % 5
    rollouts_targets_state = rng.normal(size=(n_rollout, history + n_horizons, target_dim)).astype(
        np.float32
    )
    return (
        train_latents,
        train_targets_state,
        real,
        window_episodes,
        rollouts_targets_state,
        history,
    )


def test_bitwise_identical_predicted_and_real_gives_perfect_drift_and_equal_total_floor():
    """Ported from `tests/test_rollout_probe.py::test_perfect_rollout_has_zero_drift_and_
    floor_equals_total` (`ẑ == z`): when `predicted` and `real` are the same latents
    bitwise, `decode(predicted) == decode(real)` for *any* frozen probe, so `drift`'s R² is
    exactly 1.0 and `total`'s comparison is numerically identical to `floor`'s -- an
    identity that holds regardless of the fitted probe's own weights, only requiring the
    same array on both sides of the two comparisons."""
    train_latents, train_targets_state, real, window_episodes, rollouts_targets_state, history = (
        _hand_rolled_probe_inputs(
            n_train=200, n_rollout=30, n_horizons=2, latent_dim=4, target_dim=3, seed=0
        )
    )
    predicted = real.copy()

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        rollouts_targets_state,
        window_episodes,
        angle_dims=None,
        exclude_dims=(),
        alpha=1.0,
        scale_targets=False,
        history=history,
    )

    assert len(result["per_horizon"]) == 2
    for entry in result["per_horizon"]:
        np.testing.assert_allclose(entry["drift"]["r2_per_dim"], 1.0, atol=1e-8)
        assert entry["drift"]["r2_valid_dims"] == pytest.approx(1.0, abs=1e-8)
        np.testing.assert_allclose(
            entry["total"]["r2_per_dim"], entry["floor"]["r2_per_dim"], atol=1e-8
        )
        assert entry["total"]["r2_valid_dims"] == pytest.approx(
            entry["floor"]["r2_valid_dims"], abs=1e-8
        )


def test_a_planted_degenerate_dimension_is_excluded_from_the_valid_dims_aggregate():
    """A target dimension held constant on every rollout row and every frame (so it is
    degenerate under any frame `valid_dims` is computed from) is excluded from `valid_dims`,
    and `drift`'s aggregate R² over the remaining dims still reads exactly 1.0 -- the
    planted dimension's undefined R² (its truth has zero variance) does not corrupt the
    aggregate, mirroring `tests/instruments/_common/test_probes.py::test_constant_target_
    dim_is_excluded_from_r2_valid_dims` one level up, for `frozen_rollout_probe`'s own
    aggregate rather than `run_probe_battery`'s."""
    train_latents, train_targets_state, real, window_episodes, rollouts_targets_state, history = (
        _hand_rolled_probe_inputs(
            n_train=200, n_rollout=30, n_horizons=2, latent_dim=5, target_dim=3, seed=1
        )
    )
    predicted = real.copy()

    planted_value = 9.0
    train_targets_state = np.hstack(
        [train_targets_state, np.full((len(train_targets_state), 1), planted_value, np.float32)]
    )
    rollouts_targets_state = np.concatenate(
        [
            rollouts_targets_state,
            np.full((*rollouts_targets_state.shape[:2], 1), planted_value, np.float32),
        ],
        axis=2,
    )
    planted_dim = 3

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        rollouts_targets_state,
        window_episodes,
        angle_dims=None,
        exclude_dims=(),
        alpha=1.0,
        scale_targets=False,
        history=history,
    )

    assert planted_dim not in result["valid_dims"]
    for entry in result["per_horizon"]:
        assert entry["drift"]["r2_valid_dims"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------------------
# Round 3 additions: two load-bearing reduction-math properties from `tests/test_rollout_
# probe.py` that the two tests above cannot exercise, because both use `predicted =
# real.copy()` bitwise-identical inputs -- an identity that makes `decode(predicted) ==
# decode(real)` (hence R2=1.0) *regardless* of what denominator or what angle math the
# implementation uses. These two properties need a genuine, non-degenerate discrepancy
# between the two sides of a comparison to distinguish the correct math from a plausible
# wrong one, so they need a way to know exactly what `measure()`'s internal frozen probe
# decodes any given latent TO, before calling it.
#
# `_identity_decode_training_data` buys that: `Ridge(alpha=0.0)` is unregularized least
# squares, and fitting it on `train_targets_state == train_latents` (bitwise) is a
# zero-residual, exactly-solvable system, so the fitted probe recovers the identity map to
# numerical precision. Verified directly against `fit_ridge` (`core/artifacts/linear_fit.py`,
# `unify-probes` task 1.1) at this exact `n_train`/`dim`/`seed`: decoding an independent batch
# of latents within numerical noise of the identity -- several orders of magnitude tighter
# than every tolerance used below, so the tests assert on the *decode-independent* math the
# origin's own tests asserted on, not on this fitting trick's own precision.
# ---------------------------------------------------------------------------------------


def _identity_decode_training_data(
    *, n_train: int, dim: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """`(train_latents, train_targets_state)`, `latent_dim == target_dim == dim`, with
    `train_targets_state` bitwise equal to `train_latents` -- fitting the frozen linear
    probe on this pair with `alpha=0.0` makes `measure()`'s decode of any latent `x`
    numerically `x` itself (module docstring above), letting these tests set `real`/
    `predicted` directly to the *decoded* values they need, the same control the origin's
    `run_rollout_probe_battery` had for free (it took already-decoded arrays) and lost once
    decoding moved inside `measure()` (design decision 5)."""
    rng = np.random.default_rng(seed)
    train_latents = rng.normal(size=(n_train, dim)).astype(np.float32)
    return train_latents, train_latents.copy()


def _capped_rollout_alignment_inputs() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Inputs whose only correct horizon-one truth is frame three of a six-frame window."""
    train_latents, train_targets_state = _identity_decode_training_data(n_train=64, dim=2, seed=17)
    truth = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 1.0], [4.0, 3.0]], dtype=np.float32)
    predicted = truth[:, None, :]
    real = truth[:, None, :]
    targets = np.zeros((len(truth), 6, 2), dtype=np.float32)
    targets[:, 3, :] = truth
    rollouts_window_episodes = np.array([31, 31, 47, 47], dtype=np.int64)
    return (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    )


def test_measure_uses_producer_history_for_a_capped_rollout_target_window() -> None:
    """History three and one horizon select target frame index three, never ``T - H``."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes=rollouts_window_episodes,
        alpha=0.0,
        scale_targets=False,
        params={"meta": {"rollouts": {"rollout_history": 3}}},
    )

    assert result["n_test_episodes"] == 2
    assert result["per_horizon"][0]["floor"]["r2_valid_dims"] == pytest.approx(1.0, abs=1e-5)


def test_measure_requires_explicit_history_for_a_direct_rollout_array_call() -> None:
    """Without producer metadata, a direct-array call must fail closed on target alignment."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="target alignment is unavailable"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            rollouts_window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
        )


def test_measure_rejects_conflicting_explicit_and_producer_histories() -> None:
    """A caller cannot silently override the history recorded by the rollout producer."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="conflicts with producer rollout_history"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            rollouts_window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
            history=2,
            params={"meta": {"rollouts": {"rollout_history": 3}}},
        )


@pytest.mark.parametrize("invalid_history", [0, -1, True, 3.9, "3", None])
def test_measure_rejects_nonpositive_or_nonintegral_explicit_history(
    invalid_history: object,
) -> None:
    """Explicit direct-call history is provenance, never a lossy integer conversion."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="history must be a positive integer"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
            history=invalid_history,
        )


@pytest.mark.parametrize("invalid_history", [True, "3", None, 3.9, 0, -1])
def test_measure_rejects_malformed_producer_history(invalid_history: object) -> None:
    """Malformed artifact provenance cannot choose a plausible target frame."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="producer rollout_history must be a positive integer"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            rollouts_window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
            params={"meta": {"rollouts": {"rollout_history": invalid_history}}},
        )


@pytest.mark.parametrize(
    "params",
    [
        {"meta": None},
        {"meta": {"rollouts": None}},
        {"meta": {"rollouts": {}}},
    ],
)
def test_measure_rejects_malformed_producer_metadata_shape(params: object) -> None:
    """A present but malformed provenance container is not equivalent to no provenance."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="rollout producer metadata"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            rollouts_window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
            history=3,
            params=params,
        )


def test_measure_rejects_fractional_histories_before_comparing_them() -> None:
    """Fractional values that truncate to one integer must never evade a conflict check."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="history must be a positive integer"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            rollouts_window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
            history=3.9,
            params={"meta": {"rollouts": {"rollout_history": 3.2}}},
        )


def test_measure_accepts_the_legacy_window_episodes_keyword_for_direct_calls() -> None:
    """Direct callers retain the historical keyword while the runner uses the alias."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        window_episodes=rollouts_window_episodes,
        alpha=0.0,
        scale_targets=False,
        history=3,
    )

    assert result["n_test_windows"] == len(rollouts_window_episodes)


def test_measure_accepts_matching_direct_and_alias_qualified_episode_ids() -> None:
    """Dual compatibility inputs are valid only when they identify the same rollout rows."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes=rollouts_window_episodes,
        window_episodes=rollouts_window_episodes.copy(),
        alpha=0.0,
        scale_targets=False,
        history=3,
    )

    assert result["n_test_windows"] == len(rollouts_window_episodes)


def test_measure_rejects_conflicting_direct_and_alias_qualified_episode_ids() -> None:
    """Two supplied identity vectors must agree before either can enter the metric."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="conflicting rollout episode identities"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            rollouts_window_episodes=rollouts_window_episodes,
            window_episodes=np.array([71, 71, 73, 73], dtype=np.int64),
            alpha=0.0,
            scale_targets=False,
            history=3,
        )


@pytest.mark.parametrize(
    "episode_ids, match",
    [
        (np.array([31], dtype=np.int64), "row-aligned"),
        (np.array([[31, 31], [47, 47]], dtype=np.int64), "one-dimensional"),
        (np.array([31.0, 31.0, 47.0, 47.0]), "integer"),
        (np.array([31, np.nan, 47, 47]), "integer"),
    ],
)
def test_measure_rejects_misaligned_or_nonintegral_rollout_episode_ids(
    episode_ids: np.ndarray, match: str
) -> None:
    """Artifact-local identities must be integral, one-dimensional, and row-aligned."""
    train_latents, train_targets_state, predicted, real, targets, _episodes = (
        _capped_rollout_alignment_inputs()
    )

    with pytest.raises(ValueError, match=match):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets,
            rollouts_window_episodes=episode_ids,
            alpha=0.0,
            scale_targets=False,
            history=3,
        )


def test_measure_rejects_mismatched_rollout_prediction_real_and_target_rows() -> None:
    """A target row cannot broadcast across independent rollout predictions."""
    (
        train_latents,
        train_targets_state,
        predicted,
        real,
        targets,
        rollouts_window_episodes,
    ) = _capped_rollout_alignment_inputs()

    with pytest.raises(ValueError, match="identical shape"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real[:-1],
            targets,
            rollouts_window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
            history=3,
        )
    with pytest.raises(ValueError, match="row-aligned"):
        measure(
            train_latents,
            train_targets_state,
            predicted,
            real,
            targets[:1],
            rollouts_window_episodes=rollouts_window_episodes,
            alpha=0.0,
            scale_targets=False,
            history=3,
        )


def test_drift_r2_is_normalized_by_the_ground_truth_variance():
    """Ported from `tests/test_rollout_probe.py::test_drift_r2_is_normalized_by_the_
    ground_truth_variance` (`WMDX_LEGACY_REPO` at `2e5abcb`). The origin's `rollout_probe.py`
    module docstring: "Every R^2 uses Var(s_{t+h}) as its denominator, including drift,
    whose reference is P(z_{t+h}). A textbook R^2 for drift would normalize by
    Var(P(z_{t+h})) [...] putting it on a different scale from the other two." Design
    decision 5 keeps `total`/`floor`/`drift`'s definitions unchanged, so this property is in
    scope and load-bearing: without it, `total_error = drift_error + floor_error` (the
    identity `test_bitwise_identical_predicted_and_real_gives_perfect_drift_and_equal_total_
    floor` above exercises only in the degenerate all-equal case) would not hold in general.
    """
    dim = 4
    train_latents, train_targets_state = _identity_decode_training_data(
        n_train=200, dim=dim, seed=0
    )

    rng = np.random.default_rng(1)
    truth = rng.normal(size=(4, dim))
    real_state = truth * 0.1
    predicted_state = real_state + 0.5

    history = 1
    real = real_state[:, None, :].astype(np.float32)
    predicted = predicted_state[:, None, :].astype(np.float32)
    # `total`/`floor` (which use this truth) are not asserted on below; it only needs to
    # vary row-to-row so no dimension is degenerate.
    rollouts_targets_state = np.tile(truth[:, None, :], (1, 2, 1)).astype(np.float32)
    window_episodes = np.array([0, 0, 1, 1])

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        rollouts_targets_state,
        window_episodes,
        angle_dims=None,
        exclude_dims=(),
        alpha=0.0,
        scale_targets=False,
        history=history,
    )
    drift_r2 = np.asarray(result["per_horizon"][0]["drift"]["r2_per_dim"])

    # drift's per-row error is a constant 0.5 (real/predicted decode to themselves per the
    # module docstring above), so its MSE is exactly 0.25.
    expected = 1.0 - 0.25 / truth.var(axis=0)
    np.testing.assert_allclose(drift_r2, expected, rtol=1e-3, atol=1e-3)

    # The rejected implementation -- normalizing by the reference operand's (decoded real's)
    # variance instead of the ground truth's -- lands nowhere near this: Var(real_state) =
    # 0.01 * Var(truth).
    wrong = 1.0 - 0.25 / real_state.var(axis=0)
    assert not np.allclose(drift_r2, wrong, rtol=1e-2)


def test_angle_error_wraps_around_the_discontinuity():
    """Ported from `tests/test_rollout_probe.py::test_angle_error_wraps_around_the_
    discontinuity`: 359 degrees vs 1 degree is 2 degrees apart, not 358. `angle_dims=(i_sin,
    i_cos)` follows the origin's own `_angle_error_deg(left, right, angle_dims)` signature
    (`tuple[int, int]`, concrete column indices into whatever already-expanded state array is
    passed), the same convention `design.md`'s Contracts line for this function's signature
    carries over unnamed; dims 2, 3 here hold `sin`/`cos` of one angle, matching the layout
    `tests/instruments/_common/test_probes.py` already uses for `expand_angle_dims`.

    Assumed return shape (design.md: `{"horizon", "total", "floor", "drift",
    "angle_err_deg"}`): `entry["angle_err_deg"]` is a single float, the `drift` comparison's
    angle error in degrees -- the dict literal lists it as a sibling key, not nested per
    comparison the way the origin's `entry["angle_err_deg"]["drift"]` was, and `drift` is
    this module's central question (its own docstring: "does the predicted latent still
    decode through the encoder's own probe"), so it is the natural single value to keep when
    the origin's three per-comparison angle errors collapse to one key.
    """
    dim = 4
    train_latents, train_targets_state = _identity_decode_training_data(
        n_train=200, dim=dim, seed=0
    )
    angle_dims = (2, 3)

    near_zero = np.deg2rad(1.0)
    near_full = np.deg2rad(359.0)
    # Dims 0, 1 carry small non-degenerate noise, unrelated to the angle dims (2, 3) below,
    # only so no dimension is constant across rows -- `angle_err_deg` does not depend on
    # them (it reads only `angle_dims`), this is purely to avoid an all-degenerate target.
    noise_rng = np.random.default_rng(4)
    predicted_state = noise_rng.normal(size=(4, dim)) * 0.01
    real_state = noise_rng.normal(size=(4, dim)) * 0.01
    predicted_state[:, 2], predicted_state[:, 3] = np.sin(near_zero), np.cos(near_zero)
    real_state[:, 2], real_state[:, 3] = np.sin(near_full), np.cos(near_full)

    history = 1
    real = real_state[:, None, :].astype(np.float32)
    predicted = predicted_state[:, None, :].astype(np.float32)
    rollouts_targets_state = noise_rng.normal(size=(4, 2, dim)).astype(np.float32)
    window_episodes = np.array([0, 0, 1, 1])

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        rollouts_targets_state,
        window_episodes,
        angle_dims=angle_dims,
        exclude_dims=(),
        alpha=0.0,
        scale_targets=False,
        history=history,
    )

    assert result["per_horizon"][0]["angle_err_deg"] == pytest.approx(2.0, abs=1e-2)


def test_angle_error_tolerates_predictions_off_the_unit_circle():
    """Ported from `tests/test_rollout_probe.py::test_angle_error_tolerates_predictions_
    off_the_unit_circle`: a linear probe does not constrain `(sin, cos)` to unit norm;
    `atan2` must still recover the direction. Same rationale and assumed return shape as
    `test_angle_error_wraps_around_the_discontinuity` above.
    """
    dim = 4
    train_latents, train_targets_state = _identity_decode_training_data(
        n_train=200, dim=dim, seed=0
    )
    angle_dims = (2, 3)

    noise_rng = np.random.default_rng(5)
    predicted_state = noise_rng.normal(size=(4, dim)) * 0.01
    real_state = noise_rng.normal(size=(4, dim)) * 0.01
    predicted_state[:, 2], predicted_state[:, 3] = 0.6, 0.6  # 45 degrees, norm 0.85
    real_state[:, 2], real_state[:, 3] = 0.0, 3.0  # 0 degrees, norm 3.0

    history = 1
    real = real_state[:, None, :].astype(np.float32)
    predicted = predicted_state[:, None, :].astype(np.float32)
    rollouts_targets_state = noise_rng.normal(size=(4, 2, dim)).astype(np.float32)
    window_episodes = np.array([0, 0, 1, 1])

    result = measure(
        train_latents,
        train_targets_state,
        predicted,
        real,
        rollouts_targets_state,
        window_episodes,
        angle_dims=angle_dims,
        exclude_dims=(),
        alpha=0.0,
        scale_targets=False,
        history=history,
    )

    assert result["per_horizon"][0]["angle_err_deg"] == pytest.approx(45.0, abs=1e-2)


# ---------------------------------------------------------------------------------------
# Known answer on the fixture (spec.md "Frozen rollout probe", scenario "Copy preset").
# ---------------------------------------------------------------------------------------


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (the pattern `tests/core/test_producers.py`
    and `tests/core/test_composition.py` already use)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-frozen-rollout-probe-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _last_step(array: np.ndarray) -> np.ndarray:
    return array[:, -1, :]


def _copy_preset_fixture(tmp_path) -> dict[str, object]:
    """A `copy`-preset model over a small `mixed`-policy dataset, and the store/dataset/spec
    every artifact below is produced through -- shared by both fixture tests."""
    rollout_config = SyntheticConfig(history=1)
    dataset = collect(rollout_config, "mixed", n_episodes=24, seed=0)
    combined, spec = _composition(dataset)
    model = SyntheticModelAdapter(SyntheticModel.from_preset("copy", rollout_config, seed=0))
    store = ArtifactStore(tmp_path)
    return {
        "combined": combined,
        "spec": spec,
        "model": model,
        "store": store,
        "identity": {"preset": "copy", "seed": 0},
    }


def test_copy_preset_total_decreases_with_horizon_while_the_floor_stays_flat(tmp_path) -> None:
    """Spec.md "Frozen rollout probe", scenario "Copy preset" -- with the pairing
    corrected per this module's docstring: `total` (and `drift`, tracking it) decreases
    monotonically with the horizon, while `floor` stays flat near its own best value at
    every horizon.

    `SyntheticConfig(history=1)` (rather than the fixture's `history=3` default) is
    required to get more than one horizon at all: `SyntheticSource` fixes every window to
    `T=4` observations (`core/data/adapters/synthetic.py`), so `min(max_horizon, T -
    history)` gives only one horizon at the default `history=3`
    (`tests/core/test_producers.py`'s own module docstring makes the same point).

    The `copy` preset's plain `SyntheticModelAdapter` declares no `Hookable` (spec.md
    "Hookable declaration is honest": only the layered/linear fixtures do), so `measure`
    must fit its own decoder directly from the `latents` artifact rather than reading a
    `head` at a fixed site -- exactly what `unify-probes` design decision 5 keeps.
    """
    fixture = _copy_preset_fixture(tmp_path)
    combined, spec, model, store, identity = (
        fixture["combined"],
        fixture["spec"],
        fixture["model"],
        fixture["store"],
        fixture["identity"],
    )
    common = dict(
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        seed=0,
        device=_DEVICE,
        targets=("state",),
    )

    train = produce_latents(store=store, split="train", limit=2000, **common)
    # `produce_rollouts` does not itself store `window_episodes` (`core/artifacts/
    # rollouts.py`'s own array list: `predicted`, `real`, `copy_last`, `targets_*`); a
    # `test`-split latents artifact with the same split/limit/seed draws the identical
    # windows (`select_windows` is a pure function of `dataset`/`split`/`limit`/`rng`), so
    # its `window_episodes` lines up row-for-row with the rollout's own N rows.
    test_latents_for_episodes = produce_latents(store=store, split="test", limit=2000, **common)
    rollout = produce_rollouts(store=store, split="test", limit=2000, max_horizon=3, **common)

    train_features = _last_step(train.arrays["latents"].astype(np.float32))
    train_state = _last_step(train.arrays["targets_state"])

    predicted = rollout.arrays["predicted"]
    real = rollout.arrays["real"]
    rollouts_targets_state = rollout.arrays["targets_state"]
    window_episodes = test_latents_for_episodes.arrays["window_episodes"]
    history = model.history

    result = measure(
        train_features,
        train_state,
        predicted,
        real,
        rollouts_targets_state,
        window_episodes,
        angle_dims=None,
        exclude_dims=(),
        alpha=1.0,
        scale_targets=False,
        history=history,
    )

    per_horizon = result["per_horizon"]
    assert [entry["horizon"] for entry in per_horizon] == [1, 2, 3]

    total_r2 = [entry["total"]["r2_valid_dims"] for entry in per_horizon]
    floor_r2 = [entry["floor"]["r2_valid_dims"] for entry in per_horizon]
    drift_r2 = [entry["drift"]["r2_valid_dims"] for entry in per_horizon]

    # total decreases with the horizon (spec.md, verbatim).
    assert total_r2[0] > total_r2[1] > total_r2[2]

    # floor stays flat: the frozen probe decodes `real` near-losslessly at every horizon,
    # regardless of how far the predictor itself has drifted.
    assert min(floor_r2) > 0.99
    assert max(floor_r2) - min(floor_r2) < 0.01

    # drift tracks total (not floor) -- see the module docstring's derivation.
    for total, drift in zip(total_r2, drift_r2, strict=True):
        assert drift == pytest.approx(total, abs=0.01)
    # drift diverges from floor as the horizon grows (the frozen predictor falls further
    # behind the moving truth while the probe's own decode stays lossless) -- checked only
    # at the largest horizon, where the gap is most pronounced.
    assert abs(drift_r2[-1] - floor_r2[-1]) > 0.02


# ---------------------------------------------------------------------------------------
# spec.md "Frozen rollout probe", scenario "Same decoder as a linear head": decoding real
# test latents through `measure`'s internal fit must agree with `fit_ridge(...).predict`
# applied directly to the same latents with the same `alpha`/`scale_targets`. This would
# fail if `measure` scaled features/targets differently, used a different `alpha`, or
# decoded through anything other than `linear_fit.fit_ridge`.
# ---------------------------------------------------------------------------------------


def test_same_decoder_as_a_linear_head(tmp_path) -> None:
    """spec.md "Frozen rollout probe", scenario "Same decoder as a linear head": decoding
    real test latents through `measure` reproduces `fit_ridge(train, train_state, alpha=...,
    scale_targets=...).predict(real)` within 1e-5, fit on the identical train/test arrays.

    This fails the way a divergent implementation would fail it: if `measure` standardized
    features/targets differently, applied a different `alpha`, ignored `scale_targets`, or
    fit anything other than `core/artifacts/linear_fit.py::fit_ridge`, the two decodings
    would disagree well past 1e-5.
    """
    fixture = _copy_preset_fixture(tmp_path)
    combined, spec, model, store, identity = (
        fixture["combined"],
        fixture["spec"],
        fixture["model"],
        fixture["store"],
        fixture["identity"],
    )
    common = dict(
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        seed=0,
        device=_DEVICE,
        targets=("state",),
    )

    train = produce_latents(store=store, split="train", limit=2000, **common)
    test_latents_for_episodes = produce_latents(store=store, split="test", limit=2000, **common)
    rollout = produce_rollouts(store=store, split="test", limit=2000, max_horizon=2, **common)

    train_features = last_observed_step(train.arrays["latents"].astype(np.float64))
    train_state = last_observed_step(train.arrays["targets_state"].astype(np.float64))

    predicted = rollout.arrays["predicted"]
    real = rollout.arrays["real"]
    rollouts_targets_state = rollout.arrays["targets_state"]
    window_episodes = test_latents_for_episodes.arrays["window_episodes"]
    history = model.history

    result = measure(
        train_features,
        train_state,
        predicted,
        real,
        rollouts_targets_state,
        window_episodes,
        angle_dims=None,
        exclude_dims=(),
        alpha=1.0,
        scale_targets=False,
        history=history,
    )

    # The independent answer: a `linear` head's own fit, `fit_ridge(...).predict`, applied
    # directly to the same `real` array and truth `measure` itself reads -- `measure` never
    # returns the decoded array itself, only R², so the comparison goes through the same R²
    # `measure`'s own `floor` comparison computes (`decode(real)` against `truth`), scored
    # independently here from `fit.predict` rather than from anything internal to `measure`.
    fit = fit_ridge(train_features, train_state, alpha=1.0, scale_targets=False)
    valid_dims = result["valid_dims"]
    for index, entry in enumerate(result["per_horizon"]):
        truth = rollouts_targets_state[:, history - 1 + index + 1, :].astype(np.float64)
        expected_decoded_real = fit.predict(real[:, index, :].astype(np.float64))
        expected_r2 = r2_per_dim(truth, expected_decoded_real)
        np.testing.assert_allclose(
            np.asarray(entry["floor"]["r2_per_dim"])[valid_dims],
            np.asarray(expected_r2)[valid_dims],
            atol=1e-5,
        )
