"""Known-answer tests for `voe.measure` and its protocol-aware controls.

`measure(surprise_real, window_episodes, *, n_resamples, confidence, seed, params,
**arrays) -> {violation: {"auroc", "auroc_ci", "auroc_distance_matched",
"auroc_valid_action", "n"}}` is a pure function over the `surprise` artifact's own arrays
(design "Contracts"): `**arrays` carries each violation `v`'s own `surprise_<v>`,
`target_distance_pixels_<v>`, `target_distance_latent_<v>` and `valid_action_<v>`
(`core/artifacts/surprise.py`'s own stored keys), and `params["meta"]["surprise"]
["violations"]` names which violations to report (the sole alias `requires.yaml` names for
the `surprise` artifact, `core/artifacts/surprise.py`'s own `meta = {"inputs": inputs,
"violations": violation_names}` reaching `measure` through `run.py::_instrument_params`'s
`meta` field). Every array below is constructed directly, not produced through the real
`perfect`/`copy` presets (`tests/core/test_surprise.py` already exercises the producer
itself): this file pins `measure`'s own math -- the AUROC reduction, the distance-matched
bin-and-minimum, and the valid-action comparison -- against exact, engineered known
answers, free of the floating-point noise a real forward pass would add.

Three known answers, spec.md "VoE instrument" -> "Known answers" and tasks.md 4.1's own
"AUROC 1 and 0.5 known answers, matched control pairs windows by latent distance,
valid-action control":

1. `test_measure_gives_auroc_one_for_a_separated_violation_and_half_for_a_tied_one`: a
   violation whose surprise sits uniformly above the real distribution (perfect
   separation, no overlap) gets AUROC 1; a violation whose surprise exactly ties the real
   distribution (spec.md: "a violation that leaves the target unchanged") gets AUROC 0.5 --
   the textbook degenerate cases of the Mann-Whitney statistic AUROC reduces to.
2. `test_measure_auroc_distance_matched_collapses_in_the_low_distance_bin`: design decision
   2 (as revised in this change's own `progress.md`, task 3.2 round 3): "bins each
   violation's own windows into quantiles of `target_distance_latent_<v>` ... computes
   `AUROC(surprise_<v>[bin] > surprise_real)` against the full real distribution within
   each bin; `auroc_distance_matched` is the minimum AUROC over reported bins." Half of one
   violation's windows substitute a target that coincides with the real one and whose
   surprise ties the real distribution exactly (the near-distance windows); the other half
   substitutes a far target with surprise far above every real value. Any quantile split
   that groups by ascending distance isolates the near windows into a low-distance bin,
   whose AUROC is 0.5 -- well below the *unbinned* AUROC over all windows pooled together,
   which the control exists to catch ("the bins that matter are the low-distance ones: ...
   where surprise only tracks distance, not physics would show up as AUROC collapsing
   toward 0.5", design.md decision 2). The near/far groups are sized generously (500 each)
   so the low-distance bin clears whatever minimum-windows-per-bin floor task 4.2 ports
   from the origin's own `_distance_matched` (`min_per_bin=30`, `$WMDX_LEGACY_REPO`,
   `origin/voe-first-try`, `src/jepa_interp/voe/protocol.py`) -- a tiny handful of windows
   would risk that bin being silently dropped rather than reported.
3. `test_measure_auroc_valid_action_controls_for_surprise_no_higher_than_a_valid_wrong_action`:
   `instruments/surprise/voe/controls.py`'s own docstring: "the control a violation's
   surprise must survive that is not explained by the model simply detecting an impossible
   action." A violation whose surprise exactly ties `valid_action_<v>` (`core/artifacts/
   surprise.py`'s own per-window surprise of predicting the real target from a valid but
   wrong action) is no more surprising than a plain wrong action, so `auroc_valid_action` is
   0.5 -- even though the very same surprise sits far above `surprise_real` and gives a
   plain `auroc` of 1.0. The two fields disagreeing on the same numbers is the point: the
   control catches what the raw AUROC alone would miss.

The global-v2 cases use shared-history transition magnitudes and retain full matching
diagnostics. Legacy direct-call cases remain compatibility coverage for the archived
target-to-real scalar.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

import worldmodel_dx.instruments.surprise.voe.measure as measure_module
from worldmodel_dx.instruments.surprise.voe.controls import distance_matched, valid_action
from worldmodel_dx.instruments.surprise.voe.measure import measure
from worldmodel_dx.instruments.surprise.voe.report import report


def _params(violation_names: Sequence[str]) -> dict[str, Any]:
    """`params["meta"]["surprise"]["violations"]` names which violations `measure` reports
    (module docstring): `"surprise"` is the sole alias `requires.yaml` names for the
    producer this instrument consumes (design "Contracts": `requires.yaml`: `artifacts:
    {surprise: {violations: [...]}}`)."""
    return {
        "meta": {
            "surprise": {
                "violations": list(violation_names),
                "protocol": "legacy-batch-v1",
            }
        }
    }


def _global_params(violation_names: Sequence[str]) -> dict[str, Any]:
    """Metadata for the current global-v2 estimand."""
    return {
        "meta": {
            "surprise": {
                "violations": list(violation_names),
                "protocol": "global-v2",
            }
        }
    }


def _flat_arrays(
    name: str,
    *,
    surprise: np.ndarray,
    target_distance_pixels: np.ndarray,
    target_distance_latent: np.ndarray,
    valid_action: np.ndarray,
) -> dict[str, np.ndarray]:
    """The four `_<name>`-suffixed keys `core/artifacts/surprise.py` stores for one
    violation (design "Contracts": `surprise_<v>`, `target_distance_pixels_<v>`,
    `target_distance_latent_<v>`, `valid_action_<v>`), so a test can build exactly the
    `**arrays` `measure` receives for a made-up violation name without going through the
    real producer."""
    return {
        f"surprise_{name}": np.asarray(surprise, dtype=np.float32),
        f"target_distance_pixels_{name}": np.asarray(target_distance_pixels, dtype=np.float32),
        f"target_distance_latent_{name}": np.asarray(target_distance_latent, dtype=np.float32),
        f"valid_action_{name}": np.asarray(valid_action, dtype=np.float32),
    }


def _global_arrays(
    name: str,
    *,
    surprise: np.ndarray,
    real_distance: np.ndarray,
    violated_distance: np.ndarray,
    valid_action: np.ndarray,
) -> dict[str, np.ndarray]:
    """Arrays for global-v2, which matches shared-history transition magnitudes."""
    arrays = _flat_arrays(
        name,
        surprise=surprise,
        target_distance_pixels=violated_distance,
        target_distance_latent=violated_distance,
        valid_action=valid_action,
    )
    arrays["transition_distance_latent_real"] = np.asarray(real_distance, dtype=np.float32)
    arrays[f"transition_distance_latent_{name}"] = np.asarray(violated_distance, dtype=np.float32)
    return arrays


# ---------------------------------------------------------------------------
# 1. AUROC 1 and 0.5 known answers (spec.md "Known answers")
# ---------------------------------------------------------------------------


def test_measure_gives_auroc_one_for_a_separated_violation_and_half_for_a_tied_one() -> None:
    surprise_real = np.array([0.10, 0.12, 0.09, 0.11, 0.10, 0.13, 0.08, 0.12], dtype=np.float32)
    window_episodes = np.array([0, 0, 1, 1, 2, 2, 3, 3])

    arrays: dict[str, np.ndarray] = {}
    arrays.update(
        _flat_arrays(
            "freeze",
            # Uniformly above every real value: perfect, tie-free separation.
            surprise=surprise_real + 5.0,
            target_distance_pixels=np.linspace(1.9, 2.3, 8),
            target_distance_latent=np.linspace(1.9, 2.3, 8),
            valid_action=surprise_real,
        )
    )
    arrays.update(
        _flat_arrays(
            "time_reversal",
            # Ties the real distribution value for value: spec.md's "a violation that
            # leaves the target unchanged" -- the algebraic outcome
            # `tests/core/test_surprise.py` pins for a target-keeping violation
            # (`surprise_<v> == surprise_real`).
            surprise=surprise_real,
            target_distance_pixels=np.linspace(0.0, 1e-6, 8),
            target_distance_latent=np.linspace(0.0, 1e-6, 8),
            valid_action=surprise_real,
        )
    )

    result = measure(
        surprise_real=surprise_real,
        window_episodes=window_episodes,
        n_resamples=100,
        confidence=0.95,
        seed=0,
        params=_params(("freeze", "time_reversal")),
        **arrays,
    )

    freeze = result["freeze"]
    assert freeze["auroc"] == pytest.approx(1.0)
    assert freeze["n"] == 8
    assert len(freeze["auroc_ci"]) == 2
    assert 0.0 <= freeze["auroc_ci"][0] <= freeze["auroc_ci"][1] <= 1.0

    time_reversal = result["time_reversal"]
    assert time_reversal["auroc"] == pytest.approx(0.5)
    assert len(time_reversal["auroc_ci"]) == 2
    assert 0.0 <= time_reversal["auroc_ci"][0] <= time_reversal["auroc_ci"][1] <= 1.0


# ---------------------------------------------------------------------------
# 2. Matched control pairs windows by latent distance (design decision 2, revised)
# ---------------------------------------------------------------------------


def test_measure_auroc_distance_matched_collapses_in_the_low_distance_bin() -> None:
    n_near = 500
    n_far = 500
    surprise_real = np.ones(n_near + n_far, dtype=np.float32)
    window_episodes = np.arange(n_near + n_far) % 50

    near_surprise = np.ones(n_near)  # ties surprise_real exactly
    near_distance = np.linspace(0.0, 1.0, n_near)  # the substituted target sits near real
    far_surprise = np.full(n_far, 100.0)  # far above every real value
    far_distance = np.linspace(50.0, 60.0, n_far)  # the substituted target sits far from real

    arrays = _flat_arrays(
        "target_teleport",
        surprise=np.concatenate([near_surprise, far_surprise]),
        target_distance_pixels=np.concatenate([near_distance, far_distance]),
        target_distance_latent=np.concatenate([near_distance, far_distance]),
        valid_action=surprise_real,
    )

    result = measure(
        surprise_real=surprise_real,
        window_episodes=window_episodes,
        n_resamples=20,
        confidence=0.95,
        seed=0,
        params=_params(("target_teleport",)),
        **arrays,
    )

    entry = result["target_teleport"]
    # Unbinned (pooled) AUROC: the near half ties (contributes 0.5 per pair against every
    # real value), the far half always wins (contributes 1 per pair) -- 0.5 * 0.5 + 1 * 0.5
    # = 0.75, by simple two-sample counting, independent of exactly how `measure` bins.
    assert entry["auroc"] == pytest.approx(0.75, abs=1e-6)
    # Binned by target_distance_latent, the purely-near, low-distance bin(s) tie the real
    # distribution exactly (0.5) -- well below the pooled 0.75, which is exactly what
    # design decision 2 says the control is for.
    assert entry["auroc_distance_matched"] == pytest.approx(0.5, abs=1e-6)
    assert entry["auroc_distance_matched"] < entry["auroc"]


# ---------------------------------------------------------------------------
# 3. Valid-action control (design "Contracts"; controls.py's own docstring)
# ---------------------------------------------------------------------------


def test_measure_auroc_valid_action_controls_for_surprise_no_higher_than_a_valid_wrong_action() -> (
    None
):
    surprise_real = np.full(6, 0.1, dtype=np.float32)
    window_episodes = np.array([0, 0, 1, 1, 2, 2])
    valid_action = np.full(6, 5.0, dtype=np.float32)

    arrays = _flat_arrays(
        "freeze",
        # No more surprising than a plain wrong-but-valid action: ties valid_action_<v>
        # exactly, even though it sits far above surprise_real.
        surprise=valid_action,
        target_distance_pixels=np.linspace(0.5, 3.0, 6),
        target_distance_latent=np.linspace(0.5, 3.0, 6),
        valid_action=valid_action,
    )

    result = measure(
        surprise_real=surprise_real,
        window_episodes=window_episodes,
        n_resamples=100,
        confidence=0.95,
        seed=0,
        params=_params(("freeze",)),
        **arrays,
    )

    entry = result["freeze"]
    # Far above the real baseline: a plain auroc of 1.0 on its own.
    assert entry["auroc"] == pytest.approx(1.0)
    # But exactly as surprising as a valid-but-wrong action: the control collapses to 0.5,
    # catching what the raw auroc above does not.
    assert entry["auroc_valid_action"] == pytest.approx(0.5)


def test_legacy_control_assertion_rejects_mutation_with_ordinary_auroc_unchanged() -> None:
    """A reference control assertion must fail when only a control value changes."""
    surprise_real = np.full(8, 0.1, dtype=np.float32)
    window_episodes = np.arange(8)
    arrays = _flat_arrays(
        "freeze",
        surprise=np.full(8, 5.0, dtype=np.float32),
        target_distance_pixels=np.ones(8, dtype=np.float32),
        target_distance_latent=np.ones(8, dtype=np.float32),
        valid_action=np.full(8, 5.0, dtype=np.float32),
    )
    result = measure(
        surprise_real=surprise_real,
        window_episodes=window_episodes,
        n_resamples=2,
        min_per_bin=2,
        params=_params(("freeze",)),
        **arrays,
    )
    entry = result["freeze"]
    assert entry["auroc"] == pytest.approx(1.0)
    assert entry["auroc_distance_matched"] == pytest.approx(1.0)
    assert entry["auroc_valid_action"] == pytest.approx(0.5)

    mutated = dict(entry)
    mutated["auroc_valid_action"] = 0.75
    assert mutated["auroc"] == entry["auroc"]
    with pytest.raises(AssertionError, match="0.75"):
        assert mutated["auroc_valid_action"] == pytest.approx(0.5)


def test_global_distance_matched_uses_uneven_count_weights() -> None:
    """The scalar is the weighted mean with one weight per retained stratum."""
    real = np.zeros(6, dtype=np.float32)
    violated = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    real_distance = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    violated_distance = np.array([0.0, 0.0, 0.9, 0.9, 0.9, 0.9], dtype=np.float32)

    result = measure(
        surprise_real=real,
        window_episodes=np.arange(6),
        n_resamples=10,
        params=_global_params(("teleport",)),
        n_bins=2,
        min_per_bin=2,
        **_global_arrays(
            "teleport",
            surprise=violated,
            real_distance=real_distance,
            violated_distance=violated_distance,
            valid_action=real,
        ),
    )

    entry = result["teleport"]
    # First stratum: 3 real / 2 violated, AUROC 1. Second: 3 real / 4 violated, AUROC 0.5.
    assert entry["auroc_distance_matched"] == pytest.approx((2 * 1.0 + 3 * 0.5) / 5)
    assert [item["weight"] for item in entry["distance_matched"]["retained_bins"]] == [2, 3]
    assert entry["distance_matched"]["coverage"]["real"] == pytest.approx(1.0)
    assert entry["distance_matched"]["coverage"]["violated"] == pytest.approx(1.0)


def test_global_distance_matched_is_half_when_surprise_depends_only_on_distance() -> None:
    distance = np.repeat(np.array([0.0, 1.0], dtype=np.float32), 30)
    surprise_real = distance.copy()
    surprise_violated = distance.copy()
    arrays = _global_arrays(
        "teleport",
        surprise=surprise_violated,
        real_distance=distance,
        violated_distance=distance,
        valid_action=surprise_real,
    )

    result = measure(
        surprise_real=surprise_real,
        window_episodes=np.arange(distance.size),
        n_resamples=2,
        params=_global_params(("teleport",)),
        **arrays,
    )

    entry = result["teleport"]
    assert entry["auroc_distance_matched"] == pytest.approx(0.5)
    assert entry["distance_matched"]["status"] == "available"


def test_global_distance_matched_is_one_for_an_extra_within_stratum_effect() -> None:
    distance = np.repeat(np.array([0.0, 1.0], dtype=np.float32), 30)
    surprise_real = distance.copy()
    surprise_violated = distance + 1.0
    arrays = _global_arrays(
        "teleport",
        surprise=surprise_violated,
        real_distance=distance,
        violated_distance=distance,
        valid_action=surprise_real,
    )

    result = measure(
        surprise_real=surprise_real,
        window_episodes=np.arange(distance.size),
        n_resamples=2,
        params=_global_params(("teleport",)),
        **arrays,
    )

    assert result["teleport"]["auroc_distance_matched"] == pytest.approx(1.0)


def test_global_distance_matched_is_unavailable_for_disjoint_support() -> None:
    real_distance = np.arange(4, dtype=np.float32)
    violated_distance = real_distance + 10.0
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=real_distance,
        violated_distance=violated_distance,
        valid_action=np.ones(4, dtype=np.float32),
    )

    result = measure(
        surprise_real=np.ones(4, dtype=np.float32),
        window_episodes=np.arange(4),
        n_resamples=2,
        params=_global_params(("teleport",)),
        min_per_bin=2,
        **arrays,
    )

    entry = result["teleport"]
    assert entry["auroc_distance_matched"] is None
    assert entry["distance_matched"]["status"] == "unavailable"
    assert entry["distance_matched"]["reason"]
    assert entry["distance_matched"]["excluded"]["violated"] == 4
    diagnostics = entry["distance_matched"]
    assert diagnostics["counts"]["before_support"] == {"real": 4, "violated": 4}
    assert diagnostics["counts"]["after_distance_support"] == {"real": 4, "violated": 0}
    assert diagnostics["counts"]["after_support"] == {"real": 0, "violated": 0}
    assert diagnostics["excluded"] == {
        "real": 0,
        "violated": 4,
        "violated_outside_real_support": 4,
    }
    assert diagnostics["coverage"]["retained_real"] == 0
    assert diagnostics["coverage"]["retained_violated"] == 0


def test_global_distance_matched_counts_mixed_outside_and_inside_rows() -> None:
    real_distance = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    violated_distance = np.array([0.0, 0.0, 1.0, 10.0], dtype=np.float32)
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=real_distance,
        violated_distance=violated_distance,
        valid_action=np.ones(4, dtype=np.float32),
    )

    result = measure(
        surprise_real=np.ones(4, dtype=np.float32),
        window_episodes=np.arange(4),
        n_resamples=2,
        params=_global_params(("teleport",)),
        n_bins=2,
        min_per_bin=2,
        **arrays,
    )

    diagnostics = result["teleport"]["distance_matched"]
    assert diagnostics["counts"]["real"] == [2, 2]
    assert diagnostics["counts"]["violated"] == [2, 1]
    assert diagnostics["counts"]["before_support"] == {"real": 4, "violated": 4}
    assert diagnostics["counts"]["after_distance_support"] == {"real": 4, "violated": 3}
    assert diagnostics["counts"]["after_support"] == {"real": 2, "violated": 2}
    assert diagnostics["excluded"]["real"] == 0
    assert diagnostics["excluded"]["violated"] == 1
    assert diagnostics["coverage"]["retained_real"] == 2
    assert diagnostics["coverage"]["retained_violated"] == 2
    assert result["teleport"]["auroc_distance_matched"] == pytest.approx(0.5)


def test_global_distance_matched_distinguishes_minimum_count_loss_from_range_exclusion() -> None:
    real_distance = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    violated_distance = real_distance.copy()
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=real_distance,
        violated_distance=violated_distance,
        valid_action=np.ones(4, dtype=np.float32),
    )

    result = measure(
        surprise_real=np.ones(4, dtype=np.float32),
        window_episodes=np.arange(4),
        n_resamples=2,
        params=_global_params(("teleport",)),
        n_bins=2,
        min_per_bin=3,
        **arrays,
    )

    entry = result["teleport"]
    diagnostics = entry["distance_matched"]
    assert entry["auroc_distance_matched"] is None
    assert diagnostics["status"] == "unavailable"
    assert diagnostics["reason"]
    assert diagnostics["counts"]["before_support"] == {"real": 4, "violated": 4}
    assert diagnostics["counts"]["after_distance_support"] == {"real": 4, "violated": 4}
    assert diagnostics["counts"]["after_support"] == {"real": 0, "violated": 0}
    assert diagnostics["excluded"] == {
        "real": 0,
        "violated": 0,
        "violated_outside_real_support": 0,
    }


def test_global_constant_distance_accepts_only_exactly_equal_violated_rows() -> None:
    real_distance = np.full(4, 3.0, dtype=np.float32)
    violated_distance = np.array([3.0, 3.0, 3.0, 3.1], dtype=np.float32)
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=real_distance,
        violated_distance=violated_distance,
        valid_action=np.ones(4, dtype=np.float32),
    )

    result = measure(
        surprise_real=np.ones(4, dtype=np.float32),
        window_episodes=np.arange(4),
        n_resamples=2,
        params=_global_params(("teleport",)),
        min_per_bin=2,
        **arrays,
    )

    diagnostics = result["teleport"]["distance_matched"]
    assert result["teleport"]["auroc_distance_matched"] == pytest.approx(0.5)
    assert diagnostics["excluded"]["violated"] == 1
    assert diagnostics["coverage"]["violated"] == pytest.approx(0.75)


def test_global_quantile_duplicate_edges_collapse_and_include_final_edge() -> None:
    # With only two nonzero values, all interior quantiles are exactly zero and collapse.
    real_distance = np.concatenate([np.zeros(58, dtype=np.float32), np.ones(2, dtype=np.float32)])
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(60, dtype=np.float32),
        real_distance=real_distance,
        violated_distance=real_distance,
        valid_action=np.ones(60, dtype=np.float32),
    )

    result = measure(
        surprise_real=np.ones(60, dtype=np.float32),
        window_episodes=np.arange(60),
        n_resamples=2,
        params=_global_params(("teleport",)),
        **arrays,
    )

    diagnostics = result["teleport"]["distance_matched"]
    assert diagnostics["edges"] == [0.0, 1.0]
    assert len(diagnostics["retained_bins"]) == 1
    assert diagnostics["retained_bins"][0]["n_real"] == 60
    assert diagnostics["retained_bins"][0]["n_violated"] == 60


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_bins": True}, "n_bins must be a positive integer"),
        ({"n_bins": 2.0}, "n_bins must be a positive integer"),
        ({"min_per_bin": 0}, "min_per_bin must be a positive integer"),
    ],
)
def test_global_distance_matched_rejects_invalid_positive_integer_parameters(
    kwargs: dict[str, Any], message: str
) -> None:
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=np.arange(4, dtype=np.float32),
        violated_distance=np.arange(4, dtype=np.float32),
        valid_action=np.ones(4, dtype=np.float32),
    )
    with pytest.raises(ValueError, match=message):
        measure(
            surprise_real=np.ones(4, dtype=np.float32),
            window_episodes=np.arange(4),
            n_resamples=2,
            params=_global_params(("teleport",)),
            **kwargs,
            **arrays,
        )


def test_measure_rejects_nonfinite_or_misaligned_global_arrays() -> None:
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=np.arange(4, dtype=np.float32),
        violated_distance=np.arange(4, dtype=np.float32),
        valid_action=np.ones(4, dtype=np.float32),
    )
    arrays["transition_distance_latent_teleport"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        measure(
            surprise_real=np.ones(4, dtype=np.float32),
            window_episodes=np.arange(4),
            n_resamples=2,
            params=_global_params(("teleport",)),
            **arrays,
        )

    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(3, dtype=np.float32),
        real_distance=np.arange(3, dtype=np.float32),
        violated_distance=np.arange(3, dtype=np.float32),
        valid_action=np.ones(3, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="row-aligned"):
        measure(
            surprise_real=np.ones(4, dtype=np.float32),
            window_episodes=np.arange(4),
            n_resamples=2,
            params=_global_params(("teleport",)),
            **arrays,
        )


def test_measure_keeps_point_auroc_but_marks_ci_unavailable_for_one_episode() -> None:
    surprise_real = np.zeros(4, dtype=np.float32)
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=np.zeros(4, dtype=np.float32),
        violated_distance=np.zeros(4, dtype=np.float32),
        valid_action=surprise_real,
    )

    result = measure(
        surprise_real=surprise_real,
        window_episodes=np.zeros(4, dtype=np.int64),
        n_resamples=20,
        params=_global_params(("teleport",)),
        min_per_bin=2,
        **arrays,
    )

    entry = result["teleport"]
    assert entry["auroc"] == pytest.approx(1.0)
    assert entry["auroc_ci"] is None
    assert entry["uncertainty"] == {
        "status": "unavailable",
        "reason": "fewer than two recipient episodes",
    }


def test_measure_does_not_drop_an_invalid_bootstrap_replicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    surprise_real = np.zeros(4, dtype=np.float32)
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=np.zeros(4, dtype=np.float32),
        violated_distance=np.zeros(4, dtype=np.float32),
        valid_action=surprise_real,
    )
    original_auroc = measure_module._auroc
    calls = 0

    def invalid_second_call(real: np.ndarray, other: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return float("nan") if calls == 2 else original_auroc(real, other)

    monkeypatch.setattr(measure_module, "_auroc", invalid_second_call)
    result = measure(
        surprise_real=surprise_real,
        window_episodes=np.array([0, 0, 1, 1]),
        n_resamples=4,
        params=_global_params(("teleport",)),
        min_per_bin=2,
        **arrays,
    )

    entry = result["teleport"]
    assert entry["auroc"] == pytest.approx(1.0)
    assert entry["auroc_ci"] is None
    assert entry["uncertainty"] == {
        "status": "unavailable",
        "reason": "a clustered bootstrap replicate is non-finite",
    }


def test_report_exposes_protocol_matching_status_and_coverage() -> None:
    arrays = _global_arrays(
        "teleport",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=np.zeros(4, dtype=np.float32),
        violated_distance=np.full(4, 10.0, dtype=np.float32),
        valid_action=np.ones(4, dtype=np.float32),
    )
    result = measure(
        surprise_real=np.ones(4, dtype=np.float32),
        window_episodes=np.arange(4),
        n_resamples=2,
        params=_global_params(("teleport",)),
        min_per_bin=2,
        **arrays,
    )

    rendered = report(result)
    assert "protocol\tglobal-v2" in rendered
    assert "teleport\t0.500\t" in rendered
    assert "unavailable" in rendered
    assert "0.000/0.000" in rendered


def test_measure_places_protocol_inside_each_violation_and_no_top_level_scalar() -> None:
    surprise_real = np.zeros(4, dtype=np.float32)
    arrays = _global_arrays(
        "freeze",
        surprise=np.ones(4, dtype=np.float32),
        real_distance=np.zeros(4, dtype=np.float32),
        violated_distance=np.zeros(4, dtype=np.float32),
        valid_action=surprise_real,
    )

    result = measure(
        surprise_real=surprise_real,
        window_episodes=np.arange(4),
        n_resamples=2,
        params=_global_params(("freeze",)),
        min_per_bin=2,
        **arrays,
    )

    assert "protocol" not in result
    assert result["freeze"]["protocol"] == "global-v2"


def test_report_derives_common_protocol_rejects_contradictions_and_keeps_untagged_unknown() -> None:
    tagged = {
        "freeze": {"protocol": "global-v2", "auroc": 0.5, "n": 1},
        "teleport": {"protocol": "global-v2", "auroc": 0.6, "n": 1},
    }
    assert "protocol\tglobal-v2" in report(tagged)

    with pytest.raises(ValueError, match="contradictory"):
        report(
            {
                "freeze": {"protocol": "global-v2", "auroc": 0.5},
                "teleport": {"protocol": "legacy-batch-v1", "auroc": 0.6},
            }
        )

    assert "protocol\tunknown" in report({"freeze": {"auroc": 0.5}})


def test_report_rejects_mixed_tagged_and_untagged_violation_entries() -> None:
    with pytest.raises(ValueError, match="mixed.*tagged.*untagged"):
        report(
            {
                "freeze": {"protocol": "global-v2", "auroc": 0.5},
                "teleport": {"auroc": 0.6},
            }
        )


def test_internal_voe_controls_require_their_actual_arguments() -> None:
    with pytest.raises(TypeError):
        distance_matched()
    with pytest.raises(TypeError):
        valid_action()
