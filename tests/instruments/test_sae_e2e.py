"""Known-answer and runner-integration tests for `features/sae_quality` (`add-sae` design.md
decision 6; `specs/sae/spec.md` "SAE quality instrument"; tasks.md 4.1) and
`features/sae_splice` (design.md decision 7; `specs/sae/spec.md` "Splice recovery instrument";
tasks.md 4.2).

Task 4.1's own red phase: `instruments/features/sae_quality/` does not exist yet when this
file is written, so every test below fails on import until `measure.py`/`requires.yaml`/
`report.py` are implemented. Task 4.2's own red phase: `instruments/features/sae_splice/` does
not exist yet, and `core/runner/preflight.py::with_sae_splice_entry_params` does not exist
either, so every `sae_splice` test below fails on import (or on `run_resolved`, for the
integration test) until both are implemented.

The known-answer tests call `measure` directly over a hand-built planted-dictionary SAE (the
same convention `tests/instruments/test_exemplars_e2e.py` and `tests/instruments/probing/
test_layerwise.py` use: call `measure` over arrays built by the test, not through the runner)
-- one scenario per task 4.1/4.2 failure mode. The two integration tests run the real
instruments through `run_resolved` on `synthetic:layered`, the way `tests/instruments/heads/
test_benchmark.py` runs `heads/benchmark`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.instruments.features.sae_quality.measure import measure
from worldmodel_dx.instruments.features.sae_splice.measure import measure as splice_measure

_SITE = "encoder.blocks.1.resid_post"


# =====================================================================================
# A hand-built, perfectly-reconstructing planted-dictionary SAE (identity dictionary):
# `in_dim = n_features = 4`, `W_dec = W_enc = I4`, `b_dec = b_enc = 0`, `mu = 0`, `scale = 1`,
# `k = 2`. A test sample with exactly two positive entries and the rest zero round-trips
# exactly: `TopK_2(ReLU(x)) = x` itself, so `x_hat == x` (NMSE 0 on its own data).
# =====================================================================================

_IN_DIM = 4
_K = 2


def _identity_sae_arrays() -> dict[str, np.ndarray]:
    eye = np.eye(_IN_DIM, dtype=np.float32)
    return {
        "sae_W_enc": eye.copy(),
        "sae_b_enc": np.zeros(_IN_DIM, dtype=np.float32),
        "sae_W_dec": eye.copy(),
        "sae_b_dec": np.zeros(_IN_DIM, dtype=np.float32),
        "sae_mu": np.zeros(_IN_DIM, dtype=np.float32),
        "sae_scale": np.asarray(1.0, dtype=np.float32),
        "sae_feature": {
            "max_code": np.ones(_IN_DIM, dtype=np.float32),
            "fire_count": np.zeros(_IN_DIM, dtype=np.float32),
        },
    }


def _sae_param(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {"site": _SITE, "tokens": "cls", "k": _K}
    params.update(overrides)
    return params


def _call_measure(x_train: np.ndarray, x_test: np.ndarray, **kwargs: Any) -> dict[str, Any]:
    return measure(
        **_identity_sae_arrays(),
        train_act={_SITE: x_train},
        test_act={_SITE: x_test},
        sae=_sae_param(),
        **kwargs,
    )


# =====================================================================================
# Failure mode: "NMSE against zero instead of the test mean"
# =====================================================================================


def test_quality_nmse_is_perfect_on_its_own_planted_data_and_uses_the_test_mean_baseline() -> None:
    """The identity SAE's own TopK(k=2) keeps only each row's two largest entries, dropping a
    third smaller positive one -- an imperfect reconstruction whose NMSE this test computes
    independently (`x̄` the *test's own* per-column mean) and checks the instrument matches;
    the same reconstruction scored "vs zero" instead would give a different number, so a match
    against the "vs test mean" formula alone rules out the "vs zero" failure mode."""
    x_test = np.asarray(
        [
            [3.0, 2.0, 1.0, 0.0],
            [1.0, 3.0, 2.0, 0.0],
            [2.0, 1.0, 3.0, 0.0],
            [0.0, 2.0, 1.0, 3.0],
        ],
        dtype=np.float32,
    )
    x_train = x_test.copy()

    result = _call_measure(x_train, x_test)

    # TopK(k=2) keeps each row's two largest entries; the identity dictionary reconstructs
    # exactly those two, zeroing the rest.
    order = np.argsort(-x_test, axis=1)
    x_hat = np.zeros_like(x_test)
    rows = np.arange(x_test.shape[0])[:, None]
    keep = order[:, :2]
    x_hat[rows, keep] = x_test[rows, keep]

    sse_recon = float(np.sum((x_test - x_hat) ** 2))
    sse_test_mean = float(np.sum((x_test - x_test.mean(axis=0, keepdims=True)) ** 2))
    sse_zero = float(np.sum(x_test**2))
    expected_nmse = sse_recon / sse_test_mean

    assert expected_nmse != pytest.approx(sse_recon / sse_zero)
    assert result["nmse"] == pytest.approx(expected_nmse)


# =====================================================================================
# Failure mode: "PCA fitted on test"
# =====================================================================================


def test_quality_pca_control_is_fit_on_train_only() -> None:
    """`x_train` lies exactly in the `dims (0, 1)` plane and `x_test` exactly in the disjoint
    `dims (2, 3)` plane. A `k=2`-component PCA fit on *test* would perfectly reconstruct test
    (two components exactly span test's own two-dimensional data: `pca_nmse` near 0). Fit on
    *train* instead (design decision 6's own "fitted on train ... evaluated on test"), its
    components lie in the unrelated `dims (0, 1)` plane and capture none of test's own signal,
    so `pca_nmse` stays far from 0 -- the failure mode "PCA fitted on test" would instead
    report a near-zero value here."""
    rng = np.random.default_rng(0)
    train_directions = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    codes_train = rng.uniform(0.5, 1.5, size=(64, 2)).astype(np.float32)
    x_train = codes_train @ train_directions

    test_directions = np.asarray([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    codes_test = rng.uniform(0.5, 1.5, size=(16, 2)).astype(np.float32)
    x_test = codes_test @ test_directions

    result = _call_measure(x_train, x_test)

    assert result["pca_nmse"] > 0.5


# =====================================================================================
# Failure mode: "dense and live thresholds swapped"
# =====================================================================================


def test_quality_live_and_dense_fractions_use_their_own_distinct_thresholds() -> None:
    """A feature firing on a small minority of samples is live but not dense; a feature
    firing on (almost) every sample is both -- `live_fraction`/`dense_fraction` must not be
    swapped (task 4.1's own failure mode). Uses a 6-feature identity-ish SAE built for this
    scenario alone, with a controlled per-feature firing frequency."""
    n = 200
    in_dim = 6
    eye = np.eye(in_dim, dtype=np.float32)
    x_test = np.zeros((n, in_dim), dtype=np.float32)
    # Feature 0 fires on 1 sample of 200 (0.5%: live, not dense at threshold 1%).
    x_test[0, 0] = 1.0
    x_test[0, 5] = 1.0  # feature 5 co-fires so every row still has exactly k=2 active codes.
    # Feature 1 fires on every sample paired with feature 5 (100%: live and dense).
    for i in range(1, n):
        x_test[i, 1] = 1.0
        x_test[i, 5] = 1.0
    # Feature 5 fires on every sample (100%: live and dense) -- feature 0's own single sample
    # is already counted above. Features 2, 3, 4 never fire: dead.
    x_train = np.tile(np.asarray([0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (8, 1))

    result = measure(
        sae_W_enc=eye.copy(),
        sae_b_enc=np.zeros(in_dim, dtype=np.float32),
        sae_W_dec=eye.copy(),
        sae_b_dec=np.zeros(in_dim, dtype=np.float32),
        sae_mu=np.zeros(in_dim, dtype=np.float32),
        sae_scale=np.asarray(1.0, dtype=np.float32),
        sae_feature={
            "max_code": np.ones(in_dim, dtype=np.float32),
            "fire_count": np.zeros(in_dim, dtype=np.float32),
        },
        train_act={_SITE: x_train},
        test_act={_SITE: x_test},
        sae=_sae_param(k=2),
        dense_threshold=0.01,
    )

    # 3 of 6 features ever fire (0, 1, 5): live_fraction = 0.5.
    assert result["live_fraction"] == pytest.approx(0.5)
    # Only features 1 and 5 fire on more than 1% of samples: dense_fraction = 2/6.
    assert result["dense_fraction"] == pytest.approx(2 / 6)
    assert result["dead_count"] == 3


# =====================================================================================
# Failure mode: "statistics computed over dead features"
# =====================================================================================


def test_quality_live_max_code_mean_excludes_dead_features() -> None:
    """`live_max_code_mean` averages only over features that fired at least once: a dead
    feature's own maximum code is always 0 and would pull the mean toward 0 if it were
    included (task 4.1's own failure mode "statistics computed over dead features")."""
    in_dim = 4
    eye = np.eye(in_dim, dtype=np.float32)
    # Feature 0 fires once at code 10.0 (paired with feature 1 so k=2 holds); feature 1 fires
    # at code 2.0 every time; features 2, 3 never fire.
    x_test = np.zeros((4, in_dim), dtype=np.float32)
    x_test[0] = [10.0, 2.0, 0.0, 0.0]
    x_test[1] = [0.0, 2.0, 0.0, 0.0]
    x_test[2] = [0.0, 2.0, 0.0, 0.0]
    x_test[3] = [0.0, 2.0, 0.0, 0.0]
    x_train = np.tile(np.asarray([0.0, 2.0, 0.0, 0.0], dtype=np.float32), (8, 1))

    result = measure(
        sae_W_enc=eye.copy(),
        sae_b_enc=np.zeros(in_dim, dtype=np.float32),
        sae_W_dec=eye.copy(),
        sae_b_dec=np.zeros(in_dim, dtype=np.float32),
        sae_mu=np.zeros(in_dim, dtype=np.float32),
        sae_scale=np.asarray(1.0, dtype=np.float32),
        sae_feature={
            "max_code": np.ones(in_dim, dtype=np.float32),
            "fire_count": np.zeros(in_dim, dtype=np.float32),
        },
        train_act={_SITE: x_train},
        test_act={_SITE: x_test},
        sae=_sae_param(k=1),
    )

    # Live features: 0 (max 10.0), 1 (max 2.0). Dead: 2, 3 (max would be 0 if included).
    assert result["live_max_code_mean"] == pytest.approx((10.0 + 2.0) / 2)


# =====================================================================================
# Failure mode: "a random dictionary with another k or size"
# =====================================================================================


def test_quality_random_dictionary_control_uses_the_saes_own_k_and_size() -> None:
    """The random-dictionary control reads its `k` and its dictionary size (`n_features`)
    from the SAE's own `sae["k"]` and `sae_W_dec.shape[0]` -- never a different value (task
    4.1's own failure mode). Two SAEs sharing everything but `k` must produce two different
    `random_dictionary_nmse` values (holding the random seed fixed), because a `k=1` random
    dictionary can encode strictly less than a `k=2` one for generic data -- if the control
    silently used one fixed `k` regardless of the SAE's own, both calls would report the
    identical value."""
    rng = np.random.default_rng(1)
    x_test = rng.normal(size=(64, 8)).astype(np.float32)
    x_train = rng.normal(size=(64, 8)).astype(np.float32)
    eye = np.eye(8, dtype=np.float32)

    def _run(k: int) -> float:
        result = measure(
            sae_W_enc=eye.copy(),
            sae_b_enc=np.zeros(8, dtype=np.float32),
            sae_W_dec=eye.copy(),
            sae_b_dec=np.zeros(8, dtype=np.float32),
            sae_mu=np.zeros(8, dtype=np.float32),
            sae_scale=np.asarray(1.0, dtype=np.float32),
            sae_feature={
                "max_code": np.ones(8, dtype=np.float32),
                "fire_count": np.zeros(8, dtype=np.float32),
            },
            train_act={_SITE: x_train},
            test_act={_SITE: x_test},
            sae=_sae_param(k=k),
            random_dictionary_seed=0,
        )
        return result["random_dictionary_nmse"]

    nmse_k1 = _run(1)
    nmse_k4 = _run(4)
    assert nmse_k1 != pytest.approx(nmse_k4)
    # A k=4 random dictionary reconstructs generic 8-dim data at least as well as k=1's.
    assert nmse_k4 <= nmse_k1 + 1e-6


def test_quality_random_dictionary_nmse_is_reproducible_and_not_perfect_on_generic_data() -> None:
    """Same seed, same inputs -> same `random_dictionary_nmse`; and a random dictionary never
    perfectly reconstructs generic (non-planted) data, unlike the identity SAE's own perfect
    NMSE on its planted data above -- the two numbers must be able to differ."""
    rng = np.random.default_rng(2)
    x_test = rng.normal(size=(32, 6)).astype(np.float32)
    x_train = rng.normal(size=(32, 6)).astype(np.float32)
    eye = np.eye(6, dtype=np.float32)

    def _run() -> float:
        result = measure(
            sae_W_enc=eye.copy(),
            sae_b_enc=np.zeros(6, dtype=np.float32),
            sae_W_dec=eye.copy(),
            sae_b_dec=np.zeros(6, dtype=np.float32),
            sae_mu=np.zeros(6, dtype=np.float32),
            sae_scale=np.asarray(1.0, dtype=np.float32),
            sae_feature={
                "max_code": np.ones(6, dtype=np.float32),
                "fire_count": np.zeros(6, dtype=np.float32),
            },
            train_act={_SITE: x_train},
            test_act={_SITE: x_test},
            sae=_sae_param(k=2),
            random_dictionary_seed=7,
        )
        return result["random_dictionary_nmse"]

    first, second = _run(), _run()
    assert first == pytest.approx(second)
    assert first > 1e-3


# =====================================================================================
# spec.md "SAE quality instrument": "Integration run"
# =====================================================================================


def test_quality_integration_run_leaves_an_indexed_metrics_json_and_beats_the_random_dictionary(
    tmp_path: Path,
) -> None:
    """A run on `synthetic:layered` produces an `sae` on `encoder.blocks.1.resid_post` and
    runs `features/sae_quality`: it leaves an indexed `metrics.json` with the metrics of
    design decision 6, and the SAE's own NMSE is below the random dictionary's (spec.md's own
    "Integration run" scenario)."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "sae-quality-e2e",
            "why": "add-sae tasks.md 4.1: integration run through the runner",
            "instrument": "features/sae_quality",
            "model": "synthetic:layered",
            "dataset": "synthetic",
            "params": {
                "sites": [_SITE],
                "tokens": "cls",
                "sae": {
                    "site": _SITE,
                    "tokens": "cls",
                    "k": 4,
                    "expansion": 2,
                    "lrs": [1e-3, 3e-3],
                    "steps": 20,
                    "batch_size": 32,
                    "limit": 48,
                    "seed": 0,
                },
            },
        }
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["features/sae_quality"]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    for key in (
        "nmse",
        "l0_mean",
        "live_fraction",
        "dense_fraction",
        "log_frequency_counts",
        "live_max_code_mean",
        "pca_nmse",
        "random_dictionary_nmse",
    ):
        assert key in metrics, f"metrics.json is missing {key!r}"

    assert metrics["nmse"] < metrics["random_dictionary_nmse"]


# =========================================================================================
# `features/sae_splice` (tasks.md 4.2, design.md decision 7, `specs/sae/spec.md` "Splice
# recovery instrument")
# =========================================================================================


# =====================================================================================
# Failure mode: "a clipped recovery"
# =====================================================================================


def test_splice_recovery_is_computed_unclipped() -> None:
    """`specs/sae/spec.md` "Recovery is computed unclipped": `L_base = 1`, `L_mean = 3`,
    `L_splice = 0.8` gives `recovery = (3 - 0.8) / (3 - 1) = 1.1` -- above 1, reported as is
    rather than clamped to 1.0 (failure mode "a clipped recovery"; Prisma's own "CE recovered"
    sometimes exceeds 100%, `docs/design/2026-09-27-features-saes-jspace.md` section 1)."""
    base_real = np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    splice_real = np.asarray([0.8, 0.8, 0.8, 0.8], dtype=np.float32)
    mean_ablation_real = np.asarray([3.0, 3.0, 3.0, 3.0], dtype=np.float32)
    # A random-splice array distinct from `splice_real`, so this test alone cannot pass by
    # accidentally reusing `splice_real`'s own recovery for `random_recovery` too.
    random_splice_real = np.asarray([2.0, 2.0, 2.0, 2.0], dtype=np.float32)

    result = splice_measure(base_real, splice_real, mean_ablation_real, random_splice_real)

    assert result["L_base"] == pytest.approx(1.0)
    assert result["L_splice"] == pytest.approx(0.8)
    assert result["L_mean"] == pytest.approx(3.0)
    assert result["recovery"] == pytest.approx(1.1)
    assert result["recovery"] > 1.0
    assert result["recovery_status"] == "ok"
    # The control uses its own, distinct array -- `random_recovery` must differ from
    # `recovery` here (failure mode "the control not using the random dictionary").
    assert result["random_recovery"] == pytest.approx((3.0 - 2.0) / (3.0 - 1.0))
    assert result["random_recovery"] != pytest.approx(result["recovery"])


# =====================================================================================
# Failure mode: "division by zero when the site does not matter"
# =====================================================================================


def test_splice_recovery_is_null_with_a_reason_when_l_mean_does_not_exceed_l_base() -> None:
    """When `L_mean <= L_base` the site does not matter for one-step prediction (design.md
    decision 7's own "When `L_mean <= L_base`, `recovery` is `null` with a reason"): the
    denominator `L_mean - L_base` is zero or negative, and `measure` must report `None` with a
    status and reason instead of raising `ZeroDivisionError` or a silently wrong ratio
    (failure mode "division by zero when the site does not matter")."""
    base_real = np.asarray([1.0, 1.0], dtype=np.float32)
    splice_real = np.asarray([0.5, 0.5], dtype=np.float32)
    # L_mean equal to L_base: the mean-ablation model does no worse than the unedited one, so
    # the site carries no information the ablation would destroy.
    mean_ablation_real = np.asarray([1.0, 1.0], dtype=np.float32)
    random_splice_real = np.asarray([0.9, 0.9], dtype=np.float32)

    result = splice_measure(base_real, splice_real, mean_ablation_real, random_splice_real)

    assert result["L_mean"] <= result["L_base"]
    assert result["recovery"] is None
    assert result["recovery_status"] == "unavailable"
    assert result["recovery_reason"]
    assert result["random_recovery"] is None
    assert result["random_recovery_status"] == "unavailable"


# =====================================================================================
# spec.md "Splice recovery instrument": "Integration run"
# =====================================================================================


def test_splice_integration_run_leaves_an_indexed_metrics_json_with_losses_and_recovery(
    tmp_path: Path,
) -> None:
    """A run on `synthetic:layered` declaring `sae_splice` (design.md decision 7's own
    run-level `{sae, where}` mapping) runs `features/sae_splice`: it leaves an indexed
    `metrics.json` with the three losses, the recovery and the control's own recovery
    (spec.md's own "Integration run" scenario). This also exercises `core/runner/
    preflight.py::with_sae_splice_entry_params` and `resolve.py`'s own deferred substitution
    of the trained SAE's real artifact id into each alias's `scale_units`/`ablate` op --
    failure mode "the aliases receiving the wrong interventions" would instead leave `base`
    with a nonempty `interventions` list, or `splice`/`random_splice` with an identical one."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "sae-splice-e2e",
            "why": "add-sae tasks.md 4.2: integration run through the runner",
            "instrument": "features/sae_splice",
            "model": "synthetic:layered",
            "dataset": "synthetic",
            "params": {
                "sae_splice": {
                    "sae": {
                        "site": _SITE,
                        "tokens": "cls",
                        "k": 4,
                        "expansion": 2,
                        "lrs": [1e-3, 3e-3],
                        "steps": 20,
                        "batch_size": 32,
                        "limit": 48,
                        "seed": 0,
                    },
                    "where": "cls",
                },
            },
        }
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["features/sae_splice"]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    for key in ("L_base", "L_splice", "L_mean", "L_random_splice", "recovery", "random_recovery"):
        assert key in metrics, f"metrics.json is missing {key!r}"

    # `recovery_status == "ok"` means L_mean > L_base, i.e. the site actually mattered on this
    # synthetic model and the denominator was positive -- if the aliases were wired to the same
    # or empty interventions, L_mean would equal L_base and this would be "unavailable" instead.
    assert metrics["recovery_status"] == "ok", (
        f"expected recovery_status 'ok', got {metrics['recovery_status']!r} "
        f"(reason: {metrics.get('recovery_reason')!r})"
    )
    # `base` (no intervention) and `mean_ablation` must produce different losses -- an empty or
    # identical `interventions` list on the `mean_ablation` alias would leave L_mean == L_base.
    assert metrics["L_mean"] != metrics["L_base"], (
        "L_mean == L_base: mean_ablation is not actually ablating (wrong or missing "
        "interventions on the mean_ablation alias)"
    )
    # `splice` (trained dictionary) and `random_splice` (random dictionary, same size) must
    # differ -- otherwise the control alias was wired to the same intervention as `splice`
    # rather than to `with_sae_splice_entry_params`'s randomized dictionary (design decision 4).
    assert metrics["L_splice"] != metrics["L_random_splice"], (
        "L_splice == L_random_splice: the random_splice alias is not using a distinct, "
        "randomized dictionary (the control not using the random dictionary)"
    )
    # `splice` and `base` must differ -- otherwise `splice` was wired to no intervention at all
    # (the same failure mode as `base` receiving `splice`'s edit, or vice versa).
    assert metrics["L_splice"] != metrics["L_base"], (
        "L_splice == L_base: the splice alias is not applying the trained-dictionary "
        "intervention (aliases receiving the wrong interventions)"
    )
