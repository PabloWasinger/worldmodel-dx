"""The free-running rollout primitive: golden values (design "Contracts": rollouts.py;
decision 5; spec.md "Rollout primitive" scenario "Golden bookkeeping").

Ported from `tests/test_rollout_embeddings.py` at `2e5abcb`
(`jepa_interp.analysis.checkpoint.compute_rollout_embeddings`) to
`rollout_latents(model, latents, actions, *, history, max_horizon)`. Two things changed at
the port, both required by the new model protocol (`core/model/protocol.py::Predicts`):

- The fake `LinearShiftModel.predict` now takes a full `(B, history, D)` window and a full
  `(B, history, A)` action window and returns only the next latent, `(B, 1, D)` -- the
  `Predicts` contract -- instead of returning the whole window and leaving the caller to
  slice `[:, -1]`. The arithmetic is unchanged (`latent_history * 0.9 + actions.sum(-1,
  keepdim=True) * 0.1`); since it never mixes across time, slicing to the last step before or
  after applying it gives the same numbers, so the golden values below are untouched.
- The origin's `compute_rollout_errors` (the on-device MSE reduction, pinned by
  `test_compute_rollout_errors_reduces_on_device_before_moving_to_cpu` against a measured
  ~1e-7 MPS divergence) has no equivalent here: reductions are an instrument's job, not a
  producer's (design decision 9), so `rollout_latents` returns the raw per-horizon latents,
  unreduced, on whatever device its inputs were on. The golden error values are still checked
  below (`test_rollout_latents_matches_pre_refactor_golden_error_values`, computed inline from
  `rollout_latents`'s own output), and the device pin becomes a test that `rollout_latents`
  itself never moves its inputs to another device
  (`test_rollout_latents_returns_tensors_on_the_input_device`).

`rollout_latents` still raises `NotImplementedError` (task 1.1's skeleton); this file is task
3.1's red phase, made green by task 3.2.
"""

from __future__ import annotations

import pytest
import torch

from worldmodel_dx.core.artifacts.rollouts import rollout_latents


class LinearShiftModel:
    """Deterministic stand-in for a JEPA predictor.

    Real models are stochastic to build and slow to run; the rollout logic under test is pure
    bookkeeping (which window slides where, which target each horizon compares against), so a
    closed-form predictor exercises it exactly while keeping the golden values reproducible.
    """

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """`(B, history, D)` latents and `(B, history, A)` actions -> `(B, 1, D)`
        (`Predicts` contract): the origin's elementwise, time-independent arithmetic, sliced
        to the last step instead of the caller slicing the whole-window result."""
        return (latent_history * 0.9 + actions.sum(dim=-1, keepdim=True) * 0.1)[:, -1:]


def rollout_fixture() -> tuple[LinearShiftModel, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    latents = torch.randn(3, 8, 4, generator=generator)
    actions = torch.randn(3, 8, 2, generator=generator)
    return LinearShiftModel(), latents, actions


GOLDEN_ROLLOUT_ERRORS: dict[int, dict[str, list[float]]] = {
    1: {
        "real": [2.3670258522, 1.8172101974, 0.9230018258],
        "copy_last": [1.7980998755, 1.6869390011, 1.2266492844],
    },
    2: {
        "real": [0.7253531218, 0.5106178522, 0.6078038216],
        "copy_last": [0.8187646866, 0.5392635465, 1.0669924021],
    },
    3: {
        "real": [1.1017099619, 0.4021180272, 1.3178932667],
        "copy_last": [0.7565495372, 0.5782365799, 2.2933709621],
    },
    4: {
        "real": [0.2050421387, 3.4607553482, 2.6092920303],
        "copy_last": [0.2330101579, 3.6687982082, 3.0541582108],
    },
    5: {
        "real": [2.5292425156, 2.5474350452, 0.4415753484],
        "copy_last": [2.7353889942, 2.7407758236, 0.5584995747],
    },
}


def test_rollout_latents_matches_pre_refactor_golden_error_values():
    """F7 regression guard: values, not just shapes.

    `rollout_latents` itself returns unreduced latents (design decision 9); the MSE reduction
    that produced these golden values lives here, in the test, standing in for the instrument
    that will own it later.
    """
    model, latents, actions = rollout_fixture()

    rollout = rollout_latents(model, latents, actions, history=3, max_horizon=5)

    assert sorted(rollout) == sorted(GOLDEN_ROLLOUT_ERRORS)
    for horizon, expected in GOLDEN_ROLLOUT_ERRORS.items():
        sides = rollout[horizon]
        real_error = (sides["predicted"] - sides["real"]).square().mean(dim=-1)
        copy_last_error = (sides["copy_last"] - sides["real"]).square().mean(dim=-1)
        torch.testing.assert_close(
            real_error,
            torch.tensor(expected["real"], dtype=torch.float32),
            rtol=0.0,
            atol=1e-6,
        )
        torch.testing.assert_close(
            copy_last_error,
            torch.tensor(expected["copy_last"], dtype=torch.float32),
            rtol=0.0,
            atol=1e-6,
        )


def test_rollout_latents_returns_all_three_sides_per_horizon():
    model, latents, actions = rollout_fixture()

    rollout = rollout_latents(model, latents, actions, history=3, max_horizon=5)

    # T=8, history=3 leaves 5 horizons.
    assert sorted(rollout) == [1, 2, 3, 4, 5]
    for horizon, sides in rollout.items():
        assert set(sides) == {"predicted", "real", "copy_last"}
        for value in sides.values():
            assert value.shape == (3, 4)
            assert value.device == latents.device
        # `real` is the ground-truth latent at that offset, untouched.
        torch.testing.assert_close(sides["real"], latents[:, 2 + horizon])
        # `copy_last` is persistence from the last OBSERVED latent, so it is the same anchor
        # at every horizon.
        torch.testing.assert_close(sides["copy_last"], latents[:, 2])


def test_rollout_latents_truncates_to_available_horizons():
    model, latents, actions = rollout_fixture()

    rollout = rollout_latents(model, latents[:, :5], actions[:, :5], history=3, max_horizon=5)

    # T=5 - history=3 leaves only 2 horizons, not the 5 requested.
    assert sorted(rollout) == [1, 2]


def test_rollout_latents_feeds_its_own_predictions_back():
    """Free-running, not teacher-forced: h=2 must differ from a prediction started from the
    REAL latent at that offset."""
    model, latents, actions = rollout_fixture()

    rollout = rollout_latents(model, latents, actions, history=3, max_horizon=2)
    teacher_forced = model.predict(latents[:, 1:4], actions[:, 1:4])[:, -1]

    assert not torch.allclose(rollout[2]["predicted"], teacher_forced)


def test_rollout_latents_returns_tensors_on_the_input_device():
    """Regression pin for a real, measured MPS bug (not theoretical).

    The origin's ``compute_rollout_embeddings`` had to hand back tensors on the same device
    as its input so that ``compute_rollout_errors`` could reduce on-device before moving to
    CPU (a CPU round-trip first perturbs float32 by ~1e-7 on MPS, measured on this fixture).
    That reduction now lives outside this producer (design decision 9), so this test pins
    the half of the contract `rollout_latents` still owns: it must never move `latents` or
    `actions` to another device on its own.
    """
    if not torch.backends.mps.is_available():
        pytest.skip("No non-CPU device available on this machine to exercise the device-order bug.")

    device = torch.device("mps")
    model, latents, actions = rollout_fixture()
    latents = latents.to(device)
    actions = actions.to(device)
    # `.to("mps")` reports back with an explicit index (`mps:0`); compare against that, not
    # the index-less device requested above -- torch.device("mps") != torch.device("mps:0").
    device = latents.device

    rollout = rollout_latents(model, latents, actions, history=3, max_horizon=5)

    for sides in rollout.values():
        for value in sides.values():
            assert value.device == device
