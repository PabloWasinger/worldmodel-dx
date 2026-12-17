"""Tests for the shared probe helpers (design "Contracts": `instruments/_common/probes.py`;
decisions 2, 3, 6; task 2.1).

Ported, imports changed only (port-module skill, "Tests first": "Rewrite the old tests
against the new interfaces before the implementation compiles"), from `WMDX_LEGACY_REPO` at
commit 2e5abcb: `tests/test_state_probe.py`, `tests/test_probe_battery.py`, `tests/test_mdl.py`
-- one section per origin file below, in that order. Every symbol the three files imported
from `jepa_interp.probing.{state_probe,battery,mdl}` now comes from the single merged module
`worldmodel_dx.instruments._common.probes` (proposal "What Changes": "Shared helpers under
`instruments/_common/probes.py`"); a name imported inline inside one test function in the
origin stays inline here, at the same call site, so this file's diff against the three
originals is import-path-only. The one addition beyond a literal port is a citation: the
already-present `test_constant_target_dim_is_excluded_from_r2_valid_dims` below (ported
verbatim from `test_probe_battery.py`) is the "known-answer test [that] plants a constant
target dimension" design decision 2 requires -- `docs/design/2026-09-07-scope.md` Section 6:
"R2 sobre una dimension constante da 1.0 gratis. `valid_dims` es obligatorio en todo probe."

Red phase (task 2.1): `worldmodel_dx.instruments._common.probes` is a docstring-only skeleton
(task 1.1), so every test below fails on import. Task 2.2 makes them pass.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.instruments._common.probes import (
    expand_angle_dims,
    flatten_time,
    online_code_mdl,
    run_probe_battery,
    target_dim_names,
)

# --- ported from tests/test_state_probe.py ---


def test_target_dim_names_are_keyed_by_world():
    # PushT's 7-dim state gets its named fields.
    pusht = target_dim_names("state", 7, world="pusht")
    assert pusht[:2] == ("agent_x", "agent_y")
    assert pusht[4] == "block_angle"

    # A DIFFERENT world with a 7-dim ``state`` must NOT inherit PushT's labels
    # (the mislabeling the #28 review flagged) -- it falls back to generic.
    other = target_dim_names("state", 7, world="tworoom")
    assert other == tuple(f"state_{i}" for i in range(7))

    # Unknown world / no world / mismatched arity all fall back to generic.
    assert target_dim_names("state", 7) == tuple(f"state_{i}" for i in range(7))
    assert target_dim_names("state", 2, world="pusht") == ("state_0", "state_1")


def test_flatten_time_selects_last_step():
    emb = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    target = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)

    x, y = flatten_time(emb, target, timestep="last")

    assert x.shape == (2, 4)
    assert y.shape == (2, 2)
    assert torch.equal(x[0], emb[0, -1])
    assert torch.equal(y[1], target[1, -1])


def test_flatten_time_can_use_all_steps():
    emb = torch.zeros(2, 3, 4)
    target = torch.zeros(2, 3, 2)

    x, y = flatten_time(emb, target, timestep="all")

    assert x.shape == (6, 4)
    assert y.shape == (6, 2)


def test_heldout_probe_respects_the_caller_split_and_returns_predictions():
    from worldmodel_dx.instruments._common.probes import run_heldout_probe

    generator = torch.Generator().manual_seed(1)
    x = torch.randn(120, 4, generator=generator)
    y = torch.stack([x[:, 0] + 0.5 * x[:, 1], x[:, 2] - x[:, 3]], dim=1)
    x_train, y_train = x[:100].numpy(), y[:100].numpy()
    x_test, y_test = x[100:].numpy(), y[100:].numpy()

    result, predictions = run_heldout_probe(x_train, y_train, x_test, y_test, kind="linear")

    assert predictions.shape == y_test.shape
    assert result.r2 > 0.95
    assert result.selectivity > 0.8
    assert result.n_train == 100
    assert result.n_test == 20


def test_heldout_probe_supports_an_mlp_for_the_nonlinearity_gap():
    from worldmodel_dx.instruments._common.probes import run_heldout_probe

    generator = torch.Generator().manual_seed(2)
    x = torch.randn(80, 3, generator=generator)
    y = (x[:, :1] ** 2).numpy()  # nonlinear target
    x = x.numpy()

    result, predictions = run_heldout_probe(
        x[:60], y[:60], x[60:], y[60:], kind="mlp", hidden=32, max_iter=200
    )

    assert predictions.shape == (20, 1)
    assert result.n_test == 20


def test_heldout_probe_accepts_target_scaling_and_hidden_layer_lists():
    from worldmodel_dx.instruments._common.probes import run_heldout_probe

    generator = torch.Generator().manual_seed(4)
    x = torch.randn(160, 4, generator=generator)
    y = torch.stack([x[:, 0], 1000.0 * x[:, 1]], dim=1).numpy()
    x = x.numpy()

    result, predictions = run_heldout_probe(
        x[:120],
        y[:120],
        x[120:],
        y[120:],
        kind="mlp",
        hidden=[32, 16],
        max_iter=100,
        scale_targets=True,
    )

    assert predictions.shape == (40, 2)
    assert result.n_test == 40


def test_heldout_mlp_with_early_stopping_does_not_overfit_shuffled_control():
    """In the data-rich regime (like the real eval's 20k probe windows), the
    early_stopping MLP recovers signal AND keeps its shuffled-label control near
    zero -- i.e. it passes the gate the eval checks. (On tiny data the gate, not
    the MLP, is the guarantee: a noisy validation slice can still let it overfit,
    which is exactly why the eval flags nonlinearity_gap_valid.)"""
    from worldmodel_dx.instruments._common.probes import run_heldout_probe

    generator = torch.Generator().manual_seed(3)
    x = torch.randn(1500, 5, generator=generator)
    y = torch.stack([x[:, 0] + 0.3 * x[:, 1], -x[:, 2]], dim=1)
    x_train, y_train = x[:1200].numpy(), y[:1200].numpy()
    x_test, y_test = x[1200:].numpy(), y[1200:].numpy()

    result, _ = run_heldout_probe(
        x_train,
        y_train,
        x_test,
        y_test,
        kind="mlp",
        hidden=64,
        max_iter=500,
        mlp_alpha=1e-3,
        early_stopping=True,
    )

    assert result.r2 > 0.5  # recovers the signal
    assert abs(result.r2_shuffled_control) < 0.05  # passes the control gate


# --- ported from tests/test_probe_battery.py ---


def _synthetic_split(seed: int):
    rng = np.random.default_rng(seed)
    n_train, n_test, d = 300, 100, 4
    x_train = rng.normal(size=(n_train, d)).astype(np.float32)
    x_test = rng.normal(size=(n_test, d)).astype(np.float32)
    w = np.array([[2.0], [-0.5], [0.0], [0.0]], dtype=np.float32)
    y_train = (x_train @ w + 0.01 * rng.normal(size=(n_train, 1))).astype(np.float32)
    y_test = (x_test @ w + 0.01 * rng.normal(size=(n_test, 1))).astype(np.float32)
    return x_train, y_train, x_test, y_test


def test_run_probe_battery_reports_selectivity_against_baselines():
    rng = np.random.default_rng(0)
    x_train, y_train, x_test, y_test = _synthetic_split(seed=0)
    pixels_train = rng.normal(size=(len(x_train), 8)).astype(np.float32)
    pixels_test = rng.normal(size=(len(x_test), 8)).astype(np.float32)
    random_features = [
        (
            rng.normal(size=x_train.shape).astype(np.float32),
            rng.normal(size=x_test.shape).astype(np.float32),
        )
        for _ in range(3)
    ]
    test_window_episodes = np.arange(len(x_test)) % 10

    results, arrays = run_probe_battery(
        train_features=x_train,
        test_features=x_test,
        train_targets={"state": y_train},
        test_targets={"state": y_test},
        train_pixels=pixels_train,
        test_pixels=pixels_test,
        random_encoder_features=random_features,
        test_window_episodes=test_window_episodes,
        rng=rng,
        n_bootstrap_resamples=20,
    )

    block = results["state"]
    assert block["linear"]["r2"] > 0.9
    assert block["linear"]["selectivity"] > 0.8
    assert block["baselines"]["random_encoder"]["r2_mean"] < block["linear"]["r2"]
    assert "probe_state_linear_pred" in arrays


def test_run_probe_battery_includes_mdl_when_requested():
    rng = np.random.default_rng(1)
    x_train, y_train, x_test, y_test = _synthetic_split(seed=1)
    pixels_train = rng.normal(size=(len(x_train), 8)).astype(np.float32)
    pixels_test = rng.normal(size=(len(x_test), 8)).astype(np.float32)
    test_window_episodes = np.arange(len(x_test)) % 10

    results, _ = run_probe_battery(
        train_features=x_train,
        test_features=x_test,
        train_targets={"state": y_train},
        test_targets={"state": y_test},
        train_pixels=pixels_train,
        test_pixels=pixels_test,
        random_encoder_features=[],
        test_window_episodes=test_window_episodes,
        rng=rng,
        n_bootstrap_resamples=20,
        run_mdl=True,
    )

    mdl = results["state"]["mdl"]
    assert mdl["compression"] > mdl["compression_shuffled_control"]


def test_degenerate_dims_flags_constant_targets():
    from worldmodel_dx.instruments._common.probes import degenerate_dims

    y = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    y[:, 1] = 0.0
    y[:, 3] = 7.5
    assert degenerate_dims(y) == [1, 3]
    assert degenerate_dims(y[:, [0, 2]]) == []


def test_expand_angle_dims_denormalizes_then_replaces_with_sin_cos():
    """`expand_angle_dims` receives a z-scored angle, must denormalize it
    against the SAME mean/std the pipeline normalized it with, then swap it
    for [sin, cos] -- and leave every other dimension untouched."""
    raw_theta = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2], dtype=np.float64)
    mean, std = raw_theta.mean(), raw_theta.std()
    z_theta = (raw_theta - mean) / std
    other = np.array([10.0, 20.0, 30.0, 40.0])
    # dim order: [other, theta] -- angle is not always the last dimension.
    y = np.stack([other, z_theta], axis=1).astype(np.float32)

    out = expand_angle_dims(y, dims=[1], mean=np.array([0.0, mean]), std=np.array([1.0, std]))

    assert out.shape == (4, 3)
    np.testing.assert_allclose(out[:, 0], other, atol=1e-4)
    np.testing.assert_allclose(out[:, 1], np.sin(raw_theta), atol=1e-4)
    np.testing.assert_allclose(out[:, 2], np.cos(raw_theta), atol=1e-4)


def test_expand_angle_dims_fixes_the_wraparound_that_depresses_r2():
    """The whole point: a linear probe cannot represent theta's 0==2*pi
    discontinuity, so a target that is otherwise perfectly linear in
    [sin(theta), cos(theta)] scores badly as raw theta and near-perfectly
    once expanded."""
    from worldmodel_dx.instruments._common.probes import run_heldout_probe

    rng = np.random.default_rng(0)
    n = 400
    x = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
    theta = (np.arctan2(x[:, 1], x[:, 0]) % (2 * np.pi)).astype(np.float64)
    mean, std = theta.mean(), theta.std()
    y_raw = ((theta - mean) / std).reshape(-1, 1).astype(np.float32)

    x_train, x_test = x[:300], x[300:]
    y_train, y_test = y_raw[:300], y_raw[300:]
    fit_raw, _ = run_heldout_probe(
        x_train, y_train, x_test, y_test, kind="linear", scale_targets=True
    )

    y_train_sc = expand_angle_dims(y_train, [0], np.array([mean]), np.array([std]))
    y_test_sc = expand_angle_dims(y_test, [0], np.array([mean]), np.array([std]))
    fit_sincos, _ = run_heldout_probe(
        x_train, y_train_sc, x_test, y_test_sc, kind="linear", scale_targets=True
    )

    assert fit_sincos.r2 > fit_raw.r2 + 0.3


def test_constant_target_dim_is_excluded_from_r2_valid_dims():
    """A constant target dimension makes R2 undefined, and sklearn silently
    scores it 1.0 when the prediction is exact -- inflating the uniform average.
    `r2_valid_dims` must drop it, for the probes AND for the baselines.

    (design decision 2, `docs/design/2026-09-07-scope.md` Section 6: "R2 sobre
    una dimension constante da 1.0 gratis." -- the planted-constant-dimension
    test tasks.md 2.1 calls out by name.)"""
    rng = np.random.default_rng(0)
    x_train, y_train, x_test, y_test = _synthetic_split(seed=0)
    # Append a dimension that is identically zero everywhere (as agent_vx/vy
    # are in the PushT `square` variant).
    y_train = np.hstack([y_train, np.zeros((len(y_train), 1), np.float32)])
    y_test = np.hstack([y_test, np.zeros((len(y_test), 1), np.float32)])
    pixels_train = rng.normal(size=(len(x_train), 8)).astype(np.float32)
    pixels_test = rng.normal(size=(len(x_test), 8)).astype(np.float32)
    random_features = [
        (
            rng.normal(size=x_train.shape).astype(np.float32),
            rng.normal(size=x_test.shape).astype(np.float32),
        )
    ]

    results, _ = run_probe_battery(
        train_features=x_train,
        test_features=x_test,
        train_targets={"state": y_train},
        test_targets={"state": y_test},
        train_pixels=pixels_train,
        test_pixels=pixels_test,
        random_encoder_features=random_features,
        test_window_episodes=np.arange(len(x_test)) % 10,
        rng=rng,
        n_bootstrap_resamples=20,
    )

    block = results["state"]
    assert block["degenerate_dims"] == [1]
    assert block["valid_dims"] == [0]
    # The free 1.0 on the constant dim pulls the raw 2-dim average up; the
    # valid-dims aggregate must equal the real dimension's own R2.
    assert block["linear"]["r2_valid_dims"] == pytest.approx(
        block["linear"]["r2_per_dim"][0], abs=1e-5
    )
    assert block["linear"]["r2"] > block["linear"]["r2_valid_dims"]
    # Baselines get the same treatment, so encoder-vs-pixels is compared on the
    # same well-defined dimensions.
    pixels = block["baselines"]["raw_pixels"]
    assert pixels["r2_valid_dims"] == pytest.approx(pixels["r2_per_dim"][0], abs=1e-5)
    assert len(block["baselines"]["random_encoder"]["r2_per_dim_per_seed"]) == 1


def test_selectivity_and_nonlinearity_gap_have_valid_dims_variants():
    """`selectivity`/`nonlinearity_gap` had the same degenerate-dims gap as the
    raw `r2` average: both are aggregated over ALL target dims by default.
    `*_per_dim` + `*_valid_dims` fix it the same way `r2_valid_dims` does."""
    rng = np.random.default_rng(0)
    x_train, y_train, x_test, y_test = _synthetic_split(seed=0)
    y_train = np.hstack([y_train, np.zeros((len(y_train), 1), np.float32)])
    y_test = np.hstack([y_test, np.zeros((len(y_test), 1), np.float32)])
    pixels_train = rng.normal(size=(len(x_train), 8)).astype(np.float32)
    pixels_test = rng.normal(size=(len(x_test), 8)).astype(np.float32)

    results, _ = run_probe_battery(
        train_features=x_train,
        test_features=x_test,
        train_targets={"state": y_train},
        test_targets={"state": y_test},
        train_pixels=pixels_train,
        test_pixels=pixels_test,
        random_encoder_features=[],
        test_window_episodes=np.arange(len(x_test)) % 10,
        rng=rng,
        n_bootstrap_resamples=20,
    )

    block = results["state"]
    linear = block["linear"]
    # Per-dim decomposition matches: real_per_dim - shuffled_control_per_dim.
    assert linear["selectivity_per_dim"][0] == pytest.approx(
        linear["r2_per_dim"][0] - linear["r2_shuffled_control_per_dim"][0], abs=1e-6
    )
    # valid_dims aggregate == the (single) real dimension's own value, same as
    # r2_valid_dims for a 2-dim target with one degenerate dim.
    assert linear["selectivity_valid_dims"] == pytest.approx(
        linear["selectivity_per_dim"][0], abs=1e-6
    )
    assert block["nonlinearity_gap_per_dim"][0] == pytest.approx(
        block["mlp"]["r2_per_dim"][0] - linear["r2_per_dim"][0], abs=1e-6
    )
    assert block["nonlinearity_gap_valid_dims"] == pytest.approx(
        block["nonlinearity_gap_per_dim"][0], abs=1e-6
    )


def test_exclude_dims_forces_a_non_degenerate_dim_out_of_valid_dims():
    """`exclude_dims` excludes a dim that is real (not constant) but should
    never count toward *_valid_dims in any world -- e.g. velocity, which is
    structurally unrecoverable from a single static frame everywhere, not
    only where it happens to be degenerate (as in `square`)."""
    rng = np.random.default_rng(0)
    x_train, y_train, x_test, y_test = _synthetic_split(seed=0)  # 1-dim target
    pixels_train = rng.normal(size=(len(x_train), 8)).astype(np.float32)
    pixels_test = rng.normal(size=(len(x_test), 8)).astype(np.float32)

    results, _ = run_probe_battery(
        train_features=x_train,
        test_features=x_test,
        train_targets={"state": y_train},
        test_targets={"state": y_test},
        train_pixels=pixels_train,
        test_pixels=pixels_test,
        random_encoder_features=[],
        test_window_episodes=np.arange(len(x_test)) % 10,
        rng=rng,
        n_bootstrap_resamples=20,
        exclude_dims={"state": [0]},
    )

    block = results["state"]
    assert block["degenerate_dims"] == []  # not constant -- a real, decodable dim
    assert block["excluded_dims"] == [0]
    assert block["valid_dims"] == []
    assert block["linear"]["r2_valid_dims"] is None  # nothing left to average


def test_shift_dims_after_angle_expansion_accounts_for_inserted_columns():
    from worldmodel_dx.instruments._common.probes import shift_dims_after_angle_expansion

    # Angle at raw index 2 becomes two columns; indices before it (0, 1) are
    # unaffected, indices after it (3, 4 -> agent_vx/vy) shift by +1.
    assert shift_dims_after_angle_expansion([0, 1, 3, 4], angle_dims=[2]) == [0, 1, 4, 5]
    # A dim that IS itself the angle has no single post-expansion index.
    assert shift_dims_after_angle_expansion([2, 3], angle_dims=[2]) == [4]


# --- ported from tests/test_mdl.py ---


def test_online_code_mdl_compresses_far_more_for_real_linear_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 4))
    y = (2.0 * x[:, :1] - 0.5 * x[:, 1:2] + 0.01 * rng.normal(size=(400, 1))).astype(np.float32)

    real = online_code_mdl(x, y, seed=0)

    shuffled_y = y[rng.permutation(len(y))]
    control = online_code_mdl(x, shuffled_y, seed=0)

    assert real.compression > control.compression
    assert real.codelength_bits < real.uniform_codelength_bits
    assert control.compression < real.compression * 0.5


def test_online_code_mdl_rejects_short_inputs():
    x = np.zeros((3, 2))
    y = np.zeros((3, 1))
    with pytest.raises(ValueError):
        online_code_mdl(x, y)
