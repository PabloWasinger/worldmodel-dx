"""Known-answer tests for `symmetry/equivariance_encoder` (change `add-equivariance-encoder`),
on hand-built arrays.

The instrument fits one generator `(A, b)` for the quarter turn on the consecutive pairs of
each frame's orbit, `(z_j, z_{j+1})` for j = 0..3 (j + 1 taken mod 4), and predicts the 180°
and 270° latents as powers of it. Failure modes captured here:

- a linear fit without intercept: every case adds a non-zero offset;
- Procrustes slipping in: "non-orthogonal representation" is exact but not orthogonal, which an
  orthogonal fit cannot reach and an unconstrained fit reports as `orth_defect > 0` with zero
  residual;
- a direction constant in the original frames (the PushT goal marker) left unidentified:
  "constant direction in the originals" must come out exact;
- the fit evaluated on its own train pairs: test pairs are drawn independently;
- the orthogonality defect measured in whitened coordinates: the latent is anisotropic;
- conjugate eigenvalue pairs counted twice: three rotation blocks must give exactly three;
- `shuffled_pairs` pairing frames of the same episode: "shuffled pairs cross episodes".
"""

from __future__ import annotations

import numpy as np
import pytest

from worldmodel_dx.instruments.symmetry.equivariance_encoder import controls
from worldmodel_dx.instruments.symmetry.equivariance_encoder.measure import measure
from worldmodel_dx.instruments.symmetry.equivariance_encoder.report import report

_R90 = np.array([[0.0, -1.0], [1.0, 0.0]])
_WINDOWS_PER_EPISODE = 50


def _c4_representation() -> np.ndarray:
    """Three 2D rotation blocks and two fixed dimensions: an exact C4 representation."""
    q = np.zeros((8, 8))
    for block in range(3):
        q[2 * block : 2 * block + 2, 2 * block : 2 * block + 2] = _R90
    q[6, 6] = q[7, 7] = 1.0
    return q


def _latents(n: int, seed: int) -> np.ndarray:
    """Anisotropic latents whose rotation blocks are each isotropic."""
    scales = np.array([3.0, 3.0, 1.0, 1.0, 0.5, 0.5, 2.0, 0.2])
    return np.random.default_rng(seed).standard_normal((n, 8)) * scales


def _episodes(n: int) -> np.ndarray:
    return np.arange(n) // _WINDOWS_PER_EPISODE


def _offset(k: int) -> np.ndarray:
    """A translation compatible with the group law: applying `z ↦ Q z + c` four times
    returns `z` only if `(I + Q + Q² + Q³) c = 0`, so `c` is zero on the fixed dimensions."""
    offset = np.linspace(-1.0, 1.0, 8) * k
    offset[6:] = 0.0
    return offset


def _pairs(transform, *, train=None, test=None):
    train = _latents(2000, 0) if train is None else train
    test = _latents(600, 1) if test is None else test
    return {
        "train_z": train,
        "train_z_turns": np.stack([transform(train, k) for k in (1, 2, 3)]),
        "test_z": test,
        "test_z_turns": np.stack([transform(test, k) for k in (1, 2, 3)]),
        "train_window_episodes": _episodes(len(train)),
        "test_window_episodes": _episodes(len(test)),
        "params": {"meta": {"train": {"turns": [1, 2, 3]}, "test": {"turns": [1, 2, 3]}}},
    }


def _exact(z: np.ndarray, k: int) -> np.ndarray:
    """An exact affine C4 action: `z ↦ Q z + c`, applied `k` times."""
    q = _c4_representation()
    out = z
    for _ in range(k):
        out = out @ q.T + _offset(1)
    return out


def _measure(data: dict, **kwargs) -> dict:
    arrays = {key: value for key, value in data.items() if "episodes" not in key}
    return measure(**arrays, **kwargs)


# Exact representation


def test_exact_representation_has_zero_defects_and_three_rotating_pairs() -> None:
    metrics = _measure(_pairs(_exact), variance_kept=1.0)
    assert metrics["generator_residual"] < 1e-8
    for k in ("1", "2", "3"):
        assert metrics["rel_residual"][k] < 1e-8
        assert metrics["fit_r2"][k] == pytest.approx(1.0, abs=1e-12)
    assert metrics["orth_defect"] < 1e-8
    assert metrics["h_order"] < 1e-8
    assert metrics["spectrum"]["n_rotation_pairs"] == 3
    assert metrics["spectrum"]["n_fixed"] == 2
    assert metrics["spectrum"]["n_flip"] == 0
    assert metrics["spectrum"]["n_unassigned"] == 0
    assert metrics["subspace_rank"] == 8
    assert metrics["invariance_distance"]["1"] > 0.5
    assert metrics["n_train_pairs"] == 4 * 2000
    assert metrics["n_over_d"] == pytest.approx(4 * 2000 / 8)


def test_non_orthogonal_representation_is_exact_but_not_isometric() -> None:
    """A C4 representation conjugated by a shear: a linear map exists and composes like the
    group, but stretches -- the isometry claim alone fails."""
    shear = np.eye(8)
    shear[0, 1] = 0.7
    conjugated = shear @ _c4_representation() @ np.linalg.inv(shear)

    def transform(z, k):
        return z @ np.linalg.matrix_power(conjugated, k).T

    metrics = _measure(_pairs(transform), variance_kept=1.0)
    assert metrics["generator_residual"] < 1e-8
    assert metrics["rel_residual"]["3"] < 1e-8
    assert metrics["h_order"] < 1e-8
    assert metrics["orth_defect"] > 1e-2


def test_strongly_anisotropic_representation_keeps_its_rotating_planes() -> None:
    """Each pair stored as (x, 10 y): an exact but stretching representation whose y
    directions hold ~99% of the variance. The variance-based subspace alone keeps only the y
    directions, which the turn maps onto x; closing the subspace under the generator keeps
    both, so the group claims hold and only the isometry claim fails."""
    stretch = np.diag([1.0, 10.0, 1.0, 10.0, 1.0, 10.0, 1.0, 1.0])
    conjugated = stretch @ _c4_representation() @ np.linalg.inv(stretch)
    train = _latents(2000, 0) @ stretch.T
    test = _latents(600, 1) @ stretch.T

    def transform(z, k):
        return z @ np.linalg.matrix_power(conjugated, k).T

    metrics = _measure(_pairs(transform, train=train, test=test))  # default variance_kept
    assert metrics["generator_residual"] < 1e-8
    assert metrics["h_order"] < 1e-8
    assert metrics["spectrum"]["n_rotation_pairs"] == 3
    assert metrics["orth_defect"] > 1e-2


def test_constant_direction_in_the_originals_is_identified_through_the_orbit() -> None:
    """The PushT goal marker: one rotation block is constant across the original frames and
    takes only its four turned values in the rotated ones. Fitting on the orbit's consecutive
    pairs lets that block vary in the inputs, so the generator stays exact and isometric."""
    train, test = _latents(2000, 0), _latents(600, 1)
    marker = np.array([0.8, -0.3])
    train[:, 4:6] = marker
    test[:, 4:6] = marker
    metrics = _measure(_pairs(_exact, train=train, test=test), variance_kept=1.0)
    assert metrics["generator_residual"] < 1e-8
    assert metrics["orth_defect"] < 1e-8
    assert metrics["spectrum"]["n_rotation_pairs"] == 3


def test_truncated_subspace_stays_exact_for_an_orthogonal_representation() -> None:
    """With the default `variance_kept` the smallest direction is dropped. The pooled orbit's
    covariance is invariant under an orthogonal representation, so its principal subspace is
    invariant too and the truncated restriction stays exact."""
    metrics = _measure(_pairs(_exact))
    assert metrics["principal_rank"] == 7
    assert metrics["subspace_rank"] == 7
    assert metrics["orth_defect"] < 1e-8
    assert metrics["spectrum"]["n_rotation_pairs"] == 3


# Non-linear warp


def test_cubic_warp_leaves_a_residual() -> None:
    def warped(z, k):
        exact = _exact(z, k)
        return exact + 0.05 * exact**3

    metrics = _measure(_pairs(warped))
    assert metrics["generator_residual"] > 1e-3
    assert metrics["rel_residual"]["1"] > 1e-3


# Invariant encoder


def test_invariant_encoder_reads_as_identity_with_no_rotating_pairs() -> None:
    metrics = _measure(_pairs(lambda z, k: z))
    assert metrics["invariance_distance"]["1"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["generator_residual"] < 1e-8
    assert metrics["spectrum"]["n_rotation_pairs"] == 0
    assert metrics["spectrum"]["n_fixed"] == metrics["subspace_rank"]


# Turns


def test_all_three_turns_are_required() -> None:
    data = _pairs(_exact)
    data["params"]["meta"]["train"]["turns"] = [1, 2]
    data["params"]["meta"]["test"]["turns"] = [1, 2]
    data["train_z_turns"] = data["train_z_turns"][:2]
    data["test_z_turns"] = data["test_z_turns"][:2]
    with pytest.raises(ValueError, match="turns"):
        _measure(data)


def test_train_and_test_turns_must_agree() -> None:
    data = _pairs(_exact)
    data["params"]["meta"]["train"]["turns"] = [1, 3, 2]
    with pytest.raises(ValueError, match="turns"):
        _measure(data)


# Controls


def _control_arrays(data: dict) -> dict:
    return {key: value for key, value in data.items() if key != "params"}


def test_shuffled_pairs_cross_episodes_at_every_step_of_the_orbit() -> None:
    """Every consecutive orbit pair after shuffling joins two different episodes, the
    closing 270° → 0° pair included."""
    data = _pairs(_exact)
    for split in ("train", "test"):
        n = len(data[f"{split}_z"])
        episodes = data[f"{split}_window_episodes"].astype(float)
        data[f"{split}_z"] = np.tile(episodes[:, None], (1, 8))
        data[f"{split}_z_turns"] = np.stack([data[f"{split}_z"]] * 3)
        assert n % _WINDOWS_PER_EPISODE == 0
    replaced = controls.shuffled_pairs(**_control_arrays(data), rng=np.random.default_rng(0))
    for split in ("train", "test"):
        orbit = [data[f"{split}_z"][:, 0]] + [t[:, 0] for t in replaced[f"{split}_z_turns"]]
        for j in range(4):
            assert np.all(orbit[j] != orbit[(j + 1) % 4]), (split, j)


def test_shuffled_pairs_needs_enough_episodes() -> None:
    data = _pairs(_exact)
    data["test_window_episodes"] = np.arange(600) // 200  # three episodes of 200 windows
    with pytest.raises(ValueError, match="episode"):
        controls.shuffled_pairs(**_control_arrays(data), rng=np.random.default_rng(0))


def test_shuffled_pairs_fall_to_the_gaussian_null_floor() -> None:
    data = _pairs(_exact)
    rng = np.random.default_rng(3)
    shuffled = {**data, **controls.shuffled_pairs(**_control_arrays(data), rng=rng)}
    null = {**data, **controls.gaussian_null(**_control_arrays(data), rng=rng)}
    null_r2 = _measure(null)["fit_r2"]["1"]
    assert abs(null_r2) < 0.05
    assert _measure(shuffled)["fit_r2"]["1"] < null_r2 + 0.05


def test_controls_preserve_shapes_and_leave_originals_untouched() -> None:
    data = _pairs(_exact)
    before = {key: value.copy() for key, value in _control_arrays(data).items()}
    for control in (controls.shuffled_pairs, controls.gaussian_null):
        replaced = control(**_control_arrays(data), rng=np.random.default_rng(0))
        for key, value in replaced.items():
            assert value.shape == data[key].shape
    for key, value in before.items():
        np.testing.assert_array_equal(value, data[key])


def test_report_lists_every_turn_and_the_three_claims() -> None:
    text = report(_measure(_pairs(_exact)))
    for k in ("1", "2", "3"):
        assert f"\n{k}\t" in text
    for claim in ("linear map", "group representation", "isometry"):
        assert claim in text
