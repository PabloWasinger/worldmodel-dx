"""Solver-level tests for `core/model/jspace.py`.

Task 1.1's own red phase: `src/worldmodel_dx/core/model/jspace.py` does not exist yet when
this file is written, so every test below fails on import until `clip_vocabulary`,
`random_vocabulary`, `pullback`, `nonneg_matching_pursuit` and `explained_fraction` are
implemented.

Every test builds hand-made tensors -- no model, no store, no runner -- matching design
decision 1: these are pure torch functions. Each test names the failure mode it covers (task
1.1's own list).

Task 2.1 adds "Closed form on the linear fixture" and "Disconnected source" below, through the
real lens/model pipeline (`specs/jspace/spec.md` "Pullback through the lens"): a real
`jacobian_lens` artifact and a real `train` activations vocabulary, on `synthetic:linear` and
`synthetic:layered` respectively (`tests/core/test_jacobian_lens.py`'s own fixture pattern).
"""

from __future__ import annotations

import numpy as np
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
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
from worldmodel_dx.core.model.jspace import (
    clip_vocabulary,
    explained_fraction,
    nonneg_matching_pursuit,
    pullback,
    random_vocabulary,
)
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.data import SyntheticDataset

_DEVICE = torch.device("cpu")

# --- Clip vocabulary ---------------------------------------------------------------------


def test_atoms_are_centered_unit_clips() -> None:
    """Spec "Atoms are centered unit clips": every kept atom equals the centered target
    activation of its window divided by that activation's own norm, and has norm 1.
    Failure mode: "a vocabulary atom that is not centered on `target_mean` or not unit norm".
    """
    target_mean = torch.tensor([1.0, 2.0, 3.0])
    target_act = torch.stack(
        [
            target_mean + torch.tensor([1.0, 0.0, 0.0]),
            target_mean + torch.tensor([0.0, 2.0, 0.0]),
            target_mean + torch.tensor([3.0, 4.0, 0.0]),
        ]
    )

    U, kept_index, n_dropped = clip_vocabulary(target_act, target_mean)

    assert n_dropped == 0
    assert kept_index.tolist() == [0, 1, 2]
    centered = target_act - target_mean
    expected = centered / centered.norm(dim=-1, keepdim=True)
    assert torch.allclose(U, expected, atol=1e-6)
    norms = U.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_near_zero_clip_is_dropped_not_nan() -> None:
    """Failure mode: "a near-zero clip kept, which yields a NaN atom". A window whose
    centered norm is below 1e-8 must be dropped and counted, never normalized into a NaN row.
    """
    target_mean = torch.tensor([1.0, 2.0, 3.0])
    target_act = torch.stack(
        [
            target_mean + torch.tensor([1.0, 0.0, 0.0]),
            target_mean + torch.tensor([1e-10, 0.0, 0.0]),  # centered norm << 1e-8
            target_mean + torch.tensor([0.0, 0.0, 5.0]),
        ]
    )

    U, kept_index, n_dropped = clip_vocabulary(target_act, target_mean)

    assert n_dropped == 1
    assert kept_index.tolist() == [0, 2]
    assert U.shape[0] == 2
    assert not torch.isnan(U).any()
    norms = U.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


# --- Pullback ------------------------------------------------------------------------------


def test_pullback_is_not_transposed() -> None:
    """Failure mode: "a transposed pullback". `d_target != d_source` so `U @ J.T` or
    `J @ U` would raise or produce the wrong shape; only `U @ J` normalized matches.
    """
    d_target, d_source, n = 4, 5, 3
    U = torch.eye(d_target)[:n]  # (n, d_target), already unit norm
    J = torch.arange(d_target * d_source, dtype=torch.float32).reshape(d_target, d_source)

    A, norms = pullback(U, J)

    expected_v = U @ J  # (n, d_source)
    expected_norms = expected_v.norm(dim=-1)
    expected_a = expected_v / expected_norms.unsqueeze(-1)
    assert A.shape == (n, d_source)
    assert torch.allclose(norms, expected_norms, atol=1e-5)
    assert torch.allclose(A, expected_a, atol=1e-5)


def test_pullback_keeps_zero_rows_zero() -> None:
    """Failure mode: "a zero atom chosen by the pursuit" starts here -- a disconnected
    source has `J = 0`, so every pulled-back atom must be exactly zero with norm 0, not NaN
    from dividing by a zero norm.
    """
    d_target, d_source, n = 3, 4, 2
    U = torch.stack(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
        ]
    )
    J = torch.zeros(d_target, d_source)

    A, norms = pullback(U, J)

    assert A.shape == (n, d_source)
    assert not torch.isnan(A).any()
    assert torch.allclose(A, torch.zeros_like(A))
    assert torch.allclose(norms, torch.zeros(n))


# --- Non-negative matching pursuit ----------------------------------------------------------


def _orthonormal_atoms(n: int, d: int) -> torch.Tensor:
    return torch.eye(d)[:n]


def test_planted_combination_recovered() -> None:
    """Spec "Planted combination": `x = 2 a_3 + 0.5 a_7` over nearly orthogonal unit atoms
    (mutual coherence 0 here) recovers support `{3, 7}` with coefficients 2 and 0.5, and an
    explained fraction above 0.99.
    """
    atoms = _orthonormal_atoms(10, 10)
    x = (2.0 * atoms[3] + 0.5 * atoms[7]).unsqueeze(0)

    coef, residual = nonneg_matching_pursuit(x, atoms, n_atoms=25)

    assert coef.shape == (1, 10)
    support = torch.nonzero(coef[0] > 1e-8).flatten().tolist()
    assert sorted(support) == [3, 7]
    assert abs(coef[0, 3].item() - 2.0) < 0.05
    assert abs(coef[0, 7].item() - 0.5) < 0.05
    assert (coef >= 0).all()
    frac = explained_fraction(x, residual)
    assert frac.item() > 0.99


def test_nothing_positive_leaves_x_unexplained() -> None:
    """Spec "Nothing positive": when `x` has a negative inner product with every atom, all
    coefficients stay 0 and the residual equals `x`. Failure mode: "a pursuit that keeps
    going after the best correlation turns non-positive".
    """
    atoms = torch.tensor([[1.0, 0.0, 0.0]])
    x = torch.tensor([[-1.0, 0.0, 0.0]])

    coef, residual = nonneg_matching_pursuit(x, atoms, n_atoms=25)

    assert torch.allclose(coef, torch.zeros_like(coef))
    assert torch.allclose(residual, x)


def test_more_atoms_never_explain_less() -> None:
    """Spec "More atoms never explain less": the explained fraction for the same `x` is
    non-decreasing as `n_atoms` grows through 1, 5, 10, 25. Failure mode: "an explained
    fraction that decreases with more atoms, or is NaN on zero input".
    """
    atoms = _orthonormal_atoms(25, 25)
    weights = torch.rand(25).abs() + 0.1
    x = (weights.unsqueeze(0) * atoms).sum(dim=0, keepdim=True)

    fractions = []
    for n_atoms in (1, 5, 10, 25):
        _, residual = nonneg_matching_pursuit(x, atoms, n_atoms=n_atoms)
        fractions.append(explained_fraction(x, residual).item())

    for earlier, later in zip(fractions, fractions[1:], strict=False):
        assert later >= earlier - 1e-6


def test_disconnected_atom_never_chosen() -> None:
    """Failure mode: "a zero atom chosen by the pursuit". A zero-row atom has zero
    correlation with any `x`, which is never `> 0`, so the pursuit stops before selecting it
    and leaves `x` fully unexplained.
    """
    atoms = torch.zeros(1, 4)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    coef, residual = nonneg_matching_pursuit(x, atoms, n_atoms=25)

    assert torch.allclose(coef, torch.zeros_like(coef))
    assert torch.allclose(residual, x)
    assert explained_fraction(x, residual).item() == 0.0


def test_explained_fraction_is_zero_not_nan_on_zero_input() -> None:
    """Failure mode: "... or is NaN on zero input". `Σ‖x‖² = 0` must read 0, not NaN."""
    x = torch.zeros(1, 5)
    residual = torch.zeros(1, 5)

    frac = explained_fraction(x, residual)

    assert not torch.isnan(frac).any()
    assert frac.item() == 0.0


# --- Random vocabulary -----------------------------------------------------------------------


def test_random_vocabulary_is_seeded_and_reproducible() -> None:
    """Failure mode: "a random vocabulary that is not reproducible". The same seed must give
    an identical vocabulary, a different seed a different one, and every row unit norm.
    """
    U1 = random_vocabulary(8, 6, seed=0)
    U2 = random_vocabulary(8, 6, seed=0)
    U3 = random_vocabulary(8, 6, seed=1)

    assert U1.shape == (8, 6)
    assert torch.equal(U1, U2)
    assert not torch.equal(U1, U3)
    norms = U1.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


# --- Pullback through a real lens (task 2.1) ------------------------------------------------

_SOURCE = "encoder.blocks.1.resid_post"
_TARGET = "projector.out"
_DISCONNECTED_SOURCE = "encoder.blocks.0.resid_post"


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """`tests/core/test_jacobian_lens.py::_composition`'s own pattern."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-jspace-pullback-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _lens_and_vocabulary(
    tmp_path,
    synthetic_dataset,
    model_ref: str,
    source: str,
    target: str,
    *,
    limit: int = 16,
    seed: int = 0,
):
    model, identity, _scaler = resolve_model(model_ref, outputs_root=tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    lens = produce_jacobian_lens(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=_DEVICE,
        sources=[source],
        target=target,
    )
    vocabulary = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=_DEVICE,
        sites=[target],
        tokens="cls",
    )
    return model, lens, vocabulary


def test_closed_form_pullback_on_the_linear_fixture(tmp_path, synthetic_dataset) -> None:
    """Spec "Closed form on the linear fixture": on `synthetic:linear`,
    `encoder.blocks.1.resid_post -> projector.out`, `V_s` equals `U` times the fixture's own
    projector matrix `P` within 1e-5 relative Frobenius error. Failure mode: "a transposed
    pullback" (a wrong orientation here would not match `P`, which is not symmetric)."""
    model, lens, vocabulary = _lens_and_vocabulary(
        tmp_path, synthetic_dataset, "synthetic:linear", _SOURCE, _TARGET
    )
    target_mean = torch.as_tensor(np.asarray(lens.arrays["target_mean"], dtype=np.float32))
    target_act = torch.as_tensor(
        np.asarray(vocabulary.arrays[f"act.{_TARGET}"], dtype=np.float32)[:, -1, :]
    )
    U, _kept_index, _n_dropped = clip_vocabulary(target_act, target_mean)
    J = torch.as_tensor(np.asarray(lens.arrays[f"jacobian.{_SOURCE}"], dtype=np.float32))

    A, norms = pullback(U, J)
    V = A * norms.unsqueeze(-1)

    expected = U @ model.model.P
    rel_error = (V - expected).norm() / expected.norm()
    assert rel_error < 1e-5


def test_disconnected_source_has_every_atom_zero_and_explains_nothing(
    tmp_path, synthetic_dataset
) -> None:
    """Spec "Disconnected source": a disconnected source's zero Jacobian pulls every atom back
    to zero, and the decomposition of any activation is empty. On `synthetic:layered`,
    `encoder.blocks.0.resid_post` never reaches `projector.out`
    (`tests/core/test_jacobian_lens.py::test_layered_block0_to_projector_out_is_zero_and_disconnected`).
    """
    model, lens, vocabulary = _lens_and_vocabulary(
        tmp_path,
        synthetic_dataset,
        "synthetic:layered",
        _DISCONNECTED_SOURCE,
        _TARGET,
    )
    target_mean = torch.as_tensor(np.asarray(lens.arrays["target_mean"], dtype=np.float32))
    target_act = torch.as_tensor(
        np.asarray(vocabulary.arrays[f"act.{_TARGET}"], dtype=np.float32)[:, -1, :]
    )
    U, _kept_index, _n_dropped = clip_vocabulary(target_act, target_mean)
    J = torch.as_tensor(
        np.asarray(lens.arrays[f"jacobian.{_DISCONNECTED_SOURCE}"], dtype=np.float32)
    )
    assert torch.equal(J, torch.zeros_like(J))

    A, norms = pullback(U, J)

    assert torch.allclose(A, torch.zeros_like(A))
    assert torch.allclose(norms, torch.zeros_like(norms))

    source_mean = torch.as_tensor(
        np.asarray(lens.arrays[f"source_mean.{_DISCONNECTED_SOURCE}"], dtype=np.float32)
    )
    h = source_mean + torch.randn(3, source_mean.shape[-1])
    coef, residual = nonneg_matching_pursuit(h - source_mean, A, n_atoms=25)

    assert torch.allclose(coef, torch.zeros_like(coef))
    assert torch.allclose(residual, h - source_mean)
    frac = explained_fraction(h - source_mean, residual)
    assert torch.allclose(frac, torch.zeros_like(frac))
