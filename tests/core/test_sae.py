"""Tests for the TopK SAE recipe (`add-sae` design.md decisions 1 and 2;
`specs/sae/spec.md` "TopK SAE with dead-feature loss", "Normalization in raw units") and the
`sae` producer (design.md decision 3; `specs/sae/spec.md` "Normalization in raw units" (the
producer half), "Training discipline", "SAE artifact content and identity").

Task 1.1's own red phase: `src/worldmodel_dx/core/artifacts/sae.py` does not exist yet when
this file is written, so every test below fails on import until `fit_sae` and its helpers are
implemented.

The `fit_sae`/helper tests above `# == Producer ==` are isolated known-answer tests of a core
contract on hand-built tensors, not integration tests
against a model or dataset. The producer tests below `# == Producer ==` are task 2.1's own red
phase: `produce_sae` does not exist yet when they are written, so they fail on import (or on
`AttributeError`) until it is implemented. They resolve `synthetic:layered` through
`resolve_model`, matching `tests/core/test_heads.py`'s own composition pattern -- the fixture
whose encoder blocks carry a 32-dimensional latent (`synthetic/layered.py`'s own module
docstring: "26 distractor dimensions on top of the 6-dimensional mixed state").
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.sae import (
    SAEWeights,
    _flatten_samples,
    auxk_loss,
    decode,
    encode,
    fit_sae,
    produce_sae,
    remove_parallel_grad_component,
    topk_activation,
    update_dead_steps,
)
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
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.data import SyntheticDataset

_DEVICE = torch.device("cpu")
_SITE = "encoder.blocks.1.resid_post"
_PRODUCER_LIMIT = 48
_PRODUCER_SEED = 0
_PRODUCER_STEPS = 20
_PRODUCER_BATCH_SIZE = 32
_PRODUCER_K = 2
_PRODUCER_EXPANSION = 2


def _planted_dictionary(n_directions: int, in_dim: int, *, seed: int) -> np.ndarray:
    """`n_directions` random unit vectors in `in_dim` dimensions, seeded."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_directions, in_dim))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    return directions.astype(np.float32)


def _sparse_codes(n_samples: int, n_directions: int, n_active: int, *, seed: int) -> np.ndarray:
    """`(n_samples, n_directions)`, exactly `n_active` non-negative entries per row."""
    rng = np.random.default_rng(seed)
    codes = np.zeros((n_samples, n_directions), dtype=np.float32)
    for i in range(n_samples):
        active = rng.choice(n_directions, size=n_active, replace=False)
        codes[i, active] = rng.uniform(0.5, 1.5, size=n_active)
    return codes


def _planted_dataset(
    *, n_fit: int, n_val: int, n_directions: int, in_dim: int, n_active: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A planted dictionary of `n_directions` unit vectors in `in_dim` dims, and fit/val data
    that are sparse non-negative combinations of `n_active` of them (`specs/sae/spec.md`
    "Planted dictionary")."""
    directions = _planted_dictionary(n_directions, in_dim, seed=seed)
    codes_fit = _sparse_codes(n_fit, n_directions, n_active, seed=seed + 1)
    codes_val = _sparse_codes(n_val, n_directions, n_active, seed=seed + 2)
    x_fit = codes_fit @ directions
    x_val = codes_val @ directions
    return directions, x_fit, x_val


def _pca_nmse(x_fit: np.ndarray, x_val: np.ndarray, n_components: int) -> float:
    """PCA fitted on `x_fit`, evaluated on `x_val` (`specs/sae/spec.md`'s NMSE baseline, the
    "Planted dictionary" scenario's comparator)."""
    mean = x_fit.mean(axis=0)
    centered = x_fit - mean
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components]
    val_centered = x_val - mean
    projected = val_centered @ components.T
    reconstructed = projected @ components + mean
    sse_recon = np.sum((x_val - reconstructed) ** 2)
    sse_baseline = np.sum((x_val - x_val.mean(axis=0)) ** 2)
    return float(sse_recon / sse_baseline)


def _cosine_recovery_fraction(planted: np.ndarray, w_dec: np.ndarray, threshold: float) -> float:
    """Fraction of `planted` rows that have some `w_dec` row within `threshold` cosine
    similarity (`specs/sae/spec.md`'s "80% of the planted directions have a decoder row with
    cosine above 0.9")."""
    planted_norm = planted / np.linalg.norm(planted, axis=-1, keepdims=True)
    dec_norm = w_dec / np.linalg.norm(w_dec, axis=-1, keepdims=True)
    cos = np.abs(planted_norm @ dec_norm.T)  # decoder rows can recover a direction's negation
    best = cos.max(axis=1)
    return float(np.mean(best > threshold))


# =====================================================================================
# Requirement: TopK SAE with dead-feature loss
# =====================================================================================


def test_planted_dictionary_is_recovered_and_beats_pca() -> None:
    """Scenario: Planted dictionary."""
    in_dim, n_directions, k, expansion = 32, 64, 4, 2
    directions, x_fit, x_val = _planted_dataset(
        n_fit=4096, n_val=512, n_directions=n_directions, in_dim=in_dim, n_active=k, seed=0
    )
    result = fit_sae(
        x_fit,
        x_val,
        k=k,
        expansion=expansion,
        lrs=(3e-4, 1e-3, 3e-3),
        steps=2000,
        batch_size=256,
        seed=0,
        device=_DEVICE,
    )
    assert result.weights.w_dec.shape == (expansion * in_dim, in_dim)

    recovery = _cosine_recovery_fraction(directions, result.weights.w_dec, threshold=0.9)
    assert recovery >= 0.8, f"only {recovery:.2%} of planted directions recovered"

    codes_val = encode(result.weights, x_val)
    recon_val = decode(result.weights, codes_val)
    sae_nmse = float(np.sum((x_val - recon_val) ** 2) / np.sum((x_val - x_val.mean(axis=0)) ** 2))
    pca_nmse = _pca_nmse(x_fit, x_val, n_components=k)
    assert sae_nmse < pca_nmse, f"SAE NMSE {sae_nmse} not below PCA-{k} NMSE {pca_nmse}"


def test_encoding_keeps_at_most_k_active_and_non_negative() -> None:
    """Scenario: Exactly k active."""
    rng = np.random.default_rng(1)
    in_dim, n_features, k = 16, 32, 3
    weights = SAEWeights(
        w_enc=rng.normal(size=(in_dim, n_features)).astype(np.float32),
        b_enc=rng.normal(size=(n_features,)).astype(np.float32),
        w_dec=rng.normal(size=(n_features, in_dim)).astype(np.float32),
        b_dec=rng.normal(size=(in_dim,)).astype(np.float32),
        k=k,
    )
    x = rng.normal(size=(50, in_dim)).astype(np.float32)
    codes = encode(weights, x)
    assert (codes >= 0).all()
    assert np.all((codes > 0).sum(axis=-1) <= k)


def test_fit_sae_is_reproducible_on_cpu() -> None:
    """Scenario: Reproducible."""
    in_dim, n_directions, k, expansion = 16, 16, 2, 2
    _directions, x_fit, x_val = _planted_dataset(
        n_fit=256, n_val=64, n_directions=n_directions, in_dim=in_dim, n_active=k, seed=3
    )
    kwargs = dict(
        k=k,
        expansion=expansion,
        lrs=(1e-3,),
        steps=40,
        batch_size=64,
        seed=7,
        device=_DEVICE,
    )
    result_a = fit_sae(x_fit, x_val, **kwargs)
    result_b = fit_sae(x_fit, x_val, **kwargs)
    np.testing.assert_array_equal(result_a.weights.w_enc, result_b.weights.w_enc)
    np.testing.assert_array_equal(result_a.weights.b_enc, result_b.weights.b_enc)
    np.testing.assert_array_equal(result_a.weights.w_dec, result_b.weights.w_dec)
    np.testing.assert_array_equal(result_a.weights.b_dec, result_b.weights.b_dec)


def test_decoder_rows_stay_unit_norm_after_training() -> None:
    """Failure mode: decoder rows drifting off unit norm."""
    in_dim, n_directions, k, expansion = 8, 8, 2, 2
    _directions, x_fit, x_val = _planted_dataset(
        n_fit=128, n_val=32, n_directions=n_directions, in_dim=in_dim, n_active=k, seed=4
    )
    result = fit_sae(
        x_fit,
        x_val,
        k=k,
        expansion=expansion,
        lrs=(1e-3,),
        steps=30,
        batch_size=32,
        seed=1,
        device=_DEVICE,
    )
    norms = np.linalg.norm(result.weights.w_dec, axis=-1)
    np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-4)


def test_remove_parallel_grad_component_leaves_no_projection_on_unit_rows() -> None:
    """Failure mode: the parallel gradient not removed."""
    rng = np.random.default_rng(2)
    w_dec = torch.as_tensor(rng.normal(size=(5, 4)).astype(np.float32))
    w_dec = w_dec / w_dec.norm(dim=-1, keepdim=True)
    grad = torch.as_tensor(rng.normal(size=(5, 4)).astype(np.float32))

    orthogonal = remove_parallel_grad_component(w_dec, grad)

    projection = (orthogonal * w_dec).sum(dim=-1)
    torch.testing.assert_close(projection, torch.zeros_like(projection), atol=1e-5, rtol=0)
    # sanity: the input gradient was not already orthogonal (the helper actually did something)
    original_projection = (grad * w_dec).sum(dim=-1)
    assert not torch.allclose(original_projection, torch.zeros_like(original_projection))


def test_auxk_loss_reads_only_dead_features_and_detaches_the_residual() -> None:
    """Failure mode: AuxK reading non-dead features, or backpropagating into the main
    reconstruction."""
    n_features, in_dim, k_aux, dead_window = 6, 3, 2, 10
    torch.manual_seed(0)
    pre_activation = torch.rand(4, n_features, requires_grad=True)
    residual = torch.rand(4, in_dim, requires_grad=True)
    w_dec = torch.rand(n_features, in_dim)
    # Features 0, 1, 2 are dead (>= dead_window); 3, 4, 5 are live (< dead_window).
    dead_steps = torch.tensor([10.0, 20.0, 15.0, 0.0, 1.0, 5.0])

    loss = auxk_loss(pre_activation, residual, dead_steps, dead_window, k_aux, w_dec)
    loss.backward()

    assert pre_activation.grad is not None
    # No gradient reaches the live (non-dead) columns of pre_activation through this loss.
    live_grad = pre_activation.grad[:, 3:]
    torch.testing.assert_close(live_grad, torch.zeros_like(live_grad))
    # Detaching `residual` means AuxK contributes no gradient to it at all.
    assert residual.grad is None


def test_auxk_loss_is_zero_when_no_feature_is_dead() -> None:
    n_features, in_dim = 4, 3
    pre_activation = torch.rand(2, n_features)
    residual = torch.rand(2, in_dim)
    w_dec = torch.rand(n_features, in_dim)
    dead_steps = torch.zeros(n_features)

    loss = auxk_loss(pre_activation, residual, dead_steps, dead_window=10, k_aux=2, w_dec=w_dec)
    assert float(loss.item()) == 0.0


def test_update_dead_steps_resets_on_firing_and_advances_otherwise() -> None:
    dead_steps = torch.tensor([0.0, 5.0, 20.0])
    codes = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # feature 0 fires, 1 and 2 do not

    updated = update_dead_steps(dead_steps, codes, batch_size=2)

    np.testing.assert_array_equal(updated.numpy(), np.array([0.0, 7.0, 22.0]))


def test_topk_activation_zeroes_all_but_the_top_k() -> None:
    pre = torch.tensor([[3.0, -1.0, 2.0, 5.0, 0.5]])
    codes = topk_activation(pre, k=2)
    assert (codes > 0).sum().item() == 2
    assert (codes >= 0).all()
    # the two largest ReLU values (5.0 at index 3, 3.0 at index 0) survive, in place
    expected = np.array([[3.0, 0.0, 0.0, 5.0, 0.0]])
    np.testing.assert_allclose(codes.numpy(), expected)


# =====================================================================================
# Producer (task 2.1, design.md decision 3)
# =====================================================================================


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource` (same pattern as
    `tests/core/test_heads.py::_composition`)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-sae-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _produce_sae(
    combined,
    spec,
    model,
    identity,
    tmp_path,
    *,
    site: str = _SITE,
    tokens: str = "cls",
    k: int = _PRODUCER_K,
    expansion: int = _PRODUCER_EXPANSION,
    limit: int | None = _PRODUCER_LIMIT,
    seed: int = _PRODUCER_SEED,
    store: ArtifactStore | None = None,
    lrs=(1e-3, 3e-3),
    steps: int = _PRODUCER_STEPS,
    batch_size: int = _PRODUCER_BATCH_SIZE,
    **extra,
):
    store = store if store is not None else ArtifactStore(tmp_path / "store")
    artifact = produce_sae(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        site=site,
        tokens=tokens,
        k=k,
        expansion=expansion,
        lrs=lrs,
        steps=steps,
        batch_size=batch_size,
        limit=limit,
        seed=seed,
        device=_DEVICE,
        **extra,
    )
    return artifact, store


# == Requirement: "Normalization in raw units" (producer half) =================================


def test_sae_producer_stored_normalizer_reproduces_the_transform_fit_sae_actually_saw(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch
) -> None:
    """Scenario "Affine in raw units": the stored `mu`/`scale` are a single global mean and
    scalar -- applying `(raw - mu) / scale` to the *actual* raw training activations (pulled
    independently through `produce_activations`, flattened the same way `produce_sae` does, and
    restricted to the producer's own recorded `fit_clusters`/`val_clusters`) reproduces, row for
    row, the exact `x_fit`/`x_val` arrays `fit_sae` was called with (captured via a spy,
    following this file's existing spy pattern). A per-example (non-affine) normalizer -- e.g.
    one that divides each row by its own norm -- would make `fit_sae` see something other than
    this single global affine transform of the raw data, and this test would catch that (failure
    mode "normalization that is not affine in raw units"). This does not merely check that the
    artifact's own `mu`/`scale`/`W_dec`/`b_dec` are self-consistent under the `atoms`/`offset`
    formula (an identity that holds for any linear encode/decode regardless of what normalizer
    was actually used) -- it checks that `mu`/`scale` reproduce the transform actually applied
    to training data."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    import worldmodel_dx.core.artifacts.sae as sae_module

    real_fit_sae = sae_module.fit_sae
    captured: dict[str, np.ndarray] = {}

    def _spy(x_fit, x_val, **kwargs):
        captured["x_fit"] = np.array(x_fit, copy=True)
        captured["x_val"] = np.array(x_val, copy=True)
        return real_fit_sae(x_fit, x_val, **kwargs)

    monkeypatch.setattr(sae_module, "fit_sae", _spy)

    artifact, store = _produce_sae(combined, spec, model, identity, tmp_path)

    assert "x_fit" in captured and "x_val" in captured

    mu = artifact.arrays["mu"].astype(np.float64)
    scale = float(artifact.arrays["scale"])
    fit_clusters = set(artifact.meta["fit_clusters"])
    val_clusters = set(artifact.meta["val_clusters"])

    # Pull the actual raw training activations independently (same site/tokens/limit/seed, so
    # this reuses the cached artifact rather than retraining), and flatten them the same way
    # `produce_sae` does (`_flatten_samples` is a pure reshape helper, not part of what this
    # test is checking).
    train_activations = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=_PRODUCER_LIMIT,
        seed=_PRODUCER_SEED,
        device=_DEVICE,
        sites=[_SITE],
        tokens="cls",
    )
    raw = train_activations.arrays[f"act.{_SITE}"].astype(np.float32)
    window_episodes = train_activations.arrays["window_episodes"]
    samples, sample_episodes = _flatten_samples(raw, window_episodes)

    fit_mask = np.isin(sample_episodes, list(fit_clusters))
    val_mask = np.isin(sample_episodes, list(val_clusters))
    expected_x_fit = ((samples[fit_mask].astype(np.float64) - mu) / scale).astype(np.float32)
    expected_x_val = ((samples[val_mask].astype(np.float64) - mu) / scale).astype(np.float32)

    np.testing.assert_allclose(captured["x_fit"], expected_x_fit, atol=1e-5)
    np.testing.assert_allclose(captured["x_val"], expected_x_val, atol=1e-5)


# == Requirement: "Training discipline" =========================================================


def test_sae_producer_never_reads_or_produces_a_test_split(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch
) -> None:
    """Scenario "Test never read": the producer's identity names only train activations, and
    `produce_activations` is only ever called with `split="train"` (failure mode "the test
    split read or produced")."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    import worldmodel_dx.core.artifacts.sae as sae_module
    from worldmodel_dx.core.artifacts.activations import produce_activations as real_produce

    splits_seen: list[str] = []

    def _spy(*args, **kwargs):
        splits_seen.append(kwargs.get("split"))
        return real_produce(*args, **kwargs)

    monkeypatch.setattr(sae_module, "produce_activations", _spy)

    artifact, _store = _produce_sae(combined, spec, model, identity, tmp_path)

    assert splits_seen == ["train"]
    assert isinstance(artifact.meta["inputs"]["activations"], str)
    assert "test" not in artifact.meta["inputs"]


def test_sae_producer_selects_on_validation_not_training_loss(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Selection on validation": with a grid of two learning rates where one clearly
    diverges, the stored grid metrics and the selected rate point to the other one -- never the
    diverging rate's own (lower, on a diverged run, often still-small) training loss (failure
    mode "lr selected on training loss")."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    stable_lr = 1e-3
    diverging_lr = 50.0
    artifact, _store = _produce_sae(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        lrs=(stable_lr, diverging_lr),
    )

    grid_val_nmse = artifact.arrays["grid.val_nmse"]
    assert grid_val_nmse.shape == (2,)
    # The diverging rate must actually score much worse -- otherwise this scenario tests
    # nothing (a non-finite score also counts as "much worse").
    assert not np.isfinite(grid_val_nmse[1]) or grid_val_nmse[1] > 10 * grid_val_nmse[0]
    selected_lr = artifact.meta["selected_lr"]
    assert selected_lr == pytest.approx(stable_lr)


def test_sae_producer_splits_by_episode_even_with_tokens_all(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode "`tokens: all` splitting a window's tokens across fit and validation":
    fit and validation clusters are disjoint episode sets, both subsets of the train split's
    own episodes -- true regardless of how many per-window samples `tokens: all` produces."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    artifact, _store = _produce_sae(
        combined, spec, model, identity, tmp_path, tokens="all", limit=24
    )

    fit_clusters = set(artifact.meta["fit_clusters"])
    val_clusters = set(artifact.meta["val_clusters"])
    assert fit_clusters & val_clusters == set()
    assert fit_clusters and val_clusters


def test_sae_producer_retrains_on_fit_plus_validation(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch
) -> None:
    """Failure mode "no retrain on fit plus validation": the producer passes `fit_sae` a real,
    non-trivial fit/validation split (both non-empty) -- `fit_sae` itself already retrains on
    their concatenation (task 1.1's own contract), so a producer that instead puts everything
    in `x_fit` and nothing in `x_val` would defeat both that retrain and validation-based
    selection."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    import worldmodel_dx.core.artifacts.sae as sae_module

    real_fit_sae = sae_module.fit_sae
    seen_shapes: list[tuple[int, int]] = []

    def _spy(x_fit, x_val, **kwargs):
        seen_shapes.append((x_fit.shape[0], x_val.shape[0]))
        return real_fit_sae(x_fit, x_val, **kwargs)

    monkeypatch.setattr(sae_module, "fit_sae", _spy)

    artifact, _store = _produce_sae(combined, spec, model, identity, tmp_path)

    assert len(seen_shapes) == 1
    fit_rows, val_rows = seen_shapes[0]
    fit_clusters = artifact.meta["fit_clusters"]
    val_clusters = artifact.meta["val_clusters"]
    assert fit_rows > 0 and val_rows > 0
    assert len(fit_clusters) > 0 and len(val_clusters) > 0


def test_same_sae_request_reuses_the_artifact_without_retraining(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch
) -> None:
    """Failure mode "a cached SAE retrained": the same request resolved twice keeps the same
    id, and the second resolution never calls `fit_sae`."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    first, _store = _produce_sae(combined, spec, model, identity, tmp_path, store=store)
    assert first.cache_status == "computed"

    import worldmodel_dx.core.artifacts.sae as sae_module

    calls = 0
    real_fit_sae = sae_module.fit_sae

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_fit_sae(*args, **kwargs)

    monkeypatch.setattr(sae_module, "fit_sae", _spy)

    second, _store = _produce_sae(combined, spec, model, identity, tmp_path, store=store)

    assert second.hash == first.hash
    assert second.cache_status == "reused"
    assert calls == 0


# == Requirement: "SAE artifact content and identity" ===========================================


def test_sae_artifact_stores_every_declared_array(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    artifact, _store = _produce_sae(combined, spec, model, identity, tmp_path)

    for name in (
        "W_enc",
        "b_enc",
        "W_dec",
        "b_dec",
        "mu",
        "scale",
        "curve.train_loss",
        "curve.val_nmse",
        "grid.val_nmse",
        "feature.max_code",
        "feature.fire_count",
    ):
        assert name in artifact.arrays, f"missing array {name!r}"

    n_features = _PRODUCER_EXPANSION * 32
    assert artifact.arrays["W_dec"].shape == (n_features, 32)
    assert artifact.arrays["feature.max_code"].shape == (n_features,)
    assert artifact.arrays["feature.fire_count"].shape == (n_features,)


def test_sae_artifact_id_changes_with_k(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "k changes the id" (also covers the failure mode "an id that ignores `k`,
    `tokens` or the activations id": `tokens` and the activations id are checked the same way
    below)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    k2, _store = _produce_sae(combined, spec, model, identity, tmp_path, store=store, k=2)
    k1, _store = _produce_sae(combined, spec, model, identity, tmp_path, store=store, k=1)
    assert k2.hash != k1.hash

    cls_tokens, _store = _produce_sae(
        combined, spec, model, identity, tmp_path, store=store, tokens="cls"
    )
    mean_tokens, _store = _produce_sae(
        combined, spec, model, identity, tmp_path, store=store, tokens="mean"
    )
    assert cls_tokens.hash != mean_tokens.hash

    limit_a, _store = _produce_sae(combined, spec, model, identity, tmp_path, store=store, limit=24)
    limit_b, _store = _produce_sae(combined, spec, model, identity, tmp_path, store=store, limit=32)
    assert limit_a.hash != limit_b.hash  # a different activations id (different limit)
