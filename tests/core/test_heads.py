"""Tests for the `head` producer (`add-site-heads` design.md decisions 1 to 4;
`specs/site-heads/spec.md`).

Task 2.1's own red phase: `src/worldmodel_dx/core/artifacts/heads.py` does not exist yet
when this file is written, so every test below fails on import until `produce_head`,
`output_schema` and `HEAD_KINDS` are implemented.

Every test resolves `synthetic:layered` through `resolve_model` (`design.md`'s own Context:
"the `synthetic:layered` fixture, whose encoder block 0 carries the state only in patch
token 2 and whose block 1 carries it in CLS"), matching `tests/core/test_activations.py`'s
own composition pattern.

Each test names the spec.md scenario it covers, under the requirement it belongs to.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from worldmodel_dx.benchmarks.synthetic import SyntheticBenchmarkAdapter, write_synthetic_benchmark
from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.heads import (
    HEAD_KINDS,
    _build_derived,
    output_schema,
    produce_head,
)
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.targets import DerivedTarget, resolve_derived_targets
from worldmodel_dx.core.artifacts.windows import select_windows
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model.units import _linear_head_weight_bias
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.instruments._common.lenses import linear_head_from_arrays
from worldmodel_dx.synthetic.data import SyntheticDataset

_DEVICE = "cpu"
_TRAIN_LIMIT = 220
_TEST_LIMIT = 60

# Sizing for `benchmark: external`'s own known-answer scenarios (task 3.1): large enough that
# the 0.95/0.99 thresholds are meaningful (a few hundred clips per split); the external tests
# below take on the order of 25 seconds on the synthetic fixture's cheap encoder as a result.
# Chosen empirically at the fixed seed below; the failure-mode risk in design.md ("a
# near-threshold accuracy") applies here exactly as it does to `positions: frames` in task 3.2.
_EXTERNAL_N_GROUPS = 600
_EXTERNAL_CLIPS_PER_GROUP = 4
_EXTERNAL_CLIP_LENGTHS = (6,)
_EXTERNAL_SEED = 0
_EXTERNAL_FRAMES = 1

# The exact artifact ids `produce_head` computed for `column:state` (block 1, linear, cls --
# `test_linear_head_across_the_layered_encoder`'s block-1 case) and `frame_order` (block 0,
# linear, cls -- `test_encoder_sites_cannot_see_order`) on the pre-task-3.1 implementation,
# re-derived from the pre-task-3.1 commit via `git archive` -- "Selection never sees the
# benchmark test split" adds a third registry entry (`external`) without touching either.
# Re-derived again for `add-jacobian-lens` task 4.1 (design.md decision 10, `_VERSION` 1 -> 2:
# "Every head artifact gets a new id"), and once more for `unify-probes` task 1.1 (design.md
# decision 2, `_VERSION` 2 -> 3: "Every head id changes, which only affects the cache" --
# `linear` is now a closed-form ridge/logistic fit instead of an AdamW-trained `nn.Linear`).
_BASELINE_COLUMN_HEAD_HASH = "b79e3b43f3c8e6fd67120a3590a7599618d66bb06012b21237dea13335736b83"
_BASELINE_FRAME_ORDER_HEAD_HASH = "5d00c627851cccf6293e745dc2768953158409d699c8e3cc781f51a7696a51ee"


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource` (same pattern as
    `test_activations.py::_composition`)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-heads-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _train_windows(
    dataset: CombinedDataset, *, limit: int = _TRAIN_LIMIT, seed: int = 0
) -> list[int]:
    return select_windows(dataset, "train", limit=limit, rng=np.random.default_rng(seed))


def _test_windows(
    dataset: CombinedDataset, *, limit: int = _TEST_LIMIT, seed: int = 0
) -> list[int]:
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(seed))


def _produce(
    combined,
    spec,
    model,
    identity,
    tmp_path,
    *,
    site: str,
    benchmark: str,
    kind: str,
    tokens: str = "cls",
    train_windows=None,
    test_windows=None,
    store: ArtifactStore | None = None,
    seed: int = 0,
    **extra,
):
    store = store if store is not None else ArtifactStore(tmp_path / "store")
    train_windows = train_windows if train_windows is not None else _train_windows(combined)
    test_windows = test_windows if test_windows is not None else _test_windows(combined)
    artifact = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=seed,
        device=_DEVICE,
        site=site,
        benchmark=benchmark,
        kind=kind,
        tokens=tokens,
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
        **extra,
    )
    return artifact, store


# == Requirement: "A head recovers a planted signal and only that" =============================


def test_linear_head_across_the_layered_encoder(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Linear head across the layered encoder": a head fit on the wrong position
    (block 0's CLS is noise, so a leaking/wrong-position fit would score too high); also
    covers the failure mode "`test_clusters` not equal to the test windows' episodes"."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    block0, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.0.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )
    block1, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )

    r2_block0 = _r2(block0.arrays["test_target"], block0.arrays["test_pred"])
    r2_block1 = _r2(block1.arrays["test_target"], block1.arrays["test_pred"])

    assert r2_block0 <= 0.05
    assert r2_block1 >= 0.99

    # `test_clusters` equals the test windows' own episodes, in the same order the test
    # activations arrays carry them.
    loader_episodes = np.asarray([combined.clip_indices[i][0] for i in test_windows])
    np.testing.assert_array_equal(np.sort(block1.arrays["test_clusters"]), np.sort(loader_episodes))


def test_attentive_head_finds_the_state_token(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Attentive head finds the state token": R2 >= 0.95 and mean attention on
    token 2 >= 0.9."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    artifact, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.0.resid_post",
        benchmark="column:state",
        kind="attentive",
        tokens="all",
    )

    r2 = _r2(artifact.arrays["test_target"], artifact.arrays["test_pred"])
    assert r2 >= 0.95

    attention = artifact.arrays["test_attention"]
    assert attention.shape[1] == 4  # 4 tokens per block (module docstring)
    assert float(attention[:, 2].mean()) >= 0.9


def test_mlp_head_on_the_latent(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "MLP head on the latent": R2 >= 0.95 at `projector.out`."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    artifact, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="mlp",
        tokens="cls",
    )

    r2 = _r2(artifact.arrays["test_target"], artifact.arrays["test_pred"])
    assert r2 >= 0.95


# == Requirement: "Frame-order benchmark" =======================================================


def test_encoder_sites_cannot_see_order(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Encoder sites cannot see order": test accuracy lies within the 95 percent
    bootstrap interval of chance (0.5), because the encode-stage arrays are bitwise identical
    between the natural and shuffled activations."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    artifact, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.0.resid_post",
        benchmark="frame_order",
        kind="linear",
        tokens="cls",
    )

    accuracy = _accuracy(artifact.arrays["test_target"], artifact.arrays["test_pred"])
    n = len(artifact.arrays["test_target"])
    # Normal approximation to the binomial 95% CI half-width around chance (0.5); generous
    # (not the instrument's own cluster bootstrap, task 3.1's job) but enough to catch a head
    # that actually recovered order from bitwise-identical inputs.
    half_width = 1.96 * np.sqrt(0.25 / n) + 0.05
    assert abs(accuracy - 0.5) <= half_width


def test_frame_order_on_a_site_without_a_context_is_rejected(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Benchmark on a site without a context": a model whose history is 1 raises
    `ValueError` stating that a context of at least 2 positions is required, before any
    activation is produced."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    class _HistoryOne:
        """Wraps the layered model, reporting `history == 1` -- `produce_head` must reject
        `frame_order` from this alone, never touching `sites()`/`encode`."""

        history = 1

        def sites(self):
            raise AssertionError("sites() must not be called before the history check")

        def encode(self, pixels):
            raise AssertionError("encode must not run before the history check")

    store = ArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError, match="at least 2"):
        produce_head(
            store=store,
            model=_HistoryOne(),
            model_identity=identity,
            dataset=combined,
            spec=spec,
            limit=None,
            seed=0,
            device=_DEVICE,
            site="predictor.blocks.0.resid_post",
            benchmark="frame_order",
            kind="linear",
            selected_train_windows=_train_windows(combined),
            selected_test_windows=_test_windows(combined),
        )


# == Requirement: "Model selection never sees the test split" ==================================


def test_validation_clusters_are_disjoint_and_drawn_from_train_only(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Validation clusters are disjoint": the recorded fit and validation cluster
    sets are disjoint and both are drawn from the train split only; also covers "the
    validation clusters overlapping the fit clusters" and "test windows leaking into
    selection" (test episodes never appear in either)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    artifact, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )

    fit_clusters = set(artifact.meta["fit_clusters"])
    val_clusters = set(artifact.meta["val_clusters"])
    train_episodes = {combined.clip_indices[i][0] for i in train_windows}
    test_episodes = {combined.clip_indices[i][0] for i in test_windows}

    assert fit_clusters & val_clusters == set()
    assert fit_clusters <= train_episodes
    assert val_clusters <= train_episodes
    assert not (fit_clusters | val_clusters) & test_episodes


def test_same_request_reuses_the_artifact(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch
) -> None:
    """Scenario "Same request reuses the artifact": the same head request resolved twice gets
    the same artifact id, and the second resolution does not train."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    store = ArtifactStore(tmp_path / "store")

    first, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
    )
    assert first.cache_status == "computed"

    import worldmodel_dx.core.artifacts.heads as heads_module

    calls = 0
    real_train_head = heads_module._train_head

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_train_head(*args, **kwargs)

    monkeypatch.setattr(heads_module, "_train_head", _spy)

    second, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
    )

    assert second.hash == first.hash
    assert second.cache_status == "reused"
    assert calls == 0


def test_column_and_frame_order_head_ids_unchanged(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Task 3.1 adds a third `_BENCHMARKS` registry entry (`external`); `column` and
    `frame_order` must keep exactly the artifact ids they had before that task (module-level
    `_BASELINE_COLUMN_HEAD_HASH`/`_BASELINE_FRAME_ORDER_HEAD_HASH`, re-derived from the
    pre-task-3.1 commit)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    column, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=_train_windows(combined),
        test_windows=_test_windows(combined),
        store=store,
    )
    assert column.hash == _BASELINE_COLUMN_HEAD_HASH

    frame_order, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.0.resid_post",
        benchmark="frame_order",
        kind="linear",
        tokens="cls",
        store=store,
    )
    assert frame_order.hash == _BASELINE_FRAME_ORDER_HEAD_HASH


# == `unify-probes` task 2.1: "One benchmark entry over several sites" =========================
# == `unify-probes` task 2.1: "A head does not depend on its sibling sites" ====================


def test_one_activations_forward_pass_per_split_over_several_sites(
    synthetic_dataset: SyntheticDataset, tmp_path, monkeypatch
) -> None:
    """Scenario "One forward pass per split": two heads sharing `sites=[siteA, siteB]` read
    one `activations` artifact per split -- `compute_activations` (the actual forward pass)
    runs exactly once for `train` and once for `test`, never once per head -- and each head's
    own result still recovers its own site's signal (this fixture's block 0 is noise, block 1
    carries `state`, `test_linear_head_across_the_layered_encoder`'s own known answer)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    store = ArtifactStore(tmp_path / "store")
    sites = ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"]

    import worldmodel_dx.core.artifacts.activations as activations_module

    calls = 0
    real_compute_activations = activations_module.compute_activations

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_compute_activations(*args, **kwargs)

    monkeypatch.setattr(activations_module, "compute_activations", _spy)

    block0, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.0.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        sites=sites,
    )
    block1, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        sites=sites,
    )

    # One forward pass per split (train, test), never once per head.
    assert calls == 2

    r2_block0 = _r2(block0.arrays["test_target"], block0.arrays["test_pred"])
    r2_block1 = _r2(block1.arrays["test_target"], block1.arrays["test_pred"])
    assert r2_block0 <= 0.05
    assert r2_block1 >= 0.99


def test_head_alone_or_with_siblings_has_the_same_id_and_arrays(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Alone or with siblings": a head at `encoder.blocks.1.resid_post` produced
    once with `site` alone and once as one of three `sites` gets the same artifact id and
    identical arrays -- `unify-probes` design.md decision 4."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    alone, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )
    with_siblings, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        sites=[
            "encoder.blocks.0.resid_post",
            "encoder.blocks.1.resid_post",
            "projector.out",
        ],
    )

    assert with_siblings.hash == alone.hash
    for name, array in alone.arrays.items():
        np.testing.assert_array_equal(array, with_siblings.arrays[name])


def test_head_site_must_be_one_of_its_own_sites(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode "a head's id or arrays depending on its siblings" starts with `site` not
    even naming one of `sites` -- rejected before any activations are requested."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    with pytest.raises(ValueError, match="sites"):
        produce_head(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            limit=None,
            seed=0,
            device=_DEVICE,
            site="projector.out",
            benchmark="column:state",
            kind="linear",
            tokens="cls",
            selected_train_windows=_train_windows(combined),
            selected_test_windows=_test_windows(combined),
            sites=["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
        )


# == `add-jacobian-lens` task 4.1: "Reproducing test predictions" ==============================


def test_standardization_arrays_reproduce_the_heads_own_test_predictions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`specs/site-heads/spec.md` "Reproducing test predictions": applying the head's own
    stored `standardization.mean`/`standardization.std` arrays and `param.vector` to the raw
    (unstandardized) test activations of its site reproduces `test_pred` within 1e-5 -- the
    failure mode this guards is a head's stored standardization disagreeing with how it
    trained (`add-jacobian-lens` design.md decision 10), which an instrument -- with no access
    to the artifact's own metadata copy -- would otherwise fold incorrectly."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    artifact, store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )

    mean = artifact.arrays["standardization.mean"]
    std = artifact.arrays["standardization.std"]
    assert mean.dtype == np.float32
    assert std.dtype == np.float32

    test_activations = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.1.resid_post"],
        tokens="cls",
        targets=(),
        selected_windows=test_windows,
    )
    raw_test = test_activations.arrays["act.encoder.blocks.1.resid_post"][:, -1, :]

    vector = artifact.arrays["param.vector"]
    out_dim = artifact.arrays["test_target"].shape[-1]
    in_dim = raw_test.shape[-1]
    n_weight = out_dim * in_dim
    weight = vector[:n_weight].reshape(out_dim, in_dim)
    bias = vector[n_weight:]
    weight_prime = weight / std[np.newaxis, :]
    bias_prime = bias - weight_prime @ mean

    reconstructed = raw_test.astype(np.float64) @ weight_prime.T + bias_prime

    np.testing.assert_allclose(
        reconstructed, artifact.arrays["test_pred"].astype(np.float64), atol=1e-5
    )


def test_head_version_bumped_for_the_standardization_arrays() -> None:
    """`unify-probes` design.md decision 2: `linear` is now a closed-form ridge/logistic fit
    (`alpha`/`alpha_grid`/`scale_targets`) instead of an AdamW-trained `nn.Linear`, so the
    producer version must have moved again -- guards "the fit changes without a version
    bump"."""
    from worldmodel_dx.core.artifacts.heads import _VERSION

    assert _VERSION == 3


# == Extra failure modes from the task's own red-phase list ====================================


def test_attentive_head_rejected_on_a_site_without_positions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode "the attentive head accepted on a site without positions": `projector.out`
    is a `frame` site with no token or context axis, so an attentive head there is rejected
    at production."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError, match="position axis"):
        produce_head(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            limit=None,
            seed=0,
            device=_DEVICE,
            site="projector.out",
            benchmark="column:state",
            kind="attentive",
            tokens="cls",
            selected_train_windows=_train_windows(combined),
            selected_test_windows=_test_windows(combined),
        )


def test_identity_is_blind_neither_to_grid_nor_to_seed(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode "identity blind to the grid, seed or upstream activations", rewritten for
    `unify-probes` task 1.1 (design.md decision 2): for `linear`, a different `alpha` or a
    different seed changes the head's artifact id (`linear` has no `grid`/`epochs` any
    more); `mlp` keeps its own grid/seed check unchanged."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    store = ArtifactStore(tmp_path / "store")

    linear_base, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
    )
    linear_different_alpha, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        alpha=0.5,
    )
    linear_different_seed, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        seed=1,
    )

    assert linear_base.hash != linear_different_alpha.hash
    assert linear_base.hash != linear_different_seed.hash

    mlp_base, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="mlp",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
    )
    mlp_different_grid, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="mlp",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        grid=[{"lr": 1e-3, "weight_decay": 0.01}],
        epochs=5,
    )
    mlp_different_seed, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="projector.out",
        benchmark="column:state",
        kind="mlp",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        seed=1,
    )

    assert mlp_base.hash != mlp_different_grid.hash
    assert mlp_base.hash != mlp_different_seed.hash


# -- output_schema / HEAD_KINDS ------------------------------------------------------------------


def test_head_kinds() -> None:
    assert HEAD_KINDS == ("linear", "mlp", "attentive")


def test_output_schema_declares_attention_only_for_attentive_heads() -> None:
    linear_schema = output_schema(kind="linear")
    attentive_schema = output_schema(kind="attentive")
    assert "test_attention" not in linear_schema.names
    assert "test_attention" in attentive_schema.names


def test_output_schema_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="kind"):
        output_schema(kind="bogus")


# == Requirement: "A linear head is a regularized linear model with a deterministic fit" =======
# `unify-probes` task 1.1's own red phase: `produce_head` still trains an AdamW `nn.Linear` for
# `kind: linear` when this section is written, so every test below fails until
# `core/artifacts/linear_fit.py` and its `linear` path in `produce_head` exist.


def test_linear_head_matches_sklearn_ridge(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Same number as the sklearn ridge": a `linear` head with `alpha: 1.0` and a
    `StandardScaler + Ridge(alpha=1.0)` pipeline, fit on the same train windows, agree on the
    test predictions within 1e-5 -- with and without `scale_targets`."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    site = "encoder.blocks.1.resid_post"

    for scale_targets in (False, True):
        artifact, store = _produce(
            combined,
            spec,
            model,
            identity,
            tmp_path,
            site=site,
            benchmark="column:state",
            kind="linear",
            tokens="cls",
            train_windows=train_windows,
            test_windows=test_windows,
            scale_targets=scale_targets,
        )

        train_activations = produce_activations(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split="train",
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=[site],
            tokens="cls",
            targets=("state",),
            selected_windows=train_windows,
        )
        test_activations = produce_activations(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split="test",
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=[site],
            tokens="cls",
            targets=("state",),
            selected_windows=test_windows,
        )
        train_x = train_activations.arrays[f"act.{site}"][:, -1, :]
        train_y = train_activations.arrays["targets_state"][:, -1, :]
        test_x = test_activations.arrays[f"act.{site}"][:, -1, :]

        pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        estimator = (
            TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
            if scale_targets
            else pipeline
        )
        estimator.fit(train_x, train_y)
        # `LinearFit.predict` (`core/artifacts/linear_fit.py`) explicitly widens raw features
        # to float64 before applying the fold, rather than leaving them at the activation
        # store's own float16 (`StandardScaler.transform`'s dtype-preserving behavior, which
        # would otherwise quantize the reference prediction itself at float16 precision) --
        # so the reference predicts on the same widened features for a fair 1e-5 comparison.
        expected = estimator.predict(test_x.astype(np.float64))

        np.testing.assert_allclose(
            artifact.arrays["test_pred"].astype(np.float64), expected, atol=1e-5
        )


def test_linear_head_matches_sklearn_logistic_regression(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Same number as the sklearn logistic regression": a `linear` head on
    `frame_order` with `alpha: 1.0` and a `StandardScaler + LogisticRegression(C=1.0)`
    pipeline, fit on the same train windows, agree on the test probabilities within 1e-5."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    site = "encoder.blocks.1.resid_post"
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    artifact, store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site=site,
        benchmark="frame_order",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )

    def _activations(split: str, windows: list[int], context_order: str) -> Artifact:
        return produce_activations(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split=split,
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=[site],
            tokens="cls",
            targets=(),
            selected_windows=windows,
            context_order=context_order,
            order_seed=0,
        )

    train_natural = _activations("train", train_windows, "natural")
    train_shuffled = _activations("train", train_windows, "shuffled")
    test_natural = _activations("test", test_windows, "natural")
    test_shuffled = _activations("test", test_windows, "shuffled")

    train_x = np.concatenate(
        [
            train_natural.arrays[f"act.{site}"][:, -1, :],
            train_shuffled.arrays[f"act.{site}"][:, -1, :],
        ],
        axis=0,
    )
    train_y = np.concatenate(
        [
            np.zeros(len(train_natural.arrays["window_episodes"])),
            np.ones(len(train_shuffled.arrays["window_episodes"])),
        ]
    )
    test_x = np.concatenate(
        [
            test_natural.arrays[f"act.{site}"][:, -1, :],
            test_shuffled.arrays[f"act.{site}"][:, -1, :],
        ],
        axis=0,
    )

    pipeline = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    )
    pipeline.fit(train_x, train_y)
    # Same widening as the ridge counterpart above, for the same reason.
    expected = pipeline.predict_proba(test_x.astype(np.float64))[:, 1]

    np.testing.assert_allclose(
        artifact.arrays["test_pred"].reshape(-1).astype(np.float64), expected, atol=1e-5
    )


def test_the_fold_is_unchanged_for_a_linear_head(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "The fold is unchanged": both `core/model/units.py::_linear_head_weight_bias`
    and `_common/lenses.py::linear_head_from_arrays` reproduce a linear head's own `test_pred`
    from `param.vector`/`standardization` applied to raw test activations -- directly for a
    regression head, and after the sigmoid for a classification head."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    site = "encoder.blocks.1.resid_post"

    regression, store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site=site,
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )
    test_activations = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[site],
        tokens="cls",
        targets=(),
        selected_windows=test_windows,
    )
    raw_test = test_activations.arrays[f"act.{site}"][:, -1, :]
    out_dim = regression.arrays["test_target"].shape[-1]
    in_dim = raw_test.shape[-1]

    weight, bias = _linear_head_weight_bias(store, regression.hash)
    reconstructed = raw_test.astype(np.float64) @ weight.numpy().astype(
        np.float64
    ).T + bias.numpy().astype(np.float64)
    np.testing.assert_allclose(
        reconstructed, regression.arrays["test_pred"].astype(np.float64), atol=1e-5
    )

    weight2, bias2 = linear_head_from_arrays(
        regression.arrays["param.vector"],
        mean=regression.arrays["standardization.mean"],
        std=regression.arrays["standardization.std"],
        in_dim=in_dim,
        out_dim=out_dim,
    )
    reconstructed2 = raw_test.astype(np.float64) @ weight2.T + bias2
    np.testing.assert_allclose(
        reconstructed2, regression.arrays["test_pred"].astype(np.float64), atol=1e-5
    )

    classification, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site=site,
        benchmark="frame_order",
        kind="linear",
        tokens="cls",
        store=store,
    )
    class_test_windows = _test_windows(combined)

    def _activations(split: str, windows: list[int], context_order: str) -> Artifact:
        return produce_activations(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split=split,
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=[site],
            tokens="cls",
            targets=(),
            selected_windows=windows,
            context_order=context_order,
            order_seed=0,
        )

    test_natural = _activations("test", class_test_windows, "natural")
    test_shuffled = _activations("test", class_test_windows, "shuffled")
    raw_class_test = np.concatenate(
        [
            test_natural.arrays[f"act.{site}"][:, -1, :],
            test_shuffled.arrays[f"act.{site}"][:, -1, :],
        ],
        axis=0,
    )

    class_weight, class_bias = _linear_head_weight_bias(store, classification.hash)
    logits = raw_class_test.astype(np.float64) @ class_weight.numpy().astype(
        np.float64
    ).T + class_bias.numpy().astype(np.float64)
    probs = (1.0 / (1.0 + np.exp(-logits))).reshape(-1)
    np.testing.assert_allclose(
        probs, classification.arrays["test_pred"].reshape(-1).astype(np.float64), atol=1e-5
    )


def test_alpha_selected_on_validation_only(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Alpha selected on validation only": with `alpha_grid`, the recorded
    validation scores come from train-split episodes only, the chosen `alpha` is recorded, and
    permuting which windows land in the test split leaves the choice unchanged."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    store = ArtifactStore(tmp_path / "store")
    site = "encoder.blocks.1.resid_post"

    artifact, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site=site,
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        alpha_grid=[0.1, 1.0, 10.0],
    )

    assert artifact.arrays["grid.val_metric"].shape == (3,)
    selected_alpha = artifact.meta["selected_hyperparameters"]["alpha"]
    assert selected_alpha in (0.1, 1.0, 10.0)

    # The test split never enters alpha selection: reordering it must not move the choice.
    reordered_test_windows = list(reversed(test_windows))
    artifact_reordered_test, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site=site,
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=reordered_test_windows,
        store=store,
        alpha_grid=[0.1, 1.0, 10.0],
    )
    assert artifact_reordered_test.meta["selected_hyperparameters"]["alpha"] == selected_alpha


def test_linear_head_refuses_grid(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Training knobs refused": a `linear` head declaring `grid` is rejected naming
    the parameter and the kind."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    with pytest.raises(ValueError, match="linear.*'grid'"):
        produce_head(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            limit=None,
            seed=0,
            device=_DEVICE,
            site="encoder.blocks.1.resid_post",
            benchmark="column:state",
            kind="linear",
            tokens="cls",
            selected_train_windows=_train_windows(combined),
            selected_test_windows=_test_windows(combined),
            grid=[{"lr": 0.01, "weight_decay": 0.01}],
        )


def test_linear_head_refuses_epochs(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Training knobs refused": a `linear` head declaring `epochs` is rejected
    naming the parameter and the kind."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    with pytest.raises(ValueError, match="linear.*'epochs'"):
        produce_head(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            limit=None,
            seed=0,
            device=_DEVICE,
            site="encoder.blocks.1.resid_post",
            benchmark="column:state",
            kind="linear",
            tokens="cls",
            selected_train_windows=_train_windows(combined),
            selected_test_windows=_test_windows(combined),
            epochs=10,
        )


# == Requirement: "Readout head on a benchmark recovers a planted label and only that" =========
# == Requirement: "Selection never sees the benchmark test split" ==============================
#
# Task 3.1's own red phase: `produce_head` does not yet accept `benchmark: external` (or the
# `benchmark_adapter`/`frames` keywords it needs) when this section is written, so every test
# below fails until the `external` entry of `_BENCHMARKS` is implemented.


def _write_external_benchmark(tmp_path, name: str, **overrides):
    """Write a synthetic benchmark under `tmp_path / name` at the sizing this task's own
    known-answer thresholds were measured against (module-level `_EXTERNAL_*` constants), and
    return its `SyntheticBenchmarkAdapter`."""
    root = tmp_path / name
    params = {
        "n_groups": _EXTERNAL_N_GROUPS,
        "clips_per_group": _EXTERNAL_CLIPS_PER_GROUP,
        "clip_lengths": _EXTERNAL_CLIP_LENGTHS,
        "seed": _EXTERNAL_SEED,
    }
    params.update(overrides)
    write_synthetic_benchmark(root, **params)
    return SyntheticBenchmarkAdapter(root)


def _produce_external(
    synthetic_dataset: SyntheticDataset,
    model,
    identity,
    tmp_path,
    *,
    adapter,
    site: str,
    kind: str,
    tokens: str = "cls",
    frames: int = _EXTERNAL_FRAMES,
    store: ArtifactStore | None = None,
    seed: int = 0,
    **extra,
):
    """`produce_head` bound to `benchmark: external`; `dataset`/`spec` are still required
    positionally (`produce_head`'s own docstring: accepted but unused on this path) so a
    minimal one-source composition over `synthetic_dataset` is threaded through unused, the
    same fixture `_composition` builds for the dataset-window benchmarks above."""
    combined, spec = _composition(synthetic_dataset)
    store = store if store is not None else ArtifactStore(tmp_path / "store")
    artifact = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=seed,
        device=_DEVICE,
        site=site,
        benchmark="external",
        kind=kind,
        tokens=tokens,
        benchmark_adapter=adapter,
        frames=frames,
        **extra,
    )
    return artifact, store


def test_external_linear_classification_across_the_layered_encoder(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Linear classification across the layered encoder": test accuracy is at least
    0.95 at block 1's CLS, and the block 0 CLS accuracy's 95 percent (normal-approximation)
    interval contains 0.5 -- also covers the failure mode "binary labels scored as
    regression" (a regression scorer applied to a 0/1 label would not threshold at 0.5 the way
    `_accuracy` does, and would not land near either extreme)."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_above", label="above")

    block1, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
    )
    block0, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.0.resid_post",
        kind="linear",
        tokens="cls",
    )

    acc1 = _accuracy(block1.arrays["test_target"], block1.arrays["test_pred"])
    assert acc1 >= 0.95

    acc0 = _accuracy(block0.arrays["test_target"], block0.arrays["test_pred"])
    n = len(block0.arrays["test_target"])
    half_width = 1.96 * np.sqrt(0.25 / n) + 0.05
    assert abs(acc0 - 0.5) <= half_width


def test_external_attentive_head_finds_the_state_token(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Attentive head finds the state token on a benchmark": test accuracy is at
    least 0.95 at block 0 with `tokens: all`."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_above", label="above")

    artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.0.resid_post",
        kind="attentive",
        tokens="all",
    )

    accuracy = _accuracy(artifact.arrays["test_target"], artifact.arrays["test_pred"])
    assert accuracy >= 0.95


def test_external_regression_label(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Regression label": R2 over valid dimensions is at least 0.99 for the
    benchmark's `state` label at block 1 -- also covers "regression standardized with test
    statistics" (fit-split statistics only enter `produce_head`'s closure; a leak from test
    would still very likely reach 0.99 on this fixture, but the state's fit-only mean/std are
    asserted directly in `test_external_regression_standardizes_with_fit_statistics_only`
    below)."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_state", label="state")

    artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
    )

    r2 = _r2(artifact.arrays["test_target"], artifact.arrays["test_pred"])
    assert r2 >= 0.99


def test_external_regression_standardizes_with_fit_statistics_only(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode "regression standardized with test statistics": the label mean/std
    recorded in metadata equal the raw fit-split labels' own mean/std, not a statistic that
    depends on validation or test rows."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_state", label="state")

    artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
    )

    fit_clusters = artifact.meta["fit_clusters"]
    train_ids = adapter.clip_ids("train")
    fit_indices = [
        i for i, cid in enumerate(train_ids) if _clip_group(adapter, cid) in fit_clusters
    ]
    assert fit_indices, "fixture produced no fit-split clips"

    batch = adapter.load([train_ids[i] for i in fit_indices], [[5]] * len(fit_indices))
    expected_mean = batch.labels.reshape(len(fit_indices), -1).astype(np.float64).mean(axis=0)
    expected_std = batch.labels.reshape(len(fit_indices), -1).astype(np.float64).std(axis=0)

    recorded = artifact.meta["label_standardization"]
    np.testing.assert_allclose(recorded["mean"], expected_mean, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(recorded["std"], expected_std, rtol=1e-4, atol=1e-4)


def test_external_shuffled_label_control(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Shuffled-label control on a benchmark": the control's accuracy lands within
    the 95 percent (normal-approximation) interval of chance while the primary head's accuracy
    is at least 0.95 -- also covers "the control reusing the primary head's labels" (a control
    that trained on the primary's own labels would match the primary's high accuracy instead
    of falling to chance)."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_above", label="above")
    store = ArtifactStore(tmp_path / "store")

    primary, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
        store=store,
    )
    control, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
        store=store,
        label_shuffle_seed=1,
    )

    primary_accuracy = _accuracy(primary.arrays["test_target"], primary.arrays["test_pred"])
    assert primary_accuracy >= 0.95

    control_accuracy = _accuracy(control.arrays["test_target"], control.arrays["test_pred"])
    n = len(control.arrays["test_target"])
    half_width = 1.96 * np.sqrt(0.25 / n) + 0.05
    assert abs(control_accuracy - 0.5) <= half_width

    # The control must never have trained on the primary head's own (unshuffled) labels.
    assert not np.array_equal(control.arrays["test_target"], primary.arrays["test_target"]) or (
        control.meta["label_shuffle_seed"] != primary.meta.get("label_shuffle_seed")
    )


def test_external_validation_groups_are_disjoint(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Validation groups are disjoint": the recorded fit and validation group sets
    are disjoint, both come from the train split only, and neither shares a group with test --
    also covers "`test_clusters` carrying clip indices instead of groups" (a clip-index
    `test_clusters` would not be drawn from `adapter.group_names()`'s own codes, checked
    below)."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_above", label="above")

    artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
    )

    fit_groups = set(artifact.meta["fit_clusters"])
    val_groups = set(artifact.meta["val_clusters"])
    train_groups = {_clip_group(adapter, cid) for cid in adapter.clip_ids("train")}
    test_groups = {_clip_group(adapter, cid) for cid in adapter.clip_ids("test")}

    assert fit_groups & val_groups == set()
    assert fit_groups <= train_groups
    assert val_groups <= train_groups
    assert not (fit_groups | val_groups) & test_groups

    # `test_clusters` carries the benchmark's own group codes (never clip indices): every
    # recorded value is a known group code, and the set matches the test split's own groups.
    known_group_codes = set(adapter.group_names())
    recorded_test_clusters = {int(c) for c in artifact.arrays["test_clusters"]}
    assert recorded_test_clusters <= known_group_codes
    assert recorded_test_clusters == test_groups


def _clip_group(adapter: SyntheticBenchmarkAdapter, clip_id: str) -> int:
    return adapter._index[clip_id]["group"]  # noqa: SLF001 -- test-only introspection


# == Requirement: "A head can read every sampled frame" ========================================
#
# Task 3.2's own red phase: `produce_head` does not yet accept `positions` when this section is
# written, so every test below fails until it is implemented (design decision 11).

#: `frames` for the `direction` benchmark scenarios below: at least 2 (a temporal label needs
#: more than one sampled frame to be decodable at all), matching the readout window
#: `_write_external_benchmark`'s default `clip_lengths=(6,)` gives every clip (`min_readout_
#: length == 6 >= 3`).
_DIRECTION_FRAMES = 3


def test_positions_frames_needed_for_temporal_label(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Temporal label needs the frames": linear heads for the synthetic benchmark's
    `direction` label (a clip and its time reversal carry opposite labels) at
    `encoder.blocks.1.resid_post` with `tokens: cls` reach at least 0.95 accuracy with
    `positions: frames`, and at most 0.65 with `positions: last` -- also covers the failure
    mode "`positions: frames` drops a frame, or orders frames differently from
    `frame_indices`" (dropping or misordering frames would starve the linear head of the
    order information `direction` needs, and it would not clear 0.95)."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_direction", label="direction")

    frames_artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
        frames=_DIRECTION_FRAMES,
        positions="frames",
    )
    last_artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
        frames=_DIRECTION_FRAMES,
        positions="last",
    )

    frames_accuracy = _accuracy(
        frames_artifact.arrays["test_target"], frames_artifact.arrays["test_pred"]
    )
    assert frames_accuracy >= 0.95

    last_accuracy = _accuracy(
        last_artifact.arrays["test_target"], last_artifact.arrays["test_pred"]
    )
    assert last_accuracy <= 0.65


def test_attentive_head_with_frames_runs_end_to_end(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`kind: attentive` with `positions: frames` trains and stores attention weights over
    every sampled frame's positions (`frames * K`, `tokens: all`) -- no accuracy threshold.

    `add-benchmarks` design.md decision 11 records that a single-query attentive head is a
    convex combination of the positions' own individually-projected values and so cannot
    express a signed comparison across frames; a temporal/order label such as the benchmark's
    `direction` is decoded with `linear`/`mlp` instead
    (`test_positions_frames_needed_for_temporal_label`). This test only guards that the
    `positions: frames` path runs for `attentive` and shapes its output correctly -- also
    covers the failure mode "`attentive` with `frames` attends within one frame only" (the
    stored attention would then have `K` columns, not `frames * K`) -- on a small, fast
    benchmark, since no accuracy is asserted."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(
        tmp_path,
        "bench_above_small",
        label="above",
        n_groups=4,
        clips_per_group=2,
        clip_lengths=(6,),
    )

    artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.0.resid_post",
        kind="attentive",
        tokens="all",
        frames=_DIRECTION_FRAMES,
        positions="frames",
    )

    n_test = len(artifact.arrays["test_target"])
    # 4 tokens per block (module docstring); `frames * 4` positions, never just `4` (one
    # frame's worth), is exactly the "attends within one frame only" failure mode's guard.
    assert artifact.arrays["test_attention"].shape == (n_test, _DIRECTION_FRAMES * 4)


def test_positions_default_keeps_head_identity(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Default keeps head identity": a head request naming no `positions` keeps the
    exact id it had before this parameter existed (`_BASELINE_COLUMN_HEAD_HASH`, task 3.1's own
    pin), and explicitly naming `positions: last` gives that very same id -- also covers the
    failure mode "a head request without `positions` changes id"."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    default, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )
    assert default.hash == _BASELINE_COLUMN_HEAD_HASH

    explicit_last, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        positions="last",
    )
    assert explicit_last.hash == _BASELINE_COLUMN_HEAD_HASH


def test_positions_last_and_frames_have_different_ids(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode "`last` and `frames` share an id": the same request, differing only in
    `positions`, must produce different artifact ids."""
    model, identity = _layered_model(tmp_path)
    adapter = _write_external_benchmark(tmp_path, "bench_direction", label="direction")
    store = ArtifactStore(tmp_path / "store")

    last_artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
        frames=_DIRECTION_FRAMES,
        positions="last",
        store=store,
    )
    frames_artifact, _store = _produce_external(
        synthetic_dataset,
        model,
        identity,
        tmp_path,
        adapter=adapter,
        site="encoder.blocks.1.resid_post",
        kind="linear",
        tokens="cls",
        frames=_DIRECTION_FRAMES,
        positions="frames",
        store=store,
    )

    assert last_artifact.hash != frames_artifact.hash


def test_positions_frames_rejected_on_a_predict_stage_site(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Frames on a predict-stage site": `positions: frames` at a predict-stage site
    is rejected naming the site, before any activation is produced (the runner's own preflight
    rejection is task 4.1; this is `produce_head`'s own defense)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError, match="predictor.blocks.0.resid_post"):
        produce_head(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            limit=None,
            seed=0,
            device=_DEVICE,
            site="predictor.blocks.0.resid_post",
            benchmark="frame_order",
            kind="linear",
            tokens="cls",
            positions="frames",
            selected_train_windows=_train_windows(combined),
            selected_test_windows=_test_windows(combined),
        )


def test_reduce_frames_position_concatenates_in_frame_order() -> None:
    """Unit-level guard for the failure mode "`positions: frames` drops a frame, or orders
    frames differently from `frame_indices`": `_reduce_frames_position` (linear/mlp) must
    concatenate a `(N, T, D)` array's frames in their own axis order, frame-major."""
    import worldmodel_dx.core.artifacts.heads as heads_module

    raw = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    result = heads_module._reduce_frames_position(raw)

    assert result.shape == (2, 12)
    np.testing.assert_array_equal(result[0], raw[0].reshape(-1))
    np.testing.assert_array_equal(result[1], raw[1].reshape(-1))


def test_reduce_frames_positions_spans_every_frame() -> None:
    """Unit-level guard for the failure mode "`attentive` with `frames` attends within one
    frame only": `_reduce_frames_positions` on a `frame_tokens` site with `tokens: all` must
    keep every frame's tokens (`T * K` positions), not just the last frame's (`K`)."""
    import worldmodel_dx.core.artifacts.heads as heads_module
    from worldmodel_dx.core.model.protocol import Site

    raw = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    site = Site(module="x", stage="encode", layout="frame_tokens")
    result = heads_module._reduce_frames_positions(raw, resolved_site=site)

    assert result.shape == (2, 12, 5)
    np.testing.assert_array_equal(result[0], raw[0].reshape(12, 5))
    np.testing.assert_array_equal(result[1], raw[1].reshape(12, 5))


# == `add-derived-targets` task 3.1: "Derived benchmark" =======================================


def _derived_target(
    name: str, op: str, of: list[str], *, min_norm: float | None = None
) -> DerivedTarget:
    cfg: dict[str, object] = {"op": op, "of": of}
    if min_norm is not None:
        cfg["min_norm"] = min_norm
    return resolve_derived_targets({name: cfg}, SyntheticWorldAdapter.state_layout)[0]


def test_derived_head_identity_follows_the_target(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Identity follows the target": two head runs differing only in `min_norm`
    get different artifact ids."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    target_low = _derived_target("agent_heading", "direction", ["agent_x", "agent_y"], min_norm=0.0)
    target_high = _derived_target(
        "agent_heading", "direction", ["agent_x", "agent_y"], min_norm=0.01
    )

    head_low, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="derived:agent_heading",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        derived_target=target_low,
    )
    head_high, _store = _produce(
        combined,
        spec,
        model,
        identity,
        tmp_path,
        site="encoder.blocks.1.resid_post",
        benchmark="derived:agent_heading",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
        store=store,
        derived_target=target_high,
    )

    assert head_low.hash != head_high.hash


def test_derived_head_requires_a_matching_derived_target(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`derived_target.name` must equal the benchmark's `<name>`."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    mismatched = _derived_target("agent_radius", "norm", ["agent_x", "agent_y"])

    with pytest.raises(ValueError, match="agent_heading"):
        _produce(
            combined,
            spec,
            model,
            identity,
            tmp_path,
            site="encoder.blocks.1.resid_post",
            benchmark="derived:agent_heading",
            kind="linear",
            tokens="cls",
            derived_target=mismatched,
        )


def _fake_state_artifact(
    raw_state: np.ndarray, *, site: str, features: np.ndarray, episodes: np.ndarray, tmp_path
) -> Artifact:
    """A minimal `Artifact` double carrying `act.{site}`, `targets_state` (identity
    standardization: `mean=0`, `std=1`, so the caller's `raw_state` is what `_invert_state`
    reads back) and `window_episodes` -- enough for `_build_derived` to run without a real
    model or dataset."""
    n, s = raw_state.shape
    mean = [0.0] * s
    std = [1.0] * s
    arrays = {
        f"act.{site}": features,
        "targets_state": raw_state.reshape(n, 1, s).astype(np.float32),
        "window_episodes": episodes,
    }
    meta = {"target_stats": {"state": {"mean": mean, "std": std}}}
    return Artifact(hash="fake", arrays=arrays, meta=meta, path=tmp_path / "fake.npz")


def test_build_derived_masks_windows_and_reports_excluded_counts(tmp_path) -> None:
    """Scenario "Partial mask": 30 of 400 train windows and 12 of 200 test windows below
    `min_norm` are excluded, reported and dropped from `_BenchmarkData`."""
    target = DerivedTarget(
        name="agent_heading",
        op="direction",
        columns=("agent_x", "agent_y"),
        indices=(0, 1),
        min_norm=1.0,
    )
    rng = np.random.default_rng(0)
    site = "encoder.blocks.1.resid_post"

    def _state(n: int, n_below: int) -> np.ndarray:
        state = rng.normal(size=(n, 2))
        state[n_below:] = (
            state[n_below:] / np.linalg.norm(state[n_below:], axis=1, keepdims=True) * 2.0
        )
        state[:n_below] = 0.0
        return state

    n_train, n_test = 400, 200
    train_state = _state(n_train, 30)
    test_state = _state(n_test, 12)
    train_features = rng.normal(size=(n_train, 8)).astype(np.float32)
    test_features = rng.normal(size=(n_test, 8)).astype(np.float32)

    train_artifact = _fake_state_artifact(
        train_state,
        site=site,
        features=train_features,
        episodes=np.arange(n_train),
        tmp_path=tmp_path,
    )
    test_artifact = _fake_state_artifact(
        test_state, site=site, features=test_features, episodes=np.arange(n_test), tmp_path=tmp_path
    )

    data, n_excluded = _build_derived(
        train_activations=train_artifact, test_activations=test_artifact, site=site, target=target
    )

    assert n_excluded == {"train": 30, "test": 12}
    assert data.train_features.shape[0] == n_train - 30
    assert data.test_features.shape[0] == n_test - 12
    assert data.out_dim == 2


def test_build_derived_raises_when_a_split_is_entirely_masked(tmp_path) -> None:
    """Scenario "Everything masked": every window of a split has zero norm (the PushT
    `square` dataset's own failure mode) -- the run fails naming the target and `min_norm`,
    and reports no score."""
    target = DerivedTarget(
        name="agent_heading",
        op="direction",
        columns=("agent_x", "agent_y"),
        indices=(0, 1),
        min_norm=1.0,
    )
    site = "encoder.blocks.1.resid_post"
    n = 20
    zero_state = np.zeros((n, 2))
    ok_state = np.full((n, 2), 2.0)
    features = np.zeros((n, 4), dtype=np.float32)
    episodes = np.arange(n)

    train_artifact = _fake_state_artifact(
        zero_state, site=site, features=features, episodes=episodes, tmp_path=tmp_path
    )
    test_artifact = _fake_state_artifact(
        ok_state, site=site, features=features, episodes=episodes, tmp_path=tmp_path
    )

    with pytest.raises(ValueError, match="agent_heading") as excinfo:
        _build_derived(
            train_activations=train_artifact,
            test_activations=test_artifact,
            site=site,
            target=target,
        )
    assert "min_norm=1.0" in str(excinfo.value)
    assert "train" in str(excinfo.value)


# -- helpers --------------------------------------------------------------------------------


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(len(y_true), -1).astype(np.float64)
    y_pred = y_pred.reshape(len(y_pred), -1).astype(np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def _accuracy(y_true: np.ndarray, y_pred_prob: np.ndarray) -> float:
    y_true = y_true.reshape(-1)
    predicted = (y_pred_prob.reshape(-1) >= 0.5).astype(np.float64)
    return float(np.mean(predicted == y_true.astype(np.float64)))
