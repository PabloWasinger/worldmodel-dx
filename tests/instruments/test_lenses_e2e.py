"""Known-answer and runner-integration tests for `probing/logit_lens`, `probing/jacobian_lens`
and `probing/tuned_lens`.

Task 4.2's own red phase: `instruments/_common/lenses.py` and the three instrument packages
(`instruments/probing/{logit_lens,jacobian_lens,tuned_lens}`) do not exist yet when this file
is written, so every test below fails on import until they are implemented.

Each test names the spec.md scenario or design.md failure mode it covers. Most build their own
`jacobian_lens`/`activations`/`head` artifacts directly (matching `tests/instruments/probing/
test_layerwise.py`'s own former KAT convention: call `measure` directly over hand-built
arrays -- `unify-probes` tasks.md 4.1 retired that instrument, so `test_decodable_but_not_used`
below now fits its own direct probe with `core/artifacts/linear_fit.py::fit_ridge`, the same
closed-form fit a `linear` head uses, instead of calling `probing/layerwise`'s own `measure`)
so a single train/test window selection is shared across every producer -- the spec's own
"check head test clusters equal test activations' window_episodes" invariant. The "Integration
run" scenario runs each lens through `run_resolved` instead.

`synthetic/linear.py`'s own `encoder.blocks.1.resid_post` and `projector.out` are the same
width (`D_BLOCK1 == D_PROJ`, both `>= STATE_DIM`, a fixture fix landed alongside this task), so
spec.md's own literal "Logit differs from jacobian off the identity" pair
(`encoder.blocks.1.resid_post -> projector.out`) runs directly, with no substitute pair needed.
`encoder.blocks.0.resid_post` (width `D_A + STATE_DIM`) still differs from `projector.out`'s own
width, so `probing/logit_lens`'s own "Integration run" below still reads only
`encoder.blocks.1.resid_post`, never `encoder.blocks.0.resid_post` -- `probing/logit_lens`
(correctly, per spec.md "Logit lens needs one basis") refuses a source of unequal width to the
target.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.heads import produce_head
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.linear_fit import fit_ridge
from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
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
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.instruments._common.lenses import (
    jacobian_transport,
    planning_cost_readout_metrics,
)
from worldmodel_dx.instruments._common.probes import last_observed_step, r2_per_dim
from worldmodel_dx.instruments.probing.jacobian_lens.measure import measure as jacobian_measure
from worldmodel_dx.instruments.probing.logit_lens.measure import measure as logit_measure
from worldmodel_dx.instruments.probing.tuned_lens.measure import measure as tuned_measure
from worldmodel_dx.synthetic.data import SyntheticDataset

_DEVICE = torch.device("cpu")
_OUTPUTS_ROOT = "unused-outputs-root"
_TRAIN_LIMIT = 300
_TEST_LIMIT = 120
_SEED = 0
_N_BOOTSTRAP = 20

_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"
_PROJECTOR = "projector.out"
_PRED_BLOCK0 = "predictor.blocks.0.resid_post"
_PRED_OUT = "predictor.out"


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-lenses-e2e-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _linear_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    return model, identity


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _train_windows(dataset: CombinedDataset, *, limit: int = _TRAIN_LIMIT) -> list[int]:
    return select_windows(dataset, "train", limit=limit, rng=np.random.default_rng(_SEED))


def _test_windows(dataset: CombinedDataset, *, limit: int = _TEST_LIMIT) -> list[int]:
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(_SEED))


def _activations(
    store, combined, spec, model, identity, *, split, sites, windows, targets=("state",)
) -> Artifact:
    return produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split=split,
        limit=None,
        seed=_SEED,
        device=_DEVICE,
        sites=sites,
        tokens="cls",
        targets=targets,
        selected_windows=windows,
    )


def _head(
    store,
    combined,
    spec,
    model,
    identity,
    *,
    site,
    train_windows,
    test_windows,
    benchmark="column:state",
) -> Artifact:
    return produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=_SEED,
        device=_DEVICE,
        site=site,
        benchmark=benchmark,
        kind="linear",
        tokens="cls",
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
    )


def _act_dict(artifact: Artifact, sites: list[str]) -> dict[str, np.ndarray]:
    return {site: artifact.arrays[f"act.{site}"] for site in sites}


def _readout_kwargs(head: Artifact) -> dict[str, Any]:
    return {
        "readout_param": {"vector": head.arrays["param.vector"]},
        "readout_standardization": {
            "mean": head.arrays["standardization.mean"],
            "std": head.arrays["standardization.std"],
        },
        "readout_test_pred": head.arrays["test_pred"],
        "readout_test_target": head.arrays["test_target"],
        "readout_test_clusters": head.arrays["test_clusters"],
    }


class _Fixture:
    """One `synthetic:linear` train/test window selection, shared across every producer this
    file builds a lens reading from -- the spec's own "the head's test clusters equal the
    activations' window_episodes" invariant."""

    def __init__(self, dataset: SyntheticDataset, tmp_path) -> None:
        self.combined, self.spec = _composition(dataset)
        self.model, self.identity = _linear_model(tmp_path)
        self.store = ArtifactStore(tmp_path / "store")
        self.train_windows = _train_windows(self.combined)
        self.test_windows = _test_windows(self.combined)

    def activations(self, sites: list[str], *, split: str) -> Artifact:
        windows = self.train_windows if split == "train" else self.test_windows
        return _activations(
            self.store,
            self.combined,
            self.spec,
            self.model,
            self.identity,
            split=split,
            sites=sites,
            windows=windows,
        )

    def head(self, site: str, *, benchmark: str = "column:state") -> Artifact:
        return _head(
            self.store,
            self.combined,
            self.spec,
            self.model,
            self.identity,
            site=site,
            train_windows=self.train_windows,
            test_windows=self.test_windows,
            benchmark=benchmark,
        )

    def lens(self, sources: list[str], target: str) -> Artifact:
        return produce_jacobian_lens(
            store=self.store,
            model=self.model,
            model_identity=self.identity,
            dataset=self.combined,
            spec=self.spec,
            split="train",
            limit=None,
            seed=_SEED,
            device=_DEVICE,
            sources=sources,
            target=target,
            selected_windows=self.train_windows,
        )


@pytest.fixture
def linear_fixture(synthetic_dataset: SyntheticDataset, tmp_path) -> _Fixture:
    return _Fixture(synthetic_dataset, tmp_path)


# == spec.md "Three lenses, one reading": "A linear chain transports exactly" ==================


def test_a_linear_chain_transports_exactly(linear_fixture: _Fixture) -> None:
    """`probing/jacobian_lens` on `synthetic:linear`, source `encoder.blocks.1.resid_post`,
    target `projector.out` (a linear function of that source alone): the source's fidelity R2
    is 1 within 1e-4 and its truth R2 equals the target's within 1e-4 -- guards "a lens misses
    the target readout on an exact linear chain because of an offset or a transpose"."""
    train = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="train")
    test = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="test")
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR)

    result = jacobian_measure(
        _act_dict(train, [_BLOCK1, _PROJECTOR]),
        _act_dict(test, [_BLOCK1, _PROJECTOR]),
        {_BLOCK1: lens.arrays[f"jacobian.{_BLOCK1}"]},
        test.arrays["window_episodes"],
        n_resamples=_N_BOOTSTRAP,
        **_readout_kwargs(head),
    )

    assert result[_BLOCK1]["fidelity"] == pytest.approx(1.0, abs=1e-4)
    assert result[_BLOCK1]["truth"] == pytest.approx(result[_BLOCK1]["target"], abs=1e-4)


# == spec.md "Three lenses, one reading": "Decodable but not used" =============================


def test_decodable_but_not_used(linear_fixture: _Fixture) -> None:
    """`encoder.blocks.0.resid_post`'s own state dimensions outside `u_used` (indices
    `USED_DIM..STATE_DIM`, `synthetic/linear.py`'s own `D_A`-width first half carries only
    `u_used`) live only in the block's own second half (`R @ u`), which
    `encoder.blocks.1.resid_post` never reads (`M1` reads only the first half; the skip path
    `S @ u` bypasses block 0 entirely, reading raw `u` directly). Both halves of block 0's own
    raw activation *are* an invertible linear transform of the full state (`R` orthogonal), so a
    direct probe (a `linear` head's own closed-form fit, `core/artifacts/linear_fit.py::
    fit_ridge` -- `probing/layerwise`'s own retired implementation of the same fit,
    `unify-probes` proposal) recovers `state[USED_DIM]` at the source with no bottleneck
    (>= 0.9); the average Jacobian (`probing/jacobian_lens`) is exactly zero for that portion
    (no gradient path at all), so its truth R2 is <= 0.1 -- guards "a decodable but unused
    dimension reads as transported by the Jacobian lens, or reads as missing for the tuned
    lens".

    `encoder.blocks.1.resid_post` is `D_BLOCK1 = 8` wide, `>= STATE_DIM = 6` (a fixture fix
    landed alongside this task, design.md decision 7: "so every state dimension reaches the
    latent"), so the full state -- including `state[USED_DIM]`, reached only through the skip
    path `S @ u`, never through block 0's own `M1`-read half -- is recoverable from block 1's own
    raw activation with no target-site bottleneck. `tuned_lens` (fit block 0 -> block 1 by ridge,
    no labels) therefore reconstructs block 1 near-exactly and its truth on this dimension clears
    the literal 0.9 threshold, the same as the direct probe at the source."""
    from worldmodel_dx.synthetic.linear import USED_DIM

    dim = USED_DIM  # first state dimension outside u_used

    train = linear_fixture.activations([_BLOCK0, _BLOCK1], split="train")
    test = linear_fixture.activations([_BLOCK0, _BLOCK1], split="test")
    lens = linear_fixture.lens([_BLOCK0], _BLOCK1)
    head = linear_fixture.head(_BLOCK1)

    train_block0 = last_observed_step(
        np.asarray(_act_dict(train, [_BLOCK0])[_BLOCK0], dtype=np.float32)
    )
    test_block0 = last_observed_step(
        np.asarray(_act_dict(test, [_BLOCK0])[_BLOCK0], dtype=np.float32)
    )
    train_targets = last_observed_step(np.asarray(train.arrays["targets_state"], dtype=np.float64))
    test_targets = last_observed_step(np.asarray(test.arrays["targets_state"], dtype=np.float64))
    direct_fit = fit_ridge(train_block0, train_targets, alpha=1.0, scale_targets=False)
    direct_pred = direct_fit.predict(test_block0)
    direct_r2_dim = r2_per_dim(test_targets, direct_pred)[dim]

    jacobian_result = jacobian_measure(
        _act_dict(train, [_BLOCK0, _BLOCK1]),
        _act_dict(test, [_BLOCK0, _BLOCK1]),
        {_BLOCK0: lens.arrays[f"jacobian.{_BLOCK0}"]},
        test.arrays["window_episodes"],
        n_resamples=_N_BOOTSTRAP,
        **_readout_kwargs(head),
    )
    jacobian_truth_dim = jacobian_result[_BLOCK0]["truth_per_dim"][dim]

    tuned_result = tuned_measure(
        _act_dict(train, [_BLOCK0, _BLOCK1]),
        _act_dict(test, [_BLOCK0, _BLOCK1]),
        test.arrays["window_episodes"],
        n_resamples=_N_BOOTSTRAP,
        **_readout_kwargs(head),
    )
    tuned_truth_dim = tuned_result[_BLOCK0]["truth_per_dim"][dim]

    assert direct_r2_dim >= 0.9, f"direct probe dim {dim} scored {direct_r2_dim!r}"
    assert jacobian_truth_dim <= 0.1, f"jacobian dim {dim} scored {jacobian_truth_dim!r}"
    assert tuned_truth_dim >= 0.9, f"tuned dim {dim} scored {tuned_truth_dim!r}"


# == spec.md "Disconnected source" =============================================================


def test_disconnected_source_scores_at_most_zero(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`probing/jacobian_lens` on `synthetic:layered`, source `encoder.blocks.0.resid_post`
    (never read downstream), target `projector.out`: truth R2 is at most 0.0 -- guards "a
    disconnected source scores above 0"."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    train = _activations(
        store,
        combined,
        spec,
        model,
        identity,
        split="train",
        sites=[_BLOCK0, _PROJECTOR],
        windows=train_windows,
    )
    test = _activations(
        store,
        combined,
        spec,
        model,
        identity,
        split="test",
        sites=[_BLOCK0, _PROJECTOR],
        windows=test_windows,
    )
    lens = produce_jacobian_lens(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=None,
        seed=_SEED,
        device=_DEVICE,
        sources=[_BLOCK0],
        target=_PROJECTOR,
        selected_windows=train_windows,
    )
    assert _BLOCK0 in lens.meta["disconnected"]
    head = _head(
        store,
        combined,
        spec,
        model,
        identity,
        site=_PROJECTOR,
        train_windows=train_windows,
        test_windows=test_windows,
    )

    result = jacobian_measure(
        _act_dict(train, [_BLOCK0, _PROJECTOR]),
        _act_dict(test, [_BLOCK0, _PROJECTOR]),
        {_BLOCK0: lens.arrays[f"jacobian.{_BLOCK0}"]},
        test.arrays["window_episodes"],
        n_resamples=_N_BOOTSTRAP,
        **_readout_kwargs(head),
    )

    assert result[_BLOCK0]["truth"] <= 0.0


# == spec.md "Logit lens needs one basis" ======================================================


def test_logit_lens_needs_one_basis(linear_fixture: _Fixture) -> None:
    """`encoder.blocks.0.resid_post` (width `D_A + STATE_DIM = 12`) into `projector.out`
    (width `D_PROJ = D_BLOCK1 = 16`): `probing/logit_lens` fails naming both widths -- guards
    "the logit lens silently runs across mismatched widths"."""
    train = linear_fixture.activations([_BLOCK0, _PROJECTOR], split="train")
    test = linear_fixture.activations([_BLOCK0, _PROJECTOR], split="test")

    with pytest.raises(ValueError, match=r"12.*16|16.*12"):
        logit_measure(
            _act_dict(train, [_BLOCK0, _PROJECTOR]),
            _act_dict(test, [_BLOCK0, _PROJECTOR]),
            test.arrays["window_episodes"],
        )


# == spec.md "Logit differs from jacobian off the identity" ====================================


def test_logit_differs_from_jacobian_off_the_identity(linear_fixture: _Fixture) -> None:
    """`encoder.blocks.1.resid_post -> projector.out` (both width `D_BLOCK1 == D_PROJ`, through
    `P`, not the identity) -- spec.md's own literal pair, reachable now that the fixture gives
    the two sites equal widths -- guards "the logit lens ... equals the Jacobian lens off the
    identity"."""
    train = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="train")
    test = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="test")
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR)

    logit_result = logit_measure(
        _act_dict(train, [_BLOCK1, _PROJECTOR]),
        _act_dict(test, [_BLOCK1, _PROJECTOR]),
        test.arrays["window_episodes"],
        n_resamples=_N_BOOTSTRAP,
        **_readout_kwargs(head),
    )
    jacobian_result = jacobian_measure(
        _act_dict(train, [_BLOCK1, _PROJECTOR]),
        _act_dict(test, [_BLOCK1, _PROJECTOR]),
        {_BLOCK1: lens.arrays[f"jacobian.{_BLOCK1}"]},
        test.arrays["window_episodes"],
        n_resamples=_N_BOOTSTRAP,
        **_readout_kwargs(head),
    )

    assert logit_result[_BLOCK1]["fidelity"] != pytest.approx(
        jacobian_result[_BLOCK1]["fidelity"], abs=1e-6
    )


# == spec.md "Head readout": "Any linear head" =================================================


def test_any_linear_head_reports_against_its_own_labels(linear_fixture: _Fixture) -> None:
    """A `frame_order` (classification) head on the lens target: `jacobian_lens` reports
    fidelity and truth against that head's own labels -- guards "a head readout ignores the
    head's standardization or benchmark". `frame_order`'s own test split stacks the natural
    and shuffled context orders (`heads.py::_build_frame_order`); since `encoder`/`projector`
    sites do not depend on predictor context order at all, the stacked test set's own first
    half (`natural`) is row-for-row this fixture's own `test` activations, so it is what this
    test compares against (never the shuffled half, which no `activations` alias here
    produces)."""
    train = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="train")
    test = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="test")
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR, benchmark="frame_order")

    n_test = len(test.arrays["window_episodes"])
    readout = _readout_kwargs(head)
    readout["readout_test_pred"] = readout["readout_test_pred"][:n_test]
    readout["readout_test_target"] = readout["readout_test_target"][:n_test]
    readout["readout_test_clusters"] = readout["readout_test_clusters"][:n_test]
    np.testing.assert_array_equal(readout["readout_test_clusters"], test.arrays["window_episodes"])

    result = jacobian_measure(
        _act_dict(train, [_BLOCK1, _PROJECTOR]),
        _act_dict(test, [_BLOCK1, _PROJECTOR]),
        {_BLOCK1: lens.arrays[f"jacobian.{_BLOCK1}"]},
        test.arrays["window_episodes"],
        task="classification",
        n_resamples=_N_BOOTSTRAP,
        **readout,
    )

    assert 0.0 <= result[_BLOCK1]["fidelity"] <= 1.0
    assert 0.0 <= result[_BLOCK1]["truth"] <= 1.0
    assert 0.0 <= result[_BLOCK1]["target"] <= 1.0


# == spec.md "Prediction loss readout": "Exact chain into the prediction" (task 4.3) ============


def test_exact_chain_into_the_prediction(linear_fixture: _Fixture) -> None:
    """`probing/jacobian_lens` reads `predictor.blocks.0.resid_post` into `predictor.out`,
    `readout: prediction_loss` -- a linear function of that source and the last action: it
    reports a fidelity R2 (no head arrays given) -- guards "readout: prediction_loss trains a
    head anyway"."""
    train = linear_fixture.activations([_PRED_BLOCK0, _PRED_OUT, _PROJECTOR], split="train")
    test = linear_fixture.activations([_PRED_BLOCK0, _PRED_OUT, _PROJECTOR], split="test")
    lens = linear_fixture.lens([_PRED_BLOCK0], _PRED_OUT)

    result = jacobian_measure(
        _act_dict(train, [_PRED_BLOCK0, _PROJECTOR, _PRED_OUT]),
        _act_dict(test, [_PRED_BLOCK0, _PROJECTOR, _PRED_OUT]),
        {_PRED_BLOCK0: lens.arrays[f"jacobian.{_PRED_BLOCK0}"]},
        test.arrays["window_episodes"],
    )

    assert "fidelity" in result[_PRED_BLOCK0]
    assert result[_PRED_BLOCK0]["fidelity"] == pytest.approx(1.0, abs=1e-3)
    assert "truth" not in result[_PRED_BLOCK0]


# == spec.md "Random transport control": "A random transport reads nothing" ====================


def test_random_transport_reads_nothing(linear_fixture: _Fixture) -> None:
    """The control on `synthetic:linear`: every connected source's truth R2 under the control
    is at most 0.1 -- guards "the random control reads the state"."""
    train = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="train")
    test = linear_fixture.activations([_BLOCK1, _PROJECTOR], split="test")
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR)

    result = jacobian_measure(
        _act_dict(train, [_BLOCK1, _PROJECTOR]),
        _act_dict(test, [_BLOCK1, _PROJECTOR]),
        {_BLOCK1: lens.arrays[f"jacobian.{_BLOCK1}"]},
        test.arrays["window_episodes"],
        n_resamples=_N_BOOTSTRAP,
        random_control=True,
        seed=_SEED,
        **_readout_kwargs(head),
    )

    assert result[_BLOCK1]["truth"] <= 0.1


# == spec.md "Planning-cost readout": task 3.1's own pure-array known answers ===================


def test_an_exact_transport_reproduces_the_cost() -> None:
    """spec.md "An exact transport reproduces the cost": the readout receives arrays whose
    target (`rollout_latent`) is exactly `J (h - mean_source) + mean_target` for the given
    `J` -- the lens's own transport of `h` under that same `J` then equals `rollout_latent`
    exactly, so the lens cost `|z_lens - goal_latent|^2` equals the actual cost
    `|rollout_latent - goal_latent|^2` window for window: fidelity R2 and Spearman are both 1
    within 1e-6 -- guards "the lens cost uses the wrong goal, the wrong sign or an unsquared
    distance"."""
    rng = np.random.default_rng(_SEED)
    n_windows, source_dim, target_dim = 40, 5, 3
    source_mean = rng.normal(size=source_dim)
    target_mean = rng.normal(size=target_dim)
    jacobian = rng.normal(size=(target_dim, source_dim))

    h = rng.normal(size=(n_windows, source_dim))
    transported = jacobian_transport(
        h, jacobian=jacobian, source_mean=source_mean, target_mean=target_mean
    )
    # The actual target is planted to equal the transport of `h` under this exact `J`.
    rollout_latent = transported.copy()
    goal_latent = rng.normal(size=(n_windows, target_dim))

    result = planning_cost_readout_metrics(
        transported, goal_latent=goal_latent, rollout_latent=rollout_latent
    )

    assert result["fidelity_r2"] == pytest.approx(1.0, abs=1e-6)
    assert result["fidelity_spearman"] == pytest.approx(1.0, abs=1e-6)


def test_a_zero_transport_reads_nothing() -> None:
    """spec.md "A zero transport reads nothing": `J` zero -- the lens's own transport collapses
    to the constant `target_mean` regardless of `h`, uncorrelated with the actual cost's own
    variation across windows -- the fidelity R2 is at most 0.0, guarding "a zero transport
    scores above 0"."""
    rng = np.random.default_rng(_SEED)
    n_windows, source_dim, target_dim = 40, 5, 3
    source_mean = rng.normal(size=source_dim)
    target_mean = rng.normal(size=target_dim)
    real_jacobian = rng.normal(size=(target_dim, source_dim))
    zero_jacobian = np.zeros((target_dim, source_dim))

    h = rng.normal(size=(n_windows, source_dim))
    rollout_latent = jacobian_transport(
        h, jacobian=real_jacobian, source_mean=source_mean, target_mean=target_mean
    )
    goal_latent = rng.normal(size=(n_windows, target_dim))
    transported = jacobian_transport(
        h, jacobian=zero_jacobian, source_mean=source_mean, target_mean=target_mean
    )

    result = planning_cost_readout_metrics(
        transported, goal_latent=goal_latent, rollout_latent=rollout_latent
    )

    assert result["fidelity_r2"] <= 0.0


# == spec.md "Lenses through the runner": "Integration run" ====================================


def _lens_run_spec(
    name: str, instrument: str, *, sources: list[str], target: str
) -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": name,
        "why": "add-jacobian-lens tasks.md 4.2: integration run through the runner",
        "instrument": instrument,
        "model": "synthetic:linear",
        "dataset": "synthetic",
        "params": {
            "lens": {"sources": sources, "target": target},
            "n_resamples": _N_BOOTSTRAP,
        },
    }


#: `probing/logit_lens` needs equal source/target widths (spec.md "Logit lens needs one
#: basis"). `synthetic:linear`'s `encoder.blocks.1.resid_post` and `projector.out` are now the
#: same width (`D_BLOCK1 == D_PROJ`, a fixture fix landed alongside this task), so
#: `probing/jacobian_lens` and `probing/tuned_lens` read spec.md's own literal pair
#: (`[encoder.blocks.0.resid_post, encoder.blocks.1.resid_post] -> projector.out`).
#: `probing/logit_lens` still reads only `encoder.blocks.1.resid_post`:
#: `encoder.blocks.0.resid_post` (width `D_A + STATE_DIM = 12`) still differs from
#: `projector.out`'s own width, so `probing/logit_lens` cannot read it at all.
_INTEGRATION_LENS_PARAMS: dict[str, dict[str, Any]] = {
    "probing/jacobian_lens": {"sources": [_BLOCK0, _BLOCK1], "target": _PROJECTOR},
    "probing/tuned_lens": {"sources": [_BLOCK0, _BLOCK1], "target": _PROJECTOR},
    "probing/logit_lens": {"sources": [_BLOCK1], "target": _PROJECTOR},
}


@pytest.mark.parametrize(
    "instrument", ["probing/jacobian_lens", "probing/logit_lens", "probing/tuned_lens"]
)
def test_integration_run_leaves_an_indexed_metrics_json(instrument: str, tmp_path) -> None:
    """spec.md "Integration run": each of the three lenses runs through the runner on
    `synthetic:linear`, on the runner's own actually-selected device (`resolve.py
    ::_select_device`, no forced CPU), and its `metrics.json` holds fidelity/truth/target per
    source site. `probing/logit_lens` reads only `encoder.blocks.1.resid_post`
    (`_INTEGRATION_LENS_PARAMS`'s own docstring: `encoder.blocks.0.resid_post` still has a
    different width)."""
    lens_params = _INTEGRATION_LENS_PARAMS[instrument]
    spec = parse_run(
        _lens_run_spec(
            f"lenses-e2e-{instrument.split('/')[-1]}",
            instrument,
            sources=lens_params["sources"],
            target=lens_params["target"],
        )
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    for site in lens_params["sources"]:
        assert "fidelity" in metrics[site]
        assert "truth" in metrics[site]
        assert "target" in metrics[site]
    assert "random_transport" in metrics.get("controls", {}), (
        "the random-transport control (controls.py) must resolve through the runner too"
    )
    for site in lens_params["sources"]:
        assert "fidelity" in metrics["controls"]["random_transport"][site]


# == spec.md "Planning-cost readout": "Integration run" (task 3.1) =============================


def _planning_cost_contract() -> dict[str, Any]:
    """A minimal `EvaluationContract.to_dict()`-shaped mapping for the planning-cost
    integration run below (`mode: control`/`selector: oracle`, the cheapest combination that
    still validates and never touches the model itself for the `plans` bridge) -- `horizon: 3`
    stays within `goal_offset: 5` (`synthetic:linear` has `frameskip: 1`, `preflight.py::
    _validate_planning_cost_horizon`'s own default)."""
    planner = PlannerContract(
        horizon=3,
        num_samples=4,
        n_steps=1,
        topk=2,
        var_scale=1.0,
        receding_horizon=1,
        warm_start=False,
        cost="oracle",
        open_loop=False,
    )
    task = TaskContract(episodes=2, goal_offset=5, eval_budget=4, min_block_displacement=0.0)
    contract = EvaluationContract(
        protocol="v3", mode="control", selector="oracle", seed=_SEED, planner=planner, task=task
    )
    contract.validate()
    return contract.to_dict()


def _planning_cost_run_spec(
    name: str, instrument: str, *, sources: list[str], target: str, contract: dict[str, Any]
) -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": name,
        "why": "add-lens-goals tasks.md 3.1: planning_cost readout integration run",
        "instrument": instrument,
        "model": "synthetic:linear",
        "dataset": "synthetic",
        "env": "synthetic/PushWorld-v1",
        "params": {
            "lens": {"sources": sources, "target": target, "readout": "planning_cost"},
            "contract": contract,
        },
    }


#: `readout: planning_cost` needs target `predictor.out` (spec.md "Planning-cost preflight").
#: `encoder.blocks.1.resid_post` shares `predictor.out`'s own width (`D_BLOCK1 == D_PROJ`, the
#: same fixture fact `_INTEGRATION_LENS_PARAMS` above relies on), so `probing/logit_lens` can
#: still read it here; `probing/jacobian_lens`/`probing/tuned_lens` read both blocks, same as
#: their own `_INTEGRATION_LENS_PARAMS` entries.
_PLANNING_COST_LENS_PARAMS: dict[str, dict[str, Any]] = {
    "probing/jacobian_lens": {"sources": [_BLOCK0, _BLOCK1], "target": _PRED_OUT},
    "probing/tuned_lens": {"sources": [_BLOCK0, _BLOCK1], "target": _PRED_OUT},
    "probing/logit_lens": {"sources": [_BLOCK1], "target": _PRED_OUT},
}


@pytest.mark.parametrize(
    "instrument", ["probing/jacobian_lens", "probing/logit_lens", "probing/tuned_lens"]
)
def test_planning_cost_integration_run_leaves_an_indexed_metrics_json(
    instrument: str, tmp_path
) -> None:
    """spec.md "Integration run" (`readout: planning_cost`): each of the three lenses runs
    through the runner on `synthetic:linear` with a run-level `contract`; `metrics.json` holds
    the per-source fidelity (`fidelity_r2`, `fidelity_spearman`), and no `head` is trained --
    `truth`/`target` (the head readout's own keys) are absent, the same guard
    `test_exact_chain_into_the_prediction` applies to `readout: prediction_loss`."""
    lens_params = _PLANNING_COST_LENS_PARAMS[instrument]
    contract = _planning_cost_contract()
    spec = parse_run(
        _planning_cost_run_spec(
            f"lenses-e2e-planning-cost-{instrument.split('/')[-1]}",
            instrument,
            sources=lens_params["sources"],
            target=lens_params["target"],
            contract=contract,
        )
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    for site in lens_params["sources"]:
        assert "fidelity_r2" in metrics[site]
        assert "fidelity_spearman" in metrics[site]
        assert "truth" not in metrics[site]
        assert "target" not in metrics[site]
