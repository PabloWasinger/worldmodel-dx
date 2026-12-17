"""Known-answer and runner-integration tests for `probing/jspace`.

Task 3.1's own red phase: `instruments/probing/jspace/` does not exist yet when this file is
written, so every test below fails on import until `measure.py`, `controls.py`,
`requires.yaml` and `report.py` are implemented.

Each test names the spec.md scenario or design.md failure mode it covers. The known-answer
test calls `measure` directly over hand-built arrays (matching `tests/instruments/
test_lenses_e2e.py`'s own convention); the rest run through the runner
(`core.runner.run.run_resolved`) on `synthetic:linear`/`synthetic:layered`, mirroring
`test_lenses_e2e.py`'s own "Integration run" scenario.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.store import ArtifactStore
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
from worldmodel_dx.core.model.jspace import nonneg_matching_pursuit, pullback
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.instruments.probing.jspace.measure import measure

_DEVICE = torch.device("cpu")
_TRAIN_LIMIT = 300
_TEST_LIMIT = 120
_SEED = 0

_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"
_PROJECTOR = "projector.out"


# == Known-answer: `measure` over hand-built arrays ============================================


def test_measure_exact_combination_explains_over_0_99() -> None:
    """Task 3.1's own known-answer scenario: a hand-built orthonormal vocabulary, an identity
    lens (source space equal to target space), and a test activation that is an exact
    non-negative combination of two pulled-back clips -- the explained fraction at `n_atoms`
    exceeds 0.99 (the residual is 0 up to floating point)."""
    d = 8
    vocabulary = torch.eye(d)
    target_mean = torch.zeros(d)
    jacobian = torch.eye(d)
    source_mean = torch.zeros(d)

    x = 2.0 * vocabulary[3] + 0.5 * vocabulary[7]

    train_act = {
        "source": vocabulary.numpy().astype(np.float32),
        "target": vocabulary.numpy().astype(np.float32),
    }
    test_act = {
        "source": x.unsqueeze(0).numpy().astype(np.float32),
        "target": x.unsqueeze(0).numpy().astype(np.float32),
    }

    result = measure(
        train_act,
        test_act,
        {"source": jacobian.numpy().astype(np.float32)},
        {"source": source_mean.numpy().astype(np.float32)},
        target_mean.numpy().astype(np.float32),
        n_atoms=10,
        seed=_SEED,
    )

    assert result["source"]["explained"]["n_atoms"] > 0.99
    assert result["source"]["vocabulary_size"] == d
    assert result["source"]["dropped"] == 0


def test_measure_centers_source_on_source_mean_not_target_mean() -> None:
    """Failure mode: "centering on the target mean instead of the source mean". `source_mean`
    and `target_mean` are distinct here, so decomposing `test_source - source_mean` (correct)
    versus `test_source - target_mean` (the bug) gives measurably different results. The test
    activation is built as `source_mean + an exact non-negative combination of two vocabulary
    atoms`: centering on `source_mean` (correct) strips the offset and leaves an exact
    combination (explained > 0.99); centering on `target_mean` (0 here, the bug) leaves a
    uniform offset in `x` that the axis-aligned atoms cannot explain, well under that bar."""
    d = 8
    n_atoms = 2
    vocabulary = torch.eye(d)
    target_mean = torch.zeros(d)
    jacobian = torch.eye(d)
    # A uniform offset. With only `n_atoms=2` atoms available, a 2-term non-negative
    # combination of standard basis vectors can capture at most 2 of its 8 equal-magnitude
    # dimensions, so it is not the kind of thing this budget's sparse solver recovers -- unlike
    # `combination`, which needs exactly 2 atoms.
    source_mean = 5.0 * torch.ones(d)

    combination = 2.0 * vocabulary[3] + 0.5 * vocabulary[7]
    x = source_mean + combination

    train_act = {
        "source": vocabulary.numpy().astype(np.float32),
        "target": vocabulary.numpy().astype(np.float32),
    }
    test_act = {
        "source": x.unsqueeze(0).numpy().astype(np.float32),
        "target": x.unsqueeze(0).numpy().astype(np.float32),
    }

    result = measure(
        train_act,
        test_act,
        {"source": jacobian.numpy().astype(np.float32)},
        {"source": source_mean.numpy().astype(np.float32)},
        target_mean.numpy().astype(np.float32),
        n_atoms=n_atoms,
        seed=_SEED,
    )

    # Centered correctly on `source_mean`, `x - source_mean` is exactly `combination`, an
    # exact 2-atom combination -- fully explained within the `n_atoms=2` budget.
    assert result["source"]["explained"]["n_atoms"] > 0.99

    # What centering on `target_mean` instead would have produced: the uncentered `x` spreads
    # across all 8 dimensions, so the same 2-atom budget leaves most of it unexplained.
    # Comparing against this directly (rather than only a fixed threshold) makes the test fail
    # for the intended reason -- the wrong mean -- even if some unrelated change also pushed
    # the correct reading below 0.99.
    atoms, _norms = pullback(vocabulary, jacobian)
    buggy_x = x - target_mean
    _coef, buggy_residual = nonneg_matching_pursuit(buggy_x.unsqueeze(0), atoms, n_atoms)
    buggy_explained = 1.0 - float((buggy_residual**2).sum()) / float((buggy_x**2).sum())
    assert buggy_explained < 0.99
    assert result["source"]["explained"]["n_atoms"] > buggy_explained + 0.01


def test_measure_needs_matching_train_and_test_sites() -> None:
    """Failure mode: `train_act`/`test_act` naming different sites must raise, not silently
    misalign a source with the wrong array (mirrors `probing/jacobian_lens`'s own guard)."""
    with pytest.raises(ValueError):
        measure(
            {
                "source": np.zeros((2, 3), dtype=np.float32),
                "target": np.zeros((2, 3), dtype=np.float32),
            },
            {"source": np.zeros((2, 3), dtype=np.float32)},
            {"source": np.eye(3, dtype=np.float32)},
            {"source": np.zeros(3, dtype=np.float32)},
            np.zeros(3, dtype=np.float32),
        )


def test_measure_examples_index_into_train_vocabulary_not_test_rows() -> None:
    """Failure mode: "example windows indexed into the wrong split". The train vocabulary here
    drops one window (row 0, all zeros, below the clip-norm floor), so its kept train-window
    indices (`kept_index` -> `1, 2, 3, 4`) are disjoint from the test set's own row indices
    (`0, 1`). Each reported example's `atoms` must be one of the *train* vocabulary's kept
    window indices, never a test-row index -- a bug that reported the atom's position among
    the pulled-back atoms (0-3) or the test row itself (0-1) instead of the real train window
    id (1-4) would be caught here."""
    d = 4
    target_train = torch.stack(
        [
            torch.zeros(d),  # dropped: centered norm 0 < 1e-8
            torch.tensor([1.0, 0.0, 0.0, 0.0]),  # train window 1 -> vocabulary atom 0
            torch.tensor([0.0, 1.0, 0.0, 0.0]),  # train window 2 -> vocabulary atom 1
            torch.tensor([0.0, 0.0, 1.0, 0.0]),  # train window 3 -> vocabulary atom 2
            torch.tensor([0.0, 0.0, 0.0, 1.0]),  # train window 4 -> vocabulary atom 3
        ]
    )
    target_mean = torch.zeros(d)
    jacobian = torch.eye(d)
    source_mean = torch.zeros(d)

    # Two test windows (rows 0 and 1), each an exact non-negative combination of train-window
    # atoms whose ids (1-4) do not overlap the test row ids (0-1).
    test_source = torch.stack(
        [
            2.0 * target_train[1] + 0.5 * target_train[2],  # -> train windows 1, 2
            3.0 * target_train[3],  # -> train window 3
        ]
    )

    train_act = {
        "source": target_train.numpy().astype(np.float32),
        "target": target_train.numpy().astype(np.float32),
    }
    test_act = {
        "source": test_source.numpy().astype(np.float32),
        "target": test_source.numpy().astype(np.float32),
    }

    result = measure(
        train_act,
        test_act,
        {"source": jacobian.numpy().astype(np.float32)},
        {"source": source_mean.numpy().astype(np.float32)},
        target_mean.numpy().astype(np.float32),
        n_atoms=10,
        seed=_SEED,
    )
    source_result = result["source"]
    assert source_result["vocabulary_size"] == 4
    assert source_result["dropped"] == 1

    examples = source_result["examples"]
    assert len(examples) == 2
    by_test_window = {example["test_window"]: example for example in examples}

    # Test window 0 (`2*w1 + 0.5*w2`): the reported atoms are the *train* window ids 1 and 2,
    # in decreasing coefficient order -- never 0 or 1 (the test row ids) and never 0 or 1 as
    # zero-based positions among the 4 pulled-back atoms.
    assert by_test_window[0]["atoms"] == [1, 2]
    assert by_test_window[0]["coefficients"] == pytest.approx([2.0, 0.5], abs=1e-4)

    # Test window 1 (`3*w3`): the reported atom is train window id 3.
    assert by_test_window[1]["atoms"] == [3]
    assert by_test_window[1]["coefficients"] == pytest.approx([3.0], abs=1e-4)

    # Every reported atom id is a valid *train* vocabulary window id (the kept rows 1-4), and
    # none is a test-row id (0-1) that a wrong-split bug could have substituted instead.
    all_atom_ids = {atom for example in examples for atom in example["atoms"]}
    assert all_atom_ids <= {1, 2, 3, 4}


# == Runner integration =========================================================================


def _composition(dataset) -> tuple[CombinedDataset, CompositionSpec]:
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-jspace-e2e-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _train_windows(dataset: CombinedDataset, *, limit: int = _TRAIN_LIMIT) -> list[int]:
    return select_windows(dataset, "train", limit=limit, rng=np.random.default_rng(_SEED))


def _test_windows(dataset: CombinedDataset, *, limit: int = _TEST_LIMIT) -> list[int]:
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(_SEED))


def _lens_run_spec(
    name: str, *, sources: list[str], target: str, model: str = "synthetic:linear"
) -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": name,
        "why": "add-jspace tasks.md 3.1: integration run through the runner",
        "instrument": "probing/jspace",
        "model": model,
        "dataset": "synthetic",
        "params": {"lens": {"sources": sources, "target": target}},
    }


@pytest.fixture
def linear_run(synthetic_dataset, tmp_path):
    combined, spec = _composition(synthetic_dataset)
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    for split, windows in (("train", train_windows), ("test", test_windows)):
        produce_activations(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split=split,
            limit=None,
            seed=_SEED,
            device=_DEVICE,
            sites=[_BLOCK0, _BLOCK1, _PROJECTOR],
            tokens="cls",
            targets=("state",),
            selected_windows=windows,
        )
    produce_jacobian_lens(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=None,
        seed=_SEED,
        device=_DEVICE,
        sources=[_BLOCK0, _BLOCK1],
        target=_PROJECTOR,
        selected_windows=train_windows,
    )
    return tmp_path


def test_integration_run_leaves_an_indexed_metrics_json(linear_run) -> None:
    """spec.md "Integration run": a run on `synthetic:linear` declaring `lens: {sources:
    [encoder.blocks.0.resid_post, encoder.blocks.1.resid_post], target: projector.out}` and
    `probing/jspace` leaves an indexed `metrics.json` with one entry per source, and each
    entry's explained fractions are non-decreasing in the atom count."""
    spec = parse_run(
        _lens_run_spec("jspace-e2e-integration", sources=[_BLOCK0, _BLOCK1], target=_PROJECTOR)
    )
    record = run_resolved(spec, outputs_root=linear_run)
    metrics = load_metrics(record.run_id, outputs_root=linear_run)["probing/jspace"]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    for site in (_BLOCK0, _BLOCK1):
        explained = metrics[site]["explained"]
        curve = [explained["1"], explained["5"], explained["10"], explained["n_atoms"]]
        assert curve == sorted(curve), f"{site} explained curve not non-decreasing: {curve!r}"


def test_matched_control_reports_same_vocabulary_size_and_n_atoms(linear_run) -> None:
    """spec.md "Matched control": the random-vocabulary control reports the same
    `vocabulary_size` and `n_atoms` as the primary entry, for every source."""
    spec = parse_run(
        _lens_run_spec("jspace-e2e-control", sources=[_BLOCK0, _BLOCK1], target=_PROJECTOR)
    )
    record = run_resolved(spec, outputs_root=linear_run)
    metrics = load_metrics(record.run_id, outputs_root=linear_run)["probing/jspace"]

    assert "random_vocabulary" in metrics.get("controls", {}), (
        "the random-vocabulary control (controls.py) must resolve through the runner too"
    )
    control = metrics["controls"]["random_vocabulary"]
    for site in (_BLOCK0, _BLOCK1):
        assert control[site]["vocabulary_size"] == metrics[site]["vocabulary_size"]
        assert len(control[site]["explained"]) == len(metrics[site]["explained"])


def test_self_dictionary_reference_between_0_and_1(linear_run) -> None:
    """spec.md "Reference present": each source entry holds a `reference_self` explained
    fraction between 0 and 1, labelled as a reference and never itself one of the named
    entries under `controls` (spec.md "Self-dictionary reference": "labelled as a reference and
    not as a control"; measure.py's own docstring: "always computed, regardless of
    random_control ... since it is a reference, never a control").

    `measure`'s `random_control` flag only swaps the pullback vocabulary; design.md's own
    `controls.py::random_vocabulary` doc says "everything else unchanged", so the
    random-vocabulary control's per-site block still carries the *same* `reference_self` value
    computed the *same* way (never itself replaced or gated by `random_control`) -- it is just
    not one of the top-level keys `metrics["controls"]` names (only `random_vocabulary` is)."""
    spec = parse_run(
        _lens_run_spec("jspace-e2e-reference", sources=[_BLOCK0, _BLOCK1], target=_PROJECTOR)
    )
    record = run_resolved(spec, outputs_root=linear_run)
    metrics = load_metrics(record.run_id, outputs_root=linear_run)["probing/jspace"]

    controls = metrics.get("controls", {})
    # `reference_self` is not itself a named control (only `random_vocabulary` is).
    assert "reference_self" not in controls

    for site in (_BLOCK0, _BLOCK1):
        reference_self = metrics[site]["reference_self"]
        assert 0.0 <= reference_self <= 1.0
        # The random-vocabulary control's own per-site block reports the identical
        # self-dictionary reference (it does not depend on `random_control`), matching design
        # decision 3's "everything else unchanged" -- a regression that dropped it from the
        # control's per-site block, or computed it differently there, would be caught here.
        control_reference_self = controls["random_vocabulary"][site]["reference_self"]
        assert control_reference_self == pytest.approx(reference_self)


def test_disconnected_source_reads_zero(synthetic_dataset, tmp_path) -> None:
    """spec.md "Disconnected source reads zero": on `synthetic:layered`, source
    `encoder.blocks.0.resid_post` (which no later site reads) has explained fraction exactly 0
    for both the clip vocabulary and the random-vocabulary control."""
    combined, spec = _composition(synthetic_dataset)
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    for split, windows in (("train", train_windows), ("test", test_windows)):
        produce_activations(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split=split,
            limit=None,
            seed=_SEED,
            device=_DEVICE,
            sites=[_BLOCK0, _PROJECTOR],
            tokens="cls",
            targets=("state",),
            selected_windows=windows,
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

    run_spec = parse_run(
        _lens_run_spec(
            "jspace-e2e-disconnected",
            sources=[_BLOCK0],
            target=_PROJECTOR,
            model="synthetic:layered",
        )
    )
    record = run_resolved(run_spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["probing/jspace"]

    assert metrics[_BLOCK0]["explained"]["n_atoms"] == 0.0
    assert metrics["controls"]["random_vocabulary"][_BLOCK0]["explained"]["n_atoms"] == 0.0
