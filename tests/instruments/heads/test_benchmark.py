"""Tests for `heads/benchmark` (`add-site-heads` design.md decision 6;
`specs/site-heads/spec.md` "Shuffled-label control", "Frame-order benchmark"; tasks.md 3.1).

Task 3.1's own red phase: `src/worldmodel_dx/instruments/heads/benchmark/` does not exist
yet when this file is written, so every test below fails on import until `measure` and
`report` are implemented.

Three failure modes this file guards (tasks.md 3.1): the control sharing the primary head's
labels (`test_control_score_is_near_zero_while_the_primary_head_is_near_perfect` fails if
`measure` accidentally scores the control's target against the primary head's predictions,
since both heads are trained on the very same planted signal and would then agree); the
metric ignoring valid dimensions (`test_metric_ignores_a_planted_degenerate_dimension`);
classification scored as regression (`test_frame_order_accuracy_ci_contains_chance` calling
`measure` with `task="classification"` and checking the returned `score`/`auroc` are
accuracy/AUROC, not an R2).

`test_two_head_configurations_score_through_the_runner_on_the_layered_fixture` is the
runner-integration half of task 3.1: a real `run_resolved` call on `synthetic:layered`
(design.md Context: the fixture whose encoder block 1 carries `state` in CLS) that leaves an
indexed `metrics.json` (`core/runs/index.py::find_run`), not a hand-built `Artifact`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import worldmodel_dx.report as worldmodel_dx_report
from worldmodel_dx.core.artifacts.heads import produce_head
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
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.instruments.heads.benchmark.measure import measure
from worldmodel_dx.instruments.heads.benchmark.report import report
from worldmodel_dx.synthetic.data import SyntheticDataset

_DEVICE = "cpu"
_TRAIN_LIMIT = 220
_TEST_LIMIT = 60
#: A value no window's real `state` ever takes (canvas coordinates live in [-1, 1],
#: `tests/instruments/probing/test_static_probe.py`'s own convention), planted as an extra
#: constant target column below.
_PLANTED_CONSTANT = 3.0


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """Same one-source composition pattern as `tests/core/test_heads.py::_composition`."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-heads-benchmark-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _train_windows(dataset: CombinedDataset, *, limit: int = _TRAIN_LIMIT, seed: int = 0):
    return select_windows(dataset, "train", limit=limit, rng=np.random.default_rng(seed))


def _test_windows(dataset: CombinedDataset, *, limit: int = _TEST_LIMIT, seed: int = 0):
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(seed))


def _produce_head(
    combined,
    spec,
    model,
    identity,
    store,
    *,
    site: str,
    benchmark: str,
    kind: str,
    tokens: str,
    train_windows,
    test_windows,
    label_shuffle_seed: int | None = None,
):
    return produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        site=site,
        benchmark=benchmark,
        kind=kind,
        tokens=tokens,
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
        label_shuffle_seed=label_shuffle_seed,
    )


# == Requirement: "Shuffled-label control" =======================================================


def test_control_score_is_near_zero_while_the_primary_head_is_near_perfect(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Control on the planted signal": at `encoder.blocks.1.resid_post` the primary
    linear head's R2 is at least 0.99 and the shuffled-label control's R2 is at most 0.05 --
    the same thresholds `tasks.md` 3.1 states. Fails on the "control shares the primary
    head's labels" bug: a control head trained on shuffled labels cannot recover the planted
    signal, so a `control_score` that came out high would mean `measure` scored the wrong
    predictions against the wrong target.
    """
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)
    common = dict(
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )

    head = _produce_head(combined, spec, model, identity, store, **common)
    control = _produce_head(combined, spec, model, identity, store, label_shuffle_seed=0, **common)

    result = measure(
        head_test_pred=head.arrays["test_pred"],
        head_test_target=head.arrays["test_target"],
        head_test_clusters=head.arrays["test_clusters"],
        task="regression",
        control_test_pred=control.arrays["test_pred"],
        control_test_target=control.arrays["test_target"],
        control_test_clusters=control.arrays["test_clusters"],
        n_resamples=200,
    )

    assert result["score"] >= 0.99
    assert result["control_score"] <= 0.05
    assert report(result)  # renders without error


def test_metric_ignores_a_planted_degenerate_dimension(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode "the metric ignores valid dimensions": a constant target column, planted
    by hand (the fixture's own `state` dims all vary), must be excluded from `valid_dims`
    and must not depress the reported `score` -- the same technique
    `test_static_probe.py::test_perfect_preset_recovers_state_with_a_planted_degenerate_
    dimension` uses one level down.
    """
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    train_windows = _train_windows(combined)
    test_windows = _test_windows(combined)

    head = _produce_head(
        combined,
        spec,
        model,
        identity,
        store,
        site="encoder.blocks.1.resid_post",
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        train_windows=train_windows,
        test_windows=test_windows,
    )

    target = head.arrays["test_target"]
    planted_target = np.hstack(
        [target, np.full((len(target), 1), _PLANTED_CONSTANT, dtype=target.dtype)]
    )
    planted_pred = np.hstack(
        [head.arrays["test_pred"], np.zeros((len(target), 1), dtype=target.dtype)]
    )

    result = measure(
        head_test_pred=planted_pred,
        head_test_target=planted_target,
        head_test_clusters=head.arrays["test_clusters"],
        task="regression",
        n_resamples=200,
    )

    n_dims = target.shape[-1]
    assert result["degenerate_dims"] == [n_dims]
    assert n_dims not in result["valid_dims"]
    assert result["score"] >= 0.99


# == Requirement: "Frame-order benchmark" ========================================================


def test_frame_order_accuracy_ci_contains_chance(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Encoder sites cannot see order": at an encode-stage site the natural and
    shuffled activations are bitwise identical, so the head's test accuracy must lie within
    its own bootstrap interval of chance (0.5). Fails on "classification is scored as
    regression": an R2 computed on a `{0, 1}` label is not accuracy or AUROC and would not
    clear this assertion the same way.
    """
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    head = _produce_head(
        combined,
        spec,
        model,
        identity,
        store,
        site="encoder.blocks.0.resid_post",
        benchmark="frame_order",
        kind="linear",
        tokens="cls",
        train_windows=_train_windows(combined),
        test_windows=_test_windows(combined),
    )

    result = measure(
        head_test_pred=head.arrays["test_pred"],
        head_test_target=head.arrays["test_target"],
        head_test_clusters=head.arrays["test_clusters"],
        task="classification",
        n_resamples=500,
        seed=0,
    )

    assert result["task"] == "classification"
    assert "auroc" in result
    ci_low, ci_high = result["score_ci"]
    assert ci_low <= 0.5 <= ci_high, (
        f"chance (0.5) must fall inside the bootstrap interval [{ci_low}, {ci_high}]"
    )


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(ValueError, match="task"):
        measure(
            head_test_pred=np.zeros((2, 1)),
            head_test_target=np.zeros((2, 1)),
            head_test_clusters=np.zeros((2,)),
            task="bogus",  # type: ignore[arg-type]
        )


# == Requirement: "Circular head scoring" (`add-derived-targets` task 3.1) =====================
#
# These three known-answer tests operate on `measure` directly, with hand-built `(sin, cos)`
# arrays: the circular/`n_excluded` fields it adds come from `params["meta"]["head"]`/
# `params["meta"]["control"]` (`core/runner/run.py::_instrument_params`'s own injection of
# each alias's producer metadata), not from anything `measure` derives itself.


def _sin_cos(angles: np.ndarray) -> np.ndarray:
    return np.stack([np.sin(angles), np.cos(angles)], axis=1).astype(np.float32)


def test_heading_head_reports_circular_mae_and_control_near_chance() -> None:
    """Scenario "Heading head": a linear head whose site carries the angle's sine and cosine
    linearly scores a circular MAE below 5 degrees; its shuffled-label control -- independent
    of the true angle -- scores within 10 degrees of the analytic chance (90 degrees)."""
    rng = np.random.default_rng(0)
    n = 300
    angles = rng.uniform(-np.pi, np.pi, size=n)
    target = _sin_cos(angles)
    head_pred = _sin_cos(angles + rng.normal(scale=np.radians(1.0), size=n))
    control_pred = _sin_cos(rng.uniform(-np.pi, np.pi, size=n))
    clusters = np.arange(n) % 20

    result = measure(
        head_test_pred=head_pred,
        head_test_target=target,
        head_test_clusters=clusters,
        task="regression",
        control_test_pred=control_pred,
        control_test_target=target,
        control_test_clusters=clusters,
        n_resamples=200,
        seed=0,
        params={"meta": {"head": {"circular": True}, "control": {"circular": True}}},
    )

    assert result["circular_mae_deg"] < 5.0
    assert abs(result["control_circular_mae_deg"] - 90.0) <= 10.0
    assert result["circular_chance_deg"] == 90.0
    assert report(result)


def test_linear_derived_target_reports_r2_and_excluded_counts_without_circular_fields() -> None:
    """Scenario "Linear derived target": a `norm` target reports R2 over valid dimensions
    and the excluded counts (from the head's own metadata), never circular fields."""
    rng = np.random.default_rng(1)
    n = 100
    target = rng.normal(size=(n, 1)).astype(np.float32)
    pred = (target + rng.normal(scale=0.01, size=(n, 1)).astype(np.float32)).astype(np.float32)
    clusters = np.arange(n) % 10

    result = measure(
        head_test_pred=pred,
        head_test_target=target,
        head_test_clusters=clusters,
        task="regression",
        n_resamples=100,
        seed=0,
        params={"meta": {"head": {"circular": False, "n_excluded": {"train": 5, "test": 2}}}},
    )

    assert result["score"] >= 0.99
    assert result["n_excluded"] == {"train": 5, "test": 2}
    assert "circular_mae_deg" not in result
    assert "circular_chance_deg" not in result
    assert report(result)


def test_no_information_circular_mae_matches_chance_for_head_and_control() -> None:
    """Scenario "No information": features independent of an angle uniform on the circle
    leave both the head's and the control's circular MAE within 10 degrees of chance."""
    rng = np.random.default_rng(2)
    n = 1000
    target = _sin_cos(rng.uniform(-np.pi, np.pi, size=n))
    head_pred = _sin_cos(rng.uniform(-np.pi, np.pi, size=n))
    control_pred = _sin_cos(rng.uniform(-np.pi, np.pi, size=n))
    clusters = np.arange(n) % 30

    result = measure(
        head_test_pred=head_pred,
        head_test_target=target,
        head_test_clusters=clusters,
        task="regression",
        control_test_pred=control_pred,
        control_test_target=target,
        control_test_clusters=clusters,
        n_resamples=200,
        seed=3,
        params={"meta": {"head": {"circular": True}, "control": {"circular": True}}},
    )

    assert abs(result["circular_mae_deg"] - 90.0) <= 10.0
    assert abs(result["control_circular_mae_deg"] - 90.0) <= 10.0


# == Runner integration (tasks.md 3.1: "a runner integration run ... that leaves an indexed
# == metrics.json") =============================================================================


def test_two_head_configurations_score_through_the_runner_on_the_layered_fixture(
    tmp_path,
) -> None:
    """`heads/benchmark` run through `run_resolved` on `model: synthetic:layered`, `dataset:
    synthetic` (the runner's own fixed composition, `resolve.py::_build_synthetic_
    composition` -- the same 64-episode "mixed" fixture `synthetic_dataset` collects, task
    2.1's own module docstring), the way a real suite would (`tests/instruments/probing/
    test_runner_integration.py`'s own pattern): both the `head` and `control` aliases
    resolve, `measure` scores them without a `params.task` mismatch, and `load_metrics`
    reads the result back from an indexed run (`core/runs/index.py::find_run`) -- the
    "verifiable, repeatable artifact" project rules asks an integration test
    to leave.
    """
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "heads_benchmark_on_layered",
            "why": "tasks.md 3.1: runner integration on synthetic:layered",
            "instrument": "heads/benchmark",
            "model": "synthetic:layered",
            "dataset": "synthetic",
            "params": {
                "head": {
                    "site": "encoder.blocks.1.resid_post",
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                },
                "task": "regression",
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)
    all_metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    metrics = all_metrics["heads/benchmark"]

    assert "skipped" not in metrics
    assert metrics["task"] == "regression"
    assert metrics["score"] >= 0.99
    assert metrics["controls"]["control"]["kind"] == "internal"
    assert metrics["control_score"] <= 0.05

    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert Path(indexed.run_dir).exists()


# == unify-probes design.md decision 7: "the layered curve" =======================================


def test_layered_curve_scores_two_sites_through_the_runner(tmp_path) -> None:
    """`unify-probes` spec.md scenario "The layered curve": `heads/benchmark` run through
    `run_resolved` with `sites: [encoder.blocks.0.resid_post, encoder.blocks.1.resid_post]`
    -- `probing/layerwise`'s own retired curve, now `heads/benchmark` over sites (`unify-probes`
    proposal "`probing/layerwise` retires"; design.md decision 7). Block 0 carries no `state`
    signal (`encoder.blocks.0.resid_post`'s own R2 at most 0.05) while block 1 carries it near
    exactly (`encoder.blocks.1.resid_post`'s own R2 at least 0.99, `synthetic:layered`'s own
    known-answer fixture, design.md Context), and each site's own shuffled-label control stays
    at or below 0.05 -- the same thresholds `probing/layerwise` pinned before its retirement."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "heads_benchmark_layered_curve",
            "why": (
                "unify-probes tasks.md 4.1: the layered curve through heads/benchmark with "
                "sites, replacing probing/layerwise"
            ),
            "instrument": "heads/benchmark",
            "model": "synthetic:layered",
            "dataset": "synthetic",
            "params": {
                "head": {
                    "sites": ["encoder.blocks.0.resid_post", "encoder.blocks.1.resid_post"],
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                },
                "task": "regression",
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)
    all_metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    metrics = all_metrics["heads/benchmark"]

    assert "skipped" not in metrics
    assert [site for site in metrics if site != "controls"] == [
        "encoder.blocks.0.resid_post",
        "encoder.blocks.1.resid_post",
    ]

    block0 = metrics["encoder.blocks.0.resid_post"]
    block1 = metrics["encoder.blocks.1.resid_post"]
    assert block0["score"] <= 0.05
    assert block0["control_score"] <= 0.05
    assert block1["score"] >= 0.99
    assert block1["control_score"] <= 0.05

    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None

    # The runner's reserved top-level `controls` key (a control's own results have no
    # `task`, unlike a site's result) must not defeat `report`'s per-site detection: the
    # rendered report has to carry the real scores from metrics.json, not nan for every
    # quantity (the bug this test guards).
    rendered = worldmodel_dx_report.render(record.run_id, outputs_root=tmp_path)
    assert "encoder.blocks.1.resid_post:score\t0.99" in rendered
    assert "encoder.blocks.0.resid_post:score\tnan" not in rendered
    assert "encoder.blocks.1.resid_post:score\tnan" not in rendered
    assert Path(indexed.run_dir).exists()
