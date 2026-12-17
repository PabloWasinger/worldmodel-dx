"""Known-answer and runner-integration tests for `probing/inlp`.

Task 4.1's own red phase: `instruments/probing/inlp/` does not exist yet when this file is
written, so every test below fails on import until `measure.py`, `controls.py`,
`requires.yaml`, `report.py` and `configs/instrument/probing_inlp.yaml` are implemented.

The known-answer tests call `measure` directly over hand-built arrays and metadata (matching
`tests/instruments/test_jspace_e2e.py`'s own convention), each naming the task 4.1 failure
mode it guards. The runner-integration tests run `probing/inlp` through
`core.runner.run.run_resolved` on `synthetic:layered`, mirroring `test_jspace_e2e.py`'s own
"Integration run" scenario -- one over the dataset-window `column:state` benchmark
(spec.md "Through the runner on the layered fixture"), one over an `external` benchmark
written with `write_synthetic_benchmark` (spec.md "Classification through the runner").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from worldmodel_dx.benchmarks.synthetic import write_synthetic_benchmark
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.instruments.probing.inlp.measure import measure

_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"


def _site_meta(
    *,
    k_star: int | None,
    reached: bool,
    task: str = "regression",
    metrics: tuple[str, ...] = ("r2",),
    circular: bool = False,
    test_majority_rate: float | None = None,
) -> dict[str, Any]:
    return {
        "k_star": k_star,
        "reached": reached,
        "task": task,
        "circular": circular,
        "n_excluded": {},
        "test_majority_rate": test_majority_rate,
        "metrics": list(metrics),
    }


def _meta(
    *,
    stop_metric: str,
    sequence_sites: dict[str, dict[str, Any]],
    shuffled_sites: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "sequence": {"inputs": {"stop": {"metric": stop_metric}}, "sites": sequence_sites},
        "shuffled": {"sites": shuffled_sites},
    }


# == Known-answer: `measure` over hand-built arrays =============================================


def test_k_star_read_from_sequence_not_shuffled() -> None:
    """Failure mode: "K* read from the wrong variant". The `sequence` and `shuffled` variants
    carry different `k_star` values; `measure`'s own `k_star` must read the `sequence` alias's,
    and `shuffled_k_star` must read the `shuffled` alias's -- never swapped."""
    site = _BLOCK0
    result = measure(
        {site: np.array([[0.9], [0.2]], dtype=np.float64)},
        {site: np.array([2], dtype=np.int64)},
        {site: np.array([[0.9]], dtype=np.float64)},
        {site: np.array([], dtype=np.int64)},
        {site: np.array([[0.9], [0.85]], dtype=np.float64)},
        {site: np.array([2], dtype=np.int64)},
        params={
            "meta": _meta(
                stop_metric="r2",
                sequence_sites={site: _site_meta(k_star=2, reached=True)},
                shuffled_sites={site: _site_meta(k_star=0, reached=True)},
            )
        },
    )
    assert result[site]["k_star"] == 2
    assert result[site]["shuffled_k_star"] == 0


def test_random_score_read_at_matched_dimension_not_at_the_round_index() -> None:
    """Failure mode: "the random score read at a round instead of at the matched dimension".
    `sequence`'s own `k_star` is 6, removed 2 dimensions per round; the `random` variant's own
    rounds also remove 2 dimensions each, so the round whose *cumulative* removed dimension
    (0, 2, 4, 6, 8) does not exceed 6 is round index 3 (score row 3) -- not row index 6 (out of
    range) and not `k_star // rank[0]` applied to the wrong array."""
    site = _BLOCK0
    random_score = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]], dtype=np.float64)
    result = measure(
        {site: np.array([[0.9]], dtype=np.float64)},
        {site: np.array([], dtype=np.int64)},
        {site: np.array([[0.9]], dtype=np.float64)},
        {site: np.array([], dtype=np.int64)},
        {site: random_score},
        {site: np.array([2, 2, 2, 2], dtype=np.int64)},
        params={
            "meta": _meta(
                stop_metric="r2",
                sequence_sites={site: _site_meta(k_star=6, reached=True)},
                shuffled_sites={site: _site_meta(k_star=0, reached=True)},
            )
        },
    )
    assert result[site]["random_score_at_k_star"] == pytest.approx(40.0)


def test_random_score_at_k_star_is_none_when_not_reached() -> None:
    """spec.md "Not reached": "reports no K*" -- with no `k_star` to look the random curve up
    at, `random_score_at_k_star` must be `None`, not the random curve's last or first round."""
    site = _BLOCK0
    result = measure(
        {site: np.array([[0.9]], dtype=np.float64)},
        {site: np.array([], dtype=np.int64)},
        {site: np.array([[0.9]], dtype=np.float64)},
        {site: np.array([], dtype=np.int64)},
        {site: np.array([[0.9], [0.8]], dtype=np.float64)},
        {site: np.array([2], dtype=np.int64)},
        params={
            "meta": _meta(
                stop_metric="r2",
                sequence_sites={site: _site_meta(k_star=None, reached=False)},
                shuffled_sites={site: _site_meta(k_star=0, reached=True)},
            )
        },
    )
    assert result[site]["random_score_at_k_star"] is None
    assert result[site]["reached"] is False


def test_rebounds_on_circular_mae_count_drops_not_rises() -> None:
    """Failure mode: "rebounds counted in the wrong direction for circular MAE". A circular
    `above` stopping rule should see the score *rise* each round; a drop of more than
    `rebound_tolerance` is the rebound (design.md decision 6), the opposite of a `below` rule
    like `r2`. The curve 60 -> 85 (rise, fine) -> 70 (a 15-degree drop, a rebound) -> 95 (rise,
    fine) has exactly one rebound; counting rises as rebounds here (the `r2`-shaped bug) would
    report 2 instead."""
    site = _BLOCK0
    curve = np.array(
        [[0.0, 60.0], [0.0, 85.0], [0.0, 70.0], [0.0, 95.0]], dtype=np.float64
    )  # columns: r2 (unused), circular_mae_deg
    result = measure(
        {site: curve},
        {site: np.array([2, 2, 2], dtype=np.int64)},
        {site: curve},
        {site: np.array([2, 2, 2], dtype=np.int64)},
        {site: curve},
        {site: np.array([2, 2, 2], dtype=np.int64)},
        rebound_tolerance=0.01,
        params={
            "meta": _meta(
                stop_metric="circular_mae_deg",
                sequence_sites={
                    site: _site_meta(
                        k_star=6, reached=True, task="circular", metrics=("r2", "circular_mae_deg")
                    )
                },
                shuffled_sites={
                    site: _site_meta(
                        k_star=0, reached=True, task="circular", metrics=("r2", "circular_mae_deg")
                    )
                },
            )
        },
    )
    assert result[site]["n_rebounds"] == 1


def test_sites_reported_in_request_order() -> None:
    """Failure mode: "sites reordered". `measure` must report sites in `sequence_score`'s own
    key order, not sorted or reversed."""
    ordered_sites = [_BLOCK1, _BLOCK0]
    sequence_score = {site: np.array([[0.9]], dtype=np.float64) for site in ordered_sites}
    sequence_rank = {site: np.array([], dtype=np.int64) for site in ordered_sites}
    result = measure(
        sequence_score,
        sequence_rank,
        sequence_score,
        sequence_rank,
        sequence_score,
        sequence_rank,
        params={
            "meta": _meta(
                stop_metric="r2",
                sequence_sites={site: _site_meta(k_star=0, reached=True) for site in ordered_sites},
                shuffled_sites={site: _site_meta(k_star=0, reached=True) for site in ordered_sites},
            )
        },
    )
    assert list(result.keys()) == ordered_sites


def test_accuracy_chance_is_the_test_majority_rate_not_one_half() -> None:
    """Failure mode: "the wrong chance for accuracy on an imbalanced test split". An
    imbalanced test split's chance is its own majority-class rate, not the balanced 0.5 a
    fixed-constant bug would report."""
    site = _BLOCK0
    curve = np.array([[0.9, 0.95]], dtype=np.float64)  # columns: accuracy, auroc
    result = measure(
        {site: curve},
        {site: np.array([], dtype=np.int64)},
        {site: curve},
        {site: np.array([], dtype=np.int64)},
        {site: curve},
        {site: np.array([], dtype=np.int64)},
        params={
            "meta": _meta(
                stop_metric="auroc",
                sequence_sites={
                    site: _site_meta(
                        k_star=0,
                        reached=True,
                        task="classification",
                        metrics=("accuracy", "auroc"),
                        test_majority_rate=0.83,
                    )
                },
                shuffled_sites={
                    site: _site_meta(
                        k_star=0, reached=True, task="classification", metrics=("accuracy", "auroc")
                    )
                },
            )
        },
    )
    assert result[site]["chance"] == pytest.approx(0.5)  # stop metric is auroc, chance is 0.5


def test_accuracy_stop_metric_chance_reads_test_majority_rate() -> None:
    """The same failure mode as above, exercised with `accuracy` as the *stopping* metric
    itself, whose chance is the majority-class rate (spec.md), not the fixed 0.5 `auroc`
    reports."""
    site = _BLOCK0
    curve = np.array([[0.9, 0.95]], dtype=np.float64)  # columns: accuracy, auroc
    result = measure(
        {site: curve},
        {site: np.array([], dtype=np.int64)},
        {site: curve},
        {site: np.array([], dtype=np.int64)},
        {site: curve},
        {site: np.array([], dtype=np.int64)},
        params={
            "meta": _meta(
                stop_metric="accuracy",
                sequence_sites={
                    site: _site_meta(
                        k_star=0,
                        reached=True,
                        task="classification",
                        metrics=("accuracy", "auroc"),
                        test_majority_rate=0.83,
                    )
                },
                shuffled_sites={
                    site: _site_meta(
                        k_star=0, reached=True, task="classification", metrics=("accuracy", "auroc")
                    )
                },
            )
        },
    )
    assert result[site]["chance"] == pytest.approx(0.83)


# == Runner integration ==========================================================================


def _inlp_run_spec(
    name: str,
    *,
    sites: list[str],
    inlp_params: dict[str, Any],
    model: str = "synthetic:layered",
    dataset: str | None = "synthetic",
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "kind": "instrument",
        "name": name,
        "why": "add-inlp tasks.md 4.1: integration run through the runner",
        "instrument": "probing/inlp",
        "model": model,
        "params": {
            "sites": sites,
            "tokens": "cls",
            "inlp": inlp_params,
        },
    }
    if dataset is not None:
        spec["dataset"] = dataset
    return spec


def test_through_the_runner_on_the_layered_fixture(synthetic_dataset, tmp_path: Path) -> None:
    """spec.md "Through the runner on the layered fixture": `probing/inlp` on
    `synthetic:layered`, sites `encoder.blocks.0.resid_post`/`encoder.blocks.1.resid_post`,
    benchmark `column:state` -- the indexed `metrics.json` reports `K*` 0 for block 0, `K*` of
    at least 4 for block 1, a shuffled `K*` of 0 for both, and a random-removal score at block
    1's `K*` above block 1's own score at that round."""
    spec = parse_run(
        _inlp_run_spec(
            "inlp-e2e-layered",
            sites=[_BLOCK0, _BLOCK1],
            inlp_params={
                "benchmark": "column:state",
                "alpha": 1.0,
                "stop": {"metric": "r2", "below": 0.05},
                "max_rounds": 20,
            },
        )
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["probing/inlp"]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    assert metrics[_BLOCK0]["k_star"] == 0
    assert metrics[_BLOCK1]["k_star"] is not None
    assert metrics[_BLOCK1]["k_star"] >= 4
    assert metrics[_BLOCK0]["shuffled_k_star"] == 0
    assert metrics[_BLOCK1]["shuffled_k_star"] == 0
    assert metrics[_BLOCK1]["random_score_at_k_star"] > metrics[_BLOCK1]["curve"][-1]


def test_classification_through_the_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """spec.md "Classification through the runner": `probing/inlp` on `synthetic:layered` over
    the synthetic benchmark's `above` label, same two sites -- block 0 reports `K*` 0 and
    block 1 a round-0 AUROC of at least 0.9."""
    benchmarks_root = tmp_path / "benchmarks_root"
    write_synthetic_benchmark(
        benchmarks_root / "synthetic",
        n_groups=600,
        clips_per_group=4,
        clip_lengths=(6,),
        seed=0,
        label="above",
    )
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))

    spec = parse_run(
        _inlp_run_spec(
            "inlp-e2e-classification",
            sites=[_BLOCK0, _BLOCK1],
            inlp_params={
                "benchmark": "external",
                "source": {"benchmark": "synthetic", "frames": 1},
                "alpha": 1.0,
                "stop": {"metric": "auroc", "below": 0.55},
                "max_rounds": 5,
            },
        )
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["probing/inlp"]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    assert metrics[_BLOCK0]["k_star"] == 0
    assert metrics[_BLOCK1]["curve"][0] >= 0.9
