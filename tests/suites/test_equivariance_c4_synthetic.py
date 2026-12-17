"""Runs `suites/interp/equivariance_c4_synthetic.yaml` once per synthetic preset and judges its
pre-registered predictions against the indexed metrics (change `add-equivariance-encoder`;
spec "Synthetic known-answer suite").

The runner records predictions verbatim and never evaluates them (`docs/scientific-contracts.md`),
so this test is where P1 to P9 are applied, with the thresholds exactly as written in the suite.
Failure modes: a threshold set after seeing the number (the thresholds live only in the suite
file, which this test reads, not re-types, for its prediction keys); a preset missing from the
runs; the random baseline compared against a different selection than perfect (every run uses
the suite's own split and the instrument's own limits, so selections match).

Passing this test is what licenses running the instrument on PushT.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run

_SUITE = (
    Path(__file__).resolve().parents[2] / "suites" / "interp" / "equivariance_c4_synthetic.yaml"
)
_PRESETS = ("perfect", "mixed", "warped", "noisy", "random", "stretched", "invariant", "partial")
_INSTRUMENT = "symmetry/equivariance_encoder"


@pytest.fixture(scope="module")
def suite_metrics(tmp_path_factory) -> dict[str, dict]:
    """One indexed suite run per preset; the instrument's metrics keyed by preset."""
    outputs_root = tmp_path_factory.mktemp("equivariance_c4_synthetic")
    base = yaml.safe_load(_SUITE.read_text())
    results = {}
    for preset in _PRESETS:
        mapping = {**base, "model": f"synthetic:{preset}"}
        record = run_resolved(parse_run(mapping), outputs_root=outputs_root)
        assert find_run(outputs_root, record.run_id) is not None
        metrics_path = next(outputs_root.rglob(f"{record.run_id}/metrics.json"))
        results[preset] = json.loads(metrics_path.read_text())[_INSTRUMENT]
    return results


def test_suite_declares_exactly_the_judged_predictions() -> None:
    predictions = yaml.safe_load(_SUITE.read_text())["predictions"]
    assert sorted(predictions) == [
        "P1_exact",
        "P2_rotating_pairs",
        "P3_not_invariant",
        "P4_warp",
        "P5_random",
        "P6_shuffled",
        "P7_stretched",
        "P8_invariant",
        "P9_partial",
    ]


def test_p1_exact(suite_metrics) -> None:
    for preset in ("perfect", "mixed"):
        metrics = suite_metrics[preset]
        assert metrics["generator_residual"] < 1e-6, preset
        for k in ("1", "2", "3"):
            assert metrics["rel_residual"][k] < 1e-6, (preset, k)
        assert metrics["orth_defect"] < 1e-6, preset
        assert metrics["h_order"] < 1e-6, preset


def test_p2_rotating_pairs(suite_metrics) -> None:
    random_count = suite_metrics["random"]["spectrum"]["n_rotation_pairs"]
    for preset in ("perfect", "mixed", "noisy", "stretched"):
        metrics = suite_metrics[preset]
        count = metrics["spectrum"]["n_rotation_pairs"]
        null_count = metrics["controls"]["gaussian_null"]["spectrum"]["n_rotation_pairs"]
        assert count == 3, preset
        assert count > null_count, preset
        assert count > random_count, preset


def test_p3_not_invariant(suite_metrics) -> None:
    for preset in ("perfect", "mixed"):
        assert suite_metrics[preset]["invariance_distance"]["1"] > 0.5, preset


def test_p4_warp(suite_metrics) -> None:
    assert suite_metrics["warped"]["generator_residual"] > 1e-3


def test_p5_random(suite_metrics) -> None:
    floor = max(suite_metrics["perfect"]["generator_residual"], 1e-12)
    assert suite_metrics["random"]["generator_residual"] >= 100 * floor


def test_p6_shuffled(suite_metrics) -> None:
    for preset, metrics in suite_metrics.items():
        null_r2 = metrics["controls"]["gaussian_null"]["fit_r2"]["1"]
        assert abs(null_r2) < 0.05, preset
        assert metrics["controls"]["shuffled_pairs"]["fit_r2"]["1"] < null_r2 + 0.05, preset


def test_p7_stretched(suite_metrics) -> None:
    metrics = suite_metrics["stretched"]
    assert metrics["generator_residual"] < 1e-6
    assert metrics["h_order"] < 1e-6
    assert metrics["orth_defect"] > 1e-2


def test_p8_invariant(suite_metrics) -> None:
    metrics = suite_metrics["invariant"]
    assert metrics["invariance_distance"]["1"] < 1e-6
    assert metrics["spectrum"]["n_rotation_pairs"] == 0
    assert metrics["spectrum"]["n_fixed"] == metrics["subspace_rank"]


def test_p9_partial(suite_metrics) -> None:
    metrics = suite_metrics["partial"]
    assert metrics["generator_residual"] < 1e-6
    assert metrics["spectrum"]["n_rotation_pairs"] == 1
