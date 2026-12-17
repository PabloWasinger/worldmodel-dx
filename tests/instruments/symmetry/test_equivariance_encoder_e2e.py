"""Integration test of `symmetry/equivariance_encoder` through the runner on the synthetic
fixture (change `add-equivariance-encoder`, task 2.2).

Failure modes: the runner does not bind `z`/`z_turns` of both aliases to `measure`; the
controls are missing from `metrics.json`; the run does not reach the index. Each run leaves
an indexed `metrics.json`, the verifiable artifact.

The Phase A known answers checked here (design "Pre-registered known answers"): `perfect`
is exactly equivariant with three rotating pairs (agent, object, goal) and is not invariant;
`warped` leaves a residual; `shuffled_pairs` falls to the `gaussian_null` floor.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run


def _run(model: str, outputs_root: Path) -> dict:
    spec = parse_run(
        {
            "kind": "instrument",
            "name": f"equivariance_encoder_{model.split(':')[1]}",
            "why": "known-answer equivariance of the synthetic presets",
            "instrument": "symmetry/equivariance_encoder",
            "model": model,
            "dataset": "synthetic",
            "split": "test",
        }
    )
    record = run_resolved(spec, outputs_root=outputs_root)
    assert find_run(outputs_root, record.run_id) is not None
    metrics_path = next(Path(outputs_root).rglob(f"{record.run_id}/metrics.json"))
    return json.loads(metrics_path.read_text())


@pytest.fixture(scope="module")
def outputs_root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("equivariance_e2e")


def _instrument_metrics(metrics: dict) -> dict:
    """The instrument's own metrics: `metrics.json` keys them by instrument name."""
    return metrics["symmetry/equivariance_encoder"]


def test_perfect_preset_is_exactly_equivariant(outputs_root: Path) -> None:
    metrics = _instrument_metrics(_run("synthetic:perfect", outputs_root))
    assert metrics["generator_residual"] < 1e-6
    for k in ("1", "2", "3"):
        assert metrics["rel_residual"][k] < 1e-6
    assert metrics["orth_defect"] < 1e-6
    assert metrics["h_order"] < 1e-6
    assert metrics["spectrum"]["n_rotation_pairs"] == 3
    assert metrics["invariance_distance"]["1"] > 0.5

    controls = metrics["controls"]
    null_r2 = controls["gaussian_null"]["fit_r2"]["1"]
    assert abs(null_r2) < 0.05
    assert controls["shuffled_pairs"]["fit_r2"]["1"] < null_r2 + 0.05


def test_warped_preset_breaks_equivariance(outputs_root: Path) -> None:
    metrics = _instrument_metrics(_run("synthetic:warped", outputs_root))
    assert metrics["generator_residual"] > 1e-3
