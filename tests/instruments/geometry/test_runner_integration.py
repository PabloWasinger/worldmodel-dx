"""Integration test for `geometry/gaussianity` through the runner.

Runs `geometry/gaussianity` end to end through `run_resolved` alone, the same shape
`tests/core/test_runner.py::test_instrument_run_end_to_end_produces_artifact_metrics_config_
and_provenance` uses for `dummy/latent_norm`: `metrics.json` must hold the ladder on the
latents at the top level and the same ladder on the state targets under `controls.
ground_truth` (proposal "What Changes": "reporting the five levels separately ... and the OU
dynamic level"; "the same ladder on the state targets stored beside the latents").

Status (task 3.1, round 3): task 3.2 landed `requires.yaml`, `measure.py` and `controls.py`
partially (commit `b2b2b83`), so `registry.discover()` now finds `geometry/gaussianity` and
`run_resolved` reaches `controls.ground_truth` -- this file no longer fails *before
discovery* the way it did when task 1.2's skeleton had no `requires.yaml`. It still fails,
one level deeper: `ground_truth`'s parameter `targets_state` names no array the runner's
dispatch provides by that name (`core/runner/run.py:233`, `ValueError: ... names array(s) no
required artifact provides: targets_state`; the artifact exposes the state target as
`targets.state`, with a literal dot, per `core/artifacts/latents.py`). This is the same
pre-existing `design.md` contract gap `test_gaussianity_measure.py`'s own docstring
documents, tracked for task 3.2 to close, not a defect this file introduces or task 3.1 is
scoped to fix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, parse_run

_INSTRUMENT = "geometry/gaussianity"
_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"
_CONTROL_NAME = "ground_truth"

#: The five static-level keys `measure` reports (test_gaussianity_measure.py's own
#: `_STATIC_LEVEL_KEYS`) -- kept in sync by hand, both files are task 3.1's own red phase.
_STATIC_LEVEL_KEYS = (
    "epsilon_whitening_gap",
    "marginal_moments",
    "shapiro_reject_fraction",
    "shapiro_n_effective",
    "sliced_wasserstein_to_gaussian",
    "eigen_spectrum_deviation",
)


def _instrument_mapping() -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": "gaussianity_on_synthetic",
        "why": "known-answer and ground-truth-control check of geometry/gaussianity on the fixture",
        "instrument": _INSTRUMENT,
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "split": "test",
    }


def test_gaussianity_runs_through_run_resolved_with_latents_and_ground_truth_control(
    tmp_path: Path,
) -> None:
    spec = parse_run(_instrument_mapping())
    # A small window budget: this test checks metrics.json's shape, not the numeric
    # thresholds test_gaussianity_measure.py already pins on the ladder functions directly.
    budget = Budget(n_windows=64)

    record = run_resolved(spec, outputs_root=tmp_path, budget=budget)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    instrument_metrics = metrics[_INSTRUMENT]

    for key in _STATIC_LEVEL_KEYS:
        assert key in instrument_metrics, (
            f"metrics.json[{_INSTRUMENT!r}] is missing level {key!r}: {sorted(instrument_metrics)}"
        )

    # produce_latents always stores the full (N, T, D) window (core/artifacts/latents.py),
    # so the OU dynamic level is present on a plain instrument run (design decision 2).
    assert "ou" in instrument_metrics
    assert "ou_omitted_reason" not in instrument_metrics

    # spec.md "Ground-truth control" scenario "Control on the fixture": "metrics.json holds
    # the ladder on latents and the ladder on states under controls".
    controls = instrument_metrics["controls"]
    assert set(controls) == {_CONTROL_NAME}
    control_metrics = controls[_CONTROL_NAME]
    for key in _STATIC_LEVEL_KEYS:
        assert key in control_metrics, (
            f"metrics.json[{_INSTRUMENT!r}]['controls']['{_CONTROL_NAME}'] is missing level "
            f"{key!r}: {sorted(control_metrics)}"
        )

    # The control's own ladder is on the state targets, generally not identical to the
    # latents' -- the whole point of the control (design decision 3: "a latent that looks
    # less Gaussian than the state it encodes says something about the encoder").
    assert instrument_metrics["epsilon_whitening_gap"] != control_metrics["epsilon_whitening_gap"]
