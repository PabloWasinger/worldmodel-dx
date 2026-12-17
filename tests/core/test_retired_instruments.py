"""Regression tests pinning the retirement of the erasure instrument (design
"Decisions" 1; specs/instrument-catalog/spec.md; tasks.md 1.1).

These tests are written and run BEFORE the erasure code is deleted (task 2.1): the
discovery and preflight tests below must FAIL on this commit, proving `intervention/erasure`
is still registered. Task 2.1's deletion turns them green.

The two `probing/layerwise` scenarios below
 pin the same retirement for `probing/layerwise`, whose
curve `heads/benchmark` with `sites` now reproduces (design.md decision 7). They are written
and run BEFORE `src/worldmodel_dx/instruments/probing/layerwise/` is deleted (`unify-probes`
tasks.md 4.1): both must FAIL on this commit, proving `probing/layerwise` is still registered.
Deleting the directory, `tests/instruments/probing/test_layerwise.py` and
`configs/instrument/probing_layerwise.yaml` turns them green.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import worldmodel_dx.core.runner.run as run_module
from worldmodel_dx.core.runner.registry import discover
from worldmodel_dx.core.runner.resolve import producer_for
from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run

_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"


def test_discovery_yields_no_intervention_key() -> None:
    """spec.md 'Discovery omits intervention': no key discovered under the repository's own
    `instruments/` starts with `intervention/`."""
    found = discover(run_module._repo_instruments_root())

    assert not any(key.startswith("intervention/") for key in found)


def test_suite_requesting_intervention_erasure_fails_preflight_before_native_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md 'Suite requests intervention/erasure': static validation of a suite listing
    the retired instrument raises `ValueError` naming it as unknown, before any model or
    data loader runs (fixture/monkeypatch pattern of
    `test_suite_invalid_second_member_fails_before_first_native_side_effect` in
    `tests/core/test_runner.py`)."""
    mapping = {
        "kind": "suite",
        "name": "eval/retired_erasure",
        "why": "regression: the retired erasure instrument must fail preflight",
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "params": {
            "instruments": [
                {"intervention/erasure": {}},
            ]
        },
    }
    spec = parse_run(mapping)

    def fail_if_loaded(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("preflight must reject the retired instrument before model/data loading")

    monkeypatch.setattr(run_module, "resolve_model", fail_if_loaded)
    monkeypatch.setattr(run_module, "resolve_data", fail_if_loaded)

    with pytest.raises(ValueError, match=r"unknown instrument: 'intervention/erasure'"):
        run_resolved(spec, outputs_root=tmp_path)


def test_producer_for_erasure_raises_naming_module_and_function() -> None:
    """spec.md 'Producer lookup for erasure': `producer_for("erasure")` raises `ValueError`
    naming the module and function that no longer exist."""
    with pytest.raises(ValueError) as excinfo:
        producer_for("erasure")

    message = str(excinfo.value)
    assert "worldmodel_dx.core.artifacts.erasure" in message
    assert "produce_erasure" in message


def test_discovery_omits_layerwise() -> None:
    """spec.md 'Discovery omits layerwise': no key discovered under the repository's own
    `instruments/` equals `probing/layerwise`."""
    found = discover(run_module._repo_instruments_root())

    assert "probing/layerwise" not in found


def test_suite_requesting_probing_layerwise_fails_preflight_before_native_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md 'Suite requests probing/layerwise': static validation of a suite listing the
    retired instrument raises `ValueError` naming it as unknown, before any model or data
    loader runs (same fixture/monkeypatch pattern as
    `test_suite_requesting_intervention_erasure_fails_preflight_before_native_side_effect`
    above)."""
    mapping = {
        "kind": "suite",
        "name": "eval/retired_layerwise",
        "why": "regression: the retired probing/layerwise instrument must fail preflight",
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "params": {
            "instruments": [
                {"probing/layerwise": {}},
            ]
        },
    }
    spec = parse_run(mapping)

    def fail_if_loaded(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("preflight must reject the retired instrument before model/data loading")

    monkeypatch.setattr(run_module, "resolve_model", fail_if_loaded)
    monkeypatch.setattr(run_module, "resolve_data", fail_if_loaded)

    with pytest.raises(ValueError, match=r"unknown instrument: 'probing/layerwise'"):
        run_resolved(spec, outputs_root=tmp_path)
