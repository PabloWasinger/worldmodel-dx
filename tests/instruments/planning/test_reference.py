"""Reference reproduction for the planning instruments (ADR-0020; spec "Reference
reproduced"; tasks 5.1 and 5.2): the three reductions on imported v3 cells of the source run
and the square runs reproduce the stored `metrics.json` blocks at three decimals.

Read-only against `WMDX_LEGACY_OUTPUTS`; `slow` and skipped outright when it is unset, as
`tests/core/test_artifacts_reference.py`. The cells are the seven the proposal names, matched
by directory suffix; `validate_v3_bundle` reads them exactly as `import_v3_artifact` would.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from worldmodel_dx.core.artifacts.plans.legacy import validate_v3_bundle
from worldmodel_dx.instruments.planning.calibration_gap.measure import (
    measure as calibration_gap_measure,
)
from worldmodel_dx.instruments.planning.certified_success.measure import (
    measure as certified_success_measure,
)
from worldmodel_dx.instruments.planning.selection_availability.measure import (
    measure as selection_availability_measure,
)

_SOURCE_RUN = Path("train/tp_pusht_4090_converge_20260616-221527/mpc")
_SQUARE_SCRATCH_RUN = Path("train/h4_sampleeff_pusht_square_scratch_all_train_20260707-214605/mpc")
_SQUARE_K1000_RUN = Path("train/h4_sampleeff_pusht_square_full_ft_k1000_20260707-011748/mpc")

# (run directory, cell directory suffix): the proposal's reference cells.
_OUTCOME_CELLS = {
    "source model": (_SOURCE_RUN, "75be4af68207"),
    "source oracle": (_SOURCE_RUN, "3f4f2e592e6a"),
    "square zero-shot model": (_SOURCE_RUN, "b98db6bf7d64"),
    "source oracle (second cell)": (_SOURCE_RUN, "fa952f7dbcb4"),
    "square scratch model": (_SQUARE_SCRATCH_RUN, "34cb9aaf7f66"),
}
_ADAPTIVE_CELL = (_SOURCE_RUN, "b98db6bf7d64")
_CALIBRATION_CELLS = {
    "square zero-shot fixed pool": (_SOURCE_RUN, "4045cb545270"),
    "K=1000 square fixed pool": (_SQUARE_K1000_RUN, "afc0c36c2583"),
}
_ADAPTIVE_FIELD_MAPPING = {
    "candidate_available_official_rate": "candidate_available_official_rate",
    "candidate_available_final_rate": "candidate_available_final_rate",
    "argmin_final_success_rate": "argmin_final_success_rate",
    "refined_mean_final_success_rate": "refined_mean_final_success_rate",
    "spearman_final_mean": "spearman_final_mean",
    "argmin_regret_median": "argmin_regret_median",
    # The stored v3 value is unmatched historical regret, not native comparable regret.
    "refined_mean_regret_median": "legacy_unmatched_refined_mean_regret_median",
}


def _skip_unless_legacy_outputs() -> Path:
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(legacy_outputs)


def _cell_dir(legacy_outputs: Path, run: Path, suffix: str) -> Path:
    matches = sorted(p for p in (legacy_outputs / run).glob("v3-*") if p.name.endswith(suffix))
    assert len(matches) == 1, f"expected one cell ending in {suffix} under {run}, got {matches}"
    return matches[0]


def _stored(cell: Path) -> dict:
    return json.loads((cell / "metrics.json").read_text())


@pytest.mark.slow
def test_certified_success_reproduces_the_stored_outcome_blocks() -> None:
    legacy_outputs = _skip_unless_legacy_outputs()
    for label, (run, suffix) in _OUTCOME_CELLS.items():
        cell = _cell_dir(legacy_outputs, run, suffix)
        bundle = validate_v3_bundle(cell)
        measured = certified_success_measure(bundle.episode_arrays)
        stored = _stored(cell)["outcome"]
        for field in ("success_rate", "official_success_rate"):
            assert measured[field] == pytest.approx(stored[field], abs=5e-4), f"{label}.{field}"
        print(
            f"{label}: success_rate {measured['success_rate']:.6f} "
            f"(stored {stored['success_rate']:.6f})"
        )


@pytest.mark.slow
def test_selection_availability_reproduces_the_stored_adaptive_pool_block() -> None:
    legacy_outputs = _skip_unless_legacy_outputs()
    cell = _cell_dir(legacy_outputs, *_ADAPTIVE_CELL)
    bundle = validate_v3_bundle(cell)
    measured = selection_availability_measure(bundle.adaptive_arrays)
    stored = _stored(cell)["adaptive_pool"]
    for stored_field, measured_field in _ADAPTIVE_FIELD_MAPPING.items():
        assert measured[measured_field] == pytest.approx(stored[stored_field], abs=5e-4), (
            stored_field
        )
    assert measured["refined_mean_regret_median"] is None
    assert measured["legacy_unmatched_status"] == "descriptive"
    # The plan's prose cites 91 percent selection failure for this cell; the stored block
    # gives availability 0.53 and argmin success 0, so the derived fraction is 1.0 (design
    # decision 4). Printed, not compared: the stored fields are the reference.
    print(
        f"selection_failure_fraction {measured['selection_failure_fraction']} "
        f"(availability {measured['candidate_available_final_rate']}, "
        f"argmin success {measured['argmin_final_success_rate']}, "
        f"n_replans {measured['n_replans']})"
    )


@pytest.mark.slow
def test_calibration_gap_reproduces_the_stored_means() -> None:
    legacy_outputs = _skip_unless_legacy_outputs()
    for label, (run, suffix) in _CALIBRATION_CELLS.items():
        cell = _cell_dir(legacy_outputs, run, suffix)
        bundle = validate_v3_bundle(cell)
        measured = calibration_gap_measure(bundle.fixed_pool_arrays)["latent_mse"][
            "calibration_gap_mean"
        ]
        stored = _stored(cell)["fixed_pool"]["selector_reports"]["latent_mse"][
            "calibration_gap_mean"
        ]
        assert measured == pytest.approx(stored, abs=5e-4), label
        print(f"{label}: calibration_gap_mean {measured:.6f} (stored {stored:.6f})")
