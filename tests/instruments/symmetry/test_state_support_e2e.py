"""Integration test of `symmetry/state_support` through the runner on the synthetic fixture
(change `add-equivariance-state-support`, task 2.2).

Failure modes: the runner does not pass `targets` to the producer; the floor is missing from
`metrics.json`; the run does not reach the index; the report has no ratio. The fixture's
collection policy is not claimed symmetric, so this test checks structure and finiteness, not
a coverage verdict. The run leaves an indexed `metrics.json`, the verifiable artifact.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.instruments.symmetry.state_support.report import report

_INSTRUMENT = "symmetry/state_support"


@pytest.fixture(scope="module")
def metrics(tmp_path_factory) -> dict:
    outputs_root = tmp_path_factory.mktemp("state_support_e2e")
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "state_support_perfect",
            "why": "level-0 coverage of the synthetic fixture through the runner",
            "instrument": _INSTRUMENT,
            "model": "synthetic:perfect",
            "dataset": "synthetic",
            "split": "train",
        }
    )
    record = run_resolved(spec, outputs_root=outputs_root)
    assert find_run(outputs_root, record.run_id) is not None
    path = next(Path(outputs_root).rglob(f"{record.run_id}/metrics.json"))
    return json.loads(path.read_text())[_INSTRUMENT]


def test_runner_reports_a_divergence_per_turn_and_group(metrics: dict) -> None:
    assert metrics["groups"]["states"] == ["agent", "object"]
    assert set(metrics["js"]) == {"agent", "object", "action"}
    for per_turn in metrics["js"].values():
        assert set(per_turn) == {"1", "2", "3"}
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in per_turn.values())
    assert metrics["n_states"] > 0 and metrics["n_actions"] > 0


def test_runner_records_the_split_half_floor(metrics: dict) -> None:
    floor = metrics["controls"]["split_half"]
    assert set(floor["js"]) == set(metrics["js"])
    for per_turn in floor["js"].values():
        assert all(math.isfinite(v) and v >= 0.0 for v in per_turn.values())


def test_report_shows_each_divergence_beside_its_floor_and_ratio(metrics: dict) -> None:
    table = report(metrics)
    header, *rows = table.splitlines()
    assert header.split("\t") == ["group", "turn", "js", "floor", "ratio"]
    ratio_rows = [row.split("\t") for row in rows if row.split("\t")[0] in metrics["js"]]
    assert len(ratio_rows) == 9
    assert all(cells[4] != "-" for cells in ratio_rows)
