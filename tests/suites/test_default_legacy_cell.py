"""End-to-end run of the default eval suite on a real legacy cell (tasks.md 4.2; spec.md "The
default suite runs end to end on the fixture", extended to a real trained model and real
data).

Imports the real legacy run `tp_pusht_4090_converge_20260616-221527`
(`WMDX_LEGACY_OUTPUTS`) with `import_legacy_run` into `tmp_path`, then runs `suites/eval/
default.yaml` with `model: run:<id>`, `dataset:
<WMDX_LEGACY_OUTPUTS>/data/pusht_weak_10k_64_swm__PushT-v1.lance` (`resolve_data`'s
`ref` is a filesystem path or dataset uid, resolved through `_resolved_source_path`;
`tests/core/test_data_reference.py` is the same reference dataset, loaded the same way), the
PushT env (`PushTAdapter.env_id`, `"swm/PushT-v1"`, `core/env/adapters/pusht.py`) and the
same explicit smoke budget task 4.1 pins
(`Budget(n_windows=8, n_episodes=2, horizons=[1, 5], seeds=1)`), through `run_resolved`.
Every instrument key must be present in `metrics.json`, `record.inputs` must name
`run:<id>`, and `render` must produce a report.

project rules: a test needing a real dataset/checkpoint carries `slow` and skips
outright (not just the marker) when `WMDX_LEGACY_OUTPUTS` is unset, so CI never touches the
stored outputs tree.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, EvalSuiteRun, parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.legacy import import_legacy_run
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.report import render

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUITE_PATH = _REPO_ROOT / "suites" / "eval" / "default.yaml"

_LEGACY_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_LEGACY_DATASET_NAME = "pusht_weak_10k_64_swm__PushT-v1"
# `PushTAdapter.env_id` verbatim (`core/env/adapters/pusht.py`).
_ENV_ID = "swm/PushT-v1"

# Same smoke budget as task 4.1's fixture run: the smallest budget covering every horizon the
# suite's instruments pin, in particular `prediction/rollout_error`'s `max_horizon: 5`.
_SMOKE_BUDGET = Budget(n_windows=8, n_episodes=2, horizons=[1, 5], seeds=1)


@pytest.mark.slow
def test_default_suite_runs_end_to_end_on_the_legacy_cell(tmp_path: Path) -> None:
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")

    legacy_run_dir = Path(legacy_outputs) / "train" / _LEGACY_RUN_ID
    import_legacy_run(legacy_run_dir, tmp_path)

    dataset_path = Path(legacy_outputs) / "data" / f"{_LEGACY_DATASET_NAME}.lance"

    mapping: dict[str, Any] = yaml.safe_load(_SUITE_PATH.read_text())
    mapping["model"] = f"run:{_LEGACY_RUN_ID}"
    mapping["dataset"] = str(dataset_path)
    mapping["env"] = _ENV_ID
    spec = parse_run(mapping)
    assert isinstance(spec, EvalSuiteRun)

    instrument_names = {next(iter(entry)) for entry in spec.params["instruments"]}

    record = run_resolved(spec, outputs_root=tmp_path, budget=_SMOKE_BUDGET)

    assert record.kind is RunKind.SUITE
    assert any(entry == f"run:{_LEGACY_RUN_ID}" for entry in record.inputs), record.inputs

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    assert set(metrics.keys()) == instrument_names
    for name in instrument_names:
        entry = metrics[name]
        assert "skipped" not in entry, f"{name} was skipped: {entry.get('skipped')}"

    index_record = find_run(tmp_path, record.run_id)
    assert index_record is not None
    assert index_record.kind is RunKind.SUITE
    assert index_record.why == spec.why

    output = render(record.run_id, tmp_path)
    for name in instrument_names:
        assert name in output

    print("\n=== rendered report ===\n" + output)
