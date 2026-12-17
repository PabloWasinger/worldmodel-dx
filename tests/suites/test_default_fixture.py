"""End-to-end fixture run of the default eval suite (tasks.md 4.1; spec.md "The default
suite runs end to end on the fixture").

`suites/eval/default.yaml` is loaded, given `model: synthetic:perfect`, `dataset:
synthetic`, the synthetic env and an explicit smoke budget
`Budget(n_windows=8, n_episodes=2, horizons=[1, 5], seeds=1)` -- the smallest budget that
covers every horizon the suite's instruments pin, including
`prediction/rollout_error`'s `max_horizon: 5` (`configs/tier/audit-smoke.yaml` stops at
horizon 3, below that ceiling, so a tier file is not used here; judgment call 1: `env`
names `SyntheticWorldAdapter.env_id` verbatim, `"synthetic/PushWorld-v1"`), then run through
`run_resolved` -- never Hydra (`tests/core/test_runner.py`'s own module docstring, judgment
call). Every instrument key in `metrics.json` must be present and not skipped, the index
must carry one `suite` record with the suite's own `why`, and `render` must name every
instrument.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from worldmodel_dx.core.env.adapters import ADAPTERS, SyntheticWorldAdapter
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, EvalSuiteRun, parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.report import render

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUITE_PATH = _REPO_ROOT / "suites" / "eval" / "default.yaml"

_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"
# `SyntheticWorldAdapter.env_id` verbatim (`core/env/adapters/synthetic.py`; the same
# judgment call `tests/instruments/planning/test_runner_integration.py` pins).
_ENV_ID = "synthetic/PushWorld-v1"

# Smallest budget covering every horizon pinned by the suite's instruments (in particular
# `prediction/rollout_error`'s `max_horizon: 5`), per tasks.md 4.1.
_SMOKE_BUDGET = Budget(n_windows=8, n_episodes=2, horizons=[1, 5], seeds=1)


def _default_suite_spec() -> EvalSuiteRun:
    mapping: dict[str, Any] = yaml.safe_load(_SUITE_PATH.read_text())
    mapping["model"] = _MODEL_REF
    mapping["dataset"] = _DATA_REF
    mapping["env"] = _ENV_ID
    spec = parse_run(mapping)
    assert isinstance(spec, EvalSuiteRun)
    return spec


def test_default_suite_runs_end_to_end_on_the_fixture(tmp_path: Path) -> None:
    spec = _default_suite_spec()
    budget = _SMOKE_BUDGET

    instrument_names = {next(iter(entry)) for entry in spec.params["instruments"]}

    record = run_resolved(spec, outputs_root=tmp_path, budget=budget)

    assert record.kind is RunKind.SUITE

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


class _RaisesOracleAttributeError:
    """A descriptor that makes `hasattr(cls, "oracle_action")` false on the class itself,
    the same way `_adapter_class_declares` (`core/runner/preflight.py`) checks a capability
    against a registered adapter *class* alone, with no instance constructed: `getattr`
    calls `__get__` even with no instance (`obj is None`), and `hasattr` treats the resulting
    `AttributeError` as "absent" (`fix-slow-suite` task 2.1)."""

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        raise AttributeError("oracle_action")


class _NoOracleSyntheticAdapter(SyntheticWorldAdapter):
    """`SyntheticWorldAdapter` (`env_id="synthetic/PushWorld-v1"`) with `oracle_action`
    hidden from the class, so `OraclePolicy` reads as unsupported the same way PushT's own
    adapter does, without dropping any of the fixture's other capabilities."""

    oracle_action = _RaisesOracleAttributeError()


def test_default_suite_certification_member_reports_incomplete_without_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md `native-planning-certification` "Certification member on a world without an
    oracle": a suite running `planning/certified_success` on a world whose registered
    adapter does not declare `OraclePolicy` does not abort -- no oracle control artifact is
    produced, the member's metrics report an incomplete result naming the unmet
    `OraclePolicy` requirement with its target still `certification`, and every other member
    still runs and records its metrics."""
    monkeypatch.setitem(ADAPTERS, _ENV_ID, _NoOracleSyntheticAdapter)

    spec = _default_suite_spec()
    budget = _SMOKE_BUDGET
    instrument_names = {next(iter(entry)) for entry in spec.params["instruments"]}

    record = run_resolved(spec, outputs_root=tmp_path, budget=budget)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    assert set(metrics.keys()) == instrument_names
    for name in instrument_names:
        entry = metrics[name]
        assert "skipped" not in entry, f"{name} was skipped: {entry.get('skipped')}"

    certified = metrics["planning/certified_success"]
    assert certified["eligibility"] == "incomplete"
    assert certified["certification_contract"]["evidence_target"] == "certification"
    assert certified.get("unmet_requirements") == {"oracle_plans": "OraclePolicy"}
    assert "OraclePolicy" in certified["eligibility_reason"]

    index_record = find_run(tmp_path, record.run_id)
    assert index_record is not None
    config = yaml.safe_load((Path(index_record.run_dir) / "config.yaml").read_text())
    realized_artifacts = config["execution"]["realized"]["artifacts"]["planning/certified_success"]
    assert "oracle_plans" not in realized_artifacts
