"""worldmodel-dx: evaluation and interpretability layer for latent world models.

Built on stable-worldmodel. Units of work: artifacts (cached model outputs), instruments
(pure measurements over artifacts), suites (compositions with scores or verdicts), studies
(sweeps). Top-level entry points: `run`, `parse_run`, `render_report`, `query_runs`,
`find_run`, and `protocols`.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from worldmodel_dx import protocols
    from worldmodel_dx.core.runner.schema import Budget, Mode, RunModel, parse_run
    from worldmodel_dx.core.runs.index import find_run, query_runs
    from worldmodel_dx.core.runs.records import RunRecord

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "find_run",
    "parse_run",
    "protocols",
    "query_runs",
    "render_report",
    "run",
]

_LAZY_ATTRS: dict[str, tuple[str, str | None]] = {
    "parse_run": ("worldmodel_dx.core.runner.schema", "parse_run"),
    "query_runs": ("worldmodel_dx.core.runs.index", "query_runs"),
    "find_run": ("worldmodel_dx.core.runs.index", "find_run"),
    "protocols": ("worldmodel_dx.protocols", None),
}


def run(
    spec: RunModel | Mapping[str, Any],
    *,
    outputs_root: str | Path = "outputs",
    mode: Mode | None = None,
    instruments_root: str | Path | None = None,
    budget: Budget | None = None,
) -> RunRecord:
    """Validate and execute a run specification or plain mapping under `outputs_root`.

    Accepts either a parsed `RunModel` (from `parse_run`) or a plain mapping (for example,
    loaded from YAML), delegates execution to `run_resolved`, and returns the recorded
    `RunRecord`.
    """
    from worldmodel_dx.core.runner.run import run_resolved
    from worldmodel_dx.core.runner.schema import parse_run as _parse_run

    resolved_spec = _parse_run(dict(spec)) if isinstance(spec, Mapping) else spec
    return run_resolved(
        resolved_spec,
        outputs_root=outputs_root,
        mode=mode,
        instruments_root=instruments_root,
        budget=budget,
    )


def render_report(run_id: str, outputs_root: str | Path = "outputs") -> str:
    """Render the Markdown report for an indexed `run_id` under `outputs_root`."""
    from worldmodel_dx.report import render

    return render(run_id, outputs_root)


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
