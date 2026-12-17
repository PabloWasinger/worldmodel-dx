"""core.runner: the runner -- resolves artifact, instrument, suite and study runs and
applies the budget (design "Contracts"; docs/ARCHITECTURE.md). Imports models and
environments only through `core.model`, `core.env`, `core.data` and `core.artifacts`;
instruments never import it.
"""

from worldmodel_dx.core.runner.registry import InstrumentSpec, discover
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, MetricAddress, parse_run

__all__ = [
    "parse_run",
    "Budget",
    "MetricAddress",
    "discover",
    "InstrumentSpec",
    "run_resolved",
    "load_metrics",
]
