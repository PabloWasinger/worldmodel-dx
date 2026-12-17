"""Report generator: a Markdown report built from the index record, the run's
`config.yaml`, and `metrics.json`.

`render(run_id, outputs_root)` reads the run's record through
`worldmodel_dx.core.runs.index.find_run`, its `config.yaml` and `metrics.json`, and calls
each instrument's own `report()` (discovered through
`worldmodel_dx.core.runner.registry.discover`) to build one section per instrument, in the
order the run's suite declared them (an `EvalSuiteRun`/`InterpSuiteRun`'s `params.instruments`
or `instruments`), or the run's own single `instrument` for a plain instrument run. A section
whose `metrics.json` entry holds `"skipped"` renders that reason instead of calling
`report()` (design decision 5 of the runner: "Skips are results").
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

import worldmodel_dx.instruments as _instruments_pkg
from worldmodel_dx.core.runner.registry import discover
from worldmodel_dx.core.runner.run import METRICS_FILENAME
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunKind, RunRecord
from worldmodel_dx.report.study import render_study

CONFIG_FILENAME = "config.yaml"


def _repo_instruments_root() -> Path:
    return Path(_instruments_pkg.__file__).parent


def _load_config(run_dir: Path) -> dict[str, Any]:
    return yaml.safe_load((run_dir / CONFIG_FILENAME).read_text()) or {}


def _load_metrics(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / METRICS_FILENAME).read_text())


def _instrument_order(config: dict[str, Any]) -> list[str]:
    """The instrument keys the run's own config names, in declaration order: a suite's
    `params.instruments`/`instruments` entries, or a plain instrument run's single
    `instrument` field."""
    params = config.get("params") or {}
    entries = config.get("instruments") or params.get("instruments")
    if entries:
        names: list[str] = []
        for entry in entries:
            ((name, _entry_params),) = entry.items()
            names.append(name)
        return names
    single = config.get("instrument")
    return [single] if single else []


def _header(record: RunRecord, config: dict[str, Any]) -> str:
    absent_identity = "n/a (no single resolved source)"
    lines = [
        f"# Run: {record.run_id}",
        "",
        f"- kind: {record.kind}",
        f"- why: {record.why}",
        f"- model: {config.get('model')}",
        f"- dataset: {config.get('dataset')}",
        f"- dataset_id: {record.dataset_id or absent_identity}",
        f"- dataset_content_hash: {record.dataset_content_hash or absent_identity}",
        f"- budget: {config.get('budget')}",
        f"- mode: {config.get('mode')}",
        f"- created: {record.created}",
        f"- commit: {record.commit}",
    ]
    return "\n".join(lines)


def _figures_block(entry: dict[str, Any]) -> str:
    """Markdown image links for an instrument's `figures` mapping (design decision 4: "report/
    renders the paths as Markdown image links"). Paths are relative to the run directory, the
    same root a rendered report is read from."""
    figures = entry.get("figures")
    if not figures:
        return ""
    links = "\n".join(f"![{name}]({path})" for name, path in figures.items())
    return f"\n\n{links}"


def _instrument_section(name: str, metrics: dict[str, Any], instruments: dict[str, Any]) -> str:
    entry = metrics.get(name)
    if entry is None:
        return f"## {name}\n\nno metrics recorded"
    if "skipped" in entry:
        return f"## {name}\n\nskipped: {entry['skipped']}"
    instrument_spec = instruments.get(name)
    if instrument_spec is None:
        raise ValueError(f"unknown instrument: {name!r}")
    body = instrument_spec.report(entry)
    return f"## {name}\n\n```\n{body}\n```{_figures_block(entry)}"


def render(run_id: str, outputs_root: str | Path) -> str:
    """Render a Markdown report for `run_id` from its index record, `config.yaml`,
    and `metrics.json`. Dataset identity comes from the record when it has one resolved
    source. Raises `ValueError` naming `run_id` when it is absent from the index.
    """
    outputs_root = Path(outputs_root)
    record = find_run(outputs_root, run_id)
    if record is None:
        raise ValueError(f"no such run: {run_id!r}")
    if record.kind == RunKind.STUDY:
        return render_study(run_id, outputs_root, fmt="markdown")

    run_dir = Path(record.run_dir)
    config = _load_config(run_dir)
    metrics = _load_metrics(run_dir)
    instruments = discover(_repo_instruments_root())

    sections = [
        _instrument_section(name, metrics, instruments) for name in _instrument_order(config)
    ]

    return "\n\n".join([_header(record, config), *sections])
