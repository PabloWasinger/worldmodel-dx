"""Study-level comparative reporting over `study_manifest.json` and child `metrics.json`.

`render_study(run_id, outputs_root, *, fmt="markdown")` reads a `kind: study` run's
index record, `config.yaml`, `study_manifest.json`, and each completed child suite run's
`metrics.json`, touching no model or environment.
"""

from __future__ import annotations

import csv
import io
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from worldmodel_dx.core.runner.run import METRICS_FILENAME
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunKind, RunRecord

_CONFIG_FILENAME = "config.yaml"
_MANIFEST_FILENAME = "study_manifest.json"
_FIXED_COLUMNS = ("model", "dataset", "env", "suite", "seed", "status", "run_id")
_EXCLUDED_METRIC_KEYS = frozenset(
    {
        "controls",
        "figures",
        "skipped",
        "evidence",
        "comparison_record",
        "certification_contract",
        "measurement_evidence",
    }
)
_EVIDENCE_STATE_PRECEDENCE = {
    "invalid": 0,
    "incomplete": 1,
    "descriptive": 2,
    "certified": 3,
}
_VALID_FORMATS = frozenset({"markdown", "csv"})


@dataclass(frozen=True)
class _CellRow:
    model: str | None
    dataset: str | None
    env: str | None
    suite: str | None
    seed: int | None
    status: str
    run_id: str | None
    reason: str | None
    skips: dict[str, Any]
    evidence_state: str | None
    metrics: dict[str, int | float]


def _load_study_manifest(run_dir: Path, run_id: str) -> dict[str, Any]:
    manifest_path = run_dir / _MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ValueError(f"study run {run_id!r} is missing {_MANIFEST_FILENAME}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"study run {run_id!r} has malformed {_MANIFEST_FILENAME}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"study run {run_id!r} has malformed {_MANIFEST_FILENAME}: expected object"
        )
    if "study_run_id" in payload and payload["study_run_id"] != run_id:
        raise ValueError(
            f"study run {run_id!r} has mismatched study_run_id {payload['study_run_id']!r}"
        )
    cells = payload.get("cells")
    if not isinstance(cells, list) or any(not isinstance(cell, dict) for cell in cells):
        raise ValueError(
            f"study run {run_id!r} has malformed {_MANIFEST_FILENAME}: "
            "'cells' must be a list of objects"
        )
    return payload


def _load_study_config(run_dir: Path, run_id: str) -> dict[str, Any]:
    config_path = run_dir / _CONFIG_FILENAME
    if not config_path.is_file():
        raise ValueError(f"study run {run_id!r} is missing {_CONFIG_FILENAME}")
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"study run {run_id!r} has malformed {_CONFIG_FILENAME}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"study run {run_id!r} has malformed {_CONFIG_FILENAME}: expected mapping")
    return loaded


def _extract_evidence_state(entry: dict[str, Any]) -> str | None:
    """Return the highest-precedence acceptance state string from an instrument entry."""
    candidates: list[Any] = [
        entry.get("eligibility"),
        entry.get("evidence_state"),
        entry.get("state"),
    ]
    evidence_block = entry.get("evidence")
    if isinstance(evidence_block, dict):
        candidates.append(evidence_block.get("state"))
    found = [
        candidate
        for candidate in candidates
        if isinstance(candidate, str) and candidate in _EVIDENCE_STATE_PRECEDENCE
    ]
    return _combine_evidence_states(found)


def _combine_evidence_states(states: list[str]) -> str | None:
    if not states:
        return None
    return min(states, key=lambda state: _EVIDENCE_STATE_PRECEDENCE[state])


def _flatten_numeric_scalars(
    mapping: dict[str, Any], prefix: str, out: dict[str, int | float]
) -> None:
    for key, value in mapping.items():
        if key in _EXCLUDED_METRIC_KEYS:
            continue
        column = f"{prefix}.{key}"
        if isinstance(value, dict):
            _flatten_numeric_scalars(value, column, out)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[column] = value


def _extract_metrics_and_state(
    metrics: dict[str, Any],
) -> tuple[dict[str, int | float], str | None]:
    scalars: dict[str, int | float] = {}
    states: list[str] = []
    for instrument_name, entry in metrics.items():
        if not isinstance(entry, dict) or "skipped" in entry:
            continue
        state = _extract_evidence_state(entry)
        if state is not None:
            states.append(state)
        _flatten_numeric_scalars(entry, str(instrument_name), scalars)
    return scalars, _combine_evidence_states(states)


def _load_child_metrics(outputs_root: Path, child_run_id: str) -> dict[str, Any] | None:
    child_record = find_run(outputs_root, child_run_id)
    if child_record is None:
        return None
    metrics_path = Path(child_record.run_dir) / METRICS_FILENAME
    if not metrics_path.is_file():
        return None
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _build_cell_rows(manifest: dict[str, Any], outputs_root: Path) -> list[_CellRow]:
    rows: list[_CellRow] = []
    for cell in manifest["cells"]:
        status = str(cell.get("status") or "unknown")
        raw_child_id = cell.get("child_run_id")
        child_run_id = raw_child_id if isinstance(raw_child_id, str) and raw_child_id else None
        raw_seed = cell.get("seed")
        seed = raw_seed if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
        raw_skips = cell.get("skips")
        skips = dict(raw_skips) if isinstance(raw_skips, dict) else {}

        scalars: dict[str, int | float] = {}
        evidence_state: str | None = None
        if status == "completed" and child_run_id is not None:
            child_metrics = _load_child_metrics(outputs_root, child_run_id)
            if child_metrics is not None:
                scalars, evidence_state = _extract_metrics_and_state(child_metrics)

        rows.append(
            _CellRow(
                model=cell.get("model"),
                dataset=cell.get("dataset"),
                env=cell.get("env"),
                suite=cell.get("suite"),
                seed=seed,
                status=status,
                run_id=child_run_id,
                reason=cell.get("reason"),
                skips=skips,
                evidence_state=evidence_state,
                metrics=scalars,
            )
        )
    return rows


def _format_scalar_markdown(value: int | float | None) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    return f"{value:.6f}"


def _format_scalar_csv(value: int | float | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    return str(value)


def _single_line(value: Any) -> str:
    return " ".join(str(value).splitlines())


def _escape_md_cell(value: Any) -> str:
    if value is None:
        return "-"
    return _single_line(value).replace("|", "\\|")


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(_escape_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _summarize_seed_values(values: list[int | float]) -> str:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return "-"
    if n == 1:
        return f"{finite[0]:.6f}"
    if n == 2:
        return f"[{min(finite):.6f}, {max(finite):.6f}]"
    return f"{statistics.mean(finite):.6f} ± {statistics.stdev(finite):.6f}"


def _render_markdown(
    record: RunRecord,
    config: dict[str, Any],
    manifest: dict[str, Any],
    rows: list[_CellRow],
    metric_cols: list[str],
    include_evidence_state: bool,
) -> str:
    n_total = len(rows)
    n_completed = sum(1 for row in rows if row.status == "completed")
    manifest_status = manifest.get("status", record.tags.get("execution_status", "unknown"))
    study_name = config.get("name") or record.run_id

    header_lines = [
        f"# Study: {_single_line(record.run_id)}",
        "",
        f"- name: {_single_line(study_name)}",
        f"- kind: {record.kind.value}",
        f"- why: {_single_line(record.why)}",
        f"- status: {_single_line(manifest_status)}",
        f"- cells: {n_completed}/{n_total} completed",
        f"- created: {record.created}",
        f"- commit: {record.commit}",
    ]

    cell_headers = list(_FIXED_COLUMNS)
    if include_evidence_state:
        cell_headers.append("evidence_state")
    cell_headers.extend(metric_cols)

    cell_table_rows: list[list[Any]] = []
    for row in rows:
        vals: list[Any] = [
            row.model,
            row.dataset,
            row.env,
            row.suite,
            row.seed,
            row.status,
            row.run_id,
        ]
        if include_evidence_state:
            vals.append(row.evidence_state)
        vals.extend(_format_scalar_markdown(row.metrics.get(col)) for col in metric_cols)
        cell_table_rows.append(vals)

    sections = [
        "\n".join(header_lines),
        "## Per-cell comparison\n\n" + _markdown_table(cell_headers, cell_table_rows),
    ]

    groups: dict[tuple[str | None, str | None, str | None, str | None], list[_CellRow]] = {}
    for row in rows:
        key = (row.model, row.dataset, row.env, row.suite)
        groups.setdefault(key, []).append(row)

    has_multi_seed = any(len(group_rows) > 1 for group_rows in groups.values())
    if has_multi_seed:
        summary_headers = [
            "model",
            "dataset",
            "env",
            "suite",
            "n_seeds",
            "completed",
            *metric_cols,
        ]
        summary_rows: list[list[Any]] = []
        for (model, dataset, env, suite), group_rows in groups.items():
            distinct_seeds = {r.seed for r in group_rows if r.seed is not None}
            n_seeds = len(distinct_seeds) if distinct_seeds else len(group_rows)
            completed_rows = [r for r in group_rows if r.status == "completed"]
            row_cells: list[Any] = [
                model,
                dataset,
                env,
                suite,
                str(n_seeds),
                f"{len(completed_rows)}/{len(group_rows)}",
            ]
            for col in metric_cols:
                metric_vals = [r.metrics[col] for r in completed_rows if col in r.metrics]
                row_cells.append(_summarize_seed_values(metric_vals))
            summary_rows.append(row_cells)
        sections.append(
            "## Aggregated summary across seeds\n\n"
            + _markdown_table(summary_headers, summary_rows)
        )
    else:
        sections.append(
            "## Aggregated summary across seeds\n\n"
            "Single seed per configuration; cross-seed aggregation omitted."
        )

    notes: list[str] = []
    for row in rows:
        label = f"{_single_line(row.model)} (seed={row.seed}, suite={_single_line(row.suite)})"
        if row.status != "completed":
            detail = _single_line(row.reason) if row.reason is not None else "no reason recorded"
            notes.append(f"- {label}: status={_single_line(row.status)} ({detail})")
        elif row.skips:
            skipped_list = ", ".join(
                f"{_single_line(name)}: {_single_line(reason)}"
                for name, reason in sorted(row.skips.items())
            )
            notes.append(f"- {label}: skipped instruments ({skipped_list})")
    if notes:
        sections.append("## Cell notes\n\n" + "\n".join(notes))

    return "\n\n".join(sections)


def _render_csv(rows: list[_CellRow], metric_cols: list[str], include_evidence_state: bool) -> str:
    headers = list(_FIXED_COLUMNS)
    if include_evidence_state:
        headers.append("evidence_state")
    headers.extend(metric_cols)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(headers)
    for row in rows:
        csv_row: list[str] = [
            "" if row.model is None else str(row.model),
            "" if row.dataset is None else str(row.dataset),
            "" if row.env is None else str(row.env),
            "" if row.suite is None else str(row.suite),
            "" if row.seed is None else str(row.seed),
            row.status,
            "" if row.run_id is None else row.run_id,
        ]
        if include_evidence_state:
            csv_row.append("" if row.evidence_state is None else row.evidence_state)
        csv_row.extend(_format_scalar_csv(row.metrics.get(col)) for col in metric_cols)
        writer.writerow(csv_row)
    return buf.getvalue()


def render_study(run_id: str, outputs_root: str | Path, *, fmt: str = "markdown") -> str:
    """Render a comparative study report for `run_id` in Markdown or RFC-4180 CSV.

    Reads the study's index record, `config.yaml`, `study_manifest.json`, and completed
    child suite `metrics.json` files. Raises `ValueError` when `fmt` is invalid, `run_id`
    is absent or not a `study` run, or `study_manifest.json` is missing or malformed.
    """
    if fmt not in _VALID_FORMATS:
        raise ValueError(f"unsupported study report format {fmt!r}; expected 'markdown' or 'csv'")
    outputs_root = Path(outputs_root)
    record = find_run(outputs_root, run_id)
    if record is None:
        raise ValueError(f"no such run: {run_id!r}")
    if record.kind != RunKind.STUDY:
        raise ValueError(
            f"run {run_id!r} has kind {record.kind.value!r}; study reporting and CSV format "
            "are supported only for study runs"
        )

    run_dir = Path(record.run_dir)
    config = _load_study_config(run_dir, run_id)
    manifest = _load_study_manifest(run_dir, run_id)
    rows = _build_cell_rows(manifest, outputs_root)

    metric_cols = sorted({col for row in rows for col in row.metrics})
    include_evidence_state = any(row.evidence_state is not None for row in rows)

    if fmt == "csv":
        return _render_csv(rows, metric_cols, include_evidence_state)
    return _render_markdown(record, config, manifest, rows, metric_cols, include_evidence_state)
