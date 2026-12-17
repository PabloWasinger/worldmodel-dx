"""The canonical table `features/exemplars` builds from its `metrics.json`. `figures`' own paths are
already Markdown image links by the time a report reads them (`run.py::_pop_instrument_
figures`, `report/__init__.py::_figures_block`); this table adds the per-row statistics that
mapping alone does not carry.

Implemented by task 4.1.
"""

from __future__ import annotations

from typing import Any


def _fmt(value: Any) -> str:
    if value is None:
        return "nan"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def report(metrics: dict[str, Any]) -> str:
    """One section per unit: its own statistics, its figure's own path (when the run wrote
    one), and one row per exemplar in figure order."""
    lines: list[str] = []
    note = metrics.get("note")
    if note:
        lines.append(note)
        lines.append("")

    units = metrics.get("units", {})
    figures = metrics.get("figures", {})
    for unit_key in sorted(units, key=lambda key: int(key)):
        entry = units[unit_key]
        lines.append(f"## unit {entry.get('index', unit_key)}")
        lines.append(
            f"frequency={_fmt(entry.get('frequency'))}\t"
            f"max={_fmt(entry.get('max'))}\t"
            f"signed={entry.get('signed')}"
        )
        figure_name = entry.get("figure")
        figure_path = figures.get(figure_name) if figure_name else None
        if isinstance(figure_path, str):
            lines.append(f"![{figure_name}]({figure_path})")
        lines.append("group\trank\tscore\tepisode\twindow\tstep\tstate")
        for row in entry.get("rows", []):
            lines.append(
                f"{row.get('group')}\t{row.get('rank')}\t{_fmt(row.get('score'))}\t"
                f"{row.get('episode')}\t{row.get('window')}\t{row.get('step')}\t"
                f"{row.get('state')}"
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n")
