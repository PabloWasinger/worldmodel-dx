"""The canonical table `heads/benchmark` builds from its `metrics.json`: the
head's score and its bootstrap interval, the shuffled-label control's score beside it, and
(for `classification`) AUROC alongside accuracy.

`add-derived-targets` (design decision 5): `n_excluded` (a derived target's masked-window
counts, any task) and, for a circular derived target, the head's and control's circular MAE
in degrees beside the analytic chance of 90 degrees.

Implemented by task 3.1.

`unify-probes` design.md decisions 3, 4 (task 2.1): `measure` returns `{site: result}` when
the run's own `head` mapping declared `sites` -- `report` detects that shape (every value is
itself a result mapping, i.e. carries its own `task`) and prints one block per site, in
`metrics`' own (request) order, each quantity prefixed `<site>:`; a single `site` keeps
today's flat table exactly.
"""

from __future__ import annotations

from typing import Any

#: Top-level keys the runner adds to an instrument's `metrics.json` entry alongside its own
#: result (`core/runner/run.py`): `controls` (a control's own results, keyed by control name,
#: never carrying a `task`) and `figures` (name -> written path). Neither is a per-site
#: result, so `_is_site_grouped` must not let either one defeat the site-grouped shape, and
#: `report` must not print them as sites.
_RESERVED_METRICS_KEYS = frozenset({"controls", "figures"})


def _fmt(value: float | None) -> str:
    return "nan" if value is None else f"{value:.6f}"


def _fmt_ci(ci: list[float] | None) -> str:
    if ci is None:
        return "nan\tnan"
    return f"{_fmt(ci[0])}\t{_fmt(ci[1])}"


def _is_site_grouped(metrics: dict[str, Any]) -> bool:
    """`unify-probes` design.md decision 3: `measure`'s own `{site: result}` shape -- every
    site value is itself a mapping carrying a `task` (a bare result's own top-level key),
    never a scalar or list a flat result also stores under other quantity names. The
    runner's own reserved top-level keys (`_RESERVED_METRICS_KEYS`: `controls`, `figures`)
    are not site results and are ignored here, since neither carries a `task`."""
    sites = {key: value for key, value in metrics.items() if key not in _RESERVED_METRICS_KEYS}
    return bool(sites) and all(
        isinstance(value, dict) and "task" in value for value in sites.values()
    )


def _report_lines(metrics: dict[str, Any]) -> list[str]:
    """One site's own quantity lines, without the `quantity\tvalue` header (shared by the
    flat and the per-site paths below)."""
    lines: list[str] = []
    task = metrics.get("task")
    lines.append(f"task\t{task}")
    lines.append(f"score\t{_fmt(metrics.get('score'))}")
    ci_low, ci_high = metrics.get("score_ci") or (None, None)
    lines.append(f"score_ci_low\t{_fmt(ci_low)}")
    lines.append(f"score_ci_high\t{_fmt(ci_high)}")
    if metrics.get("score_ci_reason"):
        lines.append(f"score_ci_reason\t{metrics['score_ci_reason']}")
    lines.append(f"n_test\t{metrics.get('n_test')}")
    if task == "regression":
        valid_dims = metrics.get("valid_dims") or []
        degenerate_dims = metrics.get("degenerate_dims") or []
        lines.append(f"n_valid_dims\t{len(valid_dims)}")
        lines.append(f"n_degenerate_dims\t{len(degenerate_dims)}")
    if task == "classification":
        lines.append(f"auroc\t{_fmt(metrics.get('auroc'))}")
    if "control_score" in metrics:
        lines.append(f"control_score\t{_fmt(metrics.get('control_score'))}")
        control_ci_low, control_ci_high = metrics.get("control_score_ci") or (None, None)
        lines.append(f"control_score_ci_low\t{_fmt(control_ci_low)}")
        lines.append(f"control_score_ci_high\t{_fmt(control_ci_high)}")
        if task == "classification" and "control_auroc" in metrics:
            lines.append(f"control_auroc\t{_fmt(metrics.get('control_auroc'))}")
    if "n_excluded" in metrics:
        n_excluded = metrics.get("n_excluded") or {}
        lines.append(f"n_excluded_train\t{n_excluded.get('train')}")
        lines.append(f"n_excluded_test\t{n_excluded.get('test')}")
    if "circular_mae_deg" in metrics:
        lines.append(f"circular_mae_deg\t{_fmt(metrics.get('circular_mae_deg'))}")
        circ_ci_low, circ_ci_high = metrics.get("circular_mae_deg_ci") or (None, None)
        lines.append(f"circular_mae_deg_ci_low\t{_fmt(circ_ci_low)}")
        lines.append(f"circular_mae_deg_ci_high\t{_fmt(circ_ci_high)}")
        lines.append(f"circular_chance_deg\t{_fmt(metrics.get('circular_chance_deg'))}")
        if "control_circular_mae_deg" in metrics:
            lines.append(
                f"control_circular_mae_deg\t{_fmt(metrics.get('control_circular_mae_deg'))}"
            )
            control_circ_ci_low, control_circ_ci_high = metrics.get(
                "control_circular_mae_deg_ci"
            ) or (None, None)
            lines.append(f"control_circular_mae_deg_ci_low\t{_fmt(control_circ_ci_low)}")
            lines.append(f"control_circular_mae_deg_ci_high\t{_fmt(control_circ_ci_high)}")
    return lines


def report(metrics: dict[str, Any]) -> str:
    """One row per quantity: `task`, the primary `score`/`score_ci` (R2 for `regression`,
    accuracy for `classification`, plus `auroc`), `n_test`, and the `control` score beside
    it when the `control` alias was resolved.

    `unify-probes` design.md decision 3: when `metrics` is `measure`'s own `{site: result}`
    shape (`_is_site_grouped`), prints one such block per site, in `metrics`' own (request)
    order, each quantity name prefixed `<site>:`. The runner's own reserved top-level keys
    (`_RESERVED_METRICS_KEYS`) are not sites and are skipped."""
    if _is_site_grouped(metrics):
        lines = ["quantity\tvalue"]
        for site, site_metrics in metrics.items():
            if site in _RESERVED_METRICS_KEYS:
                continue
            for line in _report_lines(site_metrics):
                quantity, _, value = line.partition("\t")
                lines.append(f"{site}:{quantity}\t{value}")
        return "\n".join(lines)
    return "\n".join(["quantity\tvalue", *_report_lines(metrics)])
