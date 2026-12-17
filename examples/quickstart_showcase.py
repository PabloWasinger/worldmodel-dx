"""End-to-end CPU showcase for `worldmodel-dx`.

Runs three instruments sequentially on the `synthetic:layered` known-answer model and the
`synthetic` push-world dataset under a single `--outputs-root`:

1. `prediction/one_step` -- one-step latent prediction skill vs. the copy-last baseline.
2. `heads/benchmark` -- linear state decodability across `encoder.blocks.0.resid_post` and
   `encoder.blocks.1.resid_post` with a shuffled-label control.
3. `symmetry/equivariance_encoder` -- C4 quarter-turn equivariance with orbit generator
   and `shuffled_pairs` / `gaussian_null` controls.

Usage:
    uv run python examples/quickstart_showcase.py --outputs-root outputs/showcase
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.report import render as render_run_report

_MODEL = "synthetic:layered"
_DATASET = "synthetic"
_FAST_BUDGET = {"n_windows": 128, "n_episodes": 16, "horizons": [1, 5], "seeds": 1}
# `symmetry/equivariance_encoder/requires.yaml` pins `train.limit: 4000`, which preflight checks
# against `budget.n_windows`; the `synthetic` dataset holds ~3,243 train / ~690 test windows.
_EQUIVARIANCE_BUDGET = {"n_windows": 4000, "n_episodes": 16, "horizons": [1, 5], "seeds": 1}
_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"


def _fmt(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def _fmt_sci(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2e}"


def run_showcase(outputs_root: Path) -> str:
    """Execute the three showcase runs and return a combined Markdown report."""
    outputs_root.mkdir(parents=True, exist_ok=True)

    run_specs: list[dict[str, Any]] = [
        {
            "kind": "instrument",
            "name": "showcase_one_step",
            "why": "showcase: measure one-step prediction skill vs copy-last",
            "instrument": "prediction/one_step",
            "model": _MODEL,
            "dataset": _DATASET,
            "budget": _FAST_BUDGET,
        },
        {
            "kind": "instrument",
            "name": "showcase_state_by_depth",
            "why": "showcase: locate linearly decodable state across encoder blocks",
            "instrument": "heads/benchmark",
            "model": _MODEL,
            "dataset": _DATASET,
            "budget": _FAST_BUDGET,
            "params": {
                "task": "regression",
                "head": {
                    "sites": [_BLOCK0, _BLOCK1],
                    "tokens": "cls",
                    "benchmark": "column:state",
                    "kind": "linear",
                },
            },
        },
        {
            "kind": "instrument",
            "name": "showcase_equivariance_c4",
            "why": "showcase: measure C4 quarter-turn equivariance with null controls",
            "instrument": "symmetry/equivariance_encoder",
            "model": _MODEL,
            "dataset": _DATASET,
            "split": "test",
            "budget": _EQUIVARIANCE_BUDGET,
        },
    ]

    records = [run_resolved(parse_run(raw), outputs_root=outputs_root) for raw in run_specs]
    metrics_by_instrument: dict[str, dict[str, Any]] = {}
    run_ids_by_instrument: dict[str, str] = {}
    rendered_reports: list[str] = []

    for spec, record in zip(run_specs, records, strict=True):
        instrument = spec["instrument"]
        run_ids_by_instrument[instrument] = record.run_id
        all_metrics = load_metrics(record.run_id, outputs_root=outputs_root)
        metrics_by_instrument[instrument] = all_metrics[instrument]
        rendered_reports.append(render_run_report(record.run_id, outputs_root=outputs_root))

    one_step = metrics_by_instrument["prediction/one_step"]
    heads = metrics_by_instrument["heads/benchmark"]
    block0 = heads[_BLOCK0]
    block1 = heads[_BLOCK1]
    equiv = metrics_by_instrument["symmetry/equivariance_encoder"]
    controls = equiv.get("controls", {})
    null_r2 = controls.get("gaussian_null", {}).get("fit_r2", {}).get("1")
    shuffled_r2 = controls.get("shuffled_pairs", {}).get("fit_r2", {}).get("1")

    lines = [
        "# worldmodel-dx Quickstart Showcase",
        "",
        f"- Model: `{_MODEL}`",
        f"- Dataset: `{_DATASET}`",
        f"- Outputs root: `{outputs_root}`",
        "",
        "## Indexed Runs",
        "",
        "| Instrument | `run_id` | Primary Signal | Control / Null |",
        "| --- | --- | --- | --- |",
        (
            f"| `prediction/one_step` | `{run_ids_by_instrument['prediction/one_step']}` | "
            f"skill = {_fmt(one_step.get('skill'))} "
            f"(mse_pred = {_fmt_sci(one_step.get('mse_pred'))}) | "
            f"mse_copy_last = {_fmt(one_step.get('mse_copy_last'))} |"
        ),
        (
            f"| `heads/benchmark` (`{_BLOCK0}`) | "
            f"`{run_ids_by_instrument['heads/benchmark']}` | "
            f"R² = {_fmt(block0.get('score'))} | "
            f"shuffled R² = {_fmt(block0.get('control_score'))} |"
        ),
        (
            f"| `heads/benchmark` (`{_BLOCK1}`) | "
            f"`{run_ids_by_instrument['heads/benchmark']}` | "
            f"R² = {_fmt(block1.get('score'))} | "
            f"shuffled R² = {_fmt(block1.get('control_score'))} |"
        ),
        (
            f"| `symmetry/equivariance_encoder` | "
            f"`{run_ids_by_instrument['symmetry/equivariance_encoder']}` | "
            f"fit_r2[1] = {_fmt(equiv.get('fit_r2', {}).get('1'))}, "
            f"residual = {_fmt(equiv.get('generator_residual'), 3)}, "
            f"rotating_pairs = {equiv.get('spectrum', {}).get('n_rotation_pairs')} | "
            f"shuffled R² = {_fmt(shuffled_r2)}, gaussian_null R² = {_fmt(null_r2)} |"
        ),
        "",
        "## Per-Run Reports",
        "",
        *rendered_reports,
    ]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quickstart_showcase.py",
        description="Run the 3-instrument CPU showcase on synthetic:layered.",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs"),
        help="Directory where runs and cached artifacts are written (default: outputs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = run_showcase(args.outputs_root)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
