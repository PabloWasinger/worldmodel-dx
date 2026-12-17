"""`scripts/report.py`: print a rendered report for one indexed run id.

A plain, non-Hydra CLI: `main(argv)` parses `<run_id>`, optional `--outputs-root`, and
optional `--format {markdown,csv}` (default `markdown`; `csv` is supported for
`kind: study` runs), prints the rendered report, and returns exit code `0` on success or
`1` when the run id is unknown or `--format csv` is requested for a non-study run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from worldmodel_dx.report import render, render_study

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: The repository's own `outputs/` directory, used when a caller does not pass
#: `--outputs-root` explicitly (`scripts/run.py`'s own `DEFAULT_OUTPUTS_ROOT`, same
#: reasoning).
DEFAULT_OUTPUTS_ROOT = _REPO_ROOT / "outputs"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="report.py")
    parser.add_argument("run_id", help="the id of an indexed run")
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=DEFAULT_OUTPUTS_ROOT,
        help="the outputs root the run is indexed under (default: %(default)s)",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "csv"),
        default="markdown",
        help="output format (default: %(default)s; csv is supported for study runs)",
    )
    return parser


def main(argv: list[str]) -> int:
    """Print the rendered report for `argv[0]`'s run id, returning `0` on success or `1`
    when the run id is not indexed under `--outputs-root` or `--format csv` is requested
    for a non-study run."""
    args = _build_parser().parse_args(argv)

    try:
        if args.format == "csv":
            output = render_study(args.run_id, args.outputs_root, fmt="csv")
            sys.stdout.write(output)
        else:
            print(render(args.run_id, args.outputs_root))
    except ValueError as exc:
        print(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
