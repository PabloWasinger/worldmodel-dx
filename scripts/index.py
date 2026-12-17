"""`scripts/index.py`: `query` over `core.runs.index.query_runs` (design "Contracts":
`scripts/index.py`).

A plain, non-Hydra CLI (`tests/core/test_scripts.py`'s own module docstring, judgment call
3): `main(argv, *, outputs_root=...)` reads `argv[0]` as the subcommand (`"query"`, the only
one this change needs) and the rest of `argv` as `key=value` filters passed through to
`query_runs`, printing one line per matching run's id and returning exit code `0` on success
(`1` on a malformed subcommand or filter).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from worldmodel_dx.cli import parse_index_filters
from worldmodel_dx.core.runs.index import query_runs

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: The repository's own `outputs/` directory, used when a caller does not pass
#: `outputs_root` explicitly (`scripts/run.py`'s own `DEFAULT_OUTPUTS_ROOT`, same reasoning).
DEFAULT_OUTPUTS_ROOT = _REPO_ROOT / "outputs"


def _parse_filters(tokens: list[str]) -> dict[str, Any]:
    """Parse `tokens` (`key=value` strings) into `query_runs`' keyword arguments, raising
    `ValueError` naming the malformed token or value."""
    return parse_index_filters(tokens)


def main(argv: list[str], *, outputs_root: str | Path = DEFAULT_OUTPUTS_ROOT) -> int:
    """Run the subcommand named by `argv[0]` (only `"query"` today) with the `key=value`
    filters of `argv[1:]`; prints one run id per line for every match and returns `0`, or
    prints an error and returns `1` for an unknown subcommand or a malformed filter."""
    if not argv:
        print("usage: index.py query [key=value ...]")
        return 1

    subcommand, *rest = argv
    if subcommand != "query":
        print(f"unknown subcommand: {subcommand!r}")
        return 1

    try:
        filters = _parse_filters(rest)
    except ValueError as exc:
        print(str(exc))
        return 1

    for record in query_runs(Path(outputs_root), **filters):
        print(record.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
