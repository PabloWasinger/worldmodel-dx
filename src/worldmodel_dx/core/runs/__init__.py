"""core.runs: the run contract — identity, provenance, index, resolved-YAML envelope and
legacy import (design "Contracts"). See docs/ARCHITECTURE.md.
"""

from worldmodel_dx.core.runs.index import (
    append_to_index,
    find_run,
    iter_index,
    make_run_dir,
    query_runs,
    reindex,
)
from worldmodel_dx.core.runs.legacy import import_legacy_run
from worldmodel_dx.core.runs.provenance import collect_provenance, write_provenance
from worldmodel_dx.core.runs.records import RunKind, RunRecord
from worldmodel_dx.core.runs.spec import RunSpec, load_run_spec, write_resolved_config

__all__ = [
    "RunKind",
    "RunRecord",
    "RunSpec",
    "make_run_dir",
    "append_to_index",
    "iter_index",
    "find_run",
    "query_runs",
    "reindex",
    "collect_provenance",
    "write_provenance",
    "load_run_spec",
    "write_resolved_config",
    "import_legacy_run",
]
