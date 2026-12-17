"""Legacy import contract: `import_legacy_run`, giving a run directory of the previous
repository an identity in this repository's index, as kind `train` and source `legacy`,
without copying checkpoints or artifacts (design "Contracts": legacy.py; decision 6).
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from worldmodel_dx.core.runs.index import RUNS_SUBDIR, append_to_index, find_run
from worldmodel_dx.core.runs.records import RunKind, RunRecord

RUN_RECORD_FILENAME = "run_record.json"
PROVENANCE_FILENAME = "provenance.json"
CONFIG_FILENAME = "config.yaml"


def import_legacy_run(legacy_run_dir: Path, outputs_root: Path) -> RunRecord:
    """Import `legacy_run_dir` into the index under `outputs_root`; idempotent per run id
    (design decision 6).

    Reads the legacy `run_record.json` and `provenance.json` for identity, `commit`, `seed`,
    dataset fields and `tags`, copies those two small files plus `config.yaml` (if present)
    into `runs/<run_id>/` under `outputs_root`, and appends a new `run_record.json`/index line
    with `kind` `train`, `source` `legacy` and `legacy_dir` pointing at the original directory.
    `legacy_run_dir` is resolved to an absolute path before being stored (design decision 6):
    checkpoints and other artifacts stay in `legacy_run_dir` and are read through `legacy_dir`,
    never copied (spec "Legacy import"), so a relative path recorded at import time would go
    stale the moment a later reader's working directory differs from the importer's. A second
    import of the same run id returns the existing record untouched and appends nothing (spec
    scenario "Import twice").
    """
    legacy_run_dir = Path(legacy_run_dir).resolve()

    legacy_record: dict[str, Any] = json.loads((legacy_run_dir / RUN_RECORD_FILENAME).read_text())
    legacy_provenance: dict[str, Any] = json.loads(
        (legacy_run_dir / PROVENANCE_FILENAME).read_text()
    )

    run_id = legacy_record.get("run_id", legacy_run_dir.name)

    existing = find_run(outputs_root, run_id)
    if existing is not None:
        return existing

    commit = legacy_provenance.get("commit_hash")
    seed = legacy_record.get("seed", legacy_provenance.get("seed"))
    dataset_id = legacy_record.get("dataset_id", legacy_provenance.get("dataset_id"))
    dataset_content_hash = legacy_record.get(
        "dataset_content_hash", legacy_provenance.get("dataset_content_hash")
    )
    tags = legacy_record.get("tags") or {}
    created = (
        legacy_record.get("created")
        or legacy_provenance.get("created")
        or datetime.now(UTC).isoformat(timespec="seconds")
    )

    run_dir = Path(outputs_root) / RUNS_SUBDIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(legacy_run_dir / PROVENANCE_FILENAME, run_dir / PROVENANCE_FILENAME)
    legacy_config = legacy_run_dir / CONFIG_FILENAME
    if legacy_config.is_file():
        shutil.copy2(legacy_config, run_dir / CONFIG_FILENAME)

    record = RunRecord(
        run_id=run_id,
        kind=RunKind.TRAIN,
        run_dir=str(run_dir),
        created=created,
        why=f"imported from interpretability-JEPA at {commit}",
        seed=seed,
        model=None,
        env=None,
        dataset_id=dataset_id,
        dataset_content_hash=dataset_content_hash,
        inputs=(),
        tags=tags,
        source="legacy",
        commit=commit,
        legacy_dir=str(legacy_run_dir),
    )
    append_to_index(outputs_root, record)

    stored = find_run(outputs_root, run_id)
    assert stored is not None, "just-appended record must be findable"
    return stored
