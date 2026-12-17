"""Provenance contract: what a run records about its own execution -- git state, seed,
command line, and runtime versions -- written to `provenance.json` (design "Contracts":
provenance.py).
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROVENANCE_FILENAME = "provenance.json"


def git_state() -> dict[str, Any]:
    """Return the current git commit and its dirty flag, `None` for both outside a git
    checkout. Ported from the origin `_git_state` (design decision 7), made public per the
    contract's `provenance.py`."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
        return {"commit_hash": commit, "git_dirty": bool(status)}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit_hash": None, "git_dirty": None}


def collect_provenance(
    *,
    seed: int | None,
    dataset_id: str | None,
    dataset_content_hash: str | None,
    command: list[str] | str | None = None,
    dataset_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect the provenance payload for a native run: git state, seed, command, dataset
    identity and path, Python, torch and CUDA versions, hostname and creation time (spec
    "Provenance"). Ported from the origin `collect_provenance` (design decision 7) with its
    fields, defaults included (`command` falls back to `sys.argv`), minus the composition
    fields decision 3 replaced with `RunRecord.inputs`."""
    import torch

    payload: dict[str, Any] = {
        **git_state(),
        "seed": seed,
        "dataset_path": str(dataset_path) if dataset_path else None,
        "dataset_id": dataset_id,
        "dataset_content_hash": dataset_content_hash,
        "command": command if command is not None else sys.argv,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hostname": platform.node(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if extra:
        collisions = sorted(extra.keys() & payload.keys())
        if collisions:
            names = ", ".join(collisions)
            raise ValueError(f"extra contains canonical provenance field(s): {names}")
        payload.update(extra)
    return payload


def write_provenance(run_dir: Path, payload: dict[str, Any]) -> Path:
    """Write `payload` as `provenance.json` in `run_dir`. Ported unchanged from the origin
    `write_provenance` (design decision 7)."""
    path = Path(run_dir) / PROVENANCE_FILENAME
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path
