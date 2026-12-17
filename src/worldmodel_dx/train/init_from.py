"""`init_from`: warm-starting a training run from a parent run's checkpoint (task 4.1 of
`port-train`, design decision 5, origin `training/init_from.py` at 2e5abcb).

Reuses `resolve_checkpoint`/`load_submodules` from
`core/model/families/lewm/loading.py` (already ported for `load_lewm_run`, design decision 6)
instead of a second implementation, and looks the parent run up through
`core/runs.index.find_run`, which resolves both native and imported-legacy runs, in place of
the origin's own `jepa_interp.runs.find_run`. Buffer-aware freezing (`freeze:`) is the other
half of design decision 4/5 and lives in `train/module.py`, not here: it needs the Lightning
module's `on_train_epoch_start` hook, which this module has no reason to depend on.
"""

from __future__ import annotations

from pathlib import Path

import torch

from worldmodel_dx.core.model.families.lewm.loading import (
    DEFAULT_LOAD,
    load_submodules,
    resolve_checkpoint,
)
from worldmodel_dx.core.runs.index import find_run

__all__ = ["DEFAULT_LOAD", "resolve_parent_run_dir", "apply_init_from"]


def resolve_parent_run_dir(outputs_root: str | Path, run_id: str) -> Path:
    """Locate a parent run's directory through the index -- a run that is not indexed does
    not exist (run contract), so `init_from` never reads an on-disk directory the index does
    not know about."""
    record = find_run(Path(outputs_root), run_id)
    if record is None:
        raise FileNotFoundError(
            f"parent run {run_id!r} is not indexed under {outputs_root}; "
            "only indexed runs can be reused by init_from"
        )
    return Path(record.run_dir)


def apply_init_from(
    model: torch.nn.Module,
    outputs_root: str | Path,
    run_id: str,
    names: tuple[str, ...] | list[str] = DEFAULT_LOAD,
) -> dict[str, int]:
    """Copy `names` submodules from `run_id`'s best-by-monitor checkpoint into `model`, in
    place.

    Returns `{submodule_name: n_tensors_loaded}` (`load_submodules`'s own return value).
    Raises `FileNotFoundError` when `run_id` is not indexed (`resolve_parent_run_dir`) or has
    no checkpoint (`resolve_checkpoint`), and `KeyError`/`AttributeError` when the checkpoint
    or the model is missing a requested submodule (`load_submodules`) -- a silent partial
    warm start is how invalid transfer results happen. The caller (`run_training`, task 5.1)
    is responsible for recording `f"run:{run_id}"` in the new run's `inputs`.
    """
    run_dir = resolve_parent_run_dir(outputs_root, run_id)
    checkpoint_path = resolve_checkpoint(run_dir)
    return load_submodules(model, checkpoint_path, names)
