"""Task 6.1 (`port-train`): a limited PushT epoch trains end to end through `run_training`
against the real `pusht_weak` dataset stored under `WMDX_LEGACY_OUTPUTS`.

Composes `configs/train.yaml` with `+train/preset=pusht_smoke` (which already overrides
`/data: pusht_weak`, `tests/train/test_config.py`'s composition technique) and overrides the
resolved `dataset` key to the dataset's absolute local path under `WMDX_LEGACY_OUTPUTS/data`:
`resolve_data`/`load_composition::_resolved_source_path` treats a bare id like
`pusht_weak_10k_64_swm__PushT-v1` as a hub identifier and tries to fetch it (`stable_worldmodel
.data.utils.load_dataset`'s own docstring: "Local path" vs "HuggingFace repo"), so the dataset
must be named by a path that exists on disk to load the stored `.lance` collection instead
(the same file `tests/core/test_data_reference.py::test_synthetic_source_window_matches_swm_
reference_dataset_window` opens directly with `stable_worldmodel.data.utils.load_dataset`).

Slow, skipped outright (`pytest.skip`, not just the marker) when `WMDX_LEGACY_OUTPUTS` is
unset -- the convention `tests/core/test_data_reference.py`, `test_lewm_reference.py` and
`test_artifacts_reference.py` already use, so CI never touches the stored outputs tree.

spec.md "PushT smoke epoch", scenario "Smoke on the reference dataset": losses are finite, a
checkpoint is written, and the run reloads through `load_lewm_run`.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir

from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run
from worldmodel_dx.train.run import run_training


def _assert_finite_loss_columns(run_dir: Path) -> None:
    """Every numeric `train/*`/`val/*` loss column of the CSVLogger's `metrics.csv`
    (`train/run.py`: `CSVLogger(save_dir=run_dir, name="logs")`) is finite on every logged
    step -- spec.md "PushT smoke epoch": "losses are finite"."""
    metrics_files = sorted((run_dir / "logs").glob("version_*/metrics.csv"))
    assert metrics_files, f"no metrics.csv under {run_dir / 'logs'}"

    loss_columns = None
    checked_any = False
    for metrics_file in metrics_files:
        with metrics_file.open(newline="") as handle:
            reader = csv.DictReader(handle)
            loss_columns = [
                name
                for name in (reader.fieldnames or [])
                if name.startswith("train/") or name.startswith("val/")
            ]
            for row in reader:
                for column in loss_columns:
                    raw = row.get(column, "")
                    if not raw:
                        continue
                    checked_any = True
                    assert math.isfinite(float(raw)), f"{column}={raw!r} is not finite"
    assert loss_columns, "expected at least one train/ or val/ loss column"
    assert checked_any, "expected at least one logged loss value"


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"

_DATASET_ID = "pusht_weak_10k_64_swm__PushT-v1"
_WHY = "test_pusht_smoke"


@pytest.fixture(scope="module")
def dataset_path() -> Path:
    """The real `pusht_weak` dataset's absolute local path; skips the whole module (not just
    the marker) when `WMDX_LEGACY_OUTPUTS` is unset, so CI never touches the stored outputs
    tree."""
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    path = Path(legacy_outputs) / "data" / f"{_DATASET_ID}.lance"
    if not path.exists():
        pytest.skip(f"dataset not found at {path}")
    return path


@pytest.fixture
def pusht_smoke_cfg(dataset_path: Path) -> Any:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(
            config_name="train",
            overrides=[
                "+train/preset=pusht_smoke",
                f"why={_WHY}",
                f"dataset={dataset_path}",
            ],
        )


@pytest.mark.slow
@pytest.mark.train
def test_pusht_smoke_trains_and_reloads(pusht_smoke_cfg: Any, tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"

    record = run_training(pusht_smoke_cfg, outputs_root=outputs_root)

    run_dir = Path(record.run_dir)
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "provenance.json").is_file()
    checkpoints = sorted((run_dir / "checkpoints").glob("*.ckpt"))
    assert checkpoints, "expected at least one checkpoint"

    _assert_finite_loss_columns(run_dir)

    model = load_lewm_run(run_dir)

    batch, history, channels, size = 2, 3, 3, 128
    pixels = torch.randint(0, 256, (batch, history, channels, size, size), dtype=torch.uint8)
    with torch.no_grad():
        latents = model.encode(pixels)

    assert latents.shape[:2] == (batch, history)
    assert torch.isfinite(latents).all()
