"""End-to-end test for `add-vjepa2-backbone` task 3.1 (`specs/vjepa2-backbone/spec.md`,
"V-JEPA 2 runs end to end in both modes"): a V-JEPA 2 backbone reference must run through
`run_resolved` in both of its modes, the same way a `hf_vit`/`hf_dinov2` backbone already does
(`tests/instruments/test_backbone_e2e.py`).

One failure mode (tasks.md 3.1's own list): **clip-mode activations through the runner lose
tubelet-end slot frames.** Guarded by `test_head_probing_runs_end_to_end_in_clip_mode` below
(scenario "Layerwise probing in clip mode", now scored by `heads/benchmark` -- `unify-probes`
proposal "`probing/layerwise` retires"): `heads/benchmark` runs on `random:0@backbone:<tiny
V-JEPA 2 recipe>` over the `synthetic` dataset, `view: {mode: clip}`, at every block's
`resid_post`. The run is not skipped, and its `activations` artifacts carry `slot_frames` at
tubelet ends (`tubelet - 1, 2*tubelet - 1, ...`, design.md decision 4), never one entry per
raw sampled frame.

`test_head_probing_runs_end_to_end_in_per_frame_mode` runs the identical instrument in
`per_frame` mode (the backbone's native mode, so no `view` needs declaring at all) as the
same-run comparison design decision 6 and tasks.md 3.1 both ask for: both modes reach real
instruments through the runner, on the same tiny recipe.

The tiny recipe (`_VJEPA2_TINY_CONFIG`) matches `tests/core/test_vjepa2_backbone.py`'s own
`_VJEPA2_TINY_CONFIG`: `crop_size` 32, patch 8, tubelet 2, `frames_per_clip` 4 -- the
`synthetic` dataset's own window length (`core/runner/resolve.py::_build_synthetic_
composition`, `num_steps=4`), so `clip` mode gives exactly two slots (frames 1 and 3) without
any `view: {transform: ...}` needed to shorten the window.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from worldmodel_dx.core.runner.run import METRICS_FILENAME, load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.records import RunKind

_BACKBONE = "vjepa2_e2e_tiny"
_DATASET = "synthetic"
_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"

_VJEPA2_TINY_CONFIG = {
    "crop_size": 32,
    "patch_size": 8,
    "tubelet_size": 2,
    "frames_per_clip": 4,
    "hidden_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "pred_hidden_size": 96,
    "pred_num_hidden_layers": 1,
    "pred_num_attention_heads": 2,
}

_RECIPE = {
    "name": _BACKBONE,
    "architecture": {"skeleton": "hf_vjepa2", "config": dict(_VJEPA2_TINY_CONFIG)},
    "tokens": {"prefix": 0, "cls": False},
    "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "encode": {"pool": "mean_patches"},
}


def _write_recipe(configs_root: Path, raw: dict) -> None:
    backbone_dir = configs_root / "backbone"
    backbone_dir.mkdir(parents=True, exist_ok=True)
    (backbone_dir / f"{_BACKBONE}.yaml").write_text(yaml.safe_dump(raw))


def _head_spec(*, name: str, view: dict | None) -> dict:
    params: dict = {
        "head": {
            "sites": [_BLOCK0, _BLOCK1],
            "tokens": "mean",
            "kind": "linear",
            "benchmark": "column:state",
            "alpha": 1.0,
            "scale_targets": False,
        },
        "task": "regression",
        "n_resamples": 20,
    }
    if view is not None:
        params["view"] = view
    return {
        "kind": "instrument",
        "name": name,
        "why": (
            "add-vjepa2-backbone tasks.md 3.1 / unify-probes tasks.md 4.1: head probing, "
            "V-JEPA 2 backbone, end to end, replacing probing/layerwise"
        ),
        "instrument": "heads/benchmark",
        "model": f"random:0@backbone:{_BACKBONE}",
        "dataset": _DATASET,
        "params": params,
    }


def _activation_slot_frames(record, tmp_path: Path) -> list[tuple[int, ...]]:
    """Every `activations`-producer artifact `heads/benchmark` wrote under `tmp_path`, and
    its own `slot_frames` metadata -- scanning the store's own directory, since only the
    `head`/`control` aliases (never their own internal `activations` artifact) are cited
    among `record.inputs` (mirrors `tests/instruments/test_views_e2e.py`'s own
    `_activation_artifacts_in_store` helper)."""
    from worldmodel_dx.core.artifacts.store import ArtifactStore

    store = ArtifactStore(tmp_path)
    artifacts_dir = tmp_path / "artifacts"
    slot_frames_per_artifact: list[tuple[int, ...]] = []
    if not artifacts_dir.exists():
        return slot_frames_per_artifact
    for entry in sorted(artifacts_dir.iterdir()):
        if not entry.is_dir():
            continue
        artifact = store.get(entry.name)
        if artifact is None or not any(name.startswith("act.") for name in artifact.arrays):
            continue
        slot_frames = artifact.meta.get("slot_frames")
        assert slot_frames is not None, f"activations artifact missing slot_frames: {artifact.meta}"
        slot_frames_per_artifact.append(tuple(slot_frames))
    return slot_frames_per_artifact


@pytest.fixture
def _configs_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    configs_root = tmp_path / "configs"
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(configs_root))
    _write_recipe(configs_root, _RECIPE)
    return configs_root


def test_head_probing_runs_end_to_end_in_clip_mode(tmp_path: Path, _configs_root: Path) -> None:
    """Scenario "Layerwise probing in clip mode": `heads/benchmark` on
    `random:0@backbone:vjepa2_e2e_tiny`, over `synthetic`, `view: {mode: clip}`, at both
    blocks' `resid_post` -- the run writes metrics and a report, is not skipped, and its
    `activations` artifacts carry `slot_frames` at tubelet ends: `(1, 3)` (tubelet 2, over the
    `synthetic` dataset's own 4-frame windows)."""
    spec = parse_run(_head_spec(name="vjepa2_e2e_clip", view={"mode": "clip"}))

    record = run_resolved(spec, outputs_root=tmp_path)
    assert record.kind == RunKind.INSTRUMENT
    assert any(f"random:0@backbone:{_BACKBONE}" in value for value in record.inputs)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["heads/benchmark"]
    assert "skipped" not in entry, f"heads/benchmark was skipped: {entry.get('skipped')!r}"
    assert set(entry) >= {_BLOCK0, _BLOCK1}

    on_disk = json.loads((Path(record.run_dir) / METRICS_FILENAME).read_text())
    assert on_disk["heads/benchmark"][_BLOCK0]["score"] == (entry[_BLOCK0]["score"])

    slot_frames_per_artifact = _activation_slot_frames(record, tmp_path)
    assert slot_frames_per_artifact, "expected at least one activations artifact in the store"
    for slot_frames in slot_frames_per_artifact:
        assert slot_frames == (1, 3), (
            f"clip-mode activations lost tubelet-end slot frames: got {slot_frames}"
        )


def test_head_probing_runs_end_to_end_in_per_frame_mode(
    tmp_path: Path, _configs_root: Path
) -> None:
    """The same instrument and recipe, run in `per_frame` mode (the backbone's own native
    mode, so no `view` needs declaring) -- the comparison run design decision 6 and tasks.md
    3.1 ask for: both modes reach real instruments through the runner. `per_frame` gives one
    slot per raw sampled frame, `(0, 1, 2, 3)` over the dataset's 4-frame windows, never the
    clip-mode tubelet-end slots."""
    spec = parse_run(_head_spec(name="vjepa2_e2e_per_frame", view=None))

    record = run_resolved(spec, outputs_root=tmp_path)
    assert record.kind == RunKind.INSTRUMENT

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["heads/benchmark"]
    assert "skipped" not in entry, f"heads/benchmark was skipped: {entry.get('skipped')!r}"
    assert set(entry) >= {_BLOCK0, _BLOCK1}

    slot_frames_per_artifact = _activation_slot_frames(record, tmp_path)
    assert slot_frames_per_artifact, "expected at least one activations artifact in the store"
    for slot_frames in slot_frames_per_artifact:
        assert slot_frames == (0, 1, 2, 3)
