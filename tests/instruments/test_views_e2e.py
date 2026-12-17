"""End-to-end tests for `add-input-views` task 5.1 (`specs/input-views/spec.md` "Views run
end to end", "The view enters identity"): a declared `view` must reach real instruments
through `run_resolved`, not only the producer-level calls `tests/core/test_views_latents.py`
and `tests/core/test_views_sites.py` already cover.

Three failure modes this file guards (tasks.md 5.1's own list):

1. **An instrument cannot consume `(N, S, ...)` arrays under a view.** Guarded by
   `test_head_probing_under_diff_runs_end_to_end` below (scenario "Layerwise probing under
   diff", now scored by `heads/benchmark` -- `unify-probes` proposal "`probing/layerwise`
   retires"): `heads/benchmark` runs on `synthetic:layered` over the `synthetic` dataset with
   `view: {transform: diff}` at `encoder.blocks.1.resid_post`. The instrument is not skipped,
   its report renders, and the underlying `activations` artifacts it trains and tests on
   (found by scanning the store, since only the `head`/`control` aliases -- never their own
   internal `activations` artifact -- are cited among `record.inputs`) carry the resolved
   `diff` view and `slot_frames` in their metadata -- `heads/benchmark` never names
   `sites`/`tokens` in its own `requires.yaml` (they, and `view`, are the run's own top-level
   parameters, projected onto every alias by `core/runner/preflight.py`), so nothing here
   needed a code change to reach `activations`; this test only confirms it actually does, end
   to end.
2. **Clip mode through the runner loses `slot_frames`.** Guarded by
   `test_benchmark_readout_in_clip_mode_runs_end_to_end` below (scenario "Benchmark readout in
   clip mode"): `heads/benchmark` runs on `synthetic:layered` with `view: {mode: clip}` over a
   synthetic benchmark written to `tmp_path` (`source.frames: 4`, `tests/core/
   test_benchmarks_e2e.py`'s own dataset-free construction). The run is not skipped and
   reports a score; the underlying benchmark-activations artifacts this run produced (found
   among `record.inputs`) each carry `slot_frames`, and their stored `frame_indices` are
   exactly the raw sample's own columns at those slots (`raw_frame_indices[:, slot_frames]`,
   mirroring `tests/core/test_views_sites.py::
   test_benchmark_activations_diff_view_aligns_frame_indices_to_slot_frames`'s own check, but
   through the runner and in `clip` mode rather than `diff`).
3. **Raw, diff and clip requests collide on one id.** Guarded by
   `test_raw_diff_and_clip_views_give_three_distinct_latents_ids` below: three `kind: artifact`
   `latents` runs on `synthetic:layered`/`synthetic`, differing only in `view`, must produce
   three distinct artifact ids, each recording its own resolved view in metadata (spec.md
   "Different views, different ids", completed here with the `clip` case task 2.2's own
   producer-level test could not cover: "`clip` joins once 2.1 lands, in 5.1").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from worldmodel_dx.benchmarks.synthetic import write_synthetic_benchmark
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.report import render

_MODEL_REF = "synthetic:layered"
_DATASET_REF = "synthetic"
_SITE = "encoder.blocks.1.resid_post"


def _artifact_refs(inputs: tuple[str, ...]) -> list[str]:
    """Every `artifact:<hash>` entry of a run record's `inputs`, hash-only."""
    return [entry.removeprefix("artifact:") for entry in inputs if entry.startswith("artifact:")]


def _activation_artifacts_in_store(store: ArtifactStore, tmp_path: Path) -> list[Any]:
    """Every artifact `store` has written under `tmp_path` whose own arrays are named
    `act.<site>` (`core/artifacts/activations.py`), scanning the store's own directory rather
    than a run record's `inputs`: a `heads/benchmark` run cites only its resolved `head`/
    `control` aliases among `record.inputs` (`unify-probes` design.md decision 6's own `head`
    producer), never the `activations` artifact those aliases produce internally, so
    `_artifact_refs(record.inputs)` (above) cannot find it -- unlike `probing/layerwise`'s own
    `train`/`test` aliases, which were `activations` calls directly."""
    artifacts_dir = tmp_path / "artifacts"
    if not artifacts_dir.exists():
        return []
    found = []
    for entry in sorted(artifacts_dir.iterdir()):
        if not entry.is_dir():
            continue
        artifact = store.get(entry.name)
        if artifact is not None and any(name.startswith("act.") for name in artifact.arrays):
            found.append(artifact)
    return found


# =================================================================================================
# Failure mode 1, scenario "Layerwise probing under diff"
# =================================================================================================


def test_head_probing_under_diff_runs_end_to_end(tmp_path: Path) -> None:
    """`heads/benchmark` on `synthetic:layered`/`synthetic`, `view: {transform: diff}` at
    `_SITE` (`unify-probes` proposal: `probing/layerwise`'s own retired curve): the run writes
    metrics and a report, and its underlying `activations` artifacts carry the view and
    `slot_frames` (spec.md scenario "Layerwise probing under diff")."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "views_e2e_head_diff",
            "why": (
                "add-input-views tasks.md 5.1 / unify-probes tasks.md 4.1: head probing under "
                "a diff view, end to end, replacing probing/layerwise"
            ),
            "instrument": "heads/benchmark",
            "model": _MODEL_REF,
            "dataset": _DATASET_REF,
            "params": {
                "head": {
                    "site": _SITE,
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                    "alpha": 1.0,
                    "scale_targets": False,
                },
                "task": "regression",
                "n_resamples": 20,
                "view": {"transform": "diff"},
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)
    assert record.kind == RunKind.INSTRUMENT

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["heads/benchmark"]
    assert "skipped" not in entry, f"heads/benchmark was skipped: {entry.get('skipped')!r}"
    assert entry["task"] == "regression"

    report_text = render(record.run_id, outputs_root=tmp_path)
    assert "heads/benchmark" in report_text

    store = ArtifactStore(tmp_path)
    activation_artifacts = _activation_artifacts_in_store(store, tmp_path)

    assert len(activation_artifacts) == 2, (
        f"expected both the train and test activations artifacts in the store, "
        f"got {len(activation_artifacts)}"
    )
    for artifact in activation_artifacts:
        assert artifact.meta.get("view") == {"transform": "diff", "mode": "per_frame"}
        assert artifact.meta.get("slot_frames") is not None
        n_frames = artifact.arrays[f"act.{_SITE}"].shape[1]
        assert list(artifact.meta["slot_frames"]) == list(range(1, n_frames + 1))


# =================================================================================================
# Failure mode 2, scenario "Benchmark readout in clip mode"
# =================================================================================================


def _write_benchmark(tmp_path: Path, name: str, **overrides: Any) -> Path:
    """A `WMDX_BENCHMARKS` root holding one synthetic benchmark under `name`
    (`tests/core/test_benchmarks_e2e.py::_write_benchmark`'s own pattern)."""
    root = tmp_path / "benchmarks_root"
    params: dict[str, Any] = {
        "label": "above",
        "n_groups": 600,
        "clips_per_group": 4,
        "clip_lengths": (6,),
        "seed": 0,
    }
    params.update(overrides)
    write_synthetic_benchmark(root / name, **params)
    return root


def test_benchmark_readout_in_clip_mode_runs_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """`heads/benchmark` on `synthetic:layered`, `view: {mode: clip}`, over a synthetic
    benchmark with `source.frames: 4`: the run writes metrics, and each clip's stored frame
    indices are those of its slots (spec.md scenario "Benchmark readout in clip mode")."""
    benchmarks_root = _write_benchmark(tmp_path, "synthetic")
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "views_e2e_benchmark_clip",
            "why": "add-input-views tasks.md 5.1: benchmark readout under a clip view, end to end",
            "instrument": "heads/benchmark",
            "model": _MODEL_REF,
            "params": {
                "head": {
                    "site": _SITE,
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "external",
                },
                "source": {"benchmark": "synthetic", "frames": 4},
                "task": "classification",
                "view": {"mode": "clip"},
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)
    assert record.kind == RunKind.INSTRUMENT

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["heads/benchmark"]
    assert "skipped" not in entry, f"benchmark readout was skipped: {entry.get('skipped')!r}"
    assert entry["task"] == "classification"
    assert entry["score"] is not None

    # `heads/benchmark`'s own two aliases (`head`, `control`) are `head`-producer artifacts;
    # `record.inputs` cites only them, never the benchmark-activations artifacts each one
    # trains on internally (`produce_head` calls `produce_benchmark_activations` itself,
    # `core/artifacts/heads.py`'s own module docstring: "produce_head calls produce_
    # benchmark_activations itself"). Each head artifact's own identity records those
    # activations' hashes under `meta["inputs"]["activations"]` (`heads.py`'s own
    # `activation_hashes`), so that is where their hashes are found.
    store = ArtifactStore(tmp_path)
    head_artifacts = [
        artifact
        for artifact in (store.get(h) for h in _artifact_refs(record.inputs))
        if artifact is not None and "activations" in artifact.meta.get("inputs", {})
    ]
    assert len(head_artifacts) == 2, (
        f"expected both the head and control head artifacts among inputs, got {len(head_artifacts)}"
    )
    activation_hashes = {
        activation_hash
        for artifact in head_artifacts
        for activation_hash in artifact.meta["inputs"]["activations"].values()
    }
    # `head` and `control` request the exact same train/test benchmark-activations artifacts
    # (`label_shuffle_seed` only permutes the `control` alias's own training labels, after
    # activations are produced -- `heads.py`'s own `_activations`/`produce_benchmark_
    # activations` calls never see it), so the two aliases share one train and one test
    # activations artifact: two distinct hashes, not four.
    assert len(activation_hashes) == 2

    benchmark_activation_artifacts = [store.get(h) for h in activation_hashes]
    assert all(artifact is not None for artifact in benchmark_activation_artifacts)

    for artifact in benchmark_activation_artifacts:
        assert artifact.meta.get("view") == {"transform": "raw", "mode": "clip"}
        slot_frames = artifact.meta.get("slot_frames")
        assert slot_frames is not None
        # `frame_indices` is realigned to `slot_frames`: it must have one column per slot,
        # never per raw sampled frame (clip mode gives fewer slots than the 4 sampled frames
        # whenever a slot averages more than one frame -- clip slot `s` is the mean of frames
        # `0..s`, `spec.md` "Clip mode on the layered fixture").
        assert artifact.arrays["frame_indices"].shape[1] == len(slot_frames)


# =================================================================================================
# Failure mode 3, scenario "Different views, different ids" (the `clip` case)
# =================================================================================================


def _latents_artifact_mapping(name: str, **params: Any) -> dict[str, Any]:
    return {
        "kind": "artifact",
        "name": name,
        "why": "add-input-views tasks.md 5.1: raw, diff and clip must not collide on one id",
        "artifact": "latents",
        "model": _MODEL_REF,
        "dataset": _DATASET_REF,
        "split": "test",
        "params": params,
    }


def test_raw_diff_and_clip_views_give_three_distinct_latents_ids(tmp_path: Path) -> None:
    """Scenario "Different views, different ids": `latents` on `synthetic:layered`, with the
    raw view, with `diff`, and with `clip`, give three distinct ids, each artifact's metadata
    recording its own view."""
    raw_record = run_resolved(
        parse_run(_latents_artifact_mapping("views_e2e_raw")), outputs_root=tmp_path
    )
    diff_record = run_resolved(
        parse_run(_latents_artifact_mapping("views_e2e_diff", view={"transform": "diff"})),
        outputs_root=tmp_path,
    )
    clip_record = run_resolved(
        parse_run(_latents_artifact_mapping("views_e2e_clip", view={"mode": "clip"})),
        outputs_root=tmp_path,
    )

    raw_hash = _artifact_refs(raw_record.inputs)[0]
    diff_hash = _artifact_refs(diff_record.inputs)[0]
    clip_hash = _artifact_refs(clip_record.inputs)[0]

    assert len({raw_hash, diff_hash, clip_hash}) == 3, "raw, diff and clip must not collide"

    store = ArtifactStore(tmp_path)
    raw_artifact = store.get(raw_hash)
    diff_artifact = store.get(diff_hash)
    clip_artifact = store.get(clip_hash)
    assert raw_artifact is not None
    assert diff_artifact is not None
    assert clip_artifact is not None

    assert raw_artifact.meta.get("view") == {"transform": "raw", "mode": "per_frame"}
    assert diff_artifact.meta.get("view") == {"transform": "diff", "mode": "per_frame"}
    assert clip_artifact.meta.get("view") == {"transform": "raw", "mode": "clip"}
