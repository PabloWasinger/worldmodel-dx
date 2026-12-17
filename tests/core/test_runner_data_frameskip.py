"""Data for a `run:` model follows its training frameskip (tasks.md 4.0; design.md decision
8; spec.md "Data for a run model follows its training frameskip").

`resolve_data` always composed a caller's default `CompositionSpec` with `frameskip=1`,
regardless of the model. A `run:` model trained with `data.frameskip: k` (e.g. the legacy
cell `tp_pusht_4090_converge_20260616-221527`, `frameskip: 5`) then has its evaluation data
composed with the wrong frameskip, producing actions of the wrong width for its action
encoder -- `_resolve_lewm_action_scaler_details` already reads this same `data.frameskip`
field to tile the action normalizer, but nothing carried it to the dataset the suite/
instrument runner actually loads.

`resolve_model_data_frameskip(ref, outputs_root=...)` reads `data.frameskip` off a `run:`
model's own resolved `config.yaml` the same way; `resolve_data(ref, model_frameskip=...)`
uses it to build the default `CompositionSpec` when the caller passes no explicit `spec`,
and raises before any producer runs when an explicit `spec.frameskip` contradicts it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import worldmodel_dx.core.runner.resolve as resolve_module
from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec
from worldmodel_dx.core.runner.resolve import resolve_data, resolve_model_data_frameskip
from worldmodel_dx.core.runs.records import RunKind, RunRecord

_EFFECTIVE_MODEL_CONFIG = """
model:
  encoder: {{image_size: 16}}
  predictor: {{num_frames: 3}}
  action_encoder: {{input_dim: 10}}
input_norm: false
data:
  format: lance
  num_steps: 4
  frameskip: {frameskip}
  sources:
    - name: outputs/data/tiny.lance
      episodes: all
"""


def _record_for_resolution(*, run_id: str, run_dir: Path) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        kind=RunKind.TRAIN,
        run_dir=str(run_dir),
        created="2026-01-01T00:00:00+00:00",
        why="fixture",
        seed=0,
        model=None,
        env=None,
        dataset_id=None,
        dataset_content_hash=None,
        inputs=(),
        tags={},
        source="native",
        commit=None,
        legacy_dir=None,
    )


def _write_run_dir(tmp_path: Path, *, frameskip: int) -> tuple[Path, RunRecord]:
    run_dir = tmp_path / "outputs" / "runs" / "source-run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG.format(frameskip=frameskip))
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    record = _record_for_resolution(run_id="source-run", run_dir=run_dir)
    return run_dir, record


def test_resolve_model_data_frameskip_reads_the_run_models_training_frameskip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_dir, record = _write_run_dir(tmp_path, frameskip=5)
    monkeypatch.setattr(resolve_module, "find_run", lambda *_args, **_kwargs: record)

    assert resolve_model_data_frameskip("run:source-run", outputs_root=tmp_path) == 5


def test_resolve_model_data_frameskip_is_none_for_a_synthetic_model() -> None:
    assert resolve_model_data_frameskip("synthetic:perfect", outputs_root=Path(".")) is None


def test_resolve_data_composes_with_the_run_models_frameskip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_load(spec: CompositionSpec) -> object:
        captured["spec"] = spec
        return object()

    monkeypatch.setattr(resolve_module, "load_composition", fake_load)

    resolve_data("outputs/data/tiny.lance", model_frameskip=5)

    assert captured["spec"].frameskip == 5


def test_resolve_data_default_frameskip_is_unchanged_without_a_model_frameskip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_load(spec: CompositionSpec) -> object:
        captured["spec"] = spec
        return object()

    monkeypatch.setattr(resolve_module, "load_composition", fake_load)

    resolve_data("outputs/data/tiny.lance")

    assert captured["spec"].frameskip == 1


def test_resolve_data_synthetic_ref_ignores_model_frameskip() -> None:
    """`synthetic` builds the fixed synthetic composition (design "Contracts": resolve.py);
    a `model_frameskip` from a `run:` model must not touch it."""
    _dataset, spec = resolve_data("synthetic", model_frameskip=5)

    assert spec.frameskip == 1


def test_resolve_data_explicit_frameskip_contradicting_the_model_fails_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_loaded(*_args: object, **_kwargs: object) -> object:
        pytest.fail("a contradicting frameskip must be rejected before any dataset loads")

    monkeypatch.setattr(resolve_module, "load_composition", fail_if_loaded)

    explicit_spec = CompositionSpec(
        sources=[SourceSpec("outputs/data/tiny.lance", "all")], frameskip=2
    )

    with pytest.raises(ValueError, match="2.*5|5.*2"):
        resolve_data("outputs/data/tiny.lance", spec=explicit_spec, model_frameskip=5)


def test_resolve_model_data_frameskip_unknown_run_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown run"):
        resolve_model_data_frameskip("run:does-not-exist", outputs_root=tmp_path)
