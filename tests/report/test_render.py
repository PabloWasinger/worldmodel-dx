"""Tests for `worldmodel_dx.report.render` (design "Contracts": decision 3; spec.md "A
report renders from the index"; tasks.md 2.1).

`render(run_id, outputs_root)` builds a Markdown report from the index record and
`config.yaml` and `metrics.json`: a header naming the run id, its `why`, model,
dataset identity and budget, then
one section per suite instrument holding its `report()` output or its skip reason. The
fixture run below mirrors `configs/suite/dummy_eval.yaml`'s shape (module docstring there):
a `kind: suite` mapping over the single `dummy/latent_norm` instrument, resolved on the
synthetic fixture through `run_resolved` -- never Hydra (`tests/core/test_runner.py`'s own
module docstring, judgment call 1).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from worldmodel_dx.core.runner.resolve import resolve_data
from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.report import render

_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"
_INSTRUMENT = "dummy/latent_norm"


def _dummy_eval_suite_mapping() -> dict[str, Any]:
    """The `configs/suite/dummy_eval.yaml` shape as a plain mapping (design decision 1: the
    resolved YAML, never Hydra, is the contract this test parses)."""
    return {
        "kind": "suite",
        "name": "eval/dummy",
        "why": "the eval suite fixture -- one dummy instrument over the synthetic fixture",
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "params": {
            "instruments": [
                {_INSTRUMENT: {}},
            ],
        },
    }


def _write_needs_simulator_instrument(root: Path, name: str) -> str:
    """A self-contained `dummy/<name>` instrument requiring a simulator, so a `mode: logs`
    suite run skips it (`tests/core/test_runner.py::_write_needs_simulator_instrument`, same
    shape) -- used to check `render` renders `skipped: <reason>` for a skipped entry."""
    instrument_dir = root / "dummy" / name
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(
        "artifacts:\n  latents: {}\nmodel_methods: []\nlabels: false\nsimulator: true\n"
        "cost: 1\ndescriptive: true\n"
    )
    (instrument_dir / "measure.py").write_text(
        "from __future__ import annotations\n\n"
        "def measure(latents, *, params=None):\n"
        "    return {'mean_norm': 0.0, 'per_source': {}}\n"
    )
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return f"dummy/{name}"


def test_render_contains_run_id_why_model_dataset_budget_and_instrument_report(
    tmp_path: Path,
) -> None:
    spec = parse_run(_dummy_eval_suite_mapping())
    record = run_resolved(spec, outputs_root=tmp_path)

    output = render(record.run_id, tmp_path)

    assert record.run_id in output
    assert spec.why in output
    assert _MODEL_REF in output
    assert _DATA_REF in output
    # the effective budget (code defaults, since the mapping names none) is rendered
    assert "n_windows" in output
    assert "20000" in output
    # the dummy instrument's own `report()` table, built from its `metrics.json` entry
    assert "mean_norm" in output
    assert "source\tmean_norm" in output


def test_single_source_suite_records_resolved_dataset_identity_in_index_and_report(
    tmp_path: Path,
) -> None:
    expected_dataset, _ = resolve_data(_DATA_REF)
    manifest = expected_dataset.sources[0].manifest
    record = run_resolved(parse_run(_dummy_eval_suite_mapping()), outputs_root=tmp_path)

    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert (record.dataset_id, record.dataset_content_hash) == (
        manifest.dataset_id,
        manifest.content_hash,
    )
    assert (indexed.dataset_id, indexed.dataset_content_hash) == (
        manifest.dataset_id,
        manifest.content_hash,
    )
    provenance = json.loads((Path(record.run_dir) / "provenance.json").read_text())
    assert (provenance["dataset_id"], provenance["dataset_content_hash"]) == (
        manifest.dataset_id,
        manifest.content_hash,
    )
    output = render(record.run_id, tmp_path)
    assert f"- dataset_id: {manifest.dataset_id}" in output
    assert f"- dataset_content_hash: {manifest.content_hash}" in output


@pytest.mark.parametrize(
    "kind, field, value",
    [
        ("artifact", "artifact", "latents"),
        ("instrument", "instrument", _INSTRUMENT),
    ],
)
def test_single_source_native_run_records_dataset_identity_for_each_kind(
    tmp_path: Path, kind: str, field: str, value: str
) -> None:
    expected_dataset, _ = resolve_data(_DATA_REF)
    manifest = expected_dataset.sources[0].manifest
    mapping = {
        "kind": kind,
        "name": f"test/{kind}",
        "why": "record the resolved source identity",
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        field: value,
    }
    record = run_resolved(parse_run(mapping), outputs_root=tmp_path)
    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert (record.dataset_id, record.dataset_content_hash) == (
        manifest.dataset_id,
        manifest.content_hash,
    )
    assert (indexed.dataset_id, indexed.dataset_content_hash) == (
        manifest.dataset_id,
        manifest.content_hash,
    )
    provenance = json.loads((Path(record.run_dir) / "provenance.json").read_text())
    assert (provenance["dataset_id"], provenance["dataset_content_hash"]) == (
        manifest.dataset_id,
        manifest.content_hash,
    )


def test_dataset_identity_is_absent_without_exactly_one_source() -> None:
    from worldmodel_dx.core.runner.run import _dataset_identity

    manifest = SimpleNamespace(dataset_id="one", content_hash="hash-one")
    source = SimpleNamespace(manifest=manifest)
    assert _dataset_identity(None) == (None, None)
    assert _dataset_identity(SimpleNamespace(sources=[])) == (None, None)
    assert _dataset_identity(SimpleNamespace(sources=[source, source])) == (None, None)


def test_render_of_a_skipped_entry_shows_the_skip_reason(tmp_path: Path) -> None:
    instruments_root = tmp_path / "extra_instruments"
    needs_sim = _write_needs_simulator_instrument(instruments_root, "needs_sim")
    mapping = _dummy_eval_suite_mapping()
    mapping["params"]["instruments"].append({needs_sim: {}})
    spec = parse_run(mapping)

    record = run_resolved(
        spec, outputs_root=tmp_path, mode="logs", instruments_root=instruments_root
    )

    output = render(record.run_id, tmp_path)

    assert "skipped:" in output
    assert "simulator" in output.lower() or "logs" in output.lower()


def test_render_of_an_unknown_run_id_raises_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does-not-exist"):
        render("does-not-exist", tmp_path)
