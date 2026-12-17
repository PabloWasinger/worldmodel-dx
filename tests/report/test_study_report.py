"""Tests for study-level comparative reporting (`worldmodel_dx.report.study` and
`scripts/report.py --format {markdown,csv}`).

Failure modes covered before implementation:
1. Unknown `run_id`, non-study `run_id`, unsupported `fmt`, and missing or malformed
   `study_manifest.json` must fail cleanly with `ValueError` naming `run_id` / `fmt`.
2. Failed, skipped, or pending cells and `NaN` metrics must not crash or corrupt
   cross-seed aggregations (`n_completed / n_total`, `[min, max]` for `n == 2`,
   `mean ± std` for `n >= 3`).
3. Reserved blocks (`controls`, `figures`, `skipped`) must be excluded from flattened
   scalar columns.
4. Recorded evidence states (`certified`, `descriptive`, `incomplete`, `invalid`) must
   surface without colliding with dict-valued metric blocks such as `static_probe.state`.
5. `worldmodel_dx.report.render` must delegate `kind: study` runs to `render_study`.
6. `scripts/report.py --format csv` must emit RFC-4180 CSV for studies and exit 1 with a
   clear message on non-study runs.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import statistics
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.report import render
from worldmodel_dx.report.study import render_study

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPORT_SCRIPT_PATH = _REPO_ROOT / "scripts" / "report.py"


def _load_report_script() -> ModuleType:
    module_name = "_worldmodel_dx_scripts_report_test"
    spec = importlib.util.spec_from_file_location(module_name, _REPORT_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {_REPORT_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _suite_file(path: Path, *, instruments: list[dict[str, Any]] | None = None) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "kind": "suite",
                "name": "eval/study-report-cell",
                "why": "suite cell for study report tests",
                "model": "synthetic:perfect",
                "env": "synthetic",
                "dataset": "synthetic",
                "params": {
                    "instruments": instruments
                    if instruments is not None
                    else [{"dummy/latent_norm": {}}, {"prediction/one_step": {}}],
                },
            }
        )
    )
    return path


def _run_synthetic_study(
    tmp_path: Path,
    *,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
    instruments: list[dict[str, Any]] | None = None,
) -> tuple[Any, Path]:
    suite = _suite_file(tmp_path / "cell.yaml", instruments=instruments)
    outputs_root = tmp_path / "outputs"
    seed_list = [17, 18] if seeds is None else seeds
    study = parse_run(
        {
            "kind": "study",
            "name": "study/report-e2e",
            "why": "verify comparative study reporting end-to-end",
            "models": models if models is not None else ["synthetic:perfect", "synthetic:noisy"],
            "envs": ["synthetic"],
            "seeds": seed_list,
            "suites": [str(suite)],
            "mode": "logs",
            "budget": {
                "n_windows": 12,
                "n_episodes": 2,
                "horizons": [1],
                "seeds": max(1, len(seed_list)),
            },
        }
    )
    record = run_resolved(study, outputs_root=outputs_root)
    return record, outputs_root


# ---------------------------------------------------------------------------
# Failure modes: validation of run_id, kind, format, and study_manifest.json
# ---------------------------------------------------------------------------


def test_render_study_unknown_run_id_raises_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing-study-id"):
        render_study("missing-study-id", tmp_path)


def test_render_study_non_study_run_raises_value_error(tmp_path: Path) -> None:
    suite_path = _suite_file(tmp_path / "single.yaml")
    suite_spec = parse_run(yaml.safe_load(suite_path.read_text()))
    suite_record = run_resolved(
        suite_spec,
        outputs_root=tmp_path / "outputs",
        mode="logs",
        budget=Budget(n_windows=8, n_episodes=2, horizons=[1], seeds=1),
    )

    with pytest.raises(ValueError, match=suite_record.run_id):
        render_study(suite_record.run_id, tmp_path / "outputs")


def test_render_study_unsupported_format_raises_value_error(tmp_path: Path) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect"],
        seeds=[17],
        instruments=[{"dummy/latent_norm": {}}],
    )

    with pytest.raises(ValueError, match="xml"):
        render_study(record.run_id, outputs_root, fmt="xml")


@pytest.mark.parametrize(
    "corruption",
    ["missing", "invalid_json", "not_dict", "cells_not_list", "cell_not_dict"],
)
def test_render_study_missing_or_malformed_manifest_raises_value_error(
    tmp_path: Path, corruption: str
) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect"],
        seeds=[17],
        instruments=[{"dummy/latent_norm": {}}],
    )
    manifest_path = Path(record.run_dir) / "study_manifest.json"
    if corruption == "missing":
        manifest_path.unlink()
    elif corruption == "invalid_json":
        manifest_path.write_text("{not-json")
    elif corruption == "not_dict":
        manifest_path.write_text(json.dumps(["bad"]))
    elif corruption == "cells_not_list":
        manifest_path.write_text(json.dumps({"study_run_id": record.run_id, "cells": "bad"}))
    elif corruption == "cell_not_dict":
        manifest_path.write_text(json.dumps({"study_run_id": record.run_id, "cells": ["bad"]}))

    with pytest.raises(ValueError, match=record.run_id):
        render_study(record.run_id, outputs_root)


# ---------------------------------------------------------------------------
# E2E: 2 models x 2 seeds, render() delegation, Markdown views, and CSV
# ---------------------------------------------------------------------------


def test_e2e_study_two_models_two_seeds_renders_markdown_and_csv(tmp_path: Path) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect", "synthetic:noisy"],
        seeds=[17, 18],
    )

    via_render = render(record.run_id, outputs_root)
    via_render_study = render_study(record.run_id, outputs_root, fmt="markdown")
    assert via_render == via_render_study

    # Header and summary counts
    assert record.run_id in via_render
    assert "4/4 completed" in via_render

    # Per-cell table columns and excluded reserved blocks
    assert "| model | dataset | env | suite | seed | status | run_id |" in via_render
    assert "dummy/latent_norm.mean_norm" in via_render
    assert "dummy/latent_norm.per_source.synthetic" in via_render
    assert "prediction/one_step.skill" in via_render
    assert "controls." not in via_render
    assert "figures." not in via_render
    assert ".skipped" not in via_render

    # Exact child run IDs and statuses preserved; check 2-seed [min, max] aggregation
    manifest = json.loads((Path(record.run_dir) / "study_manifest.json").read_text())
    by_model: dict[str, list[float]] = {"synthetic:perfect": [], "synthetic:noisy": []}
    for cell in manifest["cells"]:
        assert cell["child_run_id"] in via_render
        assert cell["status"] == "completed"
        child_metrics = load_metrics(cell["child_run_id"], outputs_root=outputs_root)
        by_model[cell["model"]].append(float(child_metrics["dummy/latent_norm"]["mean_norm"]))

    for vals in by_model.values():
        expected_range = f"[{min(vals):.6f}, {max(vals):.6f}]"
        assert expected_range in via_render

    # CSV view: RFC-4180 with exact rows and deterministic metric columns
    csv_text = render_study(record.run_id, outputs_root, fmt="csv")
    assert "\r\n" in csv_text
    reader = csv.DictReader(io.StringIO(csv_text))
    rows = list(reader)
    assert reader.fieldnames is not None
    fixed_cols = ["model", "dataset", "env", "suite", "seed", "status", "run_id"]
    assert reader.fieldnames[: len(fixed_cols)] == fixed_cols
    metric_cols = reader.fieldnames[len(fixed_cols) :]
    assert metric_cols == sorted(metric_cols)
    assert all("controls" not in col and "figures" not in col for col in metric_cols)
    assert len(rows) == 4
    for row, cell in zip(rows, manifest["cells"], strict=True):
        assert row["model"] == cell["model"]
        assert row["dataset"] == cell["dataset"]
        assert row["env"] == cell["env"]
        assert row["suite"] == cell["suite"]
        assert row["seed"] == str(cell["seed"])
        assert row["status"] == "completed"
        assert row["run_id"] == cell["child_run_id"]
        child_metrics = load_metrics(cell["child_run_id"], outputs_root=outputs_root)
        assert float(row["dummy/latent_norm.mean_norm"]) == pytest.approx(
            child_metrics["dummy/latent_norm"]["mean_norm"]
        )


def test_e2e_study_three_seeds_aggregates_mean_plus_minus_std(tmp_path: Path) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:noisy"],
        seeds=[11, 12, 13],
        instruments=[{"dummy/latent_norm": {}}],
    )

    md = render_study(record.run_id, outputs_root, fmt="markdown")
    manifest = json.loads((Path(record.run_dir) / "study_manifest.json").read_text())
    vals = [
        float(
            load_metrics(cell["child_run_id"], outputs_root=outputs_root)["dummy/latent_norm"][
                "mean_norm"
            ]
        )
        for cell in manifest["cells"]
    ]
    expected_summary = f"{statistics.mean(vals):.6f} ± {statistics.stdev(vals):.6f}"
    assert "3/3" in md
    assert expected_summary in md


# ---------------------------------------------------------------------------
# Failed, skipped, and NaN cells + evidence state surfacing
# ---------------------------------------------------------------------------


def test_study_report_preserves_failed_cell_in_real_study_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as run_module

    suite = _suite_file(tmp_path / "cell.yaml", instruments=[{"dummy/latent_norm": {}}])
    outputs_root = tmp_path / "outputs"
    original = run_module.run_suite
    calls = 0

    def fail_second(spec: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected second-cell failure")
        return original(spec, **kwargs)

    monkeypatch.setattr(run_module, "run_suite", fail_second)
    study = parse_run(
        {
            "kind": "study",
            "name": "study/partial-failure",
            "why": "verify failed cell reporting",
            "models": ["synthetic:perfect", "synthetic:noisy"],
            "envs": ["synthetic"],
            "seeds": [17],
            "suites": [str(suite)],
            "mode": "logs",
            "budget": {"n_windows": 8, "n_episodes": 2, "horizons": [1], "seeds": 1},
        }
    )
    with pytest.raises(RuntimeError, match="failed cell") as exc_info:
        run_resolved(study, outputs_root=outputs_root)

    parent_id = exc_info.value.args[0].split("parent run:")[-1].split()[0]
    md = render(parent_id, outputs_root)
    csv_text = render_study(parent_id, outputs_root, fmt="csv")

    assert "1/2 completed" in md
    assert "| failed |" in md
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert [row["status"] for row in rows] == ["completed", "failed"]
    assert rows[0]["run_id"] != ""
    assert rows[1]["run_id"] == ""
    assert rows[1]["dummy/latent_norm.mean_norm"] == ""


def test_study_report_ignores_nan_and_skipped_cells_in_seed_aggregation(tmp_path: Path) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect"],
        seeds=[1, 2, 3],
        instruments=[{"dummy/latent_norm": {}}],
    )
    manifest_path = Path(record.run_dir) / "study_manifest.json"
    manifest = json.loads(manifest_path.read_text())

    # Cell 0 -> completed with value 2.0
    child0 = find_run(outputs_root, manifest["cells"][0]["child_run_id"])
    assert child0 is not None
    (Path(child0.run_dir) / "metrics.json").write_text(
        json.dumps(
            {
                "dummy/latent_norm": {
                    "mean_norm": 2.0,
                    "controls": {"shuffled_dims": {"mean_norm": 2.0}},
                },
                "planning/sim_only": {"skipped": "requires simulator"},
            }
        )
    )
    # Cell 1 -> completed with NaN metric
    child1 = find_run(outputs_root, manifest["cells"][1]["child_run_id"])
    assert child1 is not None
    (Path(child1.run_dir) / "metrics.json").write_text(
        json.dumps({"dummy/latent_norm": {"mean_norm": math.nan}})
    )
    # Cell 2 -> skipped cell with no child_run_id
    manifest["cells"][2]["status"] = "skipped"
    manifest["cells"][2]["child_run_id"] = None
    manifest["cells"][2]["reason"] = "skipped by fixture"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    md = render_study(record.run_id, outputs_root, fmt="markdown")
    csv_text = render_study(record.run_id, outputs_root, fmt="csv")

    assert "2/3 completed" in md
    assert "| skipped |" in md
    assert "planning/sim_only" not in md
    # Finite values across completed cells are {2.0}, so n=1 (not NaN or [min, max])
    assert "| 2.000000 |" in md
    assert "nan" in md.lower()

    # Now give cell 1 a finite 4.0 while cell 2 stays skipped -> [2.000000, 4.000000]
    (Path(child1.run_dir) / "metrics.json").write_text(
        json.dumps({"dummy/latent_norm": {"mean_norm": 4.0}})
    )

    md2 = render_study(record.run_id, outputs_root, fmt="markdown")
    assert "[2.000000, 4.000000]" in md2
    assert "2/3" in md2
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 3
    assert rows[2]["status"] == "skipped"
    assert rows[2]["run_id"] == ""


def test_study_report_surfaces_evidence_state_and_flattens_dict_state(tmp_path: Path) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect", "synthetic:noisy"],
        seeds=[17],
        instruments=[{"dummy/latent_norm": {}}],
    )
    manifest = json.loads((Path(record.run_dir) / "study_manifest.json").read_text())
    child0 = find_run(outputs_root, manifest["cells"][0]["child_run_id"])
    child1 = find_run(outputs_root, manifest["cells"][1]["child_run_id"])
    assert child0 is not None and child1 is not None

    (Path(child0.run_dir) / "metrics.json").write_text(
        json.dumps(
            {
                "planning/certified_success": {
                    "success_rate": 1.0,
                    "eligibility": "certified",
                    "per_dim_final_error": {"x": 0.01},
                },
                "probing/static_probe": {
                    "state": {"r2": 0.95},
                },
            }
        )
    )
    (Path(child1.run_dir) / "metrics.json").write_text(
        json.dumps(
            {
                "planning/certified_success": {
                    "success_rate": 0.5,
                    "eligibility": "certified",
                },
                "custom/check": {
                    "score": 0.2,
                    "state": "incomplete",
                },
            }
        )
    )

    md = render_study(record.run_id, outputs_root, fmt="markdown")
    csv_text = render_study(record.run_id, outputs_root, fmt="csv")

    assert "evidence_state" in md
    assert "probing/static_probe.state.r2" in md
    assert "planning/certified_success.per_dim_final_error.x" in md

    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows[0]["evidence_state"] == "certified"
    assert float(rows[0]["probing/static_probe.state.r2"]) == pytest.approx(0.95)
    # Precedence: incomplete overrides certified when multiple instruments report states
    assert rows[1]["evidence_state"] == "incomplete"


# ---------------------------------------------------------------------------
# CLI: scripts/report.py --format {markdown,csv}
# ---------------------------------------------------------------------------


def test_report_script_supports_markdown_and_csv_and_rejects_csv_on_non_study(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report_script = _load_report_script()
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect", "synthetic:noisy"],
        seeds=[17],
        instruments=[{"dummy/latent_norm": {}}],
    )
    manifest = json.loads((Path(record.run_dir) / "study_manifest.json").read_text())
    child_run_id = manifest["cells"][0]["child_run_id"]

    # Default format is markdown
    rc_md = report_script.main([record.run_id, "--outputs-root", str(outputs_root)])
    out_md = capsys.readouterr().out
    assert rc_md == 0
    assert "| model |" in out_md
    assert child_run_id in out_md

    # --format csv on study run emits RFC-4180 CSV
    rc_csv = report_script.main(
        [record.run_id, "--outputs-root", str(outputs_root), "--format", "csv"]
    )
    out_csv = capsys.readouterr().out
    assert rc_csv == 0
    rows = list(csv.DictReader(io.StringIO(out_csv)))
    assert len(rows) == 2
    assert rows[0]["run_id"] == child_run_id

    # --format csv on non-study run exits 1 with clear explanation
    rc_bad = report_script.main(
        [child_run_id, "--outputs-root", str(outputs_root), "--format", "csv"]
    )
    out_bad = capsys.readouterr().out
    assert rc_bad == 1
    assert "study" in out_bad.lower()
    assert "csv" in out_bad.lower()


def test_study_report_escapes_pipes_once_and_collapses_newlines_in_tables_and_bullets(
    tmp_path: Path,
) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect"],
        seeds=[1, 2],
        instruments=[{"dummy/latent_norm": {}}],
    )
    # Inject pipes and CRLF/LF newlines into config/record/manifest metadata
    run_dir = Path(record.run_dir)
    config_path = run_dir / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    cfg["name"] = "study/name\r\nline2"
    config_path.write_text(yaml.safe_dump(cfg))

    index_path = outputs_root / "runs" / "index.jsonl"
    lines = index_path.read_text().splitlines()
    updated_lines = []
    for line in lines:
        entry = json.loads(line)
        if entry["run_id"] == record.run_id:
            entry["why"] = "why line1\r\nwhy line2\rwhy line3"
        updated_lines.append(json.dumps(entry))
    index_path.write_text("\n".join(updated_lines) + "\n")

    manifest_path = run_dir / "study_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cells"][0]["model"] = "model|pipe\r\nnext"
    manifest["cells"][1]["model"] = "model|pipe\r\nnext"
    manifest["cells"][1]["status"] = "failed"
    manifest["cells"][1]["child_run_id"] = None
    manifest["cells"][1]["reason"] = "err line1\r\nerr line2\nerr line3"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    md = render_study(record.run_id, outputs_root, fmt="markdown")

    assert "- name: study/name line2\n" in md
    assert "- why: why line1 why line2 why line3\n" in md
    assert "err line1 err line2 err line3" in md
    assert "model\\|pipe next" in md
    assert "model\\\\|pipe" not in md
    assert "\r" not in md


def test_study_report_excludes_booleans_preserves_inf_and_handles_all_nonfinite_group(
    tmp_path: Path,
) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect"],
        seeds=[1, 2, 3],
        instruments=[{"dummy/latent_norm": {}}],
    )
    manifest_path = Path(record.run_dir) / "study_manifest.json"
    manifest = json.loads(manifest_path.read_text())

    c0 = find_run(outputs_root, manifest["cells"][0]["child_run_id"])
    c1 = find_run(outputs_root, manifest["cells"][1]["child_run_id"])
    c2 = find_run(outputs_root, manifest["cells"][2]["child_run_id"])
    assert c0 is not None and c1 is not None and c2 is not None

    (Path(c0.run_dir) / "metrics.json").write_text(
        json.dumps(
            {
                "dummy/latent_norm": {
                    "mean_norm": float("inf"),
                    "flag_true": True,
                    "flag_false": False,
                }
            }
        )
    )
    (Path(c1.run_dir) / "metrics.json").write_text(
        json.dumps({"dummy/latent_norm": {"mean_norm": float("-inf")}})
    )
    (Path(c2.run_dir) / "metrics.json").write_text(
        json.dumps({"dummy/latent_norm": {"mean_norm": float("nan")}})
    )

    md = render_study(record.run_id, outputs_root, fmt="markdown")
    csv_text = render_study(record.run_id, outputs_root, fmt="csv")

    assert "flag_true" not in md
    assert "flag_false" not in md
    assert "| inf |" in md
    assert "| -inf |" in md
    assert "| nan |" in md
    # Aggregated summary across 3 non-finite cells -> n == 0 -> "-"
    summary_section = md.split("## Aggregated summary across seeds", 1)[1]
    assert "| 3 | 3/3 | - |" in summary_section

    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert "dummy/latent_norm.flag_true" not in rows[0]
    assert [row["dummy/latent_norm.mean_norm"] for row in rows] == ["inf", "-inf", "nan"]


def test_study_report_handles_completed_cell_with_missing_or_malformed_metrics(
    tmp_path: Path,
) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect", "synthetic:noisy"],
        seeds=[17],
        instruments=[{"dummy/latent_norm": {}}],
    )
    manifest = json.loads((Path(record.run_dir) / "study_manifest.json").read_text())
    c0 = find_run(outputs_root, manifest["cells"][0]["child_run_id"])
    c1 = find_run(outputs_root, manifest["cells"][1]["child_run_id"])
    assert c0 is not None and c1 is not None

    (Path(c0.run_dir) / "metrics.json").unlink()
    (Path(c1.run_dir) / "metrics.json").write_text("{corrupt json")

    md = render_study(record.run_id, outputs_root, fmt="markdown")
    csv_text = render_study(record.run_id, outputs_root, fmt="csv")

    assert "2/2 completed" in md
    assert c0.run_id in md
    assert c1.run_id in md
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert [row["run_id"] for row in rows] == [c0.run_id, c1.run_id]


def test_study_report_combines_multiple_evidence_fields_and_excludes_evidence_dict(
    tmp_path: Path,
) -> None:
    record, outputs_root = _run_synthetic_study(
        tmp_path,
        models=["synthetic:perfect"],
        seeds=[17],
        instruments=[{"dummy/latent_norm": {}}],
    )
    manifest = json.loads((Path(record.run_dir) / "study_manifest.json").read_text())
    c0 = find_run(outputs_root, manifest["cells"][0]["child_run_id"])
    assert c0 is not None

    (Path(c0.run_dir) / "metrics.json").write_text(
        json.dumps(
            {
                "custom/check": {
                    "score": 0.8,
                    "eligibility": "certified",
                    "evidence": {"state": "invalid", "n_samples": 10},
                }
            }
        )
    )

    md = render_study(record.run_id, outputs_root, fmt="markdown")
    csv_text = render_study(record.run_id, outputs_root, fmt="csv")

    assert "evidence.n_samples" not in md
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert "custom/check.evidence.n_samples" not in rows[0]
    assert rows[0]["evidence_state"] == "invalid"


def test_report_script_renders_non_study_markdown_and_rejects_invalid_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report_script = _load_report_script()
    suite_path = _suite_file(tmp_path / "single.yaml", instruments=[{"dummy/latent_norm": {}}])
    suite_spec = parse_run(yaml.safe_load(suite_path.read_text()))
    outputs_root = tmp_path / "outputs"
    suite_record = run_resolved(
        suite_spec,
        outputs_root=outputs_root,
        mode="logs",
        budget=Budget(n_windows=8, n_episodes=2, horizons=[1], seeds=1),
    )

    rc = report_script.main([suite_record.run_id, "--outputs-root", str(outputs_root)])
    out = capsys.readouterr().out
    assert rc == 0
    assert f"# Run: {suite_record.run_id}" in out
    assert "## dummy/latent_norm" in out

    with pytest.raises(SystemExit) as exc_info:
        report_script.main(
            [suite_record.run_id, "--outputs-root", str(outputs_root), "--format", "json"]
        )
    assert exc_info.value.code == 2
