"""E2E tests for public-launch templates, changelog, and `examples/quickstart_showcase.py`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from worldmodel_dx.core.runs.index import iter_index
from worldmodel_dx.core.runs.records import RunKind

ROOT = Path(__file__).resolve().parents[1]
ISSUE_TEMPLATE_DIR = ROOT / ".github" / "ISSUE_TEMPLATE"
CHANGELOG_PATH = ROOT / "CHANGELOG.md"
SHOWCASE_SCRIPT = ROOT / "examples" / "quickstart_showcase.py"
EXAMPLES_README = ROOT / "examples" / "README.md"

_VALID_FORM_ITEM_TYPES = {"markdown", "input", "textarea", "dropdown", "checkboxes"}


def test_github_issue_templates_are_valid_yaml_with_required_fields() -> None:
    expected_files = ("config.yml", "bug_report.yml", "new_adapter.yml", "new_instrument.yml")
    for filename in expected_files:
        path = ISSUE_TEMPLATE_DIR / filename
        assert path.exists(), f"missing issue template {path}"

    config = yaml.safe_load((ISSUE_TEMPLATE_DIR / "config.yml").read_text(encoding="utf-8"))
    assert isinstance(config, dict)
    assert config.get("blank_issues_enabled") is True

    for form_name in ("bug_report.yml", "new_adapter.yml", "new_instrument.yml"):
        payload = yaml.safe_load((ISSUE_TEMPLATE_DIR / form_name).read_text(encoding="utf-8"))
        assert isinstance(payload, dict), f"{form_name} did not parse to a mapping"
        for key in ("name", "description"):
            value = payload.get(key)
            assert isinstance(value, str) and value.strip(), f"{form_name} missing {key}"
        labels = payload.get("labels")
        assert isinstance(labels, list) and labels, f"{form_name} missing non-empty labels"
        body = payload.get("body")
        assert isinstance(body, list) and body, f"{form_name} missing non-empty body"
        seen_ids: set[str] = set()
        for item in body:
            assert isinstance(item, dict), f"{form_name} body entry must be a mapping"
            item_type = item.get("type")
            assert item_type in _VALID_FORM_ITEM_TYPES, (
                f"{form_name} has invalid item type {item_type!r}"
            )
            attributes = item.get("attributes")
            assert isinstance(attributes, dict), f"{form_name} item missing attributes"
            if item_type == "markdown":
                value = attributes.get("value")
                assert isinstance(value, str) and value.strip(), (
                    f"{form_name} markdown item missing attributes.value"
                )
            else:
                item_id = item.get("id")
                assert isinstance(item_id, str) and item_id.strip(), (
                    f"{form_name} input item missing id"
                )
                assert item_id not in seen_ids, f"{form_name} has duplicate id {item_id!r}"
                seen_ids.add(item_id)
                label = attributes.get("label")
                assert isinstance(label, str) and label.strip(), (
                    f"{form_name} item {item_id!r} missing attributes.label"
                )
                if item_type == "dropdown":
                    options = attributes.get("options")
                    assert isinstance(options, list) and options, (
                        f"{form_name} dropdown {item_id!r} missing non-empty options"
                    )

    adapter_text = (ISSUE_TEMPLATE_DIR / "new_adapter.yml").read_text(encoding="utf-8").lower()
    for adapter_kind in ("model", "world", "benchmark"):
        assert adapter_kind in adapter_text

    instrument_payload = yaml.safe_load(
        (ISSUE_TEMPLATE_DIR / "new_instrument.yml").read_text(encoding="utf-8")
    )
    instrument_ids = {
        item.get("id") for item in instrument_payload["body"] if isinstance(item, dict)
    }
    assert "controls" in instrument_ids, "new_instrument.yml must require a controls section"


def test_changelog_follows_keep_a_changelog_with_0_1_0() -> None:
    assert CHANGELOG_PATH.exists(), "CHANGELOG.md is missing"
    text = CHANGELOG_PATH.read_text(encoding="utf-8")
    assert "# Changelog" in text
    assert "Keep a Changelog" in text
    assert "## [Unreleased]" in text
    assert "## [0.1.0]" in text
    assert "### Added" in text


def test_quickstart_showcase_runs_end_to_end_and_indexes_three_runs(tmp_path: Path) -> None:
    assert EXAMPLES_README.exists(), "examples/README.md is missing"
    assert "quickstart_showcase.py" in EXAMPLES_README.read_text(encoding="utf-8")
    assert SHOWCASE_SCRIPT.exists(), "examples/quickstart_showcase.py is missing"

    start = time.monotonic()
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    src_dir = str(ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}:{existing_pythonpath}" if existing_pythonpath else src_dir
    completed = subprocess.run(
        [sys.executable, str(SHOWCASE_SCRIPT), "--outputs-root", str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    elapsed = time.monotonic() - start
    assert completed.returncode == 0, (
        f"quickstart_showcase.py failed ({completed.returncode}):\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    assert elapsed < 90.0, f"showcase took too long: {elapsed:.2f}s"

    records = list(iter_index(tmp_path))
    assert len(records) == 3, f"expected 3 indexed runs, found {len(records)}"
    for record in records:
        assert record.kind == RunKind.INSTRUMENT
        assert record.why.strip()
        assert record.run_id in completed.stdout, f"stdout missing run_id {record.run_id}"

    by_instrument: dict[str, dict] = {}
    for record in records:
        metrics_path = Path(record.run_dir) / "metrics.json"
        assert metrics_path.exists(), f"missing metrics.json for {record.run_id}"
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        for instrument_name, entry in payload.items():
            by_instrument[instrument_name] = entry

    assert set(by_instrument) == {
        "prediction/one_step",
        "heads/benchmark",
        "symmetry/equivariance_encoder",
    }

    one_step = by_instrument["prediction/one_step"]
    assert "skipped" not in one_step
    assert one_step["skill"] > 0.99

    heads = by_instrument["heads/benchmark"]
    assert "skipped" not in heads
    block0 = heads["encoder.blocks.0.resid_post"]
    block1 = heads["encoder.blocks.1.resid_post"]
    assert block0["score"] <= 0.05
    assert block0["control_score"] <= 0.05
    assert block1["score"] >= 0.99
    assert block1["control_score"] <= 0.05

    equiv = by_instrument["symmetry/equivariance_encoder"]
    assert "skipped" not in equiv
    assert equiv["generator_residual"] < 0.5
    assert equiv["fit_r2"]["1"] > 0.8
    assert equiv["spectrum"]["n_rotation_pairs"] == 3
    null_r2 = equiv["controls"]["gaussian_null"]["fit_r2"]["1"]
    shuffled_r2 = equiv["controls"]["shuffled_pairs"]["fit_r2"]["1"]
    assert abs(null_r2) < 0.05
    assert shuffled_r2 < null_r2 + 0.05
    assert equiv["fit_r2"]["1"] > shuffled_r2 + 0.5

    stdout = completed.stdout
    assert "#" in stdout
    assert "prediction/one_step" in stdout
    assert "heads/benchmark" in stdout
    assert "symmetry/equivariance_encoder" in stdout


def test_showcase_docs_page_contains_svg_diagram_and_positioning_table() -> None:
    index_page = ROOT / "docs" / "site" / "pages" / "index.html"
    showcase_page = ROOT / "docs" / "site" / "pages" / "showcase.html"
    assert index_page.exists()
    assert showcase_page.exists()
    assert "<svg" in index_page.read_text(encoding="utf-8")
    content = showcase_page.read_text(encoding="utf-8")
    assert "<table" in content
    assert "stable-worldmodel" in content
    assert "examples/quickstart_showcase.py" in content
