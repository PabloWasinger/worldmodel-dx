"""E2E tests for the installable `wmdx` CLI (`src/worldmodel_dx/cli.py`).

Exercises `python -m worldmodel_dx.cli` from an empty temporary working directory outside
the repository so config resolution, outputs-root defaulting, Hydra composition, default
eval suite execution, indexing, reporting, and error handling are verified end to end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS_DIR = _REPO_ROOT / "configs"
_SUITE_PATH = _REPO_ROOT / "suites" / "eval" / "default.yaml"


def _cli_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    src_path = str(_REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    if extra_env:
        env.update(extra_env)
    return env


def _run_cli(
    *args: str, cwd: Path, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "worldmodel_dx.cli", *args],
        cwd=cwd,
        env=_cli_env(extra_env),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_version_flag_from_external_cwd(tmp_path: Path) -> None:
    result = _run_cli("--version", cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0.1.0" in result.stdout


def test_cli_run_index_and_report_from_external_cwd(tmp_path: Path) -> None:
    run_result = _run_cli(
        "run",
        "instrument=dummy_latent_norm",
        "model=synthetic",
        "data=synthetic",
        "why=cli smoke",
        cwd=tmp_path,
    )
    assert run_result.returncode == 0, run_result.stdout + run_result.stderr
    run_id = run_result.stdout.strip().splitlines()[-1]
    assert run_id

    run_dir = tmp_path / "outputs" / "runs" / run_id
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "provenance.json").exists()
    assert (tmp_path / "outputs" / "runs" / "index.jsonl").exists()

    index_inst = _run_cli("index", "query", "kind=instrument", cwd=tmp_path)
    assert index_inst.returncode == 0, index_inst.stdout + index_inst.stderr
    assert run_id in index_inst.stdout.splitlines()

    index_suite = _run_cli("index", "query", "kind=suite", cwd=tmp_path)
    assert index_suite.returncode == 0, index_suite.stdout + index_suite.stderr
    assert run_id not in index_suite.stdout.splitlines()

    report_result = _run_cli("report", run_id, cwd=tmp_path)
    assert report_result.returncode == 0, report_result.stdout + report_result.stderr
    assert run_id in report_result.stdout
    assert "dummy/latent_norm" in report_result.stdout
    assert "cli smoke" in report_result.stdout


def test_cli_run_default_eval_suite_from_external_cwd(tmp_path: Path) -> None:
    suite_mapping = yaml.safe_load(_SUITE_PATH.read_text())
    expected_instruments = {next(iter(entry)) for entry in suite_mapping["params"]["instruments"]}

    result = _run_cli(
        "run",
        "suite=eval_default",
        "model=synthetic",
        "data=synthetic",
        "+budget.n_windows=8",
        "+budget.n_episodes=2",
        "+budget.horizons=[1,5]",
        "why=default eval via cli",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    run_id = result.stdout.strip().splitlines()[-1]

    run_dir = tmp_path / "outputs" / "runs" / run_id
    run_record = json.loads((run_dir / "run_record.json").read_text())
    assert run_record["why"] == "default eval via cli"

    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    assert set(metrics.keys()) == expected_instruments
    for name in expected_instruments:
        assert "skipped" not in metrics[name], f"{name} skipped: {metrics[name].get('skipped')}"

    index_suite = _run_cli("index", "query", "kind=suite", cwd=tmp_path)
    assert index_suite.returncode == 0, index_suite.stdout + index_suite.stderr
    assert run_id in index_suite.stdout.splitlines()


def test_cli_explicit_outputs_root_and_config_dir_overrides(tmp_path: Path) -> None:
    custom_outputs = tmp_path / "custom_out"
    result = _run_cli(
        "run",
        "--outputs-root",
        str(custom_outputs),
        "--config-dir",
        str(_CONFIGS_DIR),
        "instrument=dummy_latent_norm",
        "model=synthetic",
        "data=synthetic",
        "why=override",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    run_id = result.stdout.strip().splitlines()[-1]
    assert (custom_outputs / "runs" / "index.jsonl").exists()
    assert not (tmp_path / "outputs").exists()

    report_result = _run_cli(
        "report",
        "--outputs-root",
        str(custom_outputs),
        run_id,
        cwd=tmp_path,
    )
    assert report_result.returncode == 0, report_result.stdout + report_result.stderr
    assert run_id in report_result.stdout


def test_cli_resolves_configs_via_env_var_and_rejects_missing_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from worldmodel_dx.cli import resolve_configs_root

    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(_CONFIGS_DIR))
    assert resolve_configs_root() == _CONFIGS_DIR.resolve()

    missing = tmp_path / "does_not_exist"
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(missing))
    with pytest.raises(FileNotFoundError, match="WMDX_CONFIGS_ROOT"):
        resolve_configs_root()


def test_cli_error_exit_codes_without_creating_runs(tmp_path: Path) -> None:
    unknown_cmd = _run_cli("bogus", cwd=tmp_path)
    assert unknown_cmd.returncode != 0

    unknown_run = _run_cli("report", "nonexistent-run-id", cwd=tmp_path)
    assert unknown_run.returncode != 0
    assert "nonexistent-run-id" in (unknown_run.stdout + unknown_run.stderr)

    bad_index_cmd = _run_cli("index", "bogus", cwd=tmp_path)
    assert bad_index_cmd.returncode != 0

    bad_index_filter = _run_cli("index", "query", "notafilter", cwd=tmp_path)
    assert bad_index_filter.returncode != 0

    train_missing_why = _run_cli("train", cwd=tmp_path)
    assert train_missing_why.returncode != 0
    assert not (tmp_path / "outputs" / "runs").exists()

    run_missing_why = _run_cli(
        "run",
        "instrument=dummy_latent_norm",
        "model=synthetic",
        "data=synthetic",
        cwd=tmp_path,
    )
    assert run_missing_why.returncode != 0
    assert not (tmp_path / "outputs" / "runs").exists()

    index_trailing_outputs_root = _run_cli("index", "query", "--outputs-root", cwd=tmp_path)
    assert index_trailing_outputs_root.returncode != 0
    assert "malformed filter" not in index_trailing_outputs_root.stderr
    assert "--outputs-root" in index_trailing_outputs_root.stderr


def test_cli_index_help_exits_zero_and_prints_usage(tmp_path: Path) -> None:
    for argv in (("index", "--help"), ("index", "query", "--help"), ("index", "query", "-h")):
        result = _run_cli(*argv, cwd=tmp_path)
        assert result.returncode == 0, f"{argv}: {result.stdout + result.stderr}"
        assert "usage: wmdx index" in result.stdout


def test_cli_run_sets_and_restores_configs_root_env_during_run_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.runner.run as runner_run
    from worldmodel_dx.cli import main
    from worldmodel_dx.core.runs.records import RunKind, RunRecord

    observed_env: list[str | None] = []

    def fake_run_resolved(spec: object, *, outputs_root: Path) -> RunRecord:
        observed_env.append(os.environ.get("WMDX_CONFIGS_ROOT"))
        return RunRecord(
            run_id="fake-run-id",
            kind=RunKind.INSTRUMENT,
            run_dir=str(outputs_root / "runs" / "fake-run-id"),
            created="2026-01-01T00:00:00Z",
            why="env test",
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

    monkeypatch.setattr(runner_run, "run_resolved", fake_run_resolved)
    monkeypatch.delenv("WMDX_CONFIGS_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)

    exit_code = main(
        [
            "run",
            "instrument=dummy_latent_norm",
            "model=synthetic",
            "data=synthetic",
            "why=env unset",
        ]
    )
    assert exit_code == 0
    assert observed_env == [str(_CONFIGS_DIR.resolve())]
    assert "WMDX_CONFIGS_ROOT" not in os.environ

    prior_dir = tmp_path / "prior_configs"
    prior_dir.mkdir()
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(prior_dir))

    def failing_run_resolved(spec: object, *, outputs_root: Path) -> RunRecord:
        observed_env.append(os.environ.get("WMDX_CONFIGS_ROOT"))
        raise RuntimeError("boom")

    monkeypatch.setattr(runner_run, "run_resolved", failing_run_resolved)
    observed_env.clear()
    exit_code = main(
        [
            "run",
            "--config-dir",
            str(_CONFIGS_DIR),
            "instrument=dummy_latent_norm",
            "model=synthetic",
            "data=synthetic",
            "why=env override",
        ]
    )
    assert exit_code != 0
    assert observed_env == [str(_CONFIGS_DIR.resolve())]
    assert os.environ.get("WMDX_CONFIGS_ROOT") == str(prior_dir)


def test_cli_train_validates_before_importing_train_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from worldmodel_dx.cli import main

    monkeypatch.setitem(sys.modules, "worldmodel_dx.train.run", None)  # type: ignore[arg-type]
    monkeypatch.chdir(tmp_path)

    exit_code = main(["train", "--config-dir", str(_CONFIGS_DIR)])
    captured = capsys.readouterr()
    assert exit_code != 0
    assert "why" in captured.err
    assert "worldmodel_dx.train.run" not in captured.err
