"""Regression coverage for CI's locked uv workflow."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import yaml

REPOSITORY = Path(__file__).parents[1]
WORKFLOW = REPOSITORY / ".github" / "workflows" / "ci.yml"
PYPROJECT = REPOSITORY / "pyproject.toml"
LOCKFILE = REPOSITORY / "uv.lock"
FIXTURE_PRESET = REPOSITORY / "configs" / "train" / "preset" / "fixture.yaml"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _uv_environment(project: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "UV_NO_CONFIG": "1",
            "UV_CACHE_DIR": str(project / "uv-cache"),
            "UV_PROJECT_ENVIRONMENT": str(project / ".venv"),
        }
    )
    return environment


def _run_uv(uv: str, project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [uv, *arguments],
        cwd=project,
        env=_uv_environment(project),
        capture_output=True,
        text=True,
        check=False,
    )


def _locked_package_arguments(lockfile: Path) -> list[str]:
    package_names = re.findall(r'^name = "([^"]+)"$', lockfile.read_text(), re.MULTILINE)
    assert package_names, "the copied lockfile must contain package records"
    return [argument for name in package_names for argument in ("--no-install-package", name)]


def _copy_project(destination: Path) -> None:
    shutil.copy2(PYPROJECT, destination / "pyproject.toml")
    shutil.copy2(LOCKFILE, destination / "uv.lock")


def _write_minimal_project(destination: Path) -> None:
    destination.mkdir()
    (destination / "pyproject.toml").write_text(
        """[project]
name = "ci-lock-fixture"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = []
"""
    )


def _copy_minimal_project(source: Path, destination: Path) -> None:
    destination.mkdir()
    shutil.copy2(source / "pyproject.toml", destination / "pyproject.toml")
    shutil.copy2(source / "uv.lock", destination / "uv.lock")


def _locked_sync(
    uv: str, project: Path, *, extras: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    extra_arguments = [argument for extra in extras for argument in ("--extra", extra)]
    return _run_uv(
        uv,
        project,
        "sync",
        "--locked",
        "--offline",
        "--no-dev",
        "--no-install-project",
        *extra_arguments,
        *_locked_package_arguments(project / "uv.lock"),
    )


def test_ci_keeps_sync_and_uv_checks_locked() -> None:
    workflow = WORKFLOW.read_text()

    assert "uv sync --locked --extra cpu" in workflow
    uv_runs = re.findall(r"^\s*- run: (uv run[^\n]+)$", workflow, re.MULTILINE)
    # Every check CI runs through uv resolves from the lock with the CPU extra; the number
    # of checks is CI's own business (ADR-0035 added the slow-suite collection), so the test
    # does not pin it.
    assert uv_runs
    assert all(command.startswith("uv run --locked --extra cpu ") for command in uv_runs)


def test_pyproject_declares_pep621_metadata_and_mutually_exclusive_pytorch_extras() -> None:
    data = tomllib.loads(PYPROJECT.read_text())
    project = data["project"]

    assert project["version"] == "0.1.0"
    assert project.get("urls"), "project.urls must be non-empty"
    assert project.get("classifiers"), "project.classifiers must be non-empty"
    assert project.get("keywords"), "project.keywords must be non-empty"
    assert project.get("scripts", {}).get("wmdx") == "worldmodel_dx.cli:main"

    wheel_cfg = (
        data.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})
    )
    assert wheel_cfg.get("force-include", {}).get("configs") == "worldmodel_dx/_configs"

    optional = project.get("optional-dependencies", {})
    for extra_name in ("cpu", "cu126"):
        specs = optional.get(extra_name, [])
        assert any(s.startswith("torch") and not s.startswith("torchvision") for s in specs), (
            f"optional extra {extra_name!r} must declare torch"
        )
        assert any(s.startswith("torchvision") for s in specs), (
            f"optional extra {extra_name!r} must declare torchvision"
        )

    uv_cfg = data.get("tool", {}).get("uv", {})
    conflicts = uv_cfg.get("conflicts", [])
    assert any({"extra": "cpu"} in group and {"extra": "cu126"} in group for group in conflicts), (
        f"tool.uv.conflicts must declare cpu/cu126 mutual exclusion, got {conflicts!r}"
    )

    sources = uv_cfg.get("sources", {})
    for package_name in ("torch", "torchvision"):
        entries = sources.get(package_name)
        assert isinstance(entries, list), (
            f"tool.uv.sources.{package_name} must be a list of extra-keyed sources"
        )
        assert {
            "index": "pytorch-cpu",
            "extra": "cpu",
            "marker": "sys_platform == 'linux'",
        } in entries
        assert {
            "index": "pytorch-cu126",
            "extra": "cu126",
            "marker": "sys_platform == 'linux'",
        } in entries
        assert all("extra" in entry and "marker" in entry for entry in entries)

    indexes = {idx["name"]: idx for idx in uv_cfg.get("index", [])}
    assert indexes["pytorch-cpu"]["url"] == "https://download.pytorch.org/whl/cpu"
    assert indexes["pytorch-cpu"]["explicit"] is True
    assert indexes["pytorch-cu126"]["url"] == "https://download.pytorch.org/whl/cu126"
    assert indexes["pytorch-cu126"]["explicit"] is True


def test_ci_python_job_configures_headless_osmesa_for_mujoco() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    python_job = workflow["jobs"]["python"]

    assert python_job.get("env", {}).get("MUJOCO_GL") == "osmesa", (
        "the python CI job must set MUJOCO_GL=osmesa so dm_control renders without X11/GPU"
    )

    steps = python_job["steps"]
    osmesa_indices = [
        index
        for index, step in enumerate(steps)
        if "apt-get" in step.get("run", "") and "libosmesa6" in step.get("run", "")
    ]
    assert osmesa_indices, (
        "the python CI job must install libosmesa6 via apt-get for headless dm_control rendering"
    )

    pytest_indices = [index for index, step in enumerate(steps) if "pytest" in step.get("run", "")]
    assert pytest_indices
    assert osmesa_indices[0] < min(pytest_indices), (
        "libosmesa6 must be installed before any pytest step runs"
    )


def test_ci_splits_train_tests_and_fixture_disables_dataloader_workers() -> None:
    fixture = yaml.safe_load(FIXTURE_PRESET.read_text())
    assert fixture.get("num_workers") == 0, (
        "configs/train/preset/fixture.yaml must set num_workers: 0 to avoid worker forking in CI"
    )

    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["python"]["steps"]
    osmesa_index = next(
        index
        for index, step in enumerate(steps)
        if "apt-get" in step.get("run", "") and "libosmesa6" in step.get("run", "")
    )
    runs = [(index, step.get("run", "")) for index, step in enumerate(steps)]
    non_train_indices = [
        index
        for index, run in runs
        if re.search(r"\buv run --locked(?:\s+--extra\s+cpu)?\s+pytest\b", run)
        and '"not slow and not train"' in run
    ]
    train_indices = [
        index
        for index, run in runs
        if re.search(r"\buv run --locked(?:\s+--extra\s+cpu)?\s+pytest\b", run)
        and '"train and not slow"' in run
    ]

    assert non_train_indices, (
        'CI must run uv run --locked --extra cpu pytest -m "not slow and not train"'
    )
    assert train_indices, 'CI must run uv run --locked --extra cpu pytest -m "train and not slow"'
    assert osmesa_index < non_train_indices[0]
    assert osmesa_index < train_indices[0]


def test_locked_sync_accepts_current_repository_copy_without_mutation(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "the CI lock regression requires the installed uv executable"
    version = subprocess.run([uv, "--version"], capture_output=True, text=True, check=False)
    assert version.returncode == 0, version.stderr
    assert version.stdout.startswith("uv "), version.stdout

    for label, extras in (("default", ()), ("cpu", ("cpu",)), ("cu126", ("cu126",))):
        compatible = tmp_path / f"compatible-{label}"
        compatible.mkdir()
        _copy_project(compatible)
        compatible_before = _sha256(compatible / "uv.lock")
        compatible_result = _locked_sync(uv, compatible, extras=extras)
        compatible_after = _sha256(compatible / "uv.lock")
        assert compatible_result.returncode == 0, (
            f"{label}: {compatible_result.stdout}{compatible_result.stderr}"
        )
        assert compatible_after == compatible_before


def test_locked_sync_rejects_conflicting_cpu_and_cu126_extras(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "the CI lock regression requires the installed uv executable"

    conflicting = tmp_path / "conflicting"
    conflicting.mkdir()
    _copy_project(conflicting)
    before = _sha256(conflicting / "uv.lock")
    result = _locked_sync(uv, conflicting, extras=("cpu", "cu126"))
    after = _sha256(conflicting / "uv.lock")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "cpu" in output and "cu126" in output, output
    assert after == before


def test_locked_sync_rejects_stale_metadata_and_unlocked_control_updates_lock(
    tmp_path: Path,
) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "the CI lock regression requires the installed uv executable"

    seed = tmp_path / "minimal-seed"
    _write_minimal_project(seed)
    generated = _run_uv(uv, seed, "lock", "--offline")
    assert generated.returncode == 0, generated.stdout + generated.stderr

    locked = tmp_path / "minimal-locked"
    unlocked = tmp_path / "minimal-unlocked"
    _copy_minimal_project(seed, locked)
    _copy_minimal_project(seed, unlocked)
    for project in (locked, unlocked):
        pyproject = project / "pyproject.toml"
        text = pyproject.read_text()
        pyproject.write_text(text.replace('version = "0.1.0"', 'version = "0.2.0"', 1))

    locked_before = _sha256(locked / "uv.lock")
    locked_result = _run_uv(uv, locked, "sync", "--locked", "--offline", "--no-install-project")
    locked_after = _sha256(locked / "uv.lock")
    locked_output = locked_result.stdout + locked_result.stderr
    assert locked_result.returncode != 0, locked_output
    assert "The lockfile at `uv.lock` needs to be updated, but `--locked` was provided." in (
        locked_output
    )
    assert locked_after == locked_before

    unlocked_before = _sha256(unlocked / "uv.lock")
    unlocked_result = _run_uv(uv, unlocked, "sync", "--offline", "--no-install-project")
    unlocked_after = _sha256(unlocked / "uv.lock")
    assert unlocked_result.returncode == 0, unlocked_result.stdout + unlocked_result.stderr
    assert unlocked_after != unlocked_before
