"""E2E and known-answer tests for the top-level `worldmodel_dx` public Python API and
`worldmodel_dx.protocols` facade.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

import worldmodel_dx
from worldmodel_dx.core.env import protocol as core_env_protocol
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model import protocol as core_model_protocol
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.core.runner.run import load_metrics
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.model import SyntheticModel

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYPROJECT = _REPO_ROOT / "pyproject.toml"

_EXPECTED_EXPORTS = frozenset(
    {
        "__version__",
        "run",
        "parse_run",
        "render_report",
        "query_runs",
        "find_run",
        "protocols",
    }
)


def _dummy_instrument_mapping(why: str) -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": "public_api_smoke",
        "why": why,
        "instrument": "dummy/latent_norm",
        "model": "synthetic:perfect",
        "dataset": "synthetic",
        "budget": {
            "n_windows": 4,
            "n_episodes": 1,
            "horizons": [1, 2],
            "seeds": 1,
        },
    }


def test_version_matches_pyproject_toml() -> None:
    pyproject_version = tomllib.loads(_PYPROJECT.read_text())["project"]["version"]
    assert pyproject_version == "0.1.0"
    assert worldmodel_dx.__version__ == pyproject_version


def test_public_api_exports_all_expected_symbols() -> None:
    exported = set(getattr(worldmodel_dx, "__all__", ()))
    assert _EXPECTED_EXPORTS <= exported
    for name in _EXPECTED_EXPORTS:
        assert hasattr(worldmodel_dx, name), f"worldmodel_dx is missing export {name!r}"


def test_import_worldmodel_dx_stays_lightweight() -> None:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    src_path = str(_REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path

    probe = (
        "import sys, worldmodel_dx; "
        "assert worldmodel_dx.__version__ == '0.1.0'; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'hydra' not in sys.modules, 'hydra eagerly imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_top_level_run_query_find_and_render_report_end_to_end(tmp_path: Path) -> None:
    mapping = _dummy_instrument_mapping("top-level mapping run")
    parsed_spec = worldmodel_dx.parse_run(_dummy_instrument_mapping("top-level parsed run"))

    record_from_mapping = worldmodel_dx.run(mapping, outputs_root=tmp_path)
    record_from_spec = worldmodel_dx.run(parsed_spec, outputs_root=tmp_path)

    assert record_from_mapping.kind is RunKind.INSTRUMENT
    assert record_from_spec.kind is RunKind.INSTRUMENT

    metrics_mapping = load_metrics(record_from_mapping.run_id, outputs_root=tmp_path)
    metrics_spec = load_metrics(record_from_spec.run_id, outputs_root=tmp_path)
    assert metrics_mapping["dummy/latent_norm"]["mean_norm"] == pytest.approx(
        metrics_spec["dummy/latent_norm"]["mean_norm"]
    )

    found = worldmodel_dx.find_run(tmp_path, record_from_mapping.run_id)
    assert found is not None
    assert found.run_id == record_from_mapping.run_id
    assert found.why == "top-level mapping run"

    queried_ids = {r.run_id for r in worldmodel_dx.query_runs(tmp_path, kind=RunKind.INSTRUMENT)}
    assert {record_from_mapping.run_id, record_from_spec.run_id} <= queried_ids

    markdown = worldmodel_dx.render_report(record_from_mapping.run_id, tmp_path)
    assert record_from_mapping.run_id in markdown
    assert "dummy/latent_norm" in markdown
    assert "top-level mapping run" in markdown


def test_protocols_facade_matches_core_capability_protocols() -> None:
    from worldmodel_dx import protocols

    assert protocols.Encodes is core_model_protocol.Encodes
    assert protocols.Predicts is core_model_protocol.Predicts
    assert protocols.RollsOut is core_model_protocol.RollsOut
    assert protocols.Decodes is core_model_protocol.Decodes
    assert protocols.Costable is core_model_protocol.Costable
    assert protocols.Hookable is core_model_protocol.Hookable
    assert protocols.Site is core_model_protocol.Site
    assert protocols.ModelDeclaration is core_model_protocol.ModelDeclaration
    assert protocols.model_capabilities_of is core_model_protocol.capabilities_of

    assert protocols.EnvAdapter is core_env_protocol.EnvAdapter
    assert protocols.GoalCriterion is core_env_protocol.GoalCriterion
    assert protocols.Simulates is core_env_protocol.Simulates
    assert protocols.RendersState is core_env_protocol.RendersState
    assert protocols.Symmetric is core_env_protocol.Symmetric
    assert protocols.OraclePolicy is core_env_protocol.OraclePolicy
    assert protocols.env_capabilities_of is core_env_protocol.capabilities_of

    cfg = SyntheticConfig()
    model = SyntheticModelAdapter(SyntheticModel.from_preset("perfect", cfg, seed=0))
    assert isinstance(model, protocols.Encodes)
    assert isinstance(model, protocols.Predicts)
    assert isinstance(model, protocols.RollsOut)
    assert isinstance(model, protocols.Costable)
    assert {"Encodes", "Predicts", "RollsOut", "Costable"} <= protocols.model_capabilities_of(model)

    world = SyntheticWorldAdapter(cfg)
    assert isinstance(world, protocols.EnvAdapter)
    assert isinstance(world, protocols.GoalCriterion)
    assert isinstance(world, protocols.Simulates)
    assert isinstance(world, protocols.RendersState)
    assert isinstance(world, protocols.Symmetric)
    assert isinstance(world, protocols.OraclePolicy)
    assert {
        "GoalCriterion",
        "Simulates",
        "RendersState",
        "Symmetric",
        "OraclePolicy",
    } <= protocols.env_capabilities_of(world)
