"""Tests for `scripts/collect.py` and `configs/collect.yaml` (+ presets).

Covers `specs/data-contract/spec.md` ("Hydra collection CLI with mandatory reason and presets")
without invoking `hydra.main` directly (mirroring `tests/core/test_scripts.py`):

- Missing or blank `why:` fails before any world is constructed or file written.
- Invalid counts (`episodes < 3`, non-positive `max_episode_steps`, `num_envs`, `image_size`)
  fail before touching any world or filesystem.
- E2E `collect_from_config` with `collect/preset=synthetic_smoke` writes a valid Lance dataset,
  a verified `.manifest.json` (`env_id == "synthetic/PushWorld-v1"`, `n_episodes == 8`), and a
  `.collect.yaml` sidecar recording `why:`; the dataset loads cleanly through `resolve_data` and
  runs an instrument (`dummy/latent_norm`) end to end.
- `collect/preset=pusht_demo` keeps `why:` mandatory, composes to 20 episodes of `swm/PushT-v1`,
  and delegates the matching `RolloutSpec` to `collect_rollouts` through a fake world factory.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue

from worldmodel_dx.core.data.manifest import find_manifest, verify_manifest
from worldmodel_dx.core.runner.resolve import resolve_data
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_CONFIGS_DIR = _REPO_ROOT / "configs"


def _load_script(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


collect_script = _load_script(_SCRIPTS_DIR / "collect.py", "_worldmodel_dx_scripts_collect")


def _compose_collect(overrides: list[str]) -> Any:
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        return compose(config_name="collect", overrides=overrides)


def test_collect_rejects_missing_or_blank_why_before_touching_world(tmp_path: Path) -> None:
    world_called = False

    def fail_world(**kwargs: object) -> object:
        nonlocal world_called
        world_called = True
        raise AssertionError("world_factory must not run when why is missing or blank")

    cfg_missing = _compose_collect(["collect/preset=synthetic_smoke", f"output_dir={tmp_path}"])
    assert OmegaConf.is_missing(cfg_missing, "why")
    with pytest.raises(MissingMandatoryValue):
        collect_script.collect_from_config(cfg_missing, world_factory=fail_world)

    cfg_blank = _compose_collect(
        ["collect/preset=synthetic_smoke", f"output_dir={tmp_path}", "why=   "]
    )
    with pytest.raises(ValueError, match="why"):
        collect_script.collect_from_config(cfg_blank, world_factory=fail_world)

    assert not world_called
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "override,match",
    [
        ("episodes=2", "episodes"),
        ("episodes=0", "episodes"),
        ("max_episode_steps=0", "max_episode_steps"),
        ("num_envs=0", "num_envs"),
        ("image_size=0", "image_size"),
    ],
)
def test_collect_rejects_invalid_counts_before_touching_world(
    tmp_path: Path, override: str, match: str
) -> None:
    world_called = False

    def fail_world(**kwargs: object) -> object:
        nonlocal world_called
        world_called = True
        raise AssertionError("world_factory must not run on invalid counts")

    cfg = _compose_collect(
        [
            "collect/preset=synthetic_smoke",
            f"output_dir={tmp_path}",
            "why=validate counts",
            override,
        ]
    )
    with pytest.raises(ValueError, match=match):
        collect_script.collect_from_config(cfg, world_factory=fail_world)

    assert not world_called
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad_env_kwargs", [[], "", "not-a-dict", 123])
def test_collect_rejects_non_mapping_env_kwargs_before_touching_world(
    tmp_path: Path, bad_env_kwargs: object
) -> None:
    world_called = False

    def fail_world(**kwargs: object) -> object:
        nonlocal world_called
        world_called = True
        raise AssertionError("world_factory must not run on non-mapping env_kwargs")

    cfg = _compose_collect(
        [
            "collect/preset=synthetic_smoke",
            f"output_dir={tmp_path}",
            "why=validate env_kwargs",
        ]
    )
    cfg.env_kwargs = bad_env_kwargs
    with pytest.raises(ValueError, match="env_kwargs"):
        collect_script.collect_from_config(cfg, world_factory=fail_world)

    assert not world_called
    assert list(tmp_path.iterdir()) == []


def test_collect_synthetic_smoke_e2e_writes_manifest_and_runs_instrument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STABLEWM_HOME", str(tmp_path / "swm_home"))
    out_dir = tmp_path / "datasets"
    cfg = _compose_collect(
        [
            "collect/preset=synthetic_smoke",
            f"output_dir={out_dir}",
            "why=smoke collection",
        ]
    )

    output_path = collect_script.collect_from_config(cfg)

    assert output_path.exists()
    assert output_path.parent == out_dir.resolve()
    assert output_path.name == "synthetic_smoke_synthetic__PushWorld-v1.lance"

    manifest = find_manifest(output_path)
    assert manifest is not None
    assert manifest.env_id == "synthetic/PushWorld-v1"
    assert manifest.n_episodes == 8
    assert verify_manifest(output_path, manifest, n_episodes=8) == []

    sidecar = output_path.parent / f"{output_path.stem}.collect.yaml"
    assert sidecar.is_file()
    saved_cfg = yaml.safe_load(sidecar.read_text())
    assert saved_cfg["why"] == "smoke collection"
    assert saved_cfg["env_id"] == "synthetic/PushWorld-v1"
    assert saved_cfg["episodes"] == 8

    # Round-trip through resolve_data and execute an instrument end to end
    dataset, _spec = resolve_data(str(output_path))
    assert len(dataset) > 0
    sample = dataset[0]
    assert "pixels" in sample and "action" in sample and "state" in sample

    runs_root = tmp_path / "outputs"
    record = run_resolved(
        parse_run(
            {
                "kind": "instrument",
                "name": "collected-synthetic-smoke",
                "why": "verify collected dataset runs end to end",
                "instrument": "dummy/latent_norm",
                "model": "synthetic:perfect",
                "dataset": str(output_path),
                "budget": {"n_windows": 4, "n_episodes": 2, "horizons": [1, 2], "seeds": 1},
            }
        ),
        outputs_root=runs_root,
    )
    metrics = load_metrics(record.run_id, outputs_root=runs_root)
    assert "dummy/latent_norm" in metrics
    assert "mean_norm" in metrics["dummy/latent_norm"]


def test_collect_pusht_demo_preset_composes_and_delegates_to_collect_rollouts(
    tmp_path: Path,
) -> None:
    cfg_no_why = _compose_collect(["collect/preset=pusht_demo", f"output_dir={tmp_path}"])
    assert OmegaConf.is_missing(cfg_no_why, "why")

    cfg = _compose_collect(
        ["collect/preset=pusht_demo", f"output_dir={tmp_path}", "why=pusht demo"]
    )
    mapping = OmegaConf.to_container(cfg, resolve=True)
    assert mapping["env_id"] == "swm/PushT-v1"
    assert mapping["episodes"] == 20
    assert mapping["format"] == "lance"
    assert mapping["tag"] == "pusht_demo"
    assert mapping["why"] == "pusht demo"

    created_worlds: list[dict[str, Any]] = []

    class _FakeWorld:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.policy: object | None = None
            self.collect_args: dict[str, object] | None = None
            self.closed = False
            created_worlds.append({"world": self, "kwargs": kwargs})

        def set_policy(self, policy: object) -> None:
            self.policy = policy

        def collect(self, **kwargs: object) -> None:
            self.collect_args = kwargs

        def close(self) -> None:
            self.closed = True

    output_path = collect_script.collect_from_config(
        cfg,
        world_factory=lambda **kw: _FakeWorld(**kw),
        policy_factory=lambda seed: f"policy-{seed}",
    )

    assert output_path == tmp_path.resolve() / "pusht_demo_swm__PushT-v1.lance"
    assert len(created_worlds) == 1
    world = created_worlds[0]["world"]
    assert created_worlds[0]["kwargs"]["env_name"] == "swm/PushT-v1"
    assert created_worlds[0]["kwargs"]["num_envs"] == 1
    assert world.policy == "policy-0"
    assert world.collect_args["episodes"] == 20
    assert world.collect_args["seed"] == 0
    assert world.closed is True
