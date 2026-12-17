"""Tests for `extract-levjepa-plugin` (`specs/backbone-adapter/spec.md`).

Covers entry-point plugin discovery (`worldmodel_dx.backbone_skeletons` and
`worldmodel_dx.backbone_configs`), config search precedence, collision and invalid-type
rejections, unknown-skeleton preflight failures, and (added in Task 2.1) the pure-MIT core
invariant and actionable missing-LeVJEPA guidance.
"""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import nn

from worldmodel_dx.core.model.backbones import (
    CONFIG_ENTRY_POINT_GROUP,
    SKELETON_ENTRY_POINT_GROUP,
    SKELETONS,
    BackboneAdapter,
    Role,
    Skeleton,
    available_recipes,
    available_skeletons,
    get_skeleton,
    load_recipe,
    static_site_map,
)
from worldmodel_dx.core.model.sites import capture_sites
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run


@dataclass(frozen=True)
class _FakeEntryPoint:
    """Minimal `importlib.metadata.EntryPoint` stand-in for deterministic tests."""

    name: str
    value: str
    group: str
    target: Any

    def load(self) -> Any:
        return self.target


def _install_fake_entry_points(
    monkeypatch: pytest.MonkeyPatch,
    *,
    skeletons: list[_FakeEntryPoint] | None = None,
    configs: list[_FakeEntryPoint] | None = None,
) -> None:
    by_group: dict[str, list[_FakeEntryPoint]] = {
        SKELETON_ENTRY_POINT_GROUP: list(skeletons or ()),
        CONFIG_ENTRY_POINT_GROUP: list(configs or ()),
    }

    def _fake_entry_points(*, group: str | None = None) -> Any:
        if group is not None:
            return tuple(by_group.get(group, ()))
        return tuple(ep for eps in by_group.values() for ep in eps)

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)


# ---------------------------------------------------------------------------
# Synthetic MIT plugin skeleton for E2E verification
# ---------------------------------------------------------------------------


class _SyntheticBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        x = x + self.mlp(self.norm2(x))
        return x


class _SyntheticPluginEncoder(nn.Module):
    def __init__(self, *, image_size: int, patch_size: int, hidden_size: int, depth: int) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed = nn.Linear(3 * patch_size * patch_size, hidden_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.blocks = nn.ModuleList([_SyntheticBlock(hidden_size) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        b, c, h, w = pixels.shape
        p = self.patch_size
        patches = pixels.unfold(2, p, p).unfold(3, p, p)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, c * p * p)
        tokens = self.embed(patches)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def _synthetic_plugin_skeleton() -> Skeleton:
    return Skeleton(
        build=lambda cfg: _SyntheticPluginEncoder(
            image_size=cfg["image_size"],
            patch_size=cfg["patch_size"],
            hidden_size=cfg["hidden_size"],
            depth=cfg["depth"],
        ),
        forward=lambda mod, x: mod(x),
        tokens=lambda cfg: (1, True),
        n_blocks=lambda cfg: cfg["depth"],
        block_roles={
            "resid_post": Role("{root}.blocks.{i}"),
            "attn_out": Role("{root}.blocks.{i}.attn"),
            "mlp_out": Role("{root}.blocks.{i}.mlp"),
            "resid_mid": Role(
                "{root}.blocks.{i}.norm2",
                read="input",
                steer_via="encoder.blocks.{i}.attn_out",
            ),
        },
        fixed_roles={
            "embed": Role("{root}.blocks.0", read="input"),
            "norm": Role("{root}.norm"),
        },
        accepts_size=lambda cfg, size: (
            None
            if size == cfg["image_size"]
            else f"input.size must equal architecture.config.image_size ({cfg['image_size']}), "
            f"got {size}"
        ),
    )


def _write_yaml(directory: Path, name: str, payload: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


def _plugin_recipe_payload(
    *,
    name: str = "plugin_tiny",
    skeleton: str = "synthetic_plugin",
    depth: int = 2,
    hidden_size: int = 16,
) -> dict[str, Any]:
    return {
        "name": name,
        "architecture": {
            "skeleton": skeleton,
            "config": {
                "image_size": 32,
                "patch_size": 16,
                "hidden_size": hidden_size,
                "depth": depth,
            },
        },
        "tokens": {"prefix": 1, "cls": True},
        "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "encode": {"pool": "cls"},
    }


# ---------------------------------------------------------------------------
# Entry-point plugin discovery (end-to-end + known-answer)
# ---------------------------------------------------------------------------


def test_synthetic_plugin_skeleton_and_config_dir_work_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 'Synthetic plugin skeleton and config directory resolve end to end':
    a plugin registered via `worldmodel_dx.backbone_skeletons` and
    `worldmodel_dx.backbone_configs` resolves through `load_recipe`, `static_site_map`,
    `BackboneAdapter`, `resolve_model`, and `run_resolved`."""
    plugin_configs = tmp_path / "plugin_configs"
    _write_yaml(plugin_configs, "plugin_tiny", _plugin_recipe_payload())
    skeleton = _synthetic_plugin_skeleton()

    _install_fake_entry_points(
        monkeypatch,
        skeletons=[
            _FakeEntryPoint(
                name="synthetic_plugin",
                value="fake_pkg.skeleton:SYNTHETIC_PLUGIN",
                group=SKELETON_ENTRY_POINT_GROUP,
                target=skeleton,
            )
        ],
        configs=[
            _FakeEntryPoint(
                name="synthetic_plugin",
                value="fake_pkg.configs:backbone_configs_dir",
                group=CONFIG_ENTRY_POINT_GROUP,
                target=lambda: plugin_configs,
            )
        ],
    )

    assert "synthetic_plugin" in available_skeletons()
    assert "plugin_tiny" in available_recipes()
    assert get_skeleton("synthetic_plugin") is skeleton

    recipe = load_recipe("plugin_tiny")
    assert recipe.architecture.skeleton == "synthetic_plugin"

    site_map = static_site_map("random:0@backbone:plugin_tiny")
    assert site_map is not None

    model, identity, scaler = resolve_model("random:0@backbone:plugin_tiny", outputs_root=tmp_path)
    assert isinstance(model, BackboneAdapter)
    assert scaler == "identity"
    assert identity["recipe"]["name"] == "plugin_tiny"
    assert site_map == model.sites()

    pixels = torch.randint(0, 256, (2, 3, 3, 32, 32), dtype=torch.uint8)
    with capture_sites(model, ["encoder.blocks.0.resid_post", "encoder.norm"]) as acts:
        latents = model.encode(pixels)
    assert latents.shape == (2, 3, 16)
    assert torch.allclose(latents.reshape(-1, 16), acts["encoder.norm"][:, 0, :], atol=1e-5)

    # End-to-end through the runner (`dummy/latent_norm`).
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "plugin_e2e_smoke",
            "why": "verify synthetic backbone plugin works end to end through the runner",
            "instrument": "dummy/latent_norm",
            "model": "random:0@backbone:plugin_tiny",
            "dataset": "synthetic",
        }
    )
    record = run_resolved(spec, outputs_root=tmp_path / "outputs")
    metrics = load_metrics(record.run_id, outputs_root=tmp_path / "outputs")
    assert "dummy/latent_norm" in metrics
    assert "skipped" not in metrics["dummy/latent_norm"]


def test_config_search_precedence_favors_explicit_root_and_builtins_over_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 'Config search precedence favors explicit root and built-ins over plugins':
    `configs_root` > built-in `configs/backbone/` > plugin directories."""
    plugin_configs = tmp_path / "plugin_configs"
    # Plugin attempts to ship its own `vit_tiny.yaml` with different pooling.
    _write_yaml(
        plugin_configs,
        "vit_tiny",
        {
            "name": "vit_tiny",
            "architecture": {
                "skeleton": "hf_vit",
                "config": {
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "intermediate_size": 64,
                    "image_size": 32,
                    "patch_size": 8,
                    "num_channels": 3,
                },
            },
            "tokens": {"prefix": 1, "cls": True},
            "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
            "encode": {"pool": "mean_patches"},
        },
    )
    _install_fake_entry_points(
        monkeypatch,
        configs=[
            _FakeEntryPoint(
                name="override_attempt",
                value="fake_pkg.configs:backbone_configs_dir",
                group=CONFIG_ENTRY_POINT_GROUP,
                target=lambda: plugin_configs,
            )
        ],
    )

    # Built-in `configs/backbone/vit_tiny.yaml` (pool: cls) wins over plugin (pool: mean_patches).
    builtin_recipe = load_recipe("vit_tiny")
    assert builtin_recipe.encode.pool == "cls"

    # Explicit `configs_root` wins over built-in `configs/backbone/`.
    explicit_root = tmp_path / "explicit"
    _write_yaml(
        explicit_root / "backbone",
        "vit_tiny",
        {
            **builtin_recipe.model_dump(mode="json", exclude_none=True),
            "encode": {"pool": "mean_patches"},
        },
    )
    explicit_recipe = load_recipe("vit_tiny", configs_root=explicit_root)
    assert explicit_recipe.encode.pool == "mean_patches"


def test_plugin_cannot_shadow_builtin_skeleton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 'Plugin cannot shadow a built-in skeleton'."""
    _install_fake_entry_points(
        monkeypatch,
        skeletons=[
            _FakeEntryPoint(
                name="hf_vit",
                value="evil_pkg.skeleton:FAKE_VIT",
                group=SKELETON_ENTRY_POINT_GROUP,
                target=_synthetic_plugin_skeleton(),
            )
        ],
    )

    with pytest.raises(ValueError, match="hf_vit") as exc_info:
        get_skeleton("hf_vit")
    assert "evil_pkg.skeleton:FAKE_VIT" in str(exc_info.value)


def test_duplicate_plugin_skeleton_registration_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 'Duplicate plugin registrations are rejected' (skeletons)."""
    skeleton = _synthetic_plugin_skeleton()
    _install_fake_entry_points(
        monkeypatch,
        skeletons=[
            _FakeEntryPoint(
                name="dup_skel",
                value="pkg_a.skeleton:SKEL",
                group=SKELETON_ENTRY_POINT_GROUP,
                target=skeleton,
            ),
            _FakeEntryPoint(
                name="dup_skel",
                value="pkg_b.skeleton:SKEL",
                group=SKELETON_ENTRY_POINT_GROUP,
                target=skeleton,
            ),
        ],
    )

    with pytest.raises(ValueError, match="dup_skel") as exc_info:
        get_skeleton("dup_skel")
    msg = str(exc_info.value)
    assert "pkg_a.skeleton:SKEL" in msg
    assert "pkg_b.skeleton:SKEL" in msg


def test_duplicate_plugin_recipe_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 'Duplicate plugin registrations are rejected' (configs)."""
    dir_a = tmp_path / "plugin_a"
    dir_b = tmp_path / "plugin_b"
    payload = _plugin_recipe_payload(name="shared_recipe", skeleton="hf_vit")
    _write_yaml(dir_a, "shared_recipe", payload)
    _write_yaml(dir_b, "shared_recipe", payload)

    _install_fake_entry_points(
        monkeypatch,
        configs=[
            _FakeEntryPoint(
                name="plugin_a",
                value="pkg_a.configs:dir_a",
                group=CONFIG_ENTRY_POINT_GROUP,
                target=lambda: dir_a,
            ),
            _FakeEntryPoint(
                name="plugin_b",
                value="pkg_b.configs:dir_b",
                group=CONFIG_ENTRY_POINT_GROUP,
                target=lambda: dir_b,
            ),
        ],
    )

    with pytest.raises(ValueError, match="shared_recipe") as exc_info:
        load_recipe("shared_recipe")
    msg = str(exc_info.value)
    assert "plugin_a" in msg
    assert "plugin_b" in msg


def test_invalid_plugin_skeleton_type_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 'Invalid plugin entry point type is rejected' (skeleton)."""
    _install_fake_entry_points(
        monkeypatch,
        skeletons=[
            _FakeEntryPoint(
                name="bad_skel",
                value="bad_pkg.skeleton:NOT_A_SKELETON",
                group=SKELETON_ENTRY_POINT_GROUP,
                target="not a skeleton",
            )
        ],
    )

    with pytest.raises(TypeError, match="bad_skel") as exc_info:
        get_skeleton("bad_skel")
    assert "bad_pkg.skeleton:NOT_A_SKELETON" in str(exc_info.value)


def test_invalid_plugin_config_provider_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 'Invalid plugin entry point type is rejected' (configs)."""
    _install_fake_entry_points(
        monkeypatch,
        configs=[
            _FakeEntryPoint(
                name="bad_cfg_noncallable",
                value="bad_pkg.configs:NOT_CALLABLE",
                group=CONFIG_ENTRY_POINT_GROUP,
                target=123,
            )
        ],
    )
    with pytest.raises(TypeError, match="bad_cfg_noncallable"):
        available_recipes()

    missing_dir = tmp_path / "does_not_exist"
    _install_fake_entry_points(
        monkeypatch,
        configs=[
            _FakeEntryPoint(
                name="bad_cfg_missing_dir",
                value="bad_pkg.configs:MISSING",
                group=CONFIG_ENTRY_POINT_GROUP,
                target=lambda: missing_dir,
            )
        ],
    )
    with pytest.raises(ValueError, match="bad_cfg_missing_dir"):
        available_recipes()


def test_unknown_skeleton_fails_at_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 'Requesting an unknown skeleton fails at preflight'."""
    _install_fake_entry_points(monkeypatch)
    configs_root = tmp_path / "configs"
    _write_yaml(
        configs_root / "backbone",
        "bad_skel_recipe",
        _plugin_recipe_payload(name="bad_skel_recipe", skeleton="does_not_exist"),
    )
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(configs_root))

    with pytest.raises(ValueError, match="does_not_exist") as exc_info:
        static_site_map("backbone:bad_skel_recipe", configs_root=configs_root)
    for builtin_name in ("hf_vit", "hf_dinov2", "hf_vjepa2"):
        assert builtin_name in str(exc_info.value)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unknown_skeleton_preflight",
            "why": "verify unknown skeleton fails at preflight before any model loads",
            "instrument": "dummy/latent_norm",
            "model": "random:0@backbone:bad_skel_recipe",
            "dataset": "synthetic",
        }
    )
    with pytest.raises(ValueError, match="does_not_exist"):
        run_resolved(spec, outputs_root=tmp_path / "outputs")


def test_builtin_skeletons_dict_keeps_core_mit_keys() -> None:
    """Built-in `SKELETONS` exposes only the core MIT skeletons (`hf_vit`, `hf_dinov2`,
    `hf_vjepa2`), never `levjepa`."""
    assert set(SKELETONS) == {"hf_vit", "hf_dinov2", "hf_vjepa2"}


# ---------------------------------------------------------------------------
# Pure-MIT core invariant and actionable missing-LeVJEPA guidance (Task 2.1)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_core_source_tree_and_root_license_have_no_cc_by_nc_or_levjepa_vendored_files() -> None:
    """Scenario 'Core source tree and root license carry no CC BY-NC files or exceptions':
    no `vendored/levjepa` files or `levjepa` recipes exist in core `src/worldmodel_dx/` or
    `configs/backbone/`, and root `LICENSE` is pure MIT."""
    src_root = _REPO_ROOT / "src" / "worldmodel_dx"
    levjepa_src_paths = [
        path.relative_to(_REPO_ROOT).as_posix()
        for path in src_root.rglob("*")
        if "levjepa" in path.name.lower()
    ]
    assert levjepa_src_paths == [], (
        f"found LeVJEPA files inside core src/worldmodel_dx/: {levjepa_src_paths}"
    )

    backbone_cfg_dir = _REPO_ROOT / "configs" / "backbone"
    levjepa_cfg_paths = [
        path.relative_to(_REPO_ROOT).as_posix()
        for path in backbone_cfg_dir.glob("*")
        if "levjepa" in path.name.lower()
    ]
    assert levjepa_cfg_paths == [], (
        f"found LeVJEPA recipes inside core configs/backbone/: {levjepa_cfg_paths}"
    )

    root_license = (_REPO_ROOT / "LICENSE").read_text()
    assert "MIT License" in root_license
    assert "CC BY-NC" not in root_license
    assert "vendored/levjepa" not in root_license


def test_requesting_levjepa_without_companion_package_fails_with_install_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 'Requesting LeVJEPA without the companion package fails with install guidance':
    preflight (`static_site_map`, `run_resolved`), `resolve_model`, and `load_recipe` on a
    recipe naming skeleton `levjepa` all fail naming `worldmodel-dx-levjepa` and `CC BY-NC 4.0`."""
    _install_fake_entry_points(monkeypatch)

    with pytest.raises(FileNotFoundError, match="worldmodel-dx-levjepa") as exc_static:
        static_site_map("backbone:levjepa_videomix_large")
    assert "CC BY-NC 4.0" in str(exc_static.value)

    with pytest.raises(ValueError, match="worldmodel-dx-levjepa") as exc_resolve:
        resolve_model("backbone:levjepa_videomix_large", outputs_root=tmp_path)
    assert "CC BY-NC 4.0" in str(exc_resolve.value)

    configs_root = tmp_path / "configs"
    _write_yaml(
        configs_root / "backbone",
        "custom_levjepa",
        _plugin_recipe_payload(name="custom_levjepa", skeleton="levjepa"),
    )
    with pytest.raises(ValueError, match="worldmodel-dx-levjepa") as exc_skel:
        load_recipe("custom_levjepa", configs_root=configs_root)
    assert "CC BY-NC 4.0" in str(exc_skel.value)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "missing_levjepa_preflight",
            "why": "verify missing LeVJEPA plugin fails cleanly at preflight",
            "instrument": "dummy/latent_norm",
            "model": "random:0@backbone:levjepa_videomix_large",
            "dataset": "synthetic",
        }
    )
    with pytest.raises(FileNotFoundError, match="worldmodel-dx-levjepa") as exc_run:
        run_resolved(spec, outputs_root=tmp_path / "outputs")
    assert "CC BY-NC 4.0" in str(exc_run.value)
