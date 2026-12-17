"""Backbone recipes (backbone-adapter design.md decision 1): a declarative YAML description of
a vision-backbone architecture, its weights (if any), how it tokenizes pixels, and how it pools
patch tokens into one latent per frame -- validated (`extra="forbid"` pydantic models) before
any model is built, so an unknown key, a pooling choice with no CLS token, or a token
declaration the skeleton's own architecture cannot produce fails naming the offending field
(spec.md "Recipes are validated before any model is built"), not silently on the first forward
pass.
"""

from __future__ import annotations

import importlib.metadata
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

#: `weights.hub.revision` must be a full commit hash (dinov2-backbone design.md decision 1):
#: a branch or tag name can move to other bytes, so only a fixed 40-character hex commit is
#: accepted -- refused here, before anything is fetched (spec.md "Branch name refused").
_HUB_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class Architecture(BaseModel):
    """`skeleton` names an entry of `skeletons.SKELETONS`; `config` is passed to that
    skeleton's `build` and `tokens` as-is (for `hf_vit`, the keyword arguments of
    `transformers.ViTConfig`)."""

    model_config = ConfigDict(extra="forbid")

    skeleton: str
    config: dict


class HubWeights(BaseModel):
    """`weights.hub` (dinov2-backbone design.md decision 1): `repo` is a Hugging Face Hub
    repository id, `revision` a commit at which its weights are pinned. `resolve.py` fetches
    only `config.json` and `*.safetensors` for this exact `repo`/`revision` and treats the
    result as a `local` directory."""

    model_config = ConfigDict(extra="forbid")

    repo: str
    revision: str

    @model_validator(mode="after")
    def _revision_is_a_full_commit_hash(self) -> HubWeights:
        if not _HUB_REVISION_RE.match(self.revision):
            raise ValueError(
                "weights.hub.revision must be a 40-character hexadecimal commit hash, "
                f"got {self.revision!r} (a branch or tag name can move to other bytes)"
            )
        return self


class Weights(BaseModel):
    """`local` is a directory `from_pretrained` can load, `hub` a Hugging Face Hub repository
    at a fixed revision (dinov2-backbone design.md decision 1) -- both are `resolve.py`
    concerns (tasks 4.1 and 1.1). Exactly one of the two is declared. `None` on
    `BackboneRecipe.weights` means the recipe has no weights to load."""

    model_config = ConfigDict(extra="forbid")

    local: str | None = None
    hub: HubWeights | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> Weights:
        if (self.local is None) == (self.hub is None):
            raise ValueError("weights must declare exactly one of 'local' or 'hub'")
        return self


class Tokens(BaseModel):
    """The token layout the recipe declares -- checked against what its skeleton's
    architecture actually produces (`load_recipe`, spec.md "Declared tokens disagree with the
    architecture")."""

    model_config = ConfigDict(extra="forbid")

    prefix: int
    cls: bool


class InputSpec(BaseModel):
    """`size` is the square side `BackboneAdapter.encode` resizes pixels to; `mean`/`std`
    normalize per channel; `interpolation` (dinov2-backbone design.md decision 4) selects
    `BackboneAdapter.encode`'s resize mode. Whether a given `size` is one its skeleton's
    architecture can take is `Skeleton.accepts_size`'s own concern (`load_recipe`), not
    checked here -- `hf_vit` still requires `size == image_size`, `hf_dinov2` only that `size`
    is divisible by `patch_size`."""

    model_config = ConfigDict(extra="forbid")

    size: int
    mean: list[float]
    std: list[float]
    interpolation: Literal["bilinear", "bicubic"] = "bilinear"


class Encode(BaseModel):
    """`pool` selects `BackboneAdapter.encode`'s pooling: `"cls"` reads the final norm's token
    0; `"mean_patches"` averages its tokens from `tokens.prefix` onward."""

    model_config = ConfigDict(extra="forbid")

    pool: Literal["cls", "mean_patches"]


class BackboneRecipe(BaseModel):
    """A validated backbone recipe (design.md decision 1). `extra="forbid"` on every nested
    model rejects an unknown key anywhere in the YAML, naming it in the `ValidationError`."""

    model_config = ConfigDict(extra="forbid")

    name: str
    architecture: Architecture
    weights: Weights | None = None
    tokens: Tokens
    input: InputSpec
    encode: Encode

    @model_validator(mode="after")
    def _pool_needs_cls(self) -> BackboneRecipe:
        if self.encode.pool == "cls" and not self.tokens.cls:
            raise ValueError(
                "encode.pool='cls' requires tokens.cls=true (no CLS token is declared)"
            )
        return self


#: Entry-point group for external backbone recipe directories (each entry point loads a
#: zero-argument callable returning a `Path` directory of `<name>.yaml` recipes).
CONFIG_ENTRY_POINT_GROUP = "worldmodel_dx.backbone_configs"

#: Actionable install guidance for known optional plugin recipes (pure MIT text).
_OPTIONAL_RECIPE_HINTS: Mapping[str, str] = {
    "levjepa_videomix_large": (
        "recipe 'levjepa_videomix_large' is provided by the optional CC BY-NC 4.0 companion "
        "package 'worldmodel-dx-levjepa' (packages/worldmodel-dx-levjepa/); install it "
        "explicitly for non-commercial use"
    ),
}


def _default_configs_root() -> Path:
    """The repository's own `configs/` (design.md decision 1) -- five parents up from
    `.../src/worldmodel_dx/core/model/backbones/recipe.py`."""
    return Path(__file__).resolve().parents[5] / "configs"


def plugin_config_dirs() -> list[tuple[str, Path]]:
    """Return `(entry_point_name, directory)` pairs from `worldmodel_dx.backbone_configs`."""
    dirs: list[tuple[str, Path]] = []
    entries = sorted(
        importlib.metadata.entry_points(group=CONFIG_ENTRY_POINT_GROUP),
        key=lambda ep: (ep.name, ep.value),
    )
    for ep in entries:
        provider = ep.load()
        if not callable(provider):
            raise TypeError(
                f"backbone configs entry point {ep.name!r} ({ep.value}) must load a callable "
                f"returning a Path directory, got {type(provider).__name__}"
            )
        directory = provider()
        if not isinstance(directory, Path) or not directory.is_dir():
            raise ValueError(
                f"backbone configs entry point {ep.name!r} ({ep.value}) must return an existing "
                f"Path directory, got {directory!r}"
            )
        dirs.append((ep.name, directory))
    return dirs


def available_recipes(*, configs_root: str | Path | None = None) -> list[str]:
    """Sorted backbone recipe names visible across explicit `configs_root`, built-in
    `configs/backbone/`, and `worldmodel_dx.backbone_configs` plugin directories."""
    names: set[str] = set()
    search_dirs: list[Path] = []
    if configs_root is not None:
        search_dirs.append(Path(configs_root) / "backbone")
    search_dirs.append(_default_configs_root() / "backbone")
    search_dirs.extend(directory for _ep_name, directory in plugin_config_dirs())
    for directory in search_dirs:
        if directory.is_dir():
            names.update(path.stem for path in directory.glob("*.yaml"))
    return sorted(names)


def _locate_recipe_path(name: str, *, configs_root: str | Path | None) -> Path:
    """Locate `<name>.yaml` in precedence order: explicit `configs_root`, built-in
    `configs/backbone/`, then `worldmodel_dx.backbone_configs` plugin directories."""
    if configs_root is not None:
        explicit = Path(configs_root) / "backbone" / f"{name}.yaml"
        if explicit.is_file():
            return explicit
    builtin = _default_configs_root() / "backbone" / f"{name}.yaml"
    if builtin.is_file():
        return builtin

    matches: list[tuple[str, Path]] = []
    for ep_name, directory in plugin_config_dirs():
        candidate = directory / f"{name}.yaml"
        if candidate.is_file():
            matches.append((ep_name, candidate))
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        providers = [ep_name for ep_name, _ in matches]
        raise ValueError(
            f"duplicate backbone recipe {name!r} provided by multiple plugins: {providers}"
        )

    available = available_recipes(configs_root=configs_root)
    hint = _OPTIONAL_RECIPE_HINTS.get(name)
    detail = f"; {hint}" if hint else ""
    raise FileNotFoundError(f"unknown backbone recipe {name!r}; available: {available}{detail}")


def load_recipe(name: str, *, configs_root: str | Path | None = None) -> BackboneRecipe:
    """Load and validate `<name>.yaml`, searching explicit `configs_root` first, then built-in
    `configs/backbone/`, then `worldmodel_dx.backbone_configs` plugin directories.

    Raises:
        FileNotFoundError: no recipe named `name` exists in any search directory.
        pydantic.ValidationError: an unknown key, or `encode.pool="cls"` without a CLS token
            (`BackboneRecipe._pool_needs_cls`).
        ValueError: an unknown or colliding `architecture.skeleton`, colliding plugin recipes,
            or a declared `tokens`/`input.size` that disagrees with the skeleton.
    """
    # Imported here, not at module scope: `skeletons.py` never needs `recipe.py`, but keeping
    # the registry lookup local avoids the two modules having to agree on import order.
    from worldmodel_dx.core.model.backbones.skeletons import get_skeleton

    path = _locate_recipe_path(name, configs_root=configs_root)
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    recipe = BackboneRecipe.model_validate(raw)

    skeleton = get_skeleton(recipe.architecture.skeleton)
    expected_prefix, expected_cls = skeleton.tokens(recipe.architecture.config)
    if (recipe.tokens.prefix, recipe.tokens.cls) != (expected_prefix, expected_cls):
        raise ValueError(
            f"recipe {name!r} declares tokens (prefix={recipe.tokens.prefix}, "
            f"cls={recipe.tokens.cls}) but architecture.skeleton "
            f"{recipe.architecture.skeleton!r} produces "
            f"(prefix={expected_prefix}, cls={expected_cls})"
        )
    size_violation = skeleton.accepts_size(recipe.architecture.config, recipe.input.size)
    if size_violation is not None:
        raise ValueError(
            f"recipe {name!r} declares input.size={recipe.input.size}, which "
            f"architecture.skeleton {recipe.architecture.skeleton!r} does not accept: "
            f"{size_violation}"
        )
    return recipe
