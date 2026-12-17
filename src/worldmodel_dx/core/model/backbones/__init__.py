"""`core/model/backbones/`: wraps declarative vision backbones -- a YAML `BackboneRecipe`
(`recipe.py`) built by a code `Skeleton` (`skeletons.py`) -- into `BackboneAdapter`
(`adapter.py`), which implements the model protocol's `Encodes` and `Hookable` (design.md
decision 1). `static_site_map` derives a backbone's site map from its recipe alone, without
building a model or reading weights (design.md decision 6), so `core/runner/preflight.py`
(task 5.2) can validate requested sites before any model loads.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from worldmodel_dx.core.model.backbones.adapter import ROOT, BackboneAdapter
from worldmodel_dx.core.model.backbones.recipe import (
    CONFIG_ENTRY_POINT_GROUP,
    BackboneRecipe,
    available_recipes,
    load_recipe,
    plugin_config_dirs,
)
from worldmodel_dx.core.model.backbones.skeletons import (
    SKELETON_ENTRY_POINT_GROUP,
    SKELETONS,
    Role,
    Skeleton,
    available_skeletons,
    get_skeleton,
)
from worldmodel_dx.core.model.protocol import Site

__all__ = [
    "CONFIG_ENTRY_POINT_GROUP",
    "SKELETON_ENTRY_POINT_GROUP",
    "SKELETONS",
    "BackboneAdapter",
    "BackboneRecipe",
    "Role",
    "Skeleton",
    "available_recipes",
    "available_skeletons",
    "get_skeleton",
    "load_recipe",
    "plugin_config_dirs",
    "static_backbone_modes",
    "static_backbone_recipe",
    "static_site_map",
]


def _backbone_name(model_ref: str) -> str | None:
    """The recipe name a `backbone:<name>` or `random:<seed>@backbone:<name>` reference names,
    or `None` for any other reference (e.g. `run:<id>`, `synthetic:<preset>`)."""
    if model_ref.startswith("backbone:"):
        return model_ref.removeprefix("backbone:")
    if model_ref.startswith("random:") and "@backbone:" in model_ref:
        return model_ref.split("@backbone:", 1)[1]
    return None


def static_backbone_recipe(
    model_ref: str, *, configs_root: str | Path | None = None
) -> tuple[BackboneRecipe, Skeleton] | None:
    """The recipe and skeleton a `backbone:<name>` or `random:<seed>@backbone:<name>`
    reference names, derived without building a model or reading weights (design.md decision
    6). `None` when `model_ref` names no backbone, or names one whose recipe file does not
    exist -- `core/runner/resolve.py::static_encode_modes` and
    `core/runner/preflight.py`'s own mode-window check (vjepa2-backbone design.md decision 3)
    both fall back to their own defaults in that case, rather than raising this early over a
    recipe that will fail with its own clearer error once actually loaded.
    """
    name = _backbone_name(model_ref)
    if name is None:
        return None
    try:
        recipe = load_recipe(name, configs_root=configs_root)
    except FileNotFoundError:
        return None
    return recipe, get_skeleton(recipe.architecture.skeleton)


def static_backbone_modes(
    model_ref: str, *, configs_root: str | Path | None = None
) -> tuple[str, ...] | None:
    """The `encode_modes` a `backbone:<name>` or `random:<seed>@backbone:<name>` reference
    declares, read from its recipe's skeleton alone (vjepa2-backbone design.md decision 3;
    `Skeleton.modes`, decision 1). `None` under the same conditions as
    `static_backbone_recipe`."""
    recipe_and_skeleton = static_backbone_recipe(model_ref, configs_root=configs_root)
    if recipe_and_skeleton is None:
        return None
    _recipe, skeleton = recipe_and_skeleton
    return skeleton.modes


def static_site_map(
    model_ref: str, *, mode: str | None = None, configs_root: str | Path | None = None
) -> Mapping[str, Site] | None:
    """The site map a `backbone:<name>` or `random:<seed>@backbone:<name>` reference declares,
    derived from its recipe and `Skeleton.n_blocks` alone -- no model is built and no weights
    are read, so this never fails on a recipe whose `weights.local` directory does not exist
    (design.md decision 6; spec.md "The site map derives from the recipe"). `None` for any
    other reference, so `core/runner/preflight.py::validate_static` falls back to its existing
    prefix-family classification for those.

    `mode` (`add-input-views` design.md decision 6 and 8, task 2.1; vjepa2-backbone design.md
    decision 1) names the encode mode the caller means to run under, defaulting to the
    recipe's skeleton's own native mode (`Skeleton.modes[0]`); a `mode` the skeleton does not
    declare fails here, the same static check `core/runner/preflight.py` (task 4.1) later runs
    against `core/runner/resolve.py::static_encode_modes`. The site map's own layout follows
    `mode` (`Skeleton.layout`), so a multi-mode skeleton's `clip` sites differ from its
    `per_frame` ones.
    """
    name = _backbone_name(model_ref)
    if name is None:
        return None
    recipe = load_recipe(name, configs_root=configs_root)
    skeleton = get_skeleton(recipe.architecture.skeleton)
    resolved_mode = mode if mode is not None else skeleton.modes[0]
    if resolved_mode not in skeleton.modes:
        raise ValueError(
            f"backbone {name!r} does not support mode {resolved_mode!r}; "
            f"choose one of {skeleton.modes}"
        )
    n_blocks = skeleton.n_blocks(recipe.architecture.config)
    prefix, cls = skeleton.tokens(recipe.architecture.config)
    return skeleton.site_map(
        ROOT,
        n_blocks,
        prefix=prefix,
        cls=cls,
        config=recipe.architecture.config,
        mode=resolved_mode,
    )
