"""Loading LeWM checkpoints from local runs or HuggingFace repositories.

Implements `load_lewm_run(run_dir, *, checkpoint=None, device="cpu") -> LewmModel` for local
training runs and `load_lewm_hf(repo_id=None, *, revision=None, local_dir=None, ...) -> LewmModel`
for HuggingFace-format LeWM repositories (`config.json` plus `.pt` weights). Both load weights
strictly with `torch.load(..., map_location="cpu", weights_only=True)` without Lightning or remote
code execution, verify byte stability across loading, and return a frozen `LewmModel` adapter.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import huggingface_hub
import hydra.utils
import torch
from omegaconf import OmegaConf
from torch import nn

from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf

#: The five submodules a LeWM JEPA checkpoint covers.
DEFAULT_LOAD = ("encoder", "predictor", "action_encoder", "projector", "pred_proj")

#: Exact upstream `_target_` class names remapped to vendored LeWM targets.
_EXACT_TARGET_REMAP = {
    "stable_worldmodel.wm.lewm.LeWM": "worldmodel_dx.core.model.families.lewm.jepa.JEPA",
    "stable_worldmodel.wm.lewm.module.Predictor": (
        "worldmodel_dx.core.model.families.lewm.module.ARPredictor"
    ),
}

#: Upstream and origin `_target_` prefixes remapped to vendored LeWM modules.
_TARGET_REMAP = {
    "jepa_interp.models.jepa": "worldmodel_dx.core.model.families.lewm.jepa",
    "jepa_interp.models.module": "worldmodel_dx.core.model.families.lewm.module",
    "le_wm.models.jepa": "worldmodel_dx.core.model.families.lewm.jepa",
    "le_wm.models.module": "worldmodel_dx.core.model.families.lewm.module",
    "lewm.models.jepa": "worldmodel_dx.core.model.families.lewm.jepa",
    "lewm.models.module": "worldmodel_dx.core.model.families.lewm.module",
    "stable_worldmodel.models.jepa": "worldmodel_dx.core.model.families.lewm.jepa",
    "stable_worldmodel.models.module": "worldmodel_dx.core.model.families.lewm.module",
    "stable_worldmodel.wm.lewm.module": "worldmodel_dx.core.model.families.lewm.module",
    "stable_pretraining.backbone.utils": "worldmodel_dx.core.model.families.lewm.vit_hf",
}

#: Explicit allowlist of `_target_` callables permitted when instantiating an untrusted HF config.
ALLOWED_HF_TARGETS: frozenset[str] = frozenset(
    {
        "worldmodel_dx.core.model.families.lewm.jepa.JEPA",
        "worldmodel_dx.core.model.families.lewm.vit_hf.vit_hf",
        "worldmodel_dx.core.model.families.lewm.module.ARPredictor",
        "worldmodel_dx.core.model.families.lewm.module.Embedder",
        "worldmodel_dx.core.model.families.lewm.module.MLP",
        "torch.nn.BatchNorm1d",
        "torch.nn.LayerNorm",
        "torch.nn.GELU",
        "torch.nn.SiLU",
        "torch.nn.ReLU",
        "torch.nn.Identity",
    }
)

_HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HF_REVISION_RE = re.compile(r"^[A-Za-z0-9._/-]+$")

_NORM_FN_MAP: dict[str, type[nn.Module] | None] = {
    "batchnorm1d": nn.BatchNorm1d,
    "layernorm": nn.LayerNorm,
    "none": None,
}
_ACT_FN_MAP: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
}


@dataclass(frozen=True)
class HfModelRef:
    """Parsed `hf:<owner>/<name>[@<revision>]` model reference."""

    repo_id: str
    revision: str | None = None


@dataclass(frozen=True)
class HfLewmFiles:
    """Resolved local paths and provenance metadata for a HuggingFace-format LeWM checkpoint."""

    repo_id: str
    requested_revision: str | None
    resolved_revision: str
    config_path: Path
    weights_path: Path
    config_filename: str
    weights_filename: str
    source: str


def parse_hf_model_ref(ref: str) -> HfModelRef:
    """Parse and validate `hf:<owner>/<name>` or `hf:<owner>/<name>@<revision>`.

    Rejects empty repos, missing namespace separators, whitespace, path traversal (`..`),
    empty revisions after `@`, or multiple `@` separators before any network call.
    """
    if not isinstance(ref, str) or not ref.startswith("hf:"):
        raise ValueError(f"HuggingFace model reference must start with 'hf:', got {ref!r}")
    body = ref.removeprefix("hf:")
    if not body or any(ch.isspace() for ch in body):
        raise ValueError(f"Malformed HuggingFace model reference: {ref!r}")
    if body.count("@") > 1:
        raise ValueError(f"Malformed HuggingFace model reference (multiple '@'): {ref!r}")
    if "@" in body:
        repo_part, revision = body.split("@", 1)
        if (
            not revision
            or revision.startswith("/")
            or revision.endswith("/")
            or ".." in revision.split("/")
            or "//" in revision
            or _HF_REVISION_RE.fullmatch(revision) is None
        ):
            raise ValueError(
                f"Malformed revision in HuggingFace model reference {ref!r}: {revision!r}"
            )
    else:
        repo_part, revision = body, None

    parts = repo_part.split("/")
    if len(parts) != 2 or any(
        _HF_REPO_SEGMENT_RE.fullmatch(part) is None or ".." in part for part in parts
    ):
        raise ValueError(
            f"Malformed repository id in HuggingFace model reference {ref!r}: "
            "expected 'hf:<owner>/<name>'"
        )
    return HfModelRef(repo_id=repo_part, revision=revision)


def _remap_target(target: str) -> str:
    """Rewrite one `_target_` string via exact class or origin-prefix remapping; leave it
    unchanged otherwise (an unrelated target such as `torch.nn.BatchNorm1d` passes through)."""
    if target in _EXACT_TARGET_REMAP:
        return _EXACT_TARGET_REMAP[target]
    for origin_prefix, vendored_prefix in _TARGET_REMAP.items():
        if target == origin_prefix or target.startswith(f"{origin_prefix}."):
            return vendored_prefix + target[len(origin_prefix) :]
    return target


def _remap_in_place(node: object) -> None:
    """Walk a plain (already-resolved) config tree, rewriting every `_target_` key found at
    any depth through `_remap_target`."""
    if isinstance(node, dict):
        target = node.get("_target_")
        if isinstance(target, str):
            node["_target_"] = _remap_target(target)
        for value in node.values():
            _remap_in_place(value)
    elif isinstance(node, list):
        for item in node:
            _remap_in_place(item)


def remap_targets(cfg):
    """Rewrite every `_target_` under the three origin prefixes above to the vendored modules
    `hydra.utils.instantiate` resolves against (design decision 4), at any depth of `cfg`.
    Targets outside those prefixes (e.g. `torch.nn.BatchNorm1d`) are left untouched. Returns a
    new config; does not mutate `cfg`.
    """
    resolved = OmegaConf.to_container(cfg, resolve=True)
    _remap_in_place(resolved)
    return OmegaConf.create(resolved)


# -- kept from `training/init_from.py` at `2e5abcb` (design decision 6) --------------------


def resolve_checkpoint(run_dir: str | Path) -> Path:
    """Pick the checkpoint to reuse from a run directory.

    Prefers the best-by-monitor checkpoint (``save_top_k=1`` leaves exactly
    one besides ``last.ckpt``); falls back to ``last.ckpt``.
    """
    ckpt_dir = Path(run_dir) / "checkpoints"
    # macOS may place AppleDouble metadata beside copied checkpoints as
    # ``._<name>.ckpt``. Those sidecars match the suffix glob but are not
    # PyTorch archives and must never be selected for loading.
    candidates = sorted(path for path in ckpt_dir.glob("*.ckpt") if not path.name.startswith("._"))
    best = [path for path in candidates if path.name != "last.ckpt"]
    if best:
        return max(best, key=lambda path: path.stat().st_mtime)
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No checkpoints under {ckpt_dir}")


def load_submodules(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    names: tuple[str, ...] | list[str] = DEFAULT_LOAD,
) -> dict[str, int]:
    """Copy named submodule weights from a Lightning JEPA checkpoint.

    Returns ``{submodule_name: n_tensors_loaded}``. Raises if a requested
    submodule has no parameters in the checkpoint or does not exist on the
    model — silent partial loads are how invalid transfer results happen.
    """
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    loaded: dict[str, int] = {}
    for name in names:
        prefix = f"model.{name}."
        sub_state = {
            key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)
        }
        if not sub_state:
            raise KeyError(
                f"Checkpoint {checkpoint_path} has no tensors for submodule {name!r} "
                f"(prefix {prefix!r})"
            )
        submodule = getattr(model, name, None)
        if submodule is None:
            raise AttributeError(f"Model has no submodule {name!r} to load into")
        submodule.load_state_dict(sub_state)
        loaded[name] = len(sub_state)
    return loaded


# -- the port's own entry point --------------------------------------------------------------


def load_lewm_run(
    run_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    device: str = "cpu",
    expected_config_sha256: str | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> LewmModel:
    """Rebuild a `LewmModel` from a run directory (design decision 4): the run's resolved
    `config.yaml` `model:` section, targets remapped to the vendored modules, instantiated
    through `hydra.utils.instantiate`; weights loaded without Lightning (design decision 6,
    `resolve_checkpoint` plus `load_submodules`, the best-by-monitor checkpoint by default or
    `checkpoint` when given). `img_size`, `history` and `action_dim` come from the same
    resolved config, the only place those numbers are recorded once a run is trained.
    """
    run_dir = Path(run_dir).resolve()
    config_path = run_dir / "config.yaml"
    config_before = config_path.read_bytes()
    if expected_config_sha256 is not None:
        actual_config_sha256 = hashlib.sha256(config_before).hexdigest()
        if actual_config_sha256 != expected_config_sha256:
            raise RuntimeError(f"config.yaml changed before loading: {config_path}")
    # Build the graph from the exact config bytes we snapshotted.  A second read through
    # ``OmegaConf.load`` would allow a concurrent writer to select a different graph than
    # the one whose identity the resolver computed.
    config_payload = OmegaConf.create(config_before.decode("utf-8"))
    model_cfg = config_payload["model"]
    remapped_cfg = remap_targets(model_cfg)

    jepa = hydra.utils.instantiate(remapped_cfg)

    checkpoint_path = (
        Path(checkpoint).expanduser().resolve()
        if checkpoint is not None
        else resolve_checkpoint(run_dir).resolve()
    )
    checkpoint_before = checkpoint_path.read_bytes()
    if expected_checkpoint_sha256 is not None:
        actual_checkpoint_sha256 = hashlib.sha256(checkpoint_before).hexdigest()
        if actual_checkpoint_sha256 != expected_checkpoint_sha256:
            raise RuntimeError(f"checkpoint changed before loading: {checkpoint_path}")
    load_submodules(jepa, checkpoint_path, DEFAULT_LOAD)
    config_after = config_path.read_bytes()
    checkpoint_after = checkpoint_path.read_bytes()
    if hashlib.sha256(config_after).digest() != hashlib.sha256(config_before).digest():
        raise RuntimeError(f"config.yaml changed during loading: {config_path}")
    if hashlib.sha256(checkpoint_after).digest() != hashlib.sha256(checkpoint_before).digest():
        raise RuntimeError(f"checkpoint changed during loading: {checkpoint_path}")
    jepa = jepa.to(device)

    return LewmModel(
        jepa,
        img_size=int(model_cfg["encoder"]["image_size"]),
        history=int(model_cfg["predictor"]["num_frames"]),
        action_dim=int(model_cfg["action_encoder"]["input_dim"]),
    )


# -- HuggingFace and local-directory LeWM loading --------------------------------------------


def _reject_interpolations(node: object) -> None:
    """Reject any OmegaConf interpolation syntax (`${...}`) in an untrusted HF config tree."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and "${" in key:
                raise ValueError(
                    "HuggingFace LeWM config must not contain OmegaConf interpolation ('${...}')"
                )
            _reject_interpolations(value)
    elif isinstance(node, list):
        for item in node:
            _reject_interpolations(item)
    elif isinstance(node, str) and "${" in node:
        raise ValueError(
            "HuggingFace LeWM config must not contain OmegaConf interpolation ('${...}')"
        )


def _validate_allowed_targets(node: object) -> None:
    """Reject any `_target_` outside `ALLOWED_HF_TARGETS` before `hydra.utils.instantiate`."""
    if isinstance(node, dict):
        if "_target_" in node:
            target = node["_target_"]
            if not isinstance(target, str) or target not in ALLOWED_HF_TARGETS:
                raise ValueError(
                    f"Disallowed _target_ in HuggingFace LeWM config: {target!r}; "
                    f"allowed targets: {sorted(ALLOWED_HF_TARGETS)}"
                )
            if target == "worldmodel_dx.core.model.families.lewm.vit_hf.vit_hf" and bool(
                node.get("pretrained", False)
            ):
                raise ValueError(
                    "HuggingFace LeWM vit_hf target must not set pretrained=True; "
                    "weights must come from the verified .pt checkpoint"
                )
        for value in node.values():
            _validate_allowed_targets(value)
    elif isinstance(node, list):
        for item in node:
            _validate_allowed_targets(item)


def _positive_int_from(mapping: dict[str, Any], keys: tuple[str, ...], *, label: str) -> int:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            value = mapping[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"HuggingFace LeWM config {key!r} must be a positive integer")
            return value
    raise ValueError(
        f"HuggingFace LeWM flat config is missing required {label} (expected one of {keys})"
    )


def _optional_positive_int(mapping: dict[str, Any], keys: tuple[str, ...], *, default: int) -> int:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            value = mapping[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"HuggingFace LeWM config {key!r} must be a positive integer")
            return value
    return default


def _optional_nonneg_float(
    mapping: dict[str, Any], keys: tuple[str, ...], *, default: float
) -> float:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            value = mapping[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"HuggingFace LeWM config {key!r} must be a non-negative number")
            return float(value)
    return default


def _resolve_norm_cls(value: object) -> tuple[type[nn.Module] | None, str]:
    if value is None:
        return None, "none"
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _NORM_FN_MAP:
            return _NORM_FN_MAP[key], key
    raise ValueError(
        f"Unsupported norm_fn in HuggingFace LeWM config: {value!r}; "
        f"expected one of {sorted(_NORM_FN_MAP)}"
    )


def _resolve_act_cls(value: object) -> tuple[type[nn.Module], str]:
    if value is None:
        return nn.GELU, "gelu"
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _ACT_FN_MAP:
            return _ACT_FN_MAP[key], key
    raise ValueError(
        f"Unsupported act_fn in HuggingFace LeWM config: {value!r}; "
        f"expected one of {sorted(_ACT_FN_MAP)}"
    )


def _build_jepa_from_flat_config(
    cfg: dict[str, Any],
) -> tuple[JEPA, dict[str, Any], int, int, int]:
    """Build a vendored `JEPA` directly from a flat architectural `config.json` mapping."""
    img_size = _positive_int_from(cfg, ("image_size", "img_size"), label="image size")
    patch_size = _positive_int_from(cfg, ("patch_size",), label="patch size")
    embed_dim = _positive_int_from(cfg, ("embed_dim", "hidden_size"), label="embedding dim")
    history = _positive_int_from(cfg, ("history", "history_size", "num_frames"), label="history")
    action_dim = _positive_int_from(cfg, ("action_dim",), label="action dim")
    encoder_depth = _positive_int_from(
        cfg, ("encoder_depth", "num_hidden_layers"), label="encoder depth"
    )
    encoder_heads = _positive_int_from(
        cfg, ("encoder_heads", "num_attention_heads"), label="encoder heads"
    )
    predictor_depth = _positive_int_from(cfg, ("predictor_depth", "depth"), label="predictor depth")
    predictor_heads = _positive_int_from(cfg, ("predictor_heads", "heads"), label="predictor heads")

    encoder_size = str(cfg.get("encoder_size", "tiny"))
    encoder_mlp_dim = _optional_positive_int(
        cfg, ("encoder_mlp_dim", "intermediate_size"), default=embed_dim * 4
    )
    use_mask_token = bool(cfg.get("use_mask_token", False))
    predictor_mlp_dim = _optional_positive_int(
        cfg, ("predictor_mlp_dim", "mlp_dim"), default=embed_dim * 4
    )
    if (
        embed_dim % predictor_heads != 0
        and "predictor_dim_head" not in cfg
        and "dim_head" not in cfg
    ):
        raise ValueError(
            f"HuggingFace LeWM config embed_dim ({embed_dim}) is not divisible by "
            f"predictor_heads ({predictor_heads}); specify predictor_dim_head explicitly"
        )
    predictor_dim_head = _optional_positive_int(
        cfg, ("predictor_dim_head", "dim_head"), default=embed_dim // predictor_heads
    )
    predictor_dropout = _optional_nonneg_float(cfg, ("predictor_dropout", "dropout"), default=0.0)
    predictor_emb_dropout = _optional_nonneg_float(
        cfg, ("predictor_emb_dropout", "emb_dropout"), default=0.0
    )
    action_smoothed_dim = _optional_positive_int(
        cfg, ("action_smoothed_dim", "smoothed_dim"), default=action_dim
    )
    action_mlp_scale = _optional_positive_int(cfg, ("action_mlp_scale", "mlp_scale"), default=4)
    projector_hidden_dim = _optional_positive_int(cfg, ("projector_hidden_dim",), default=2048)
    pred_proj_hidden_dim = _optional_positive_int(
        cfg, ("pred_proj_hidden_dim",), default=projector_hidden_dim
    )
    norm_cls, norm_name = _resolve_norm_cls(
        cfg.get("projector_norm", cfg.get("norm_fn", "batchnorm1d"))
    )
    act_cls, act_name = _resolve_act_cls(cfg.get("projector_act", cfg.get("act_fn", "gelu")))

    encoder = vit_hf(
        size=encoder_size,
        patch_size=patch_size,
        image_size=img_size,
        pretrained=False,
        use_mask_token=use_mask_token,
        hidden_size=embed_dim,
        num_hidden_layers=encoder_depth,
        num_attention_heads=encoder_heads,
        intermediate_size=encoder_mlp_dim,
    )
    predictor = ARPredictor(
        num_frames=history,
        depth=predictor_depth,
        heads=predictor_heads,
        mlp_dim=predictor_mlp_dim,
        input_dim=embed_dim,
        hidden_dim=embed_dim,
        output_dim=embed_dim,
        dim_head=predictor_dim_head,
        dropout=predictor_dropout,
        emb_dropout=predictor_emb_dropout,
    )
    action_encoder = Embedder(
        input_dim=action_dim,
        smoothed_dim=action_smoothed_dim,
        emb_dim=embed_dim,
        mlp_scale=action_mlp_scale,
    )
    projector = MLP(
        input_dim=embed_dim,
        hidden_dim=projector_hidden_dim,
        output_dim=embed_dim,
        norm_fn=norm_cls,
        act_fn=act_cls,
    )
    pred_proj = MLP(
        input_dim=embed_dim,
        hidden_dim=pred_proj_hidden_dim,
        output_dim=embed_dim,
        norm_fn=norm_cls,
        act_fn=act_cls,
    )
    jepa = JEPA(encoder, predictor, action_encoder, projector=projector, pred_proj=pred_proj)
    canonical = {
        "format": "flat",
        "image_size": img_size,
        "patch_size": patch_size,
        "embed_dim": embed_dim,
        "history": history,
        "action_dim": action_dim,
        "encoder_size": encoder_size,
        "encoder_depth": encoder_depth,
        "encoder_heads": encoder_heads,
        "encoder_mlp_dim": encoder_mlp_dim,
        "use_mask_token": use_mask_token,
        "predictor_depth": predictor_depth,
        "predictor_heads": predictor_heads,
        "predictor_mlp_dim": predictor_mlp_dim,
        "predictor_dim_head": predictor_dim_head,
        "predictor_dropout": predictor_dropout,
        "predictor_emb_dropout": predictor_emb_dropout,
        "action_smoothed_dim": action_smoothed_dim,
        "action_mlp_scale": action_mlp_scale,
        "projector_hidden_dim": projector_hidden_dim,
        "pred_proj_hidden_dim": pred_proj_hidden_dim,
        "projector_norm": norm_name,
        "projector_act": act_name,
    }
    return jepa, canonical, img_size, history, action_dim


def build_lewm_from_hf_config(
    payload: dict[str, Any],
) -> tuple[JEPA, dict[str, Any], int, int, int]:
    """Instantiate a vendored `JEPA` from a HuggingFace `config.json` payload.

    Accepts either a Hydra-target tree (root-level or under `"model"`, remapped and checked
    against `ALLOWED_HF_TARGETS` before instantiation) or a flat architectural config.
    Returns `(jepa, canonical_model_config, img_size, history, action_dim)`.
    """
    if not isinstance(payload, dict):
        raise ValueError("HuggingFace LeWM config.json root must be a JSON object")

    _reject_interpolations(payload)
    model_section = payload.get("model") if isinstance(payload.get("model"), dict) else payload
    if "_target_" in model_section:
        canonical = copy.deepcopy(model_section)
        _remap_in_place(canonical)
        _validate_allowed_targets(canonical)
        jepa = hydra.utils.instantiate(canonical)
        if not isinstance(jepa, JEPA):
            raise ValueError(
                f"HuggingFace LeWM config instantiated {type(jepa).__name__}, expected JEPA"
            )
        img_size = int(canonical["encoder"]["image_size"])
        history = int(canonical["predictor"]["num_frames"])
        action_dim = int(canonical["action_encoder"]["input_dim"])
        return jepa, canonical, img_size, history, action_dim

    return _build_jepa_from_flat_config(model_section)


def _reject_bool_elements(value: object, *, context: str) -> None:
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            raise ValueError(f"{context} action scaler must not contain boolean values")
        return
    if isinstance(value, bool):
        raise ValueError(f"{context} action scaler must not contain boolean values")
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_bool_elements(item, context=context)


def _validate_hf_action_scaler_tensors(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    action_dim: int,
    context: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    _reject_bool_elements(mean, context=context)
    _reject_bool_elements(std, context=context)
    mean = torch.as_tensor(mean, dtype=torch.float32)
    std = torch.as_tensor(std, dtype=torch.float32)
    if mean.ndim == 1:
        mean = mean.unsqueeze(0)
    if std.ndim == 1:
        std = std.unsqueeze(0)
    if (
        mean.shape != std.shape
        or mean.ndim != 2
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
    ):
        raise ValueError(f"{context} action scaler has invalid mean/std values")
    if mean.shape != (1, action_dim):
        raise ValueError(
            f"{context} action scaler width {mean.shape[-1]} does not match "
            f"model action_dim {action_dim}"
        )
    if torch.any(std <= 0):
        raise ValueError(f"{context} action scaler requires positive std")
    return mean, std


def resolve_hf_action_scaler(
    payload: dict[str, Any],
    *,
    action_dim: int,
    action_scaler: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, dict[str, Any]]:
    """Resolve and validate the action-scaler policy for a HuggingFace LeWM checkpoint.

    Explicitly distinguishes persisted z-score stats, caller overrides, and explicit identity,
    and fails closed when `input_norm` is true without statistics.
    """
    if action_scaler is not None:
        if not isinstance(action_scaler, tuple) or len(action_scaler) != 2:
            raise ValueError("explicit action_scaler must be a (mean, std) tensor pair")
        validated = _validate_hf_action_scaler_tensors(
            action_scaler[0],
            action_scaler[1],
            action_dim=action_dim,
            context="explicit",
        )
        return validated, {"policy": "explicit", "source": "caller"}

    input_norm = payload.get("input_norm", False)
    if not isinstance(input_norm, bool):
        raise ValueError(
            f"HuggingFace LeWM config input_norm must be a boolean, got {input_norm!r}"
        )

    candidate = payload.get("action_scaler", payload.get("normalizer"))
    if candidate is None and isinstance(payload.get("data"), dict):
        data_cfg = payload["data"]
        candidate = data_cfg.get("action_scaler", data_cfg.get("normalizer"))

    if candidate is not None and candidate != "identity":
        if not isinstance(candidate, dict):
            raise ValueError(
                "HuggingFace LeWM config action_scaler/normalizer must be a mapping, "
                "'identity', or null"
            )
        method = candidate.get("method", candidate.get("kind", "zscore"))
        if method != "zscore" or "mean" not in candidate or "std" not in candidate:
            raise ValueError(
                "HuggingFace LeWM persisted action scaler must be zscore with 'mean' and 'std'"
            )
        _reject_bool_elements(candidate["mean"], context="persisted")
        _reject_bool_elements(candidate["std"], context="persisted")
        try:
            mean = torch.as_tensor(candidate["mean"], dtype=torch.float32)
            std = torch.as_tensor(candidate["std"], dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                "HuggingFace LeWM persisted action scaler has invalid mean/std values"
            ) from exc
        validated = _validate_hf_action_scaler_tensors(
            mean,
            std,
            action_dim=action_dim,
            context="persisted",
        )
        return validated, {"policy": "persisted", "source": "hf:config.json"}

    if input_norm:
        raise ValueError(
            "HuggingFace LeWM config declares input_norm=true without persisted "
            "action_scaler/normalizer statistics; supply persisted stats or an explicit "
            "action_scaler"
        )

    return None, {"policy": "identity"}


def _pick_weights_filename(filenames: list[str], requested: str | None) -> str:
    if requested is not None:
        if requested not in filenames:
            raise FileNotFoundError(
                f"Requested weights file {requested!r} not found (available: {sorted(filenames)})"
            )
        return requested
    for preferred in ("weights.pt", "model.pt"):
        if preferred in filenames:
            return preferred
    pt_files = sorted(
        name for name in filenames if name.endswith(".pt") and not Path(name).name.startswith("._")
    )
    if len(pt_files) == 1:
        return pt_files[0]
    if not pt_files:
        raise FileNotFoundError("No .pt weights file found in HuggingFace LeWM source")
    raise ValueError(
        f"Multiple .pt weights files found ({pt_files}); specify weights_filename explicitly"
    )


def resolve_local_hf_lewm_files(
    local_dir: str | Path,
    *,
    config_filename: str = "config.json",
    weights_filename: str | None = None,
    repo_id: str | None = None,
    requested_revision: str | None = None,
    resolved_revision: str = "local",
) -> HfLewmFiles:
    """Resolve `config.json` and `.pt` weights inside a local HuggingFace-format directory."""
    root = Path(local_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"HuggingFace LeWM local_dir does not exist: {root}")
    config_path = (root / config_filename).resolve()
    if not config_path.is_relative_to(root) or not config_path.is_file():
        raise FileNotFoundError(f"HuggingFace LeWM config not found: {root / config_filename}")
    if weights_filename is not None:
        candidate = (root / weights_filename).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise FileNotFoundError(
                f"HuggingFace LeWM weights not found: {root / weights_filename}"
            )
        resolved_weights_name = weights_filename
        weights_path = candidate
    else:
        available = [child.name for child in root.iterdir() if child.is_file()]
        resolved_weights_name = _pick_weights_filename(available, None)
        weights_path = (root / resolved_weights_name).resolve()
    return HfLewmFiles(
        repo_id=repo_id or root.name,
        requested_revision=requested_revision,
        resolved_revision=resolved_revision,
        config_path=config_path,
        weights_path=weights_path,
        config_filename=config_filename,
        weights_filename=resolved_weights_name,
        source="local_dir",
    )


def fetch_hf_lewm_files(
    ref: str | HfModelRef,
    *,
    config_filename: str = "config.json",
    weights_filename: str | None = None,
) -> HfLewmFiles:
    """Download `config.json` and `.pt` weights from HuggingFace Hub without remote code.

    Resolves the repository revision to an immutable commit SHA via `HfApi.model_info` and
    fetches only the config and weights files via `huggingface_hub.hf_hub_download`.
    """
    parsed = parse_hf_model_ref(ref) if isinstance(ref, str) else ref
    api = huggingface_hub.HfApi()
    info = api.model_info(repo_id=parsed.repo_id, revision=parsed.revision)
    resolved_sha = getattr(info, "sha", None) or parsed.revision or "main"
    siblings = [getattr(item, "rfilename", "") for item in (getattr(info, "siblings", None) or [])]
    resolved_weights_name = _pick_weights_filename(siblings, weights_filename)
    config_path = Path(
        huggingface_hub.hf_hub_download(
            repo_id=parsed.repo_id,
            filename=config_filename,
            revision=resolved_sha,
        )
    ).resolve()
    weights_path = Path(
        huggingface_hub.hf_hub_download(
            repo_id=parsed.repo_id,
            filename=resolved_weights_name,
            revision=resolved_sha,
        )
    ).resolve()
    return HfLewmFiles(
        repo_id=parsed.repo_id,
        requested_revision=parsed.revision,
        resolved_revision=str(resolved_sha),
        config_path=config_path,
        weights_path=weights_path,
        config_filename=config_filename,
        weights_filename=resolved_weights_name,
        source="hub",
    )


def load_hf_weights(
    model: torch.nn.Module,
    weights_path: str | Path,
    names: tuple[str, ...] | list[str] = DEFAULT_LOAD,
) -> dict[str, int]:
    """Load all named submodules strictly from a `.pt` checkpoint using `weights_only=True`.

    Accepts raw `JEPA` state dicts (`<submodule>.*`) or wrapped dicts (`state_dict`/`model`,
    with or without a `model.` Lightning prefix). Raises if any requested submodule is missing
    or has mismatched keys.
    """
    raw = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected a state_dict mapping in {weights_path}, got {type(raw).__name__}"
        )
    if isinstance(raw.get("state_dict"), dict):
        state = raw["state_dict"]
    elif isinstance(raw.get("model"), dict):
        state = raw["model"]
    else:
        state = raw

    loaded: dict[str, int] = {}
    for name in names:
        lightning_prefix = f"model.{name}."
        direct_prefix = f"{name}."
        sub_state = {
            key[len(lightning_prefix) :]: value
            for key, value in state.items()
            if isinstance(key, str) and key.startswith(lightning_prefix)
        }
        if not sub_state:
            sub_state = {
                key[len(direct_prefix) :]: value
                for key, value in state.items()
                if isinstance(key, str) and key.startswith(direct_prefix)
            }
        if not sub_state:
            raise KeyError(
                f"Weights file {weights_path} has no tensors for submodule {name!r} "
                f"(expected prefix {direct_prefix!r} or {lightning_prefix!r})"
            )
        submodule = getattr(model, name, None)
        if submodule is None:
            raise AttributeError(f"Model has no submodule {name!r} to load into")
        submodule.load_state_dict(sub_state, strict=True)
        loaded[name] = len(sub_state)
    return loaded


def load_lewm_hf_files(
    files: HfLewmFiles,
    *,
    device: str = "cpu",
    action_scaler: tuple[torch.Tensor, torch.Tensor] | None = None,
    expected_config_sha256: str | None = None,
    expected_weights_sha256: str | None = None,
) -> tuple[LewmModel, dict[str, Any], str, bytes, dict[str, Any]]:
    """Load a resolved `HfLewmFiles` bundle into a frozen `LewmModel` with full metadata.

    Returns `(model, canonical_model_config, config_sha256, weights_bytes, scaler_details)`.
    """
    config_before = files.config_path.read_bytes()
    config_sha256 = hashlib.sha256(config_before).hexdigest()
    if expected_config_sha256 is not None and config_sha256 != expected_config_sha256:
        raise RuntimeError(f"config.json changed before loading: {files.config_path}")

    weights_before = files.weights_path.read_bytes()
    weights_sha256 = hashlib.sha256(weights_before).hexdigest()
    if expected_weights_sha256 is not None and weights_sha256 != expected_weights_sha256:
        raise RuntimeError(f"weights file changed before loading: {files.weights_path}")

    payload = json.loads(config_before.decode("utf-8"))
    jepa, canonical_config, img_size, history, action_dim = build_lewm_from_hf_config(payload)
    load_hf_weights(jepa, files.weights_path, DEFAULT_LOAD)
    resolved_scaler, scaler_details = resolve_hf_action_scaler(
        payload,
        action_dim=action_dim,
        action_scaler=action_scaler,
    )

    config_after = files.config_path.read_bytes()
    weights_after = files.weights_path.read_bytes()
    if hashlib.sha256(config_after).digest() != hashlib.sha256(config_before).digest():
        raise RuntimeError(f"config.json changed during loading: {files.config_path}")
    if hashlib.sha256(weights_after).digest() != hashlib.sha256(weights_before).digest():
        raise RuntimeError(f"weights file changed during loading: {files.weights_path}")

    jepa = jepa.to(device)
    scaler_on_device = (
        None
        if resolved_scaler is None
        else (resolved_scaler[0].to(device), resolved_scaler[1].to(device))
    )
    model = LewmModel(
        jepa,
        img_size=img_size,
        history=history,
        action_dim=action_dim,
        action_scaler=scaler_on_device,
    )
    model.resolution_provenance = {
        "source": files.source,
        "repo_id": files.repo_id,
        "requested_revision": files.requested_revision,
        "resolved_revision": files.resolved_revision,
        "config_filename": files.config_filename,
        "weights_filename": files.weights_filename,
        "config_sha256": config_sha256,
        "weights_sha256": weights_sha256,
        "normalizer": scaler_details,
    }
    return model, canonical_config, config_sha256, weights_before, scaler_details


def load_lewm_hf(
    repo_id: str | None = None,
    *,
    revision: str | None = None,
    local_dir: str | Path | None = None,
    config_filename: str = "config.json",
    weights_filename: str | None = None,
    device: str = "cpu",
    action_scaler: tuple[torch.Tensor, torch.Tensor] | None = None,
    expected_config_sha256: str | None = None,
    expected_weights_sha256: str | None = None,
) -> LewmModel:
    """Load a HuggingFace-format LeWM checkpoint into a frozen `LewmModel`.

    Loads either from `local_dir` (offline) or from HuggingFace Hub (`repo_id`, optionally
    prefixed with `hf:` and suffixed with `@<revision>`). Always uses
    `torch.load(..., map_location="cpu", weights_only=True)`, enforces `ALLOWED_HF_TARGETS`,
    checks byte stability across loading, and validates action normalization fail-closed.
    """
    if local_dir is not None:
        files = resolve_local_hf_lewm_files(
            local_dir,
            config_filename=config_filename,
            weights_filename=weights_filename,
            repo_id=repo_id,
            requested_revision=revision,
        )
    elif repo_id is not None:
        ref_str = repo_id if repo_id.startswith("hf:") else f"hf:{repo_id}"
        parsed = parse_hf_model_ref(ref_str)
        if revision is not None:
            if parsed.revision is not None and parsed.revision != revision:
                raise ValueError(
                    f"Conflicting revisions in load_lewm_hf: repo_id specifies "
                    f"{parsed.revision!r} but revision={revision!r}"
                )
            if parsed.revision is None:
                ref_str = f"{ref_str}@{revision}"
                parse_hf_model_ref(ref_str)
        files = fetch_hf_lewm_files(
            ref_str,
            config_filename=config_filename,
            weights_filename=weights_filename,
        )
    else:
        raise ValueError("load_lewm_hf requires either repo_id or local_dir")

    model, *_ = load_lewm_hf_files(
        files,
        device=device,
        action_scaler=action_scaler,
        expected_config_sha256=expected_config_sha256,
        expected_weights_sha256=expected_weights_sha256,
    )
    return model
