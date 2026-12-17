"""The ViT backbone builder (design "Contracts", decision 5; vendored from stable-pretraining
0.1.7, MIT; see `VENDORED.md`).

Builds the HuggingFace `ViTModel` encoder (`transformers.ViTConfig`, `transformers.ViTModel`)
that the vendored JEPA checkpoints were trained against, since the checkpoint keys are
`ViTModel`'s. Populated by the change `add-model-protocol`.
"""

from __future__ import annotations

import logging

from torch import nn
from transformers import ViTConfig, ViTModel

logger = logging.getLogger(__name__)

# ViT size configurations (matching timm/DINOv3), stable-pretraining 0.1.7's own table
# (`stable_pretraining/backbone/utils.py::vit_hf`; see `VENDORED.md`).
_SIZE_CONFIGS: dict[str, dict[str, int]] = {
    "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
    "huge": {"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16},
}


def vit_hf(
    size: str = "tiny",
    patch_size: int = 16,
    image_size: int = 224,
    pretrained: bool = False,
    use_mask_token: bool = True,
    **kwargs,
) -> nn.Module:
    """Create a Vision Transformer using HuggingFace `transformers`.

    Vendored from stable-pretraining 0.1.7 (`backbone/utils.py::vit_hf`, MIT; see
    `VENDORED.md`), trimmed of the `timm` fallback path and the `loguru` logging this
    repository has no other use for (design decision 5) -- the `ViTConfig`/`ViTModel`
    construction below, the path the vendored LeWM checkpoints were trained through
    (`pretrained=False`), is otherwise unchanged.

    Args:
        size: model size, one of `_SIZE_CONFIGS` ("tiny", "small", "base", "large", "huge").
        patch_size: ViT patch size.
        image_size: input image size.
        pretrained: load pretrained weights from the HuggingFace Hub.
        use_mask_token: include a learnable mask token (unused by LeWM's JEPA encoder).
        **kwargs: additional `ViTConfig` fields, overriding `size`'s defaults -- the vendored
            graph builds a smaller-than-"tiny" encoder this way (`hidden_size`,
            `num_hidden_layers`, `num_attention_heads`, `intermediate_size`).

    Returns:
        A HuggingFace `ViTModel` with `config.interpolate_pos_encoding = True`.
    """
    if size not in _SIZE_CONFIGS:
        raise ValueError(f"Invalid size {size!r}. Choose from {list(_SIZE_CONFIGS)}")

    config_params = dict(_SIZE_CONFIGS[size])
    config_params["intermediate_size"] = config_params["hidden_size"] * 4
    config_params["image_size"] = image_size
    config_params["patch_size"] = patch_size
    config_params.update(kwargs)

    if pretrained:
        model_name = f"google/vit-{size}-patch{patch_size}-{image_size}"
        logger.info("Loading pretrained ViT from %s", model_name)
        model = ViTModel.from_pretrained(
            model_name, add_pooling_layer=False, use_mask_token=use_mask_token
        )
    else:
        config = ViTConfig(**config_params)
        model = ViTModel(config, add_pooling_layer=False, use_mask_token=use_mask_token)
        logger.info("Created ViT-%s from scratch with config: %s", size, config_params)

    # Always interpolate position encodings for dynamic input sizes. Must be set as an
    # instance attribute, not in the config (stable-pretraining's own comment).
    model.config.interpolate_pos_encoding = True

    return model
