"""Tests for clip mode on the layered synthetic fixture (`add-input-views` task 2.1;
`specs/input-views/spec.md` "Clip mode on the layered fixture", "Clip-token sites" (second
scenario, "CLS edit in clip mode")).

`test_clip_slot_s_equals_mean_of_per_frame_latents_0_to_s` covers scenario "Causal slots":
clip slot `s` is the mean of per-frame latents `0..s`, and the slot frames are `0..T-1`.
`test_cls_edit_in_clip_mode_shifts_only_the_clip_token` covers scenario "CLS edit in clip
mode": a `steer_sites` edit confined to a captured clip-mode tensor's token 0 (the clip token)
leaves every other (slot) token unchanged -- the mechanism `core/model/interventions.py`'s
`where: cls` will use once it lands (task 3.1); this task tests the raw site capture/steer,
not that later `where` abstraction.

The remaining tests cover this task's other named failure modes: the clip token is not built
from the frames' own token 0, `sites("clip")` keeps the old `frame_tokens` layout or omits
`slot_tokens`, and `sites()` (no mode) silently diverges from `sites("per_frame")` for any
`Hookable` adapter this change touches.
"""

from __future__ import annotations

import torch
from torch import nn

from worldmodel_dx.core.model.adapters.synthetic import LayeredSyntheticModelAdapter
from worldmodel_dx.core.model.backbones import BackboneAdapter, load_recipe
from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf
from worldmodel_dx.core.model.sites import capture_sites, steer_sites
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.layered import LayeredSyntheticModel

# The tiny LeWM graph this file builds directly, identical to
# `tests/core/test_model_protocol.py::_build_lewm_model` (module docstring pattern shared with
# `tests/core/test_views.py`).
_EMBED_DIM = 32
_DEPTH = 1
_HEADS = 2
_IMG_SIZE = 16
_PATCH_SIZE = 8
_ACTION_DIM = 2
_HISTORY = 3


def _build_lewm_model() -> LewmModel:
    torch.manual_seed(0)
    encoder = vit_hf(
        size="tiny",
        patch_size=_PATCH_SIZE,
        image_size=_IMG_SIZE,
        pretrained=False,
        use_mask_token=False,
        hidden_size=_EMBED_DIM,
        num_hidden_layers=_DEPTH,
        num_attention_heads=_HEADS,
        intermediate_size=_EMBED_DIM * 4,
    )
    predictor = ARPredictor(
        num_frames=_HISTORY,
        depth=_DEPTH,
        heads=_HEADS,
        mlp_dim=_EMBED_DIM * 4,
        input_dim=_EMBED_DIM,
        hidden_dim=_EMBED_DIM,
        output_dim=_EMBED_DIM,
        dim_head=_EMBED_DIM // _HEADS,
    )
    action_encoder = Embedder(
        input_dim=_ACTION_DIM,
        smoothed_dim=_EMBED_DIM,
        emb_dim=_EMBED_DIM,
    )
    projector = MLP(
        input_dim=_EMBED_DIM,
        hidden_dim=_EMBED_DIM * 2,
        output_dim=_EMBED_DIM,
        norm_fn=nn.BatchNorm1d,
    )
    pred_proj = MLP(
        input_dim=_EMBED_DIM,
        hidden_dim=_EMBED_DIM * 2,
        output_dim=_EMBED_DIM,
        norm_fn=nn.BatchNorm1d,
    )
    jepa = JEPA(encoder, predictor, action_encoder, projector=projector, pred_proj=pred_proj)
    return LewmModel(jepa, img_size=_IMG_SIZE, history=_HISTORY, action_dim=_ACTION_DIM)


def _layered_adapter(seed: int = 0) -> LayeredSyntheticModelAdapter:
    config = SyntheticConfig()
    return LayeredSyntheticModelAdapter(LayeredSyntheticModel(config, seed=seed))


def _pixels(batch: int, n_frames: int) -> torch.Tensor:
    config = SyntheticConfig()
    shape = (batch, n_frames, 3, config.canvas_size, config.canvas_size)
    return torch.randint(0, 256, shape, dtype=torch.uint8)


# =====================================================================================
# "Clip mode on the layered fixture": Causal slots
# =====================================================================================


def test_clip_slot_s_equals_mean_of_per_frame_latents_0_to_s() -> None:
    """Scenario "Causal slots": clip slot `s` equals the mean of per-frame latents `0..s`,
    and the slot frames are `0..3` for a four-frame window."""
    model = _layered_adapter()
    pixels = _pixels(batch=2, n_frames=4)

    per_frame = model.encode(pixels, mode="per_frame")
    clip = model.encode(pixels, mode="clip")

    assert clip.shape == per_frame.shape
    for s in range(4):
        expected = per_frame[:, : s + 1].mean(dim=1)
        assert torch.allclose(clip[:, s], expected, atol=1e-5, rtol=1e-5)

    assert model.slot_frames("clip", 4) == (0, 1, 2, 3)
    assert model.encode_modes == ("per_frame", "clip")


def test_clip_token_is_the_mean_of_the_frames_own_token_0() -> None:
    """Failure mode: the clip token is not the mean of the frames' token 0. Captured at
    `encoder.blocks.1.resid_post`, whose per-frame layout puts the latent-carrying token at
    index 0 (`synthetic/layered.py`'s own module docstring)."""
    model = _layered_adapter()
    pixels = _pixels(batch=2, n_frames=4)
    batch, n_frames = pixels.shape[:2]

    with capture_sites(model, ["encoder.blocks.1.resid_post"], mode="per_frame") as acts:
        model.encode(pixels, mode="per_frame")
    per_frame_capture = acts["encoder.blocks.1.resid_post"]  # (B*T, 4, D)

    with capture_sites(model, ["encoder.blocks.1.resid_post"], mode="clip") as acts:
        model.encode(pixels, mode="clip")
    clip_capture = acts["encoder.blocks.1.resid_post"]  # (B, 1 + T*3, D)

    per_frame_token0 = per_frame_capture.reshape(batch, n_frames, 4, -1)[:, :, 0, :]
    expected_clip_token = per_frame_token0.mean(dim=1)

    assert clip_capture.shape == (batch, 1 + n_frames * 3, per_frame_capture.shape[-1])
    assert torch.allclose(clip_capture[:, 0, :], expected_clip_token, atol=1e-6)


def test_clip_sites_use_clip_tokens_layout_with_slot_tokens() -> None:
    """Failure mode: `sites("clip")` keeps the `frame_tokens` layout or omits `slot_tokens`."""
    model = _layered_adapter()
    clip_sites = model.sites("clip")

    assert clip_sites["encoder.blocks.0.resid_post"].layout == "clip_tokens"
    assert clip_sites["encoder.blocks.0.resid_post"].slot_tokens == 3
    assert clip_sites["encoder.blocks.1.resid_post"].layout == "clip_tokens"
    assert clip_sites["encoder.blocks.1.resid_post"].slot_tokens == 3


# =====================================================================================
# "Clip-token sites": CLS edit in clip mode
# =====================================================================================


def test_cls_edit_in_clip_mode_shifts_only_the_clip_token() -> None:
    """Scenario "CLS edit in clip mode": a vector `v` added at `encoder.blocks.1.resid_post`,
    confined to token 0 (the clip token) of the captured clip-mode tensor, differs from the
    unedited capture by `v` at token 0 only -- every slot token (index 1 onward) is unchanged.
    Covers the failure mode "a `where: cls` edit leaks into slot tokens" at the raw
    site-capture level this task owns (`interventions.py`'s own `where: cls` arrives in task
    3.1 and delegates to the same mechanism)."""
    model = _layered_adapter()
    pixels = _pixels(batch=2, n_frames=4)

    with capture_sites(model, ["encoder.blocks.1.resid_post"], mode="clip") as acts:
        model.encode(pixels, mode="clip")
    baseline = acts["encoder.blocks.1.resid_post"].clone()

    v = torch.randn(baseline.shape[-1])

    def _edit_clip_token_only(out: torch.Tensor) -> torch.Tensor:
        edited = out.clone()
        edited[:, :1, :] = edited[:, :1, :] + v
        return edited

    with (
        steer_sites(model, {"encoder.blocks.1.resid_post": _edit_clip_token_only}, mode="clip"),
        capture_sites(model, ["encoder.blocks.1.resid_post"], mode="clip") as acts,
    ):
        model.encode(pixels, mode="clip")
    steered = acts["encoder.blocks.1.resid_post"]

    assert torch.allclose(
        steered[:, 0, :] - baseline[:, 0, :], v.expand_as(baseline[:, 0, :]), atol=1e-6
    )
    assert torch.equal(steered[:, 1:, :], baseline[:, 1:, :])


# =====================================================================================
# "sites() without a mode changes for any existing adapter"
# =====================================================================================


def test_lewm_sites_without_mode_matches_sites_per_frame() -> None:
    model = _build_lewm_model()
    assert model.sites() == model.sites("per_frame")


def test_layered_sites_without_mode_matches_sites_per_frame() -> None:
    model = _layered_adapter()
    assert model.sites() == model.sites("per_frame")


def test_backbone_sites_without_mode_matches_sites_per_frame() -> None:
    torch.manual_seed(0)
    recipe = load_recipe("vit_tiny")
    model = BackboneAdapter(recipe)
    assert model.sites() == model.sites("per_frame")
