"""Tests for `core/model/views.py` and the model-protocol changes it depends on
(`add-input-views` task 1.1; `specs/input-views/spec.md` "The default view reproduces
today", "Frame differences" (first scenario), "Models declare their encoding modes";
`specs/model-protocol/spec.md` "Tensor layout").

`test_default_view_ids_pinned` pins the `latents` and `activations` ids of
`synthetic:layered` computed on the commit before this change (`_PINNED_LAYERED_*`, matching
`tests/core/test_producers.py::test_activations_and_latents_ids_unchanged_on_synthetic_layered`'s
own construction) -- task 2.2 wires `produce_latents` through `encode_view`; this file only
guards that nothing this task touches has already moved a byte.

The adapter cases (`AdapterCase`, below) build one instance of every model-protocol adapter
this task changes: `LewmModel` on a tiny graph (the same construction
`test_model_protocol.py::_build_lewm_model` uses), `SyntheticModelAdapter` over the `perfect`
preset, `LayeredSyntheticModelAdapter`, and `BackboneAdapter` over `vit_tiny`
(`random:0@backbone:vit_tiny`'s own recipe, `test_backbone_adapter.py`'s construction). Each
is checked for: encoding a uint8 window and the equal float window (divided by 255) to equal
latents; declaring `encode_modes == ("per_frame",)`; and refusing `mode="clip"` before
touching the model.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from torch import nn

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.windows import select_windows
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.model.adapters.synthetic import (
    LayeredSyntheticModelAdapter,
    SyntheticModelAdapter,
)
from worldmodel_dx.core.model.backbones import BackboneAdapter, load_recipe
from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf
from worldmodel_dx.core.model.views import TRANSFORMS, View, canonical_view
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset, collect
from worldmodel_dx.synthetic.layered import LayeredSyntheticModel
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")

# The tiny LeWM graph this file builds directly, identical to
# `test_model_protocol.py::_build_lewm_model` (module docstring).
_EMBED_DIM = 32
_DEPTH = 1
_HEADS = 2
_IMG_SIZE = 16
_PATCH_SIZE = 8
_ACTION_DIM = 2
_HISTORY = 3


def _build_lewm_model() -> LewmModel:
    """See `test_model_protocol.py::_build_lewm_model`'s own docstring for the construction:
    a freshly initialized, untrained vendored graph, never a loaded checkpoint."""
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


# =====================================================================================
# "The default view reproduces today": pinned on the commit before this change (matching
# `test_producers.py::test_activations_and_latents_ids_unchanged_on_synthetic_layered`'s own
# construction and pinned ids -- this task does not touch `latents.py`/`activations.py`, so
# the ids must still be exactly these).
# =====================================================================================

_PINNED_LAYERED_ACTIVATIONS_ID = "0425edd11eba00d7769b3bfa495f50ec92efddf00a21aa0db27494dfb3f075ba"
_PINNED_LAYERED_LATENTS_ID = "da794dcfeee2f5b49e1ebc6f76ba8c1978544ee2856bd72efde29c7b44fcddb2"
_PINNED_LAYERED_WINDOWS = [2006, 2210, 2244, 2440]


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset`, the same pattern `test_producers.py::_composition`
    uses."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-producers-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


@pytest.fixture(scope="module")
def _views_synthetic_dataset() -> SyntheticDataset:
    """64 episodes of 72 steps, seed 0 -- same collection `tests/conftest.py::synthetic_dataset`
    uses, kept local to this file so `test_default_view_ids_pinned` needs no other fixture."""
    return collect(SyntheticConfig(), "mixed", n_episodes=64, seed=0)


def test_default_view_ids_pinned(_views_synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Pinned ids": `latents` and `activations` produced on `synthetic:layered`
    with the parameters used before this change give the exact ids pinned on the commit
    before this change -- this task's own protocol/adapter changes must not move either id."""
    combined, spec = _composition(_views_synthetic_dataset)
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    windows = select_windows(combined, "test", limit=4, rng=np.random.default_rng(0))
    assert windows == _PINNED_LAYERED_WINDOWS

    activations = produce_activations(
        store=ArtifactStore(tmp_path / "store-activations"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post", "projector.out"],
        selected_windows=windows,
    )
    latents = produce_latents(
        store=ArtifactStore(tmp_path / "store-latents"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        selected_windows=windows,
    )

    assert activations.hash == _PINNED_LAYERED_ACTIVATIONS_ID
    assert latents.hash == _PINNED_LAYERED_LATENTS_ID


# =====================================================================================
# "Frame differences", first scenario ("Known differences").
# =====================================================================================


def test_diff_transform_known_differences() -> None:
    """Scenario "Known differences": a window of three constant-valued frames (10, 30, 70)
    transformed with `diff` gives two frames of values 20/255 and 40/255, with slot frames
    `(1, 2)`."""
    diff = TRANSFORMS["diff"]
    pixels = torch.zeros(1, 3, 1, 1, 1, dtype=torch.uint8)
    pixels[:, 0] = 10
    pixels[:, 1] = 30
    pixels[:, 2] = 70

    out = diff.apply(pixels)

    assert out.shape == (1, 2, 1, 1, 1)
    assert out.dtype == torch.float32
    assert torch.allclose(out[:, 0], torch.full((1, 1, 1, 1), 20.0 / 255.0))
    assert torch.allclose(out[:, 1], torch.full((1, 1, 1, 1), 40.0 / 255.0))
    assert diff.source_frames(3) == (1, 2)
    assert diff.min_frames == 2


def test_diff_transform_does_not_wrap_around_or_misalign_source_frames() -> None:
    """Failure mode: `diff` subtracts in float, not uint8 (which would wrap a negative
    difference around 256), and its source frames are the *later* of each pair -- a window
    whose values decrease (70 then 10) gives a negative difference, not a wrapped positive
    one."""
    diff = TRANSFORMS["diff"]
    pixels = torch.zeros(1, 2, 1, 1, 1, dtype=torch.uint8)
    pixels[:, 0] = 70
    pixels[:, 1] = 10

    out = diff.apply(pixels)

    assert torch.allclose(out[:, 0], torch.full((1, 1, 1, 1), -60.0 / 255.0))
    assert diff.source_frames(2) == (1,)


# =====================================================================================
# "Models declare their encoding modes": `canonical_view` resolution.
# =====================================================================================


def test_canonical_view_returns_none_for_the_default() -> None:
    """`canonical_view` collapses the default view -- no view at all, or `raw` with the
    model's own native mode -- to `None`, so a default request carries no view in identity
    (design decision 1)."""
    assert canonical_view(None, ("per_frame",)) is None
    assert canonical_view(View(), ("per_frame",)) is None
    assert canonical_view(View(transform="raw", mode="per_frame"), ("per_frame",)) is None
    assert canonical_view({"transform": "raw"}, ("per_frame",)) is None


def test_canonical_view_returns_a_mapping_for_a_non_default_view() -> None:
    """A non-default transform or a non-native mode resolves to an explicit mapping, with
    `mode` always resolved (never `None`)."""
    assert canonical_view(View(transform="diff"), ("per_frame",)) == {
        "transform": "diff",
        "mode": "per_frame",
    }
    assert canonical_view(View(mode="clip"), ("per_frame", "clip")) == {
        "transform": "raw",
        "mode": "clip",
    }


def test_canonical_view_rejects_an_undeclared_mode() -> None:
    """Failure mode: a mode the model does not declare fails, naming the model's own modes."""
    with pytest.raises(ValueError, match="per_frame"):
        canonical_view(View(mode="clip"), ("per_frame",))


def test_view_rejects_an_unknown_transform() -> None:
    """An unknown transform name fails at `View` construction, before any model loads."""
    with pytest.raises(ValueError, match="raw"):
        View(transform="not_a_transform")


# =====================================================================================
# Adapter cases: uint8 vs. float/255 equality, declared `encode_modes`, and refusing a mode
# the adapter does not declare.
# =====================================================================================


@dataclasses.dataclass(frozen=True)
class AdapterCase:
    """One adapter under test (module docstring)."""

    label: str
    model: object
    channels: int
    img_size: int
    history: int

    def uint8_pixels(self, batch: int = 2) -> torch.Tensor:
        shape = (batch, self.history, self.channels, self.img_size, self.img_size)
        return torch.randint(0, 256, shape, dtype=torch.uint8)


@pytest.fixture
def synthetic_config() -> SyntheticConfig:
    return SyntheticConfig()


def _build_adapter_case(label: str, synthetic_config: SyntheticConfig) -> AdapterCase:
    """One `AdapterCase` for `label` (module docstring), shared by `adapter_case` and
    `per_frame_only_adapter_case`."""
    if label == "lewm":
        return AdapterCase("lewm", _build_lewm_model(), 3, _IMG_SIZE, _HISTORY)
    if label == "synthetic":
        model = SyntheticModel.from_preset("perfect", synthetic_config, seed=0)
        return AdapterCase(
            "synthetic",
            SyntheticModelAdapter(model),
            3,
            synthetic_config.canvas_size,
            synthetic_config.history,
        )
    if label == "layered":
        model = LayeredSyntheticModel(synthetic_config, seed=0)
        return AdapterCase(
            "layered",
            LayeredSyntheticModelAdapter(model),
            3,
            synthetic_config.canvas_size,
            synthetic_config.history,
        )
    torch.manual_seed(0)
    recipe = load_recipe("vit_tiny")
    return AdapterCase("backbone", BackboneAdapter(recipe), 3, recipe.input.size, 2)


@pytest.fixture(params=["lewm", "synthetic", "layered", "backbone"])
def adapter_case(request: pytest.FixtureRequest, synthetic_config: SyntheticConfig) -> AdapterCase:
    """One `AdapterCase` per adapter this task changes (module docstring)."""
    return _build_adapter_case(request.param, synthetic_config)


@pytest.fixture(params=["lewm", "synthetic", "backbone"])
def per_frame_only_adapter_case(
    request: pytest.FixtureRequest, synthetic_config: SyntheticConfig
) -> AdapterCase:
    """The adapters that still declare only `per_frame` after task 2.1 -- every `adapter_case`
    label except `"layered"`, which gains `"clip"` there (`test_views_clip.py`'s own
    `test_clip_slot_s_equals_mean_of_per_frame_latents_0_to_s` covers its `encode_modes`)."""
    return _build_adapter_case(request.param, synthetic_config)


def test_adapter_declares_only_per_frame(per_frame_only_adapter_case: AdapterCase) -> None:
    """Failure mode: an adapter accepts a mode it does not declare. Every adapter but the
    layered fixture declares only `per_frame` (`clip` joins the layered fixture in task 2.1,
    covered by `test_views_clip.py` instead)."""
    assert per_frame_only_adapter_case.model.encode_modes == ("per_frame",)


def test_adapter_refuses_an_undeclared_mode(per_frame_only_adapter_case: AdapterCase) -> None:
    """Failure mode: an adapter accepts a mode it does not declare. `mode="clip"` fails
    before any encoding happens. The layered fixture now declares `clip` (task 2.1); its own
    refusal of an undeclared mode is `test_views_clip.py`'s concern."""
    pixels = per_frame_only_adapter_case.uint8_pixels(batch=1)
    with pytest.raises(ValueError, match="clip"):
        per_frame_only_adapter_case.model.encode(pixels, mode="clip")


def test_adapter_encodes_uint8_and_float_pixels_to_equal_latents(
    adapter_case: AdapterCase,
) -> None:
    """Failure mode: a float input is divided by 255 a second time. `spec.md` "Float pixels
    in uint8 units": the same window encoded once as uint8 and once as the equal float
    tensor (divided by 255) gives equal latents, within float32 rounding."""
    uint8_pixels = adapter_case.uint8_pixels()
    float_pixels = uint8_pixels.to(torch.float32) / 255.0

    uint8_latents = adapter_case.model.encode(uint8_pixels)
    float_latents = adapter_case.model.encode(float_pixels)

    assert uint8_latents.shape == float_latents.shape
    assert torch.allclose(uint8_latents, float_latents, atol=1e-4, rtol=1e-4)


def test_adapter_slot_frames_is_computed_without_running_the_model(
    adapter_case: AdapterCase,
) -> None:
    """Failure mode: `slot_frames` is computed by running the model. `per_frame` gives one
    slot per frame, `0..n_frames-1`, for any `n_frames` -- including a window size the model
    was never handed."""
    assert adapter_case.model.slot_frames("per_frame", 5) == (0, 1, 2, 3, 4)
