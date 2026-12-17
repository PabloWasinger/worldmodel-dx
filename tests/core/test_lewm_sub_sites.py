"""Tests for the LeWM adapter's encoder sub-block sites.

Task 1.1 covers every scenario: "Residual decomposition on a LeWM graph", "resid_mid is
read-only", "Previous site map is a subset" and "Pinned activation ids". The depth-2 LeWM
graph and the pinned site map/windows/hash below are pasted from the commit before this
change (design.md decision 2): `_PREVIOUS_SITE_MAP` is `LewmModel.sites()`'s own output on
that commit (same construction as `tests/core/test_sites.py::_build_lewm_model`), and
`_PINNED_ACTIVATIONS_ID`/`_PINNED_WINDOWS` are `produce_activations`'s own hash and the window
selection for the same construction `tests/core/test_activations.py::_build_lewm_model` uses,
over the session `synthetic_dataset` fixture (`tests/conftest.py`), `limit=8`, `seed=0`,
`sites=["encoder.blocks.0.resid_post", "projector.out"]`.

Each test names the spec.md scenario it covers.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from worldmodel_dx.core.artifacts.activations import produce_activations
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
from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf
from worldmodel_dx.core.model.protocol import Site
from worldmodel_dx.core.model.sites import capture_sites, steer_sites
from worldmodel_dx.synthetic.data import SyntheticDataset

# The tiny, depth-2 LeWM graph `tests/core/test_sites.py::_build_lewm_model` builds, reused
# here so the pinned site map and pinned id below are computed against the exact same graph.
_EMBED_DIM = 16
_DEPTH = 2
_HEADS = 2
_IMG_SIZE = 32
_PATCH_SIZE = 16
_ACTION_DIM = 2
_HISTORY = 3
_N_PATCHES = (_IMG_SIZE // _PATCH_SIZE) ** 2

_DEVICE = torch.device("cpu")
_MODEL_IDENTITY = {"kind": "test-fixture"}
_LIMIT = 8


def _build_lewm_model() -> LewmModel:
    """A depth-2 `LewmModel` over a freshly initialized, untrained vendored graph -- see
    `tests/core/test_model_protocol.py::_build_lewm_model`'s own docstring for the
    construction."""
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


# =============================================================================================
# "Previous site map is a subset" -- pasted from the commit before this change (`_build_lewm_
# model()().sites()`'s own output there, printed on `torch.manual_seed(0)`).
# =============================================================================================

_PREVIOUS_SITE_MAP: dict[str, Site] = {
    "encoder.embed": Site("jepa.encoder.embeddings", "encode", "frame_tokens"),
    "encoder.blocks.0.resid_post": Site("jepa.encoder.encoder.layer.0", "encode", "frame_tokens"),
    "encoder.blocks.1.resid_post": Site("jepa.encoder.encoder.layer.1", "encode", "frame_tokens"),
    "encoder.norm": Site("jepa.encoder.layernorm", "encode", "frame_tokens"),
    "projector.out": Site("jepa.projector", "encode", "frame"),
    "action_encoder.out": Site("jepa.action_encoder", "predict", "sequence"),
    "predictor.input": Site("jepa.predictor.transformer.input_proj", "predict", "sequence"),
    "predictor.blocks.0.resid_post": Site(
        "jepa.predictor.transformer.layers.0", "predict", "sequence"
    ),
    "predictor.blocks.1.resid_post": Site(
        "jepa.predictor.transformer.layers.1", "predict", "sequence"
    ),
    "predictor.norm": Site("jepa.predictor.transformer.norm", "predict", "sequence"),
    "predictor.out": Site("jepa.pred_proj", "predict", "sequence_flat"),
}

# "Pinned activation ids" -- pasted from the commit before this change: `produce_activations`
# over `synthetic_dataset` (session fixture, 64 episodes), `select_windows(..., limit=8, seed=0)`,
# `sites=["encoder.blocks.0.resid_post", "projector.out"]`, on `_build_lewm_model()`.
_PINNED_WINDOWS = [841, 861, 890, 1602, 1633, 2145, 3421, 4148]
_PINNED_ACTIVATIONS_ID = "9b41ac2802ae627b10fdcd7255f1c625c68c6b6cc8f6e1db9b716c00c0bd5dad"


def test_previous_lewm_site_map_is_a_subset() -> None:
    """Scenario "Previous site map is a subset": every entry the LeWM adapter declared before
    this change is present and equal in the new map, and the only new entries are the three
    per-block sub-sites the `hf_vit` skeleton adds."""
    model = _build_lewm_model()
    site_map = model.sites()

    for name, site in _PREVIOUS_SITE_MAP.items():
        assert name in site_map, name
        assert site_map[name] == site, name

    new_names = set(site_map) - set(_PREVIOUS_SITE_MAP)
    expected_new_suffixes = {"attn_out", "mlp_out", "resid_mid"}
    for name in new_names:
        suffix = name.rsplit(".", 1)[-1]
        assert suffix in expected_new_suffixes, name
    assert new_names == {
        f"encoder.blocks.{i}.{suffix}" for i in range(_DEPTH) for suffix in expected_new_suffixes
    }


# =============================================================================================
# "Residual decomposition on a LeWM graph"
# =============================================================================================


def test_residual_decomposition_holds_at_every_lewm_encoder_block() -> None:
    """Scenario "Residual decomposition on a LeWM graph": every encoder site of a small LeWM
    graph, built from the training config and captured during one `encode` in evaluation mode,
    satisfies `resid_post = resid_pre + attn_out + mlp_out` and `resid_mid = resid_pre +
    attn_out` at every block and token within `1e-5`. Covers the failure mode "a skeleton role
    maps to a LeWM module whose output has the right shape and the wrong value"."""
    model = _build_lewm_model()
    assert not model.training
    pixels = torch.randint(0, 256, (2, 3, 3, _IMG_SIZE, _IMG_SIZE), dtype=torch.uint8)

    names = ["encoder.embed"]
    for i in range(_DEPTH):
        names += [
            f"encoder.blocks.{i}.resid_post",
            f"encoder.blocks.{i}.attn_out",
            f"encoder.blocks.{i}.mlp_out",
            f"encoder.blocks.{i}.resid_mid",
        ]

    with capture_sites(model, names) as acts, torch.no_grad():
        model.encode(pixels)

    resid_pre = acts["encoder.embed"]
    for i in range(_DEPTH):
        attn_out = acts[f"encoder.blocks.{i}.attn_out"]
        mlp_out = acts[f"encoder.blocks.{i}.mlp_out"]
        resid_mid = acts[f"encoder.blocks.{i}.resid_mid"]
        resid_post = acts[f"encoder.blocks.{i}.resid_post"]

        assert torch.allclose(resid_mid, resid_pre + attn_out, atol=1e-5), i
        assert torch.allclose(resid_post, resid_pre + attn_out + mlp_out, atol=1e-5), i
        resid_pre = resid_post


# =============================================================================================
# "resid_mid is read-only"
# =============================================================================================


def test_steering_resid_mid_is_rejected_naming_attn_out() -> None:
    """Scenario "resid_mid is read-only": steering `encoder.blocks.0.resid_mid` on a LeWM
    model is refused naming `encoder.blocks.0.attn_out`, before any hook is registered."""
    model = _build_lewm_model()
    pixels = torch.randint(0, 256, (1, 1, 3, _IMG_SIZE, _IMG_SIZE), dtype=torch.uint8)

    with pytest.raises(ValueError, match="encoder.blocks.0.attn_out"):
        with steer_sites(model, {"encoder.blocks.0.resid_mid": lambda x: x}):
            model.encode(pixels)


# =============================================================================================
# "Pinned activation ids"
# =============================================================================================


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset`, the same pattern
    `tests/core/test_activations.py::_composition` uses."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-activations-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def test_pinned_lewm_activation_id_unchanged(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """Scenario "Pinned activation ids": `activations` at `encoder.blocks.0.resid_post` and
    `projector.out`, requested on the small LeWM graph with the parameters used before this
    change, gives the artifact id pinned from the commit before this change -- this change's
    `sites()` rewrite must not move it. Covers the failure mode "an existing LeWM artifact id
    changes"."""
    combined, spec = _composition(synthetic_dataset)
    model = _build_lewm_model()
    windows = select_windows(combined, "test", limit=_LIMIT, rng=np.random.default_rng(0))
    assert windows == _PINNED_WINDOWS

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_activations(
        store=store,
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post", "projector.out"],
        selected_windows=windows,
    )

    assert artifact.hash == _PINNED_ACTIVATIONS_ID
