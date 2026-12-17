"""Contract tests for named model sites.

Task 1.1 covers every scenario reachable with the two synthetic-fixture models
(`resolve_model("synthetic:layered", ...)` and `resolve_model("synthetic:perfect", ...)`).
Task 1.2 adds the LeWM site map (spec.md "LeWM site map on a randomly initialized graph" and
"Projector site equals the latent"), built directly from the vendored modules the way
`tests/core/test_model_protocol.py::_build_lewm_model` does, at depth 2 so both scenarios have
two encoder blocks and two predictor blocks to check.

Each test names the spec.md scenario it covers.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf
from worldmodel_dx.core.model.protocol import Hookable, Site, capabilities_of
from worldmodel_dx.core.model.sites import capture_sites, steer_sites
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.config import SyntheticConfig

# The tiny, depth-2 LeWM graph this file builds directly for the LeWM site-map scenarios
# (task 1.2): same recipe as `test_model_protocol.py::_build_lewm_model`, but with two encoder
# blocks and two predictor blocks so "no `.blocks.2.` entry" has something to distinguish.
_EMBED_DIM = 16
_DEPTH = 2
_HEADS = 2
_IMG_SIZE = 32
_PATCH_SIZE = 16
_ACTION_DIM = 2
_HISTORY = 3
_N_PATCHES = (_IMG_SIZE // _PATCH_SIZE) ** 2


def _build_lewm_model() -> LewmModel:
    """A depth-2 `LewmModel` over a freshly initialized, untrained vendored graph -- see
    `test_model_protocol.py::_build_lewm_model`'s own docstring for the construction."""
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


def _pixels(model, batch: int, config: SyntheticConfig) -> torch.Tensor:
    """A `(batch, model.history, 3, canvas, canvas)` uint8 pixel history."""
    shape = (batch, model.history, 3, config.canvas_size, config.canvas_size)
    return torch.randint(0, 256, shape, dtype=torch.uint8)


# -- "Hookable declaration is honest" --------------------------------------------------------


def test_layered_synthetic_model_is_hookable_and_perfect_is_not(tmp_path) -> None:
    """Scenario "Both hookable adapters declare it" (restricted to the two synthetic-fixture
    adapters this task builds): `synthetic:layered` declares `Hookable`; a non-layered preset
    (`synthetic:perfect`) does not -- the failure mode "a non-layered synthetic preset reports
    Hookable" guarded against."""
    layered, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)
    perfect, _, _ = resolve_model("synthetic:perfect", outputs_root=tmp_path)

    assert isinstance(layered, Hookable)
    assert "Hookable" in capabilities_of(layered)
    assert "Hookable" in layered.capabilities()

    assert not isinstance(perfect, Hookable)
    assert "Hookable" not in capabilities_of(perfect)
    assert "Hookable" not in perfect.capabilities()


# -- "Unknown site names fail before any forward pass" ----------------------------------------


def test_capture_sites_rejects_unknown_name_before_registering_any_hook(tmp_path) -> None:
    """Scenario "Typo in a site name": `capture_sites` raises `ValueError` naming the unknown
    site and listing the declared sites, and registers no hook at all (not even for the valid
    name given alongside it) -- the failure mode "a name the model does not declare registers
    hooks before failing"."""
    model, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)

    with pytest.raises(ValueError, match="encoder.blok.1") as excinfo:
        with capture_sites(model, ["encoder.blocks.0.resid_post", "encoder.blok.1"]):
            pass

    assert "encoder.blocks.0.resid_post" in str(excinfo.value)
    assert len(model.model.encoder.blocks[0]._forward_hooks) == 0
    assert len(model.model.encoder.blocks[1]._forward_hooks) == 0


def test_capture_sites_raises_type_error_for_a_non_hookable_model(tmp_path) -> None:
    """Scenario "Model without sites": `capture_sites` on a model that is not `Hookable`
    raises `TypeError` naming the missing `Hookable` capability -- the failure mode "a
    non-hookable model fails late or with the wrong error"."""
    model, _, _ = resolve_model("synthetic:perfect", outputs_root=tmp_path)

    with pytest.raises(TypeError, match="Hookable"):
        with capture_sites(model, ["anything"]):
            pass


def test_steer_sites_rejects_unknown_name_before_registering_any_hook(tmp_path) -> None:
    """`steer_sites` has the same "fail before any forward pass" contract as `capture_sites`."""
    model, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)

    with pytest.raises(ValueError, match="encoder.blok.1"):
        with steer_sites(model, {"encoder.blok.1": lambda out: out}):
            pass

    assert len(model.model.encoder.blocks[0]._forward_hooks) == 0
    assert len(model.model.encoder.blocks[1]._forward_hooks) == 0


# -- "Steering a site changes everything downstream" -------------------------------------------


def test_steering_encoder_block1_shifts_the_latent_by_v_and_leaves_no_hook_behind(
    tmp_path,
) -> None:
    """Scenario "Known shift on the layered fixture": steering `encoder.blocks.1.resid_post`
    by adding a fixed vector `v` shifts every frame of the returned latent by exactly `v`
    (within 1e-6); once the `with`-block exits, encoding the same pixels again reproduces the
    unsteered baseline bitwise -- no hook survives (`core/model/hooks.py`'s own guarantee),
    covering the failure modes "an edit leaks past the block" and "an edit that changes shape
    is accepted" (the shape-changing edit below is rejected by the underlying `hooks.steer`)."""
    model, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=2, config=config)

    baseline = model.encode(pixels)
    latent_dim = baseline.shape[-1]
    v = torch.randn(latent_dim)

    with steer_sites(model, {"encoder.blocks.1.resid_post": lambda out: out + v}):
        steered = model.encode(pixels)

    assert torch.allclose(steered - baseline, v.expand_as(baseline), atol=1e-6)

    after = model.encode(pixels)
    assert torch.equal(after, baseline)

    with pytest.raises(ValueError, match="changed the output shape"):
        with steer_sites(model, {"encoder.blocks.1.resid_post": lambda out: out[:, :, :-1]}):
            model.encode(pixels)


def test_planning_cost_runs_through_the_steered_site(tmp_path) -> None:
    """Scenario "Planning cost runs through the sites": capturing
    `encoder.blocks.1.resid_post` while `get_cost` scores a batch of candidates holds a
    tensor, so a steer at that site would reach the planning cost -- the failure mode "a
    capture misses a downstream edit"."""
    model, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)
    config = SyntheticConfig(history=model.history)
    batch, n_candidates, horizon = 2, 3, 2
    pixels = _pixels(model, batch=batch, config=config)
    goal = torch.randint(
        0, 256, (batch, 3, config.canvas_size, config.canvas_size), dtype=torch.uint8
    )
    candidates = torch.zeros(batch, n_candidates, horizon, model.action_dim, dtype=torch.float32)
    info_dict = {"pixels": pixels, "goal": goal}

    with capture_sites(model, ["encoder.blocks.1.resid_post"]) as acts:
        cost = model.get_cost(info_dict, candidates)

    assert isinstance(acts["encoder.blocks.1.resid_post"], torch.Tensor)
    assert cost.shape == (batch, n_candidates)

    v = torch.randn(model.encode(pixels).shape[-1])
    with steer_sites(model, {"encoder.blocks.1.resid_post": lambda out: out + v}):
        steered_cost = model.get_cost(info_dict, candidates)
    assert not torch.allclose(steered_cost, cost)


def test_capture_sees_a_steer_registered_in_the_same_forward(tmp_path) -> None:
    """Scenario "Capture sees the edit": a site steered and a later site captured in the same
    forward reflects the edit, and the steered site's own capture returns the edited tensor --
    `encoder.blocks.1.resid_post`'s captured value has the steer applied, and it agrees exactly
    with what `projector.out` (read from block 1's CLS token) forwards downstream."""
    model, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=2, config=config)
    latent_dim = model.encode(pixels).shape[-1]
    v = torch.randn(latent_dim)

    with (
        steer_sites(model, {"encoder.blocks.1.resid_post": lambda out: out + v}),
        capture_sites(model, ["encoder.blocks.1.resid_post"]) as acts,
    ):
        steered_encode = model.encode(pixels)

    captured_cls = acts["encoder.blocks.1.resid_post"][:, 0, :]
    batch, length, dim = steered_encode.shape
    assert torch.equal(captured_cls, steered_encode.reshape(batch * length, dim))


# -- "Projector site equals the latent" --------------------------------------------------------


def test_projector_site_equals_the_latent_on_layered_synthetic(tmp_path) -> None:
    """Scenario "Projector site equals the latent" on `synthetic:layered`: the captured
    `projector.out` tensor, reshaped to `(B, T, D)`, is bitwise equal to `encode`'s own
    return value."""
    model, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=2, config=config)

    with capture_sites(model, ["projector.out"]) as acts:
        encoded = model.encode(pixels)

    batch, length, dim = encoded.shape
    reshaped = acts["projector.out"].reshape(batch, length, dim)
    assert torch.equal(reshaped, encoded)


def test_projector_site_equals_the_latent_on_lewm() -> None:
    """Scenario "Projector site equals the latent" on the LeWM adapter: the captured
    `projector.out` tensor, reshaped to `(B, T, D)`, is bitwise equal to `encode`'s own
    return value."""
    model = _build_lewm_model()
    pixels = torch.randint(0, 256, (2, 3, 3, _IMG_SIZE, _IMG_SIZE), dtype=torch.uint8)

    with capture_sites(model, ["projector.out"]) as acts:
        encoded = model.encode(pixels)

    batch, length, dim = encoded.shape
    reshaped = acts["projector.out"].reshape(batch, length, dim)
    assert torch.equal(reshaped, encoded)


# -- "LeWM site map on a randomly initialized graph" --------------------------------------------


def test_lewm_site_map_on_a_randomly_initialized_depth_2_graph() -> None:
    """Scenario "LeWM site map on a randomly initialized graph": a randomly initialized LeWM
    graph of depth 2 encodes two windows of three frames and predicts from a history of three
    with every declared site captured. Covers the failure modes "a declared LeWM site does not
    resolve on the graph", "a site fires zero or two times per call", "a layout does not match
    the tensor" and "the map lists blocks beyond the model's depth"."""
    model = _build_lewm_model()
    batch, length = 2, 3
    pixels = torch.randint(0, 256, (batch, length, 3, _IMG_SIZE, _IMG_SIZE), dtype=torch.uint8)
    latent_history = torch.randn(batch, model.history, _EMBED_DIM)
    actions = torch.randn(batch, model.history, _ACTION_DIM)

    site_map = model.sites()

    assert "encoder.blocks.0.resid_post" in site_map
    assert "encoder.blocks.1.resid_post" in site_map
    assert "predictor.blocks.0.resid_post" in site_map
    assert "predictor.blocks.1.resid_post" in site_map
    assert not any(".blocks.2." in name for name in site_map)

    encode_sites = [name for name, site in site_map.items() if site.stage == "encode"]
    predict_sites = [name for name, site in site_map.items() if site.stage == "predict"]

    with capture_sites(model, encode_sites) as acts:
        model.encode(pixels)

    n_tokens = 1 + _N_PATCHES
    for name in encode_sites:
        tensor = acts[name]
        assert tensor.shape[0] == batch * length
        if site_map[name].layout == "frame_tokens":
            assert tensor.shape[1] == n_tokens
        elif site_map[name].layout == "frame":
            assert tensor.ndim == 2

    with capture_sites(model, predict_sites) as acts:
        model.predict(latent_history, actions)

    for name in predict_sites:
        tensor = acts[name]
        layout = site_map[name].layout
        if layout == "sequence":
            assert tensor.shape[:2] == (batch, model.history)
        elif layout == "sequence_flat":
            assert tensor.shape[0] == batch * model.history


# -- Site's token and read-mode fields (backbone-adapter task 2.1) --------------------------


def test_site_rejects_cls_with_zero_prefix() -> None:
    """Failure mode "`Site` accepts `cls=True` with `prefix=0`": a CLS token cannot occupy a
    prefix of zero tokens."""
    with pytest.raises(ValueError, match="prefix"):
        Site("m", stage="encode", layout="frame_tokens", prefix=0, cls=True)


def test_site_rejects_negative_prefix() -> None:
    """Failure mode "`Site` accepts ... a negative prefix"."""
    with pytest.raises(ValueError, match="prefix"):
        Site("m", stage="encode", layout="frame_tokens", prefix=-1)


def test_site_rejects_index_with_read_input() -> None:
    """Failure mode "`Site` accepts ... an index with `read="input"`": an input hook reads the
    submodule's first positional input directly, so a tuple-output index is meaningless."""
    with pytest.raises(ValueError, match="index"):
        Site("m", stage="encode", layout="frame_tokens", read="input", index=0)


def test_existing_synthetic_sites_keep_default_token_and_read_fields(tmp_path) -> None:
    """Failure mode "an existing site changes its fields": every site of `synthetic:layered`
    keeps `prefix == 1`, `cls is True`, `read == "output"`, `index is None`."""
    model, _, _ = resolve_model("synthetic:layered", outputs_root=tmp_path)
    for name, site in model.sites().items():
        assert site.prefix == 1, name
        assert site.cls is True, name
        assert site.read == "output", name
        assert site.index is None, name


def test_existing_lewm_sites_keep_default_token_and_read_fields() -> None:
    """Same as above, for the LeWM adapter's own site map -- except `resid_mid`
    (`add-lewm-sub-sites`), whose site is honestly `read="input"` (it hooks a norm's input,
    not any submodule's own output; see `Site.read`'s own docstring)."""
    model = _build_lewm_model()
    for name, site in model.sites().items():
        assert site.prefix == 1, name
        assert site.cls is True, name
        if name.endswith(".resid_mid"):
            assert site.read == "input", name
        else:
            assert site.read == "output", name
        assert site.index is None, name


# A double declaring one `read="input"` site (a norm's input) and one `read="output"` site
# addressing a tuple element -- covers "capture_sites ignores a site's read or index" and
# "steer_sites registers a pre-hook for a read='input' site instead of refusing it before any
# hook exists".


class _TupleReadBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)

    def forward(self, x):
        return (self.norm(x), None)


class _MixedReadSitesModel(nn.Module):
    """Declares `block.resid_mid` (the norm's input, read-only) and `block.attn_out` (element 0
    of `block`'s tuple output, steerable) -- mirroring the backbone adapter's own `resid_mid`
    and `attn_out` relationship (design.md decision 2)."""

    def __init__(self) -> None:
        super().__init__()
        self.block = _TupleReadBlock()

    def forward(self, x):
        out, _ = self.block(x)
        return out

    def sites(self, mode: str | None = None) -> dict[str, Site]:
        return {
            "block.resid_mid": Site(
                "block.norm",
                stage="encode",
                layout="frame",
                read="input",
                steer_via="block.attn_out",
            ),
            "block.attn_out": Site("block", stage="encode", layout="frame", index=0),
        }


def test_capture_sites_reads_input_site_and_tuple_output_site() -> None:
    """`capture_sites` passes a site's `read` and `index` through to `hooks.capture`: the
    input-mode site captures the norm's input, and the tuple-index site captures element 0 of
    `block`'s output."""
    model = _MixedReadSitesModel()
    x = torch.randn(3, 4)

    with capture_sites(model, ["block.resid_mid", "block.attn_out"]) as acts:
        model(x)

    assert torch.equal(acts["block.resid_mid"], x)
    assert torch.allclose(acts["block.attn_out"], model.block.norm(x))


def test_steer_sites_rejects_read_only_site_before_any_hook() -> None:
    """Scenario "Steering resid_mid": steering a `read="input"` site is refused before any hook
    is registered, naming the site and its `steer_via` alternative."""
    model = _MixedReadSitesModel()

    with pytest.raises(ValueError, match="block.attn_out") as excinfo:
        with steer_sites(model, {"block.resid_mid": lambda t: t}):
            model(torch.randn(3, 4))

    assert "block.resid_mid" in str(excinfo.value)
    assert len(model.block.norm._forward_pre_hooks) == 0
    assert len(model.block._forward_hooks) == 0
