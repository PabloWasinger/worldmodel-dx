"""Contract tests for the model protocol.

Parametrized over the two adapters the change ships (`model_case`, below):

    "synthetic": `SyntheticModelAdapter` wrapping the `perfect` preset of `SyntheticModel`,
                 built the way `tests/conftest.py`'s `synthetic_model` fixture builds it, but
                 restricted to that one preset -- this file shadows `synthetic_model` with a
                 single-value `params` to get it (the shared fixture parametrizes over all
                 seven presets for `tests/synthetic/`, which this file has no use for: the
                 protocol contract does not vary by preset).
    "lewm":      a small `LewmModel` built directly from the vendored graph
                 (`families/lewm/{jepa,module,vit_hf}.py`) with freshly initialized, untrained
                 weights (embed 32, depth 1, heads 2, image 16, patch 8, action dim 2,
                 history 3) -- never a loaded checkpoint (`tests/core/test_lewm_loading.py` and
                 `tests/core/test_lewm_reference.py` cover loading and the reference encoding).

Each test names one requirement of the spec; the module names the design decision it pins.
"""

from __future__ import annotations

import dataclasses
import io

import pytest
import torch
from torch import nn

from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.families.lewm.module import MLP, ARPredictor, Embedder
from worldmodel_dx.core.model.families.lewm.vit_hf import vit_hf
from worldmodel_dx.core.model.protocol import (
    Costable,
    Decodes,
    Encodes,
    Predicts,
    RollsOut,
    capabilities_of,
)
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.model import SyntheticModel

# The tiny LeWM graph this file builds directly (task 2.1 of `add-model-protocol`): small
# enough to construct fresh in every test, never a loaded checkpoint.
_EMBED_DIM = 32
_DEPTH = 1
_HEADS = 2
_IMG_SIZE = 16
_PATCH_SIZE = 8
_ACTION_DIM = 2
_HISTORY = 3


def _build_lewm_model() -> LewmModel:
    """A `LewmModel` over a freshly initialized, untrained vendored graph (design "Contracts",
    decisions 2, 3 and 7): a HuggingFace ViT encoder (`vit_hf.py`), an `ARPredictor` and an
    `Embedder` action encoder, an `MLP` projector and `pred_proj` with `BatchNorm1d` norms --
    the buffers decision 7's frozen-adapter test exists to catch."""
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


@dataclasses.dataclass(frozen=True)
class ModelCase:
    """One adapter under test: its own pixel space and the configuration it was built with."""

    label: str
    model: object
    img_size: int
    expected_history: int
    expected_action_dim: int
    channels: int = 3

    def pixels(self, batch: int, length: int) -> torch.Tensor:
        """A `(batch, length, channels, img_size, img_size)` uint8 pixel history."""
        shape = (batch, length, self.channels, self.img_size, self.img_size)
        return torch.randint(0, 256, shape, dtype=torch.uint8)

    def goal_pixels(self, batch: int) -> torch.Tensor:
        """A `(batch, channels, img_size, img_size)` uint8 goal frame."""
        shape = (batch, self.channels, self.img_size, self.img_size)
        return torch.randint(0, 256, shape, dtype=torch.uint8)


@pytest.fixture
def synthetic_model(synthetic_config: SyntheticConfig) -> SyntheticModel:
    """Shadows `tests/conftest.py`'s `synthetic_model` fixture for this file: the model
    protocol's contract does not vary by preset, so this file needs exactly one of the seven
    that fixture parametrizes over for `tests/synthetic/`. Not itself parametrized (unlike the
    shared fixture): `model_case` reaches this indirectly via `request.getfixturevalue`, and
    pytest only applies a fixture's own parametrization to a test that requests it directly
    (as a named argument, not dynamically from inside another fixture's body) -- a single
    fixed preset sidesteps that rather than fighting it."""
    return SyntheticModel.from_preset("perfect", synthetic_config, seed=0)


@pytest.fixture(params=["synthetic", "lewm"])
def model_case(request: pytest.FixtureRequest) -> ModelCase:
    """One `ModelCase` per adapter (module docstring)."""
    if request.param == "synthetic":
        config: SyntheticConfig = request.getfixturevalue("synthetic_config")
        model: SyntheticModel = request.getfixturevalue("synthetic_model")
        return ModelCase(
            "synthetic",
            SyntheticModelAdapter(model),
            config.canvas_size,
            config.history,
            2,
        )
    return ModelCase("lewm", _build_lewm_model(), _IMG_SIZE, _HISTORY, _ACTION_DIM)


def test_declared_capabilities_match_runtime_protocol_checks(model_case: ModelCase) -> None:
    """Capability protocols with honest declarations: `capabilities()` equals the set computed
    by `capabilities_of` from `isinstance` checks, and both adapters declare `Encodes`,
    `Predicts`, `RollsOut` and `Costable` while excluding `Decodes` (spec.md "Declaration
    matches implementation"). The `lewm` case also declares `Hookable`
    (`add-model-sites` task 1.2): `LewmModel.sites()` makes it satisfy the protocol
    structurally, the same way the `synthetic` case here (the `perfect` preset, not
    `synthetic:layered`) correctly does not."""
    model = model_case.model
    declared = model.capabilities()
    expected = frozenset(cls.__name__ for cls in (Encodes, Predicts, RollsOut, Costable))
    if model_case.label == "lewm":
        expected |= {"Hookable"}

    assert declared == capabilities_of(model)
    assert declared == expected
    assert isinstance(model, Encodes)
    assert isinstance(model, Predicts)
    assert isinstance(model, RollsOut)
    assert isinstance(model, Costable)
    assert not isinstance(model, Decodes)
    assert Decodes.__name__ not in declared


def test_encode_predict_roll_out_shapes_match_the_tensor_layout(model_case: ModelCase) -> None:
    """Tensor layout: a batch of two windows encoded, predicted and rolled out for four steps
    has the shapes `encode -> (B, T, D)`, `predict -> (B, 1, D)`, `roll_out -> (B, H, D)`,
    with `D` the adapter's own latent dimension (spec.md "Shapes on both adapters")."""
    model = model_case.model
    batch = 2
    pixels = model_case.pixels(batch, model.history)

    latents = model.encode(pixels)
    assert latents.shape[:2] == (batch, model.history)
    assert latents.dtype == torch.float32
    latent_dim = latents.shape[2]

    actions = torch.zeros(batch, model.history, model.action_dim, dtype=torch.float32)
    next_latent = model.predict(latents, actions)
    assert next_latent.shape == (batch, 1, latent_dim)
    assert next_latent.dtype == torch.float32

    horizon = 4
    action_sequence = torch.zeros(batch, horizon, model.action_dim, dtype=torch.float32)
    rolled_out = model.roll_out(latents, action_sequence)
    assert rolled_out.shape == (batch, horizon, latent_dim)
    assert rolled_out.dtype == torch.float32


def test_get_cost_shape_for_eight_candidates_of_horizon_five(model_case: ModelCase) -> None:
    """Planning cost with stable-worldmodel's signature: eight candidates of horizon five
    scored for a batch of two returns `(2, 8)` (spec.md "Cost shape on both adapters")."""
    model = model_case.model
    batch, n_candidates, horizon = 2, 8, 5
    info_dict = {
        "pixels": model_case.pixels(batch, model.history),
        "goal": model_case.goal_pixels(batch),
    }
    candidates = torch.zeros(batch, n_candidates, horizon, model.action_dim, dtype=torch.float32)

    cost = model.get_cost(info_dict, candidates)

    assert cost.shape == (batch, n_candidates)


def test_repeated_encode_is_bitwise_equal(model_case: ModelCase) -> None:
    """Deterministic and frozen adapters: the same pixels encoded twice are bitwise identical
    (spec.md "Repeated encode")."""
    model = model_case.model
    pixels = model_case.pixels(2, model.history)

    first = model.encode(pixels)
    second = model.encode(pixels)

    assert torch.equal(first, second)


def test_state_dict_is_byte_identical_after_a_forward(model_case: ModelCase) -> None:
    """Deterministic and frozen adapters: a forward pass leaves the state dictionary
    byte-identical -- catches BatchNorm buffers that keep moving when an adapter is not
    actually frozen (design.md decision 7; spec.md "Buffers after a forward")."""
    model = model_case.model
    pixels = model_case.pixels(2, model.history)

    before = io.BytesIO()
    torch.save(model.state_dict(), before)

    model.encode(pixels)

    after = io.BytesIO()
    torch.save(model.state_dict(), after)

    assert before.getvalue() == after.getvalue()


def test_declares_latent_layout_history_action_dim(model_case: ModelCase) -> None:
    """`latent_layout`, `history` and `action_dim` are declared and match the configuration
    each case was built with (proposal.md "Verification")."""
    model = model_case.model
    assert model.latent_layout == "vector"
    assert model.history == model_case.expected_history
    assert model.action_dim == model_case.expected_action_dim


# -- device placement (regression: task 1.1 loads `run:` models onto the runner's selected
# accelerator; `LewmModel` must move every tensor it touches at call time to match, not just
# its own parameters/buffers) ----------------------------------------------------------------


def _lewm_model_case_on(device: torch.device) -> ModelCase:
    """A fresh `LewmModel` (`_build_lewm_model`) moved wholesale to `device` via
    `nn.Module.to` -- this moves every registered parameter and buffer (including the
    `BatchNorm1d` running stats and, notably, does *not* move `action_scaler`: it is a plain
    tensor pair, not a registered buffer, so a caller assigning it after `.to()` -- exactly
    what `resolve_model`'s `run:` branch does -- can still leave it on a different device,
    the scenario this test exercises)."""
    model = _build_lewm_model().to(device)
    return ModelCase("lewm", model, _IMG_SIZE, _HISTORY, _ACTION_DIM)


def _assert_encode_predict_roll_out_get_cost_land_on(
    model_case: ModelCase, device: torch.device
) -> None:
    """Runs `encode`, `predict`, `roll_out` and `get_cost` with CPU inputs and a CPU
    `action_scaler` against a model living on `device`, and asserts every output lands on
    `device` -- the model never silently falls back to computing on CPU, which would either
    mask the mismatch or (as it did before this fix) raise a cross-device `RuntimeError`."""
    model = model_case.model
    batch = 2
    cpu_mean = torch.zeros(1, model.action_dim)
    cpu_std = torch.ones(1, model.action_dim)
    model.action_scaler = (cpu_mean, cpu_std)

    pixels = model_case.pixels(batch, model.history)
    assert pixels.device.type == "cpu"

    latents = model.encode(pixels)
    assert latents.device.type == device.type

    actions = torch.zeros(batch, model.history, model.action_dim, dtype=torch.float32)
    assert actions.device.type == "cpu"
    next_latent = model.predict(latents, actions)
    assert next_latent.device.type == device.type

    horizon = 4
    action_sequence = torch.zeros(batch, horizon, model.action_dim, dtype=torch.float32)
    rolled_out = model.roll_out(latents, action_sequence)
    assert rolled_out.device.type == device.type

    info_dict = {
        "pixels": model_case.pixels(batch, model.history),
        "goal": model_case.goal_pixels(batch),
    }
    candidates = torch.zeros(batch, 3, horizon, model.action_dim, dtype=torch.float32)
    cost = model.get_cost(info_dict, candidates)
    assert cost.device.type == device.type


def test_lewm_model_on_a_meta_device_moves_every_call_time_tensor_there() -> None:
    """spec.md "Model and producers share a device" (task 1.1) extended to the adapter: a
    `LewmModel` moved to a non-CPU device (here a `meta` sentinel, always available, no
    accelerator needed) still runs `encode`/`predict`/`roll_out`/`get_cost` against CPU
    inputs and a CPU `action_scaler`, landing every output on that device -- `self.device`
    (the adapter's own parameters) is what every input tensor is moved to before use, not
    whatever device the caller happened to hand tensors in on."""
    device = torch.device("meta")
    model_case = _lewm_model_case_on(device)
    _assert_encode_predict_roll_out_get_cost_land_on(model_case, device)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_lewm_model_on_mps_moves_every_call_time_tensor_there() -> None:
    """Same as the `meta`-device test above, on real MPS hardware -- catches anything a
    symbolic `meta`-device pass could hide (MPS has real per-op device-mismatch checks a
    shape-only `meta` pass never exercises)."""
    device = torch.device("mps")
    model_case = _lewm_model_case_on(device)
    _assert_encode_predict_roll_out_get_cost_land_on(model_case, device)
