"""Tests for ``jepa_interp.models.hooks``.

Tests run on CPU with a tiny ``nn.Sequential`` stand-in instead of a real
JEPA: the hooks API is built on the generic ``nn.Module`` contract
(``get_submodule``, ``register_forward_hook``), so the JEPA's specifics are
irrelevant to what is being validated here.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from worldmodel_dx.core.model.hooks import capture, steer


def _toy_model() -> nn.Module:
    """A tiny network with two named submodules to hook on."""
    return nn.Sequential(
        nn.Linear(4, 8),
        nn.Linear(8, 2),
    )


def _named_toy_model() -> nn.Module:
    """A model exposing dotted submodule paths."""

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)

        def forward(self, x):
            return self.fc(x)

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Inner()
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            return self.head(self.encoder(x))

    return Outer()


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------


def test_capture_basic_single_name():
    model = _toy_model()
    x = torch.randn(3, 4)

    with capture(model, ["0"]) as acts:
        out = model(x)

    assert "0" in acts
    assert acts["0"].shape == (3, 8)
    assert torch.allclose(acts["0"], model[0](x))
    assert out.shape == (3, 2)


def test_capture_multiple_names_same_forward():
    model = _toy_model()
    x = torch.randn(3, 4)

    with capture(model, ["0", "1"]) as acts:
        model(x)

    assert set(acts.keys()) == {"0", "1"}
    assert acts["0"].shape == (3, 8)
    assert acts["1"].shape == (3, 2)


def test_capture_removes_hooks_on_exit():
    model = _toy_model()
    x = torch.randn(3, 4)

    with capture(model, ["0"]):
        model(x)

    # After the with-block, no forward hooks should remain on the submodule.
    assert len(model[0]._forward_hooks) == 0


def test_capture_removes_hooks_on_exception():
    model = _toy_model()

    with pytest.raises(RuntimeError, match="boom"):
        with capture(model, ["0"]):
            raise RuntimeError("boom")

    assert len(model[0]._forward_hooks) == 0


def test_capture_clones_and_detaches():
    model = _toy_model()
    x = torch.randn(3, 4, requires_grad=True)

    with capture(model, ["0"]) as acts:
        out = model(x)

    # Captured tensor is detached: no grad_fn.
    assert acts["0"].grad_fn is None
    # The original forward output, on the other hand, is still in the graph.
    assert out.grad_fn is not None


def test_capture_supports_dotted_submodule_names():
    model = _named_toy_model()
    x = torch.randn(2, 4)

    with capture(model, ["encoder.fc"]) as acts:
        model(x)

    assert acts["encoder.fc"].shape == (2, 4)


def test_capture_last_call_wins_when_submodule_runs_twice():
    model = _toy_model()

    with capture(model, ["0"]) as acts:
        model(torch.zeros(1, 4))
        model(torch.ones(1, 4))

    expected = model[0](torch.ones(1, 4))
    assert torch.allclose(acts["0"], expected)


@pytest.mark.parametrize(
    ("factory", "hook_attr"),
    [
        (lambda model: capture(model, ["0", "missing"]), "_forward_hooks"),
        (
            lambda model: steer(
                model,
                {"0": lambda out: out, "missing": lambda out: out},
            ),
            "_forward_hooks",
        ),
        (
            lambda model: steer(
                model,
                {"0": lambda out: out, "missing": lambda out: out},
                when="pre",
            ),
            "_forward_pre_hooks",
        ),
        (
            # Mixed input + output capture: "0" is requested as an input (pre-hook), "missing"
            # fails to resolve -- the earlier pre-hook must be cleaned up too.
            lambda model: capture(model, ["0", "missing"], inputs=("0",)),
            "_forward_pre_hooks",
        ),
        (
            # Mixed tuple-index steer: "0" edits output index 0 (never fires here, since no
            # forward runs), "missing" fails to resolve.
            lambda model: steer(
                model,
                {"0": lambda out: out, "missing": lambda out: out},
                indices={"0": 0},
            ),
            "_forward_hooks",
        ),
    ],
)
def test_setup_failure_removes_hooks_registered_before_invalid_name(factory, hook_attr):
    model = _toy_model()

    with pytest.raises(AttributeError):
        with factory(model):
            pass

    assert len(getattr(model[0], hook_attr)) == 0


# ---------------------------------------------------------------------------
# steer
# ---------------------------------------------------------------------------


def test_steer_replaces_output():
    model = _toy_model()
    x = torch.randn(3, 4)

    baseline = model(x)

    # Replace the first layer's output by ZEROS; the second layer should now
    # receive zeros and output ``bias_1``.
    with steer(model, {"0": lambda out: torch.zeros_like(out)}):
        steered = model(x)

    expected = model[1](torch.zeros(3, 8))
    assert torch.allclose(steered, expected)
    assert not torch.allclose(steered, baseline)


def test_steer_propagates_into_downstream_layers():
    model = _toy_model()
    x = torch.randn(3, 4)

    v = torch.randn(8)

    with steer(model, {"0": lambda out: out + v}):
        steered = model(x)

    # Manual replay: layer-0 output plus v, then through layer-1.
    expected = model[1](model[0](x) + v)
    assert torch.allclose(steered, expected)


def test_steer_removes_hooks_on_exit():
    model = _toy_model()
    x = torch.randn(3, 4)

    with steer(model, {"0": lambda out: out * 0}):
        model(x)

    assert len(model[0]._forward_hooks) == 0
    # And the model is back to its natural behavior.
    assert torch.allclose(model(x), model(x))


def test_steer_validates_shape_mismatch():
    model = _toy_model()
    x = torch.randn(3, 4)

    with pytest.raises(ValueError, match="changed the output shape"):
        with steer(model, {"0": lambda out: out[:, :4]}):
            model(x)

    # Hook is still cleaned up after the error.
    assert len(model[0]._forward_hooks) == 0


def test_steer_validates_non_tensor_return():
    model = _toy_model()
    x = torch.randn(3, 4)

    with pytest.raises(TypeError, match="returned a non-tensor"):
        with steer(model, {"0": lambda out: "not a tensor"}):
            model(x)


def test_capture_and_steer_compose():
    model = _toy_model()
    x = torch.randn(3, 4)

    v = torch.randn(8)

    with steer(model, {"0": lambda out: out + v}), capture(model, ["0"]) as acts:
        model(x)

    # ``capture`` sees the steered value (the steer hook ran first).
    expected = model[0](x) + v
    assert torch.allclose(acts["0"], expected)


# ---------------------------------------------------------------------------
# steer(when="pre") -- input pre-hooks
# ---------------------------------------------------------------------------


class _TwoArgBlock(nn.Module):
    """A submodule taking two positional tensor inputs, like
    ``JEPA.predictor(emb, act_emb)``."""

    def forward(self, emb, act):
        return emb + act


class _TwoArgModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _TwoArgBlock()

    def forward(self, emb, act):
        return self.block(emb, act)


def test_steer_pre_edits_first_input_only():
    model = _TwoArgModel()
    emb = torch.randn(3, 4)
    act = torch.randn(3, 4)
    v = torch.randn(4)

    # The pre-hook edits the predictor's INPUT embedding; the second input
    # (act) passes through untouched -- this is the g(P(z+v)) semantics that an
    # output hook could not express.
    with steer(model, {"block": lambda x: x + v}, when="pre"):
        out = model(emb, act)

    assert torch.allclose(out, (emb + v) + act)


def test_steer_pre_matches_manual_input_edit():
    model = _TwoArgModel()
    emb = torch.randn(3, 4)
    act = torch.randn(3, 4)
    v = torch.randn(4)

    with steer(model, {"block": lambda x: x + v}, when="pre"):
        steered = model(emb, act)

    assert torch.allclose(steered, model(emb + v, act))


def test_steer_pre_removes_hooks_on_exit():
    model = _TwoArgModel()

    with steer(model, {"block": lambda x: x + 1.0}, when="pre"):
        model(torch.zeros(1, 4), torch.zeros(1, 4))

    assert len(model.block._forward_pre_hooks) == 0


def test_steer_pre_validates_shape_mismatch():
    model = _TwoArgModel()

    with pytest.raises(ValueError, match="changed the input"):
        with steer(model, {"block": lambda x: x[:, :2]}, when="pre"):
            model(torch.randn(3, 4), torch.randn(3, 4))

    assert len(model.block._forward_pre_hooks) == 0


def test_steer_rejects_unknown_when():
    model = _toy_model()

    with pytest.raises(ValueError, match="'post' or 'pre'"):
        with steer(model, {"0": lambda out: out}, when="sideways"):
            model(torch.randn(1, 4))


# ---------------------------------------------------------------------------
# capture(inputs=...) and tuple outputs (backbone-adapter design decision 4)
# ---------------------------------------------------------------------------


class _TupleBlock(nn.Module):
    """A submodule that returns a tuple ``(tensor, None)``, like a transformer layer whose
    second element (e.g. attention weights) is not requested. Contains a `LayerNorm`, whose
    *input* is the site under test for "Capture a submodule's input"."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)

    def forward(self, x):
        return (self.norm(x), None)


class _TupleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _TupleBlock()

    def forward(self, x):
        out, _ = self.block(x)
        return out


def test_capture_a_submodules_input():
    """Scenario "Capture a submodule's input": the input of `block.norm` is captured during a
    forward pass; the captured tensor equals the tensor `norm` received, as a detached clone."""
    model = _TupleModel()
    x = torch.randn(3, 4)

    with capture(model, ["block.norm"], inputs=("block.norm",)) as acts:
        model(x)

    assert torch.equal(acts["block.norm"], x)
    assert acts["block.norm"].grad_fn is None
    assert acts["block.norm"].data_ptr() != x.data_ptr()


def test_capture_input_rejects_no_positional_args():
    """A submodule invoked with no positional inputs cannot serve an input capture."""

    class _NoArgBlock(nn.Module):
        def forward(self):
            return torch.zeros(1)

    class _NoArgModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = _NoArgBlock()

        def forward(self):
            return self.block()

    model = _NoArgModel()

    with pytest.raises(ValueError, match="no positional inputs"):
        with capture(model, ["block"], inputs=("block",)):
            model()


def test_capture_and_steer_tuple_output_element():
    """Scenario "Tuple outputs": element 0 of `block`'s tuple output is captured and then
    steered by adding a vector -- the capture holds (unsteered) element 0, downstream sees
    element 0 plus the vector, and the remaining element (`None`) is passed through
    unchanged."""
    model = _TupleModel()
    x = torch.randn(3, 4)
    v = torch.randn(4)

    baseline_elem0 = model.block.norm(x)

    with (
        capture(model, ["block"], indices={"block": 0}) as acts,
        steer(model, {"block": lambda t: t + v}, indices={"block": 0}),
    ):
        out_tuple = model.block(x)

    assert torch.allclose(acts["block"], baseline_elem0)
    assert acts["block"].grad_fn is None
    assert torch.allclose(out_tuple[0], baseline_elem0 + v)
    assert out_tuple[1] is None


def test_capture_non_tensor_element_raises():
    """Scenario "Non-tensor element": capturing element 1 of `block`'s tuple output (`None`)
    raises, naming the submodule and the element index."""
    model = _TupleModel()
    x = torch.randn(3, 4)

    with pytest.raises(TypeError, match="block") as excinfo:
        with capture(model, ["block"], indices={"block": 1}):
            model(x)

    assert "1" in str(excinfo.value)


def test_steer_non_tensor_element_raises():
    """`steer` with `indices` raises the same way as `capture` when the addressed element is
    not a tensor."""
    model = _TupleModel()
    x = torch.randn(3, 4)

    with pytest.raises(TypeError, match="block") as excinfo:
        with steer(model, {"block": lambda t: t}, indices={"block": 1}):
            model(x)

    assert "1" in str(excinfo.value)


def test_capture_tuple_index_rejects_non_tuple_output():
    """Requesting a tuple index on a submodule that does not return a tuple raises, naming the
    submodule, rather than indexing into a tensor silently."""
    model = _toy_model()
    x = torch.randn(3, 4)

    with pytest.raises(TypeError, match="'0'"):
        with capture(model, ["0"], indices={"0": 0}):
            model(x)
