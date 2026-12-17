"""Known-answer tests for `site_jacobians`.

Task 2.1's own red phase: `worldmodel_dx.synthetic.linear` and
`core/model/sites.py::site_jacobians` do not exist yet when this file is written, so every
test below fails on import (or on `AttributeError`) until they are implemented.

Every closed-form check below computes its own expected Jacobian directly from
`LinearSyntheticModel`'s own exposed matrices (`self.A`, `self.R`, `self.M1`, `self.S`,
`self.P`, `self.Cmix`, `self.Wpos`), never by calling `site_jacobians` a second time -- an
independent computation of the same number, exactly what a known-answer test needs.

Each test names the spec.md scenario or design.md failure mode it covers.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.model.protocol import Site
from worldmodel_dx.core.model.sites import capture_sites, site_jacobians, steer_sites
from worldmodel_dx.core.runner.preflight import validate_lens_declaration
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.data import SyntheticDataset

_OUTPUTS_ROOT = "unused-outputs-root"
_MODEL_IDENTITY = {"kind": "synthetic-linear", "seed": 0}
_DEVICE = torch.device("cpu")


def _linear_model():
    model, _identity, _scaler = resolve_model("synthetic:linear", outputs_root=_OUTPUTS_ROOT)
    return model


def _layered_model():
    model, _identity, _scaler = resolve_model("synthetic:layered", outputs_root=_OUTPUTS_ROOT)
    return model


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (`tests/core/test_producers.py::_composition`'s
    own pattern, task 3.1's own docstring)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-jacobian-lens-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _one_frame_pixels(batch: int) -> torch.Tensor:
    """One frame per window -- the convention an encode-stage target needs (design.md decision
    2, `sites.py::site_jacobians`'s own docstring): the target's own capture then already has
    one row per window, with no frame axis to fold."""
    return torch.randint(0, 256, (batch, 1, 3, 64, 64), dtype=torch.uint8)


def _context_pixels(batch: int, context: int) -> torch.Tensor:
    """`context` frames per window -- what a predict-stage target needs to build its own
    context (design.md decision 1: "`call` runs `encode`, or `encode` followed by `predict` on
    the resulting latents")."""
    return torch.randint(0, 256, (batch, context, 3, 64, 64), dtype=torch.uint8)


# -- "Encoder block to latent" -----------------------------------------------------------------


def test_encoder_block1_to_projector_out_matches_the_fixtures_own_p_matrix() -> None:
    """spec.md "Encoder block to latent": `encoder.blocks.1.resid_post -> projector.out`'s
    stored Jacobian equals the fixture's own `P` (module docstring: `projector.out = P @
    encoder.blocks.1`'s own CLS) within 1e-5 relative Frobenius error -- covers the failure
    mode "a Jacobian off the closed form: wrong position, transposed, or summed instead of
    averaged over windows" (a wrong position or a summed-not-per-window Jacobian would not
    equal the same `P` for every window)."""
    model = _linear_model()
    batch = 5
    pixels = _one_frame_pixels(batch)

    result = site_jacobians(
        model,
        ["encoder.blocks.1.resid_post"],
        "projector.out",
        lambda: model.encode(pixels),
    )
    jacobian = result.jacobian["encoder.blocks.1.resid_post"]

    expected = model.model.P.unsqueeze(0).expand(batch, -1, -1)
    rel_error = (jacobian - expected).norm() / expected.norm()
    assert rel_error < 1e-5
    assert not result.disconnected


# -- "Encoder block to one-step prediction" --------------------------------------------------


def test_encoder_block0_to_predictor_out_matches_the_closed_form_chain() -> None:
    """spec.md "Encoder block to one-step prediction": `encoder.blocks.0.resid_post ->
    predictor.out`'s stored Jacobian equals `Wpos @ P @ [M1 | 0] * Cmix[-1, -1]` within 1e-5
    relative Frobenius error -- the chain through the projector and the predictor (module
    docstring: `encoder.blocks.1`'s own CLS reads only the first `D_A` dimensions of block 0's
    own CLS through `M1`, so the columns beyond `D_A` -- `R @ u`'s own half -- are zero: the
    fixture's own "a dimension outside `u_used` is decodable ... but not transported").
    `Cmix[-1, -1]` is the causal mix's own self-coefficient for the last context position,
    since the source and the target are both read at the window's last observed frame (design.md
    decision 2)."""
    model = _linear_model()
    batch = 5
    context = model.history
    pixels = _context_pixels(batch, context)
    actions = torch.randn(batch, context, model.action_dim)

    def call() -> torch.Tensor:
        latents = model.encode(pixels)
        return model.predict(latents[:, -context:], actions[:, -context:])

    result = site_jacobians(model, ["encoder.blocks.0.resid_post"], "predictor.out", call)
    jacobian = result.jacobian["encoder.blocks.0.resid_post"]

    fixture = model.model
    d_a = fixture.A.shape[0]
    state_dim = fixture.R.shape[0]
    m1_padded = torch.cat([fixture.M1, torch.zeros(fixture.M1.shape[0], state_dim)], dim=1)
    self_coefficient = fixture.Cmix[context - 1, context - 1]
    expected = (fixture.Wpos @ fixture.P @ m1_padded) * self_coefficient
    expected = expected.unsqueeze(0).expand(batch, -1, -1)

    assert jacobian.shape == (batch, fixture.Wpos.shape[0], d_a + state_dim)
    rel_error = (jacobian - expected).norm() / expected.norm()
    assert rel_error < 1e-5
    assert not result.disconnected


# -- "Predictor block to prediction" ---------------------------------------------------------


def test_predictor_block0_to_predictor_out_matches_the_fixtures_own_wpos() -> None:
    """spec.md "Predictor block to prediction": `predictor.blocks.0.resid_post ->
    predictor.out`'s stored Jacobian equals the fixture's own `Wpos` (module docstring:
    `predictor.out` reads the mixed sequence's own last position through `Wpos`) within 1e-5
    relative Frobenius error."""
    model = _linear_model()
    batch = 3
    context = model.history
    pixels = _context_pixels(batch, context)
    actions = torch.randn(batch, context, model.action_dim)

    def call() -> torch.Tensor:
        latents = model.encode(pixels)
        return model.predict(latents[:, -context:], actions[:, -context:])

    result = site_jacobians(model, ["predictor.blocks.0.resid_post"], "predictor.out", call)
    jacobian = result.jacobian["predictor.blocks.0.resid_post"]

    expected = model.model.Wpos.unsqueeze(0).expand(batch, -1, -1)
    rel_error = (jacobian - expected).norm() / expected.norm()
    assert rel_error < 1e-5
    assert not result.disconnected


# -- "Block not read downstream" (spec.md "Disconnected sources") ----------------------------


def test_layered_block0_to_projector_out_is_zero_and_disconnected() -> None:
    """spec.md "Block not read downstream": on `synthetic:layered`, `encoder.blocks.0
    .resid_post` never reaches `projector.out` (`synthetic/layered.py`'s own module docstring:
    "token 2 carries the model's own latent ... [block 0's forward] fires the hook; not read
    downstream"), so its stored Jacobian is all zeros and it is reported disconnected --
    covers the failure mode "a disconnected source raising instead of giving zeros"."""
    model = _layered_model()
    batch = 4
    pixels = _one_frame_pixels(batch)

    result = site_jacobians(
        model,
        ["encoder.blocks.0.resid_post"],
        "projector.out",
        lambda: model.encode(pixels),
    )
    jacobian = result.jacobian["encoder.blocks.0.resid_post"]

    assert result.disconnected == frozenset({"encoder.blocks.0.resid_post"})
    assert torch.equal(jacobian, torch.zeros_like(jacobian))


# -- "A mixed-connectivity source is not disconnected" (review fix, device + semantics) --------


class _SelectiveConnect(torch.autograd.Function):
    """`torch.cat([2 * x, const_half], dim=-1)`, but `backward` reports `None` for `x` on any
    target dimension whose own one-hot cotangent lands entirely in the `const_half` half
    (review fix): plain `torch.cat` cannot produce this -- its backward always attempts `x`'s
    gradient whenever *any* output column is queried, regardless of which slice contributed
    that column (`needs_input_grad` is fixed per op, not per queried element), so it can only
    give a source that is uniformly connected or uniformly disconnected across every target
    dimension. A genuinely *mixed* source -- reached by some target dimensions, not others --
    needs a hand-written `backward` that inspects `grad_output` itself, the one way to
    reproduce the exact shape of bug the review found: `site_jacobians` used to mark a source
    disconnected the moment *any* target dimension's gradient came back `None`, even when
    other dimensions were genuinely connected, and built that dimension's zero row with a bare
    CPU `torch.zeros` (no `device`/`dtype`), which fails `torch.stack` once a
    genuinely-connected dimension's row lives on an accelerator."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, const_half: torch.Tensor) -> torch.Tensor:
        ctx.half = x.shape[-1]
        return torch.cat([2.0 * x, const_half], dim=-1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_x = grad_output[:, : ctx.half] * 2.0
        if torch.all(grad_x == 0):
            return None, None
        return grad_x, None


class _MixedConnectivityModel(torch.nn.Module):
    """A tiny `Hookable` model whose single source reaches only *some* target dimensions
    (review fix), via `_SelectiveConnect`: `source` is `D_SOURCE`-wide; `target`'s first half
    is `2 * source[:, :half]` (a real gradient path), its second half a constant the source
    never reaches at all."""

    d_source = 4

    def __init__(self) -> None:
        super().__init__()
        self.src = torch.nn.Identity()
        self.tgt = torch.nn.Identity()

    def sites(self, mode: str | None = None) -> dict[str, Site]:
        return {
            "source": Site(module="src", stage="encode", layout="frame"),
            "target": Site(module="tgt", stage="encode", layout="frame"),
        }

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.src(pixels)
        half = self.d_source // 2
        const_half = torch.zeros(x.shape[0], half, device=x.device, dtype=x.dtype)
        return self.tgt(_SelectiveConnect.apply(x[:, :half], const_half))


def _mixed_connectivity_case(device: torch.device) -> None:
    """Shared body for the CPU and MPS mixed-connectivity checks (review fix)."""
    torch.manual_seed(0)
    batch = 3
    model = _MixedConnectivityModel().to(device)
    pixels = torch.randn(batch, model.d_source, device=device)

    result = site_jacobians(model, ["source"], "target", lambda: model.encode(pixels))
    jacobian = result.jacobian["source"]

    assert "source" not in result.disconnected
    half = model.d_source // 2
    assert torch.equal(
        jacobian[:, half:, :], torch.zeros(batch, half, model.d_source, device=device)
    )
    expected_top = torch.zeros(batch, half, model.d_source, device=device)
    for d in range(half):
        expected_top[:, d, d] = 2.0
    assert torch.equal(jacobian[:, :half, :], expected_top)
    assert jacobian.device.type == device.type


def test_mixed_connectivity_source_is_not_disconnected_and_zero_rows_are_exact() -> None:
    """Review fix: a source reached by some but not all target dimensions is reported
    connected (`site_jacobians` used to disconnect it on the first unreachable dimension), and
    the dimensions it does not reach still get an exact zero row -- covers the failure mode "a
    mixed-connectivity source scores as fully disconnected"."""
    _mixed_connectivity_case(torch.device("cpu"))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mixed_connectivity_source_on_mps_does_not_fail_torch_stack() -> None:
    """Review fix: the same mixed-connectivity case on MPS -- before the fix, the disconnected
    dimension's zero row was a bare CPU `torch.zeros(...)` with no `device`/`dtype`, so
    `torch.stack`-ing it beside the genuinely-connected (MPS) rows raised (never on CPU, where
    every tensor already lives on the same device)."""
    _mixed_connectivity_case(torch.device("mps"))


# -- "A source that fires twice silently accumulating" ----------------------------------------


def test_a_source_firing_twice_in_one_call_raises() -> None:
    """Failure mode "a source that fires twice silently accumulating": a `call` that runs
    `model.encode` twice inside one `site_jacobians` invocation raises, naming the source,
    rather than silently accumulating a wrong Jacobian over two forward passes."""
    model = _linear_model()
    pixels = _one_frame_pixels(2)

    def call_twice() -> None:
        model.encode(pixels)
        model.encode(pixels)

    try:
        site_jacobians(model, ["encoder.blocks.1.resid_post"], "projector.out", call_twice)
    except ValueError as excinfo:
        assert "encoder.blocks.1.resid_post" in str(excinfo)
    else:
        raise AssertionError("site_jacobians did not raise for a source firing twice")


# -- "The model stays frozen" ------------------------------------------------------------------


def test_parameters_requires_grad_and_grad_and_hooks_are_unchanged_after_fitting() -> None:
    """spec.md "Parameters and hooks after fitting": every parameter tensor equals its value
    before the run, no parameter has `requires_grad` set or a `.grad`, and no forward hook
    remains on any module -- covers the failure mode "gradients leaking into parameters, or a
    hook left registered"."""
    model = _linear_model()
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    pixels = _one_frame_pixels(3)

    site_jacobians(
        model,
        ["encoder.blocks.1.resid_post"],
        "projector.out",
        lambda: model.encode(pixels),
    )

    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]), name
        assert not param.requires_grad, name
        assert param.grad is None, name

    for module in model.modules():
        assert len(module._forward_hooks) == 0
        assert len(module._forward_pre_hooks) == 0


def test_activations_producer_on_the_same_model_object_is_unaffected() -> None:
    """spec.md "Later producers are unaffected": `capture_sites` on the same model object,
    called after `site_jacobians`, still detaches by default and reproduces the unsteered
    baseline bitwise -- no hook or graph state survives `site_jacobians`' own `with`-blocks."""
    model = _linear_model()
    pixels = _one_frame_pixels(3)

    with capture_sites(model, ["projector.out"]) as acts:
        model.encode(pixels)
    baseline = acts["projector.out"].clone()

    site_jacobians(
        model,
        ["encoder.blocks.1.resid_post"],
        "projector.out",
        lambda: model.encode(pixels),
    )

    with capture_sites(model, ["projector.out"]) as acts:
        model.encode(pixels)
    after = acts["projector.out"]

    assert torch.equal(after, baseline)


# -- "capture_sites still detaches by default" -------------------------------------------------


def test_capture_sites_still_detaches_by_default() -> None:
    """Failure mode "the default `capture` becoming non-detached for existing callers": with
    no `detach` argument, `capture_sites` yields a tensor with `requires_grad=False`, exactly
    as before `add-jacobian-lens`."""
    model = _linear_model()
    pixels = _one_frame_pixels(2)

    with capture_sites(model, ["projector.out"]) as acts:
        model.encode(pixels)

    assert acts["projector.out"].requires_grad is False


def test_capture_sites_detach_false_keeps_the_autograd_graph() -> None:
    """`capture_sites(..., detach=False)` yields a tensor still attached to its autograd
    graph -- the one behavior `site_jacobians` itself relies on for `target`. A frozen model
    computing from plain pixels has no `requires_grad` leaf at all, so this steers
    `encoder.blocks.1.resid_post` with a `requires_grad` offset first (`site_jacobians`'s own
    `delta` mechanism, design.md decision 1), then checks that the downstream `projector.out`
    capture is differentiable with respect to it."""
    model = _linear_model()
    pixels = _one_frame_pixels(2)

    with torch.enable_grad():
        delta = torch.zeros(model.model.M1.shape[0], requires_grad=True)
        with steer_sites(model, {"encoder.blocks.1.resid_post": lambda out: out + delta}):
            with capture_sites(model, ["projector.out"], detach=False) as acts:
                model.encode(pixels)
            captured = acts["projector.out"]
        assert captured.requires_grad
        (grad,) = torch.autograd.grad(captured.sum(), [delta])
        assert grad is not None


# -- "Train means beside the Jacobians" -------------------------------------------------------


def test_train_means_match_the_activations_artifact_at_the_last_position(
    tmp_path, synthetic_dataset
) -> None:
    """spec.md "Means match the activations artifact": `jacobian_lens`'s own `source_mean.
    <source>`/`target_mean` equal the mean of `activations`' `act.<site>` array at the last
    position (`tokens: cls`), within 1e-3 -- both producers read `encoder.blocks.1.resid_post`
    and `projector.out` (both encode-stage) over the exact same windows (same split/limit/
    seed), so their own last position coincides by construction (module docstring)."""
    combined, spec = _composition(synthetic_dataset)
    source_name = "encoder.blocks.1.resid_post"
    target_name = "projector.out"

    lens_store = ArtifactStore(tmp_path / "lens_store")
    lens_artifact = produce_jacobian_lens(
        store=lens_store,
        model=_linear_model(),
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="train",
        limit=4,
        seed=0,
        device=_DEVICE,
        sources=[source_name],
        target=target_name,
    )

    acts_store = ArtifactStore(tmp_path / "acts_store")
    acts_artifact = produce_activations(
        store=acts_store,
        model=_linear_model(),
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="train",
        limit=4,
        seed=0,
        device=_DEVICE,
        sites=[source_name, target_name],
        tokens="cls",
    )

    expected_source_mean = (
        acts_artifact.arrays[f"act.{source_name}"][:, -1, :].astype(np.float64).mean(axis=0)
    )
    expected_target_mean = (
        acts_artifact.arrays[f"act.{target_name}"][:, -1, :].astype(np.float64).mean(axis=0)
    )

    np.testing.assert_allclose(
        lens_artifact.arrays[f"source_mean.{source_name}"], expected_source_mean, atol=1e-3
    )
    np.testing.assert_allclose(lens_artifact.arrays["target_mean"], expected_target_mean, atol=1e-3)


# -- "Lens identity" ----------------------------------------------------------------------------


def test_same_request_twice_returns_the_same_id_and_the_second_run_is_reused(
    tmp_path, synthetic_dataset
) -> None:
    """spec.md "Same request, same artifact": a repeated `jacobian_lens` request on one store
    returns the same id, and the second call is served from the cache (`Artifact.cache_status
    == "reused"`), never recomputed."""
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    kwargs = dict(
        store=store,
        model=_linear_model(),
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="train",
        limit=3,
        seed=0,
        device=_DEVICE,
        sources=["encoder.blocks.1.resid_post"],
        target="projector.out",
    )

    first = produce_jacobian_lens(**kwargs)
    second = produce_jacobian_lens(**kwargs)

    assert second.hash == first.hash
    assert second.cache_status == "reused"


def test_a_different_target_changes_the_artifact_id(tmp_path, synthetic_dataset) -> None:
    """spec.md "A different target changes the id": two requests differing only in `target`
    get different ids."""
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path)
    common = dict(
        store=store,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="train",
        limit=3,
        seed=0,
        device=_DEVICE,
        sources=["encoder.blocks.0.resid_post"],
    )

    encode_target = produce_jacobian_lens(model=_linear_model(), target="projector.out", **common)
    predict_target = produce_jacobian_lens(model=_linear_model(), target="predictor.out", **common)

    assert encode_target.hash != predict_target.hash


# -- "The model stays frozen" -> "Later producers are unaffected" (producer level) -------------


def test_activations_on_the_same_model_after_jacobian_lens_matches_a_fresh_model(
    tmp_path, synthetic_dataset
) -> None:
    """spec.md "Later producers are unaffected": an `activations` run on the same model object
    used by a prior `jacobian_lens` run equals, id and arrays, one on a freshly resolved
    model."""
    combined, spec = _composition(synthetic_dataset)
    shared_model = _linear_model()

    produce_jacobian_lens(
        store=ArtifactStore(tmp_path / "lens_store"),
        model=shared_model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="train",
        limit=3,
        seed=0,
        device=_DEVICE,
        sources=["encoder.blocks.1.resid_post"],
        target="projector.out",
    )

    def _activations_on(model) -> tuple[str, dict[str, np.ndarray]]:
        artifact = produce_activations(
            store=ArtifactStore(tmp_path / f"acts_store_{id(model)}"),
            model=model,
            model_identity=_MODEL_IDENTITY,
            dataset=combined,
            spec=spec,
            split="train",
            limit=3,
            seed=0,
            device=_DEVICE,
            sites=["projector.out"],
            tokens="cls",
        )
        return artifact.hash, artifact.arrays

    reused_hash, reused_arrays = _activations_on(shared_model)
    fresh_hash, fresh_arrays = _activations_on(_linear_model())

    assert reused_hash == fresh_hash
    np.testing.assert_array_equal(
        reused_arrays["act.projector.out"], fresh_arrays["act.projector.out"]
    )


# -- "Lens preflight" -----------------------------------------------------------------------


def test_unknown_lens_site_fails_naming_it_and_listing_declared_sites() -> None:
    """spec.md "Unknown site": a source not among the model's declared sites fails naming it
    and listing the declared sites, before any model touch -- `store`/`dataset`/`spec` are
    never read, since the check happens before either is used."""
    model = _linear_model()

    with pytest.raises(ValueError) as excinfo:
        produce_jacobian_lens(
            store=None,  # type: ignore[arg-type]
            model=model,
            model_identity=_MODEL_IDENTITY,
            dataset=None,  # type: ignore[arg-type]
            spec=None,  # type: ignore[arg-type]
            split="train",
            limit=1,
            seed=0,
            device=_DEVICE,
            sources=["encoder.blocks.0.resid_post"],
            target="bogus.site",
        )

    message = str(excinfo.value)
    assert "bogus.site" in message
    assert "projector.out" in message  # one of the declared sites the message lists


def test_missing_predicts_capability_fails_before_any_forward_pass() -> None:
    """spec.md "Lens preflight": a model lacking `Predicts`, requested with a predict-stage
    target, is refused before `encode` (or `predict`) ever runs -- mirroring `activations.py`'s
    own `_NoPredict` capability-check test."""
    inner = _linear_model()

    class _NoPredict:
        def __init__(self, inner: object) -> None:
            self._inner = inner
            self.history = inner.history  # type: ignore[attr-defined]

        def encode(self, pixels: torch.Tensor) -> torch.Tensor:
            raise AssertionError("encode must not run before the capability check")

        def sites(self):
            return self._inner.sites()  # type: ignore[attr-defined]

    wrapped = _NoPredict(inner)

    with pytest.raises(TypeError, match="Predicts"):
        produce_jacobian_lens(
            store=None,  # type: ignore[arg-type]
            model=wrapped,
            model_identity=_MODEL_IDENTITY,
            dataset=None,  # type: ignore[arg-type]
            spec=None,  # type: ignore[arg-type]
            split="train",
            limit=1,
            seed=0,
            device=_DEVICE,
            sources=["encoder.blocks.0.resid_post"],
            target="predictor.out",
        )


def test_non_per_frame_native_encode_mode_fails_before_any_forward_pass() -> None:
    """Review fix: the producer's own encode-stage and predict-stage shortcuts (module
    docstring) re-encode less than the window's full pixels, which equals encoding the full
    window only when the model's native encode mode is `per_frame` -- a model whose native mode
    is something else (`add-input-views` design.md decision 3's `clip`, the only other mode any
    adapter declares) is refused before `encode` ever runs, mirroring
    `test_missing_predicts_capability_fails_before_any_forward_pass`'s own wrapper pattern.
    `synthetic:layered` itself declares `clip` as a *non*-native second mode
    (`encode_modes = ("per_frame", "clip")`), so this wraps it with `encode_modes` reordered to
    make `clip` native, the shape a clip-first model would take."""
    inner = _layered_model()

    class _ClipNativeMode:
        encode_modes = ("clip", "per_frame")

        def __init__(self, inner: object) -> None:
            self._inner = inner
            self.history = inner.history  # type: ignore[attr-defined]

        def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
            raise AssertionError("encode must not run before the per-frame check")

        def sites(self, mode: str | None = None):
            return self._inner.sites(mode)  # type: ignore[attr-defined]

    wrapped = _ClipNativeMode(inner)

    with pytest.raises(ValueError, match="per_frame"):
        produce_jacobian_lens(
            store=None,  # type: ignore[arg-type]
            model=wrapped,
            model_identity=_MODEL_IDENTITY,
            dataset=None,  # type: ignore[arg-type]
            spec=None,  # type: ignore[arg-type]
            split="train",
            limit=1,
            seed=0,
            device=_DEVICE,
            sources=["encoder.blocks.0.resid_post"],
            target="projector.out",
        )


def test_predict_source_into_encode_target_fails_naming_both_sites_before_any_model() -> None:
    """spec.md "Predictor source into an encoder target": the runner's own static `lens`
    declaration check (`preflight.py::validate_lens_declaration`, design.md decision 8) rejects
    a predict-stage source paired with an encode-stage target from names alone -- it takes no
    model argument at all, so it structurally "resolves no model"."""
    entry_params = {
        "lens": {
            "sources": ["predictor.blocks.0.resid_post"],
            "target": "projector.out",
        }
    }

    with pytest.raises(ValueError) as excinfo:
        validate_lens_declaration(entry_params)

    message = str(excinfo.value)
    assert "predictor.blocks.0.resid_post" in message
    assert "projector.out" in message


# -- Producer-level closed-form check (task 3.1's own instruction) -----------------------------


def test_produce_jacobian_lens_stores_the_window_average_matching_the_fixtures_own_p_matrix(
    tmp_path, synthetic_dataset
) -> None:
    """`produce_jacobian_lens` on `synthetic:linear`, `encoder.blocks.1.resid_post ->
    projector.out`, stores `jacobian.encoder.blocks.1.resid_post` equal to the fixture's own
    `P` (`tests/core/test_jacobian_lens.py::test_encoder_block1_to_projector_out_matches_the_
    fixtures_own_p_matrix`'s own closed form) within 1e-5 -- `P` is constant across every
    window, so the window average the producer stores equals it exactly, the same as any
    single window's own Jacobian (spec.md "Closed-form Jacobians on the linear fixture")."""
    combined, spec = _composition(synthetic_dataset)
    source_name = "encoder.blocks.1.resid_post"
    model = _linear_model()

    artifact = produce_jacobian_lens(
        store=ArtifactStore(tmp_path),
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        split="train",
        limit=4,
        seed=0,
        device=_DEVICE,
        sources=[source_name],
        target="projector.out",
    )

    expected = model.model.P.detach().cpu().numpy()
    stored = artifact.arrays[f"jacobian.{source_name}"]
    rel_error = np.linalg.norm(stored - expected) / np.linalg.norm(expected)
    assert rel_error < 1e-5
    assert artifact.meta["disconnected"] == []
