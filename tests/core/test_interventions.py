"""Op-level tests for `core/model/interventions.py`.

Task 1.1's own red phase: `src/worldmodel_dx/core/model/interventions.py` does not exist yet
when this file is written, so every test below fails on import until `resolve_interventions`,
`apply_interventions` and the ops are implemented.

Every test resolves `synthetic:layered` (`resolve_model`, matching `test_sites.py`'s own
composition pattern) and edits `encoder.blocks.1.resid_post` (`frame_tokens`, token 0 is the
CLS that carries the fixture's own state -- `synthetic/layered.py`'s own module docstring),
through `resolve_interventions` + `apply_interventions` (`sites.py::steer_sites` underneath),
so a steer applied at `where="cls"` reaches `encode`'s own return value exactly the way
`test_sites.py::test_steering_encoder_block1_shifts_the_latent_by_v_and_leaves_no_hook_behind`
already established.

Each test names the failure mode it covers (task 1.1's own list).

Task 2.1 adds the producer-level spec scenarios below ("Shift at the layered CLS", "Mean
ablation leaves the mean", "Order and strength matter", "Unchanged ids without
interventions"): where task 1.1's tests above exercise `resolve_interventions`/
`apply_interventions` directly against `model.encode`, these instead go through
`produce_latents`/`produce_activations`/`produce_transitions`/`produce_rollouts`/
`produce_plans`, the same `interventions` parameter (design decision 5) task 2.1 adds to
those producers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.inlp import produce_inlp
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.rollouts import produce_rollouts
from worldmodel_dx.core.artifacts.sae import produce_sae
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.targets import resolve_derived_targets
from worldmodel_dx.core.artifacts.transitions import produce_transitions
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
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.model.interventions import (
    ResolvedIntervention,
    apply_interventions,
    resolve_interventions,
)
from worldmodel_dx.core.model.protocol import Site
from worldmodel_dx.core.model.sites import capture_sites
from worldmodel_dx.core.model.units import resolve_units
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset

_SITE = "encoder.blocks.1.resid_post"
_DEVICE = torch.device("cpu")


def _model(tmp_path):
    model, _identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model


def _layered_model(tmp_path):
    """`(model, model_identity)` (`tests/core/test_activations.py::_layered_model`'s own
    pattern), for the producer-level scenarios below that need the identity too."""
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource` (the same pattern
    `tests/core/test_producers.py::_composition` and `tests/core/test_activations.py::
    _composition` already use)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-interventions-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _load_plans_producer_test_helpers():
    """`tests/core/plans/test_producer.py`'s own `_closed_loop_run`, loaded by file path (the
    test tree carries no `__init__.py` packages) -- the same pattern `tests/core/
    test_producers.py::_load_plans_producer_test_helpers` uses, reused here for the
    "Unchanged ids without interventions" scenario's plans request."""
    path = Path(__file__).parent / "plans" / "test_producer.py"
    spec = importlib.util.spec_from_file_location("_plans_test_producer_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pixels(model, batch: int, config: SyntheticConfig) -> torch.Tensor:
    shape = (batch, model.history, 3, config.canvas_size, config.canvas_size)
    return torch.randint(0, 256, shape, dtype=torch.uint8)


def _put_linear_head(
    store: ArtifactStore,
    *,
    artifact_hash: str,
    weight: torch.Tensor,
    bias: torch.Tensor,
    site: str = _SITE,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
):
    """A minimal linear-head artifact in `store`, shaped exactly the way
    `core/artifacts/heads.py::produce_head` publishes one (design.md Context: `param.vector`
    is `weight` row-major then `bias`; `out` is `test_pred`'s last axis; `kind` lives at
    `meta["inputs"]["kind"]`) -- built directly here so `set_readout`'s op-level test does not
    need to train a real head through the full `produce_head` pipeline. `mean`/`std` default to
    the identity standardization (`mean=0`, `std=1`), so a caller that does not care about
    folding (design decision 6) gets `weight`/`bias` back unfolded, exactly as before that
    decision; a caller that does care passes its own to exercise the fold."""
    out_dim = weight.shape[0]
    f_dim = weight.shape[1]
    vector = np.concatenate(
        [
            weight.detach().numpy().astype(np.float32).reshape(-1),
            bias.detach().numpy().astype(np.float32),
        ]
    )
    mean_arr = (
        np.zeros(f_dim, dtype=np.float32)
        if mean is None
        else mean.detach().numpy().astype(np.float32)
    )
    std_arr = (
        np.ones(f_dim, dtype=np.float32) if std is None else std.detach().numpy().astype(np.float32)
    )
    arrays = {
        "param.vector": vector,
        "test_pred": np.zeros((1, out_dim), dtype=np.float32),
    }
    meta = {
        "inputs": {"kind": "linear", "site": site},
        "standardization": {"mean": mean_arr.tolist(), "std": std_arr.tolist()},
    }
    return store.put(artifact_hash, arrays, meta)


# -- "an op applied at the wrong positions" ----------------------------------------------------


def test_add_shifts_only_the_cls_token(tmp_path) -> None:
    """`where="cls"` edits token 0 only; token 1.. (`patches`) are untouched -- and the
    reverse: `where="patches"` never touches token 0."""
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=2, config=config)

    with capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    baseline = acts[_SITE].clone()
    latent_dim = baseline.shape[-1]
    v = torch.randn(latent_dim)

    cls_specs = [{"site": _SITE, "op": "add", "where": "cls", "source": {"vector": v.tolist()}}]
    resolved = resolve_interventions(cls_specs, model=model)
    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    cls_edited = acts[_SITE]
    assert torch.allclose(
        cls_edited[:, 0, :] - baseline[:, 0, :], v.expand_as(baseline[:, 0, :]), atol=1e-6
    )
    assert torch.equal(cls_edited[:, 1:, :], baseline[:, 1:, :])

    patch_specs = [
        {"site": _SITE, "op": "add", "where": "patches", "source": {"vector": v.tolist()}}
    ]
    resolved = resolve_interventions(patch_specs, model=model)
    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    patches_edited = acts[_SITE]
    assert torch.equal(patches_edited[:, 0, :], baseline[:, 0, :])
    assert not torch.equal(patches_edited[:, 1:, :], baseline[:, 1:, :])


# -- "add shifts by v" ---------------------------------------------------------------------------


def test_add_shifts_the_layered_latent_by_v_at_cls(tmp_path) -> None:
    """Scenario "Shift at the layered CLS": `add` at `where="cls"`, `alpha=1`, shifts every
    frame of `encode`'s own return value by exactly `v`."""
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=3, config=config)

    baseline = model.encode(pixels)
    v = torch.randn(baseline.shape[-1])

    specs = [
        {
            "site": _SITE,
            "op": "add",
            "where": "cls",
            "source": {"vector": v.tolist()},
            "params": {"alpha": 1.0},
        }
    ]
    resolved = resolve_interventions(specs, model=model)
    with apply_interventions(model, resolved):
        steered = model.encode(pixels)

    assert torch.allclose(steered - baseline, v.expand_as(baseline), atol=1e-5)


# -- "where respects the site's declared prefix/cls" (backbone-adapter design.md decision 5) ----


class _TokenSiteModel(torch.nn.Module):
    """A minimal `Hookable` double whose single site is a `frame_tokens` tensor with a
    declared `prefix`/`cls` differing from the sites `add-interventions` otherwise exercises
    (backbone-adapter design.md decision 5), matching `test_activations.py`'s own double."""

    def __init__(self, *, n_tokens: int, width: int, prefix: int, cls: bool) -> None:
        super().__init__()
        self.tokens = torch.nn.Identity()
        self._n_tokens = n_tokens
        self._width = width
        self._site = Site("tokens", stage="encode", layout="frame_tokens", prefix=prefix, cls=cls)

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        b, t = pixels.shape[0], pixels.shape[1]
        raw = torch.arange(b * t * self._n_tokens * self._width, dtype=torch.float32).reshape(
            b * t, self._n_tokens, self._width
        )
        out = self.tokens(raw)
        return out.reshape(b, t, self._n_tokens, self._width)[:, :, 0, :]

    def sites(self, mode: str | None = None) -> dict[str, Site]:
        return {"tokens.value": self._site}


def test_where_patches_covers_tokens_from_the_sites_declared_prefix() -> None:
    """`where="patches"` on a site declared with `prefix=3` scales tokens `3:` only -- not a
    hardcoded `1:` (backbone-adapter design.md decision 5)."""
    n_tokens, width, prefix = 6, 2, 3
    model = _TokenSiteModel(n_tokens=n_tokens, width=width, prefix=prefix, cls=True)
    pixels = torch.zeros(2, 2, 3, 4, 4, dtype=torch.uint8)

    with capture_sites(model, ["tokens.value"]) as acts:
        model.encode(pixels)
    baseline = acts["tokens.value"].clone()

    specs = [{"site": "tokens.value", "op": "scale", "where": "patches", "params": {"factor": 2.0}}]
    resolved = resolve_interventions(specs, model=model)
    with apply_interventions(model, resolved), capture_sites(model, ["tokens.value"]) as acts:
        model.encode(pixels)
    edited = acts["tokens.value"]

    assert torch.equal(edited[:, :prefix, :], baseline[:, :prefix, :])
    assert torch.allclose(edited[:, prefix:, :], baseline[:, prefix:, :] * 2.0)


def test_where_cls_rejected_on_a_site_without_a_cls_token() -> None:
    """Scenario "CLS requested where none exists": `where="cls"` on a site declared with
    `prefix=0, cls=False` is rejected naming the site, before any tensor is resolved."""
    model = _TokenSiteModel(n_tokens=4, width=2, prefix=0, cls=False)

    specs = [{"site": "tokens.value", "op": "scale", "where": "cls", "params": {"factor": 2.0}}]
    with pytest.raises(ValueError, match="tokens.value") as excinfo:
        resolve_interventions(specs, model=model)

    assert "cls" in str(excinfo.value).lower()


# -- "project_out with non-orthonormal sources" --------------------------------------------------


def test_project_out_leaves_x_at_q_zero_even_for_non_orthonormal_draws(tmp_path) -> None:
    """`project_out` orthonormalizes its source before projecting: two `random` directions,
    almost surely not already orthonormal, still leave `x @ Q == 0` (within float tolerance)
    after the edit, and `Q` itself is orthonormal (`Q^T Q == I`)."""
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=3, config=config)
    latent_dim = model.encode(pixels).shape[-1]

    specs = [
        {
            "site": _SITE,
            "op": "project_out",
            "where": "cls",
            "source": {"random": {"seed": 7, "k": 2}},
            "params": {"f_dim": latent_dim},
        }
    ]
    resolved = resolve_interventions(specs, model=model)
    assert len(resolved) == 1
    q = resolved[0].tensors["Q"]
    assert q.shape == (latent_dim, 2)
    assert torch.allclose(q.T @ q, torch.eye(2), atol=1e-5)

    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    cls_edited = acts[_SITE][:, 0, :]
    assert torch.allclose(cls_edited @ q, torch.zeros(cls_edited.shape[0], 2), atol=1e-5)


def test_random_source_is_reproducible_across_resolutions(tmp_path) -> None:
    """ "a random source that is not reproducible": two `resolve_interventions` calls with the
    same seed and `k` resolve bitwise-identical `Q` matrices."""
    model = _model(tmp_path)
    latent_dim = model.encode(
        _pixels(model, batch=1, config=SyntheticConfig(history=model.history))
    ).shape[-1]

    specs = [
        {
            "site": _SITE,
            "op": "project_out",
            "where": "cls",
            "source": {"random": {"seed": 11, "k": 3}},
            "params": {"f_dim": latent_dim},
        }
    ]
    first = resolve_interventions(specs, model=model)[0].tensors["Q"]
    second = resolve_interventions(specs, model=model)[0].tensors["Q"]
    assert torch.equal(first, second)

    other_seed_specs = [
        {
            "site": _SITE,
            "op": "project_out",
            "where": "cls",
            "source": {"random": {"seed": 12, "k": 3}},
            "params": {"f_dim": latent_dim},
        }
    ]
    third = resolve_interventions(other_seed_specs, model=model)[0].tensors["Q"]
    assert not torch.equal(first, third)


# -- "set_readout not minimal-norm or off-target" ------------------------------------------------


def test_set_readout_reads_target_within_tolerance_and_is_minimal_norm(tmp_path) -> None:
    """Scenario "Target state on the layered fixture" (op-level): `set_readout` makes a linear
    head read `y*` within 1e-3, and the edit's own norm equals the closed-form minimum-norm
    edit computed independently."""
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)

    with capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    baseline_cls = acts[_SITE][:, 0, :]
    latent_dim = baseline_cls.shape[-1]

    generator = torch.Generator().manual_seed(3)
    out_dim = 2
    weight = torch.randn(out_dim, latent_dim, generator=generator)
    bias = torch.randn(out_dim, generator=generator)
    target = torch.randn(out_dim, generator=generator)

    store = ArtifactStore(tmp_path / "head-store")
    artifact = _put_linear_head(
        store, artifact_hash="fake-head-set-readout", weight=weight, bias=bias
    )

    specs = [
        {
            "site": _SITE,
            "op": "set_readout",
            "where": "cls",
            "source": {"head": {"artifact": artifact.hash}},
            "params": {"target": target.tolist()},
        }
    ]
    resolved = resolve_interventions(specs, model=model, store=store)
    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    steered_cls = acts[_SITE][:, 0, :]

    readout = steered_cls @ weight.T + bias
    assert torch.allclose(readout, target.expand_as(readout), atol=1e-3)

    pinv = torch.linalg.pinv(weight.to(torch.float64)).to(torch.float32)
    closed_form_edit = (target - (baseline_cls @ weight.T + bias)) @ pinv.T
    actual_edit = steered_cls - baseline_cls
    assert torch.allclose(actual_edit, closed_form_edit, atol=1e-4)
    assert torch.allclose(actual_edit.norm(dim=-1), closed_form_edit.norm(dim=-1), atol=1e-4)


# -- Scenario "A head row moves its own readout" (design decision 6's fold) ----------------------


def test_add_with_head_source_moves_the_heads_own_readout_by_alpha_times_squared_norm(
    tmp_path,
) -> None:
    """spec.md "A head row moves its own readout": `add` with a one-row `head` source and
    `alpha` at the head's own site changes the head's own prediction by `alpha` times the
    squared norm of the folded row `w' = w / std` within 1e-4 -- design decision 6's fold
    (`W' = W / std`, `b' = b - W' @ mean`) applied to a linear head's raw activations, read
    through its own prediction path (standardize, then apply `nn.Linear`) the same way
    `tests/instruments/test_interventions_e2e.py::_head_predict` checks it. Uses
    `synthetic:linear`'s `projector.out` (`layout="frame"`, so the edit is exact, not merely
    first-order, since nothing downstream of the site is read) -- `add-jacobian-lens` task 2.1
    moved this scenario here from `synthetic:layered`, per the same fixture task 2.1 adds."""
    site = "projector.out"
    model, _identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)

    with capture_sites(model, [site]) as acts:
        model.encode(pixels)
    baseline = acts[site].clone()
    latent_dim = baseline.shape[-1]

    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(1, latent_dim, generator=generator)
    bias = torch.randn(1, generator=generator)
    mean = torch.randn(latent_dim, generator=generator)
    std = torch.rand(latent_dim, generator=generator) + 0.5  # kept away from zero

    store = ArtifactStore(tmp_path / "head-row-store")
    artifact = _put_linear_head(
        store,
        artifact_hash="fake-head-add-row",
        weight=weight,
        bias=bias,
        site=site,
        mean=mean,
        std=std,
    )
    folded_weight = weight / std

    alpha = 0.37
    specs = [
        {
            "site": site,
            "op": "add",
            "where": "all",
            "source": {"head": {"artifact": artifact.hash}},
            "params": {"alpha": alpha},
        }
    ]
    resolved = resolve_interventions(specs, model=model, store=store)
    with apply_interventions(model, resolved), capture_sites(model, [site]) as acts:
        model.encode(pixels)
    steered = acts[site]

    def _head_prediction(x: torch.Tensor) -> torch.Tensor:
        z = (x - mean) / std
        return z @ weight.T + bias

    baseline_pred = _head_prediction(baseline).squeeze(-1)
    steered_pred = _head_prediction(steered).squeeze(-1)
    expected_delta = alpha * folded_weight.norm() ** 2
    actual_delta = steered_pred - baseline_pred
    assert torch.allclose(actual_delta, expected_delta.expand_as(actual_delta), atol=1e-4), (
        f"expected delta {expected_delta.item()}, got {actual_delta}"
    )


# -- "scale and ablate behave as defined" ---------------------------------------------------------


def test_scale_multiplies_by_factor(tmp_path) -> None:
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=2, config=config)

    with capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    baseline = acts[_SITE].clone()

    specs = [{"site": _SITE, "op": "scale", "where": "all", "params": {"factor": 0.25}}]
    resolved = resolve_interventions(specs, model=model)
    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)

    assert torch.allclose(acts[_SITE], 0.25 * baseline, atol=1e-6)


def test_ablate_zero_zeroes_the_selected_positions(tmp_path) -> None:
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=2, config=config)

    specs = [{"site": _SITE, "op": "ablate", "where": "cls", "params": {"mode": "zero"}}]
    resolved = resolve_interventions(specs, model=model)
    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)

    tensor = acts[_SITE]
    assert torch.equal(tensor[:, 0, :], torch.zeros_like(tensor[:, 0, :]))
    assert not torch.equal(tensor[:, 1:, :], torch.zeros_like(tensor[:, 1:, :]))


def test_ablate_rejects_an_unknown_mode(tmp_path) -> None:
    model = _model(tmp_path)
    specs = [{"site": _SITE, "op": "ablate", "where": "cls", "params": {"mode": "median"}}]
    with pytest.raises(ValueError, match="ablate mode"):
        resolve_interventions(specs, model=model)


# -- "composition on one site in the wrong order" ------------------------------------------------


def test_project_out_then_add_differs_from_the_reverse_order(tmp_path) -> None:
    """Scenario "Order and strength matter" (op-level): composing `project_out` then `add` on
    the same site differs from composing them in the reverse order."""
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=3, config=config)
    latent_dim = model.encode(pixels).shape[-1]

    project = {
        "site": _SITE,
        "op": "project_out",
        "where": "cls",
        "source": {"random": {"seed": 5, "k": 1}},
        "params": {"f_dim": latent_dim},
    }
    q = resolve_interventions([project], model=model)[0].tensors["Q"][:, 0]
    # An add vector deliberately not orthogonal to Q, so the two orders provably differ.
    add_vector = q + torch.randn(latent_dim)
    add = {
        "site": _SITE,
        "op": "add",
        "where": "cls",
        "source": {"vector": add_vector.tolist()},
    }

    forward = resolve_interventions([project, add], model=model)
    backward = resolve_interventions([add, project], model=model)

    with apply_interventions(model, forward), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    forward_out = acts[_SITE][:, 0, :].clone()

    with apply_interventions(model, backward), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    backward_out = acts[_SITE][:, 0, :].clone()

    assert not torch.allclose(forward_out, backward_out, atol=1e-5)


# -- "a where accepted for the wrong layout" -------------------------------------------------------


def test_cls_on_a_sequence_site_is_rejected() -> None:
    """`where="cls"` is a `frame_tokens` value; `predictor.blocks.0.resid_post` is `sequence`
    (`allowed: all, last`) -- rejected before anything else is resolved."""

    class _FakeModel:
        def sites(self):

            return {
                "predictor.blocks.0.resid_post": Site("predictor.blocks.0", "predict", "sequence")
            }

    specs = [
        {
            "site": "predictor.blocks.0.resid_post",
            "op": "add",
            "where": "cls",
            "source": {"vector": [0.0]},
        }
    ]
    with pytest.raises(ValueError, match="predictor.blocks.0.resid_post"):
        resolve_interventions(specs, model=_FakeModel())


def test_all_is_always_accepted_on_every_layout() -> None:
    class _FakeModel:
        def sites(self):

            return {
                "s.frame": Site("s", "encode", "frame"),
                "s.seq_flat": Site("s", "predict", "sequence_flat"),
            }

    for name in ("s.frame", "s.seq_flat"):
        specs = [{"site": name, "op": "scale", "where": "all", "params": {"factor": 1.0}}]
        resolved = resolve_interventions(specs, model=_FakeModel())
        assert resolved[0].where == "all"


# -- apply_interventions leaves no hook behind and no-op on empty --------------------------------


def test_apply_interventions_is_a_no_op_when_resolved_is_empty(tmp_path) -> None:
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=1, config=config)

    baseline = model.encode(pixels)
    empty: list[ResolvedIntervention] = []
    with apply_interventions(model, empty):
        during = model.encode(pixels)
    assert torch.equal(during, baseline)


def test_apply_interventions_leaves_no_hook_behind(tmp_path) -> None:
    model = _model(tmp_path)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=1, config=config)

    baseline = model.encode(pixels)
    specs = [{"site": _SITE, "op": "scale", "where": "all", "params": {"factor": 2.0}}]
    resolved = resolve_interventions(specs, model=model)
    with apply_interventions(model, resolved):
        model.encode(pixels)

    after = model.encode(pixels)
    assert torch.equal(after, baseline)


# =================================================================================================
# Task 2.1: producer-level spec scenarios (design decision 5; module docstring).
# =================================================================================================


# -- Scenario "Shift at the layered CLS" (produce_latents) --------------------------------------


def test_produce_latents_shift_at_the_layered_cls(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`latents` produced on `synthetic:layered` with `add` at `encoder.blocks.1.resid_post`,
    `where: cls`, a `vector` source `v` and `alpha: 1`: the stored latents minus the
    unintervened latents equal `v` within float16 rounding at every frame (spec.md)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = select_windows(combined, "test", limit=6, rng=np.random.default_rng(0))
    latent_dim = model.model.latent_dim
    v = torch.randn(latent_dim)

    common = dict(
        store=None,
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
    baseline = produce_latents(**{**common, "store": ArtifactStore(tmp_path / "baseline")})
    steered = produce_latents(
        **{
            **common,
            "store": ArtifactStore(tmp_path / "steered"),
            "interventions": [
                {
                    "site": _SITE,
                    "op": "add",
                    "where": "cls",
                    "source": {"vector": v.tolist()},
                    "params": {"alpha": 1.0},
                }
            ],
        }
    )

    diff = steered.arrays["latents"].astype(np.float32) - baseline.arrays["latents"].astype(
        np.float32
    )
    expected = v.numpy()[None, None, :]
    np.testing.assert_allclose(diff, np.broadcast_to(expected, diff.shape), atol=5e-3)
    assert steered.hash != baseline.hash


# -- Scenario "Mean ablation leaves the mean" (produce_activations) -----------------------------


def test_produce_activations_mean_ablation_leaves_the_mean(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`activations` of the test split produced with `ablate: mean` at
    `encoder.blocks.1.resid_post`, `where: cls`: every stored CLS vector equals the
    train-split mean within float16 rounding (spec.md)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = select_windows(combined, "test", limit=6, rng=np.random.default_rng(0))

    ablate_spec = [{"site": _SITE, "op": "ablate", "where": "cls", "params": {"mode": "mean"}}]
    resolved = resolve_interventions(
        ablate_spec,
        model=model,
        store=ArtifactStore(tmp_path / "mean-store"),
        dataset=combined,
        composition=spec,
        model_identity=identity,
        device=_DEVICE,
    )
    expected_mean = resolved[0].tensors["mu"].numpy()

    artifact = produce_activations(
        store=ArtifactStore(tmp_path / "activations-store"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        selected_windows=windows,
        interventions=ablate_spec,
    )

    # `tokens` defaults to "cls" (`activations.py::_reduce_tokens`), so `act.<site>` is
    # already `(N, T, D)` with the token axis reduced to the CLS position.
    cls_values = artifact.arrays[f"act.{_SITE}"].astype(np.float32)
    np.testing.assert_allclose(
        cls_values, np.broadcast_to(expected_mean, cls_values.shape), atol=5e-3
    )


# -- Scenario "Order and strength matter" (produce_latents ids) ---------------------------------


def test_produce_latents_order_and_strength_matter(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Two `produce_latents` requests that differ only in the order of two interventions, or
    only in `alpha`, get different artifact ids (spec.md)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = select_windows(combined, "test", limit=6, rng=np.random.default_rng(0))
    latent_dim = model.model.latent_dim

    project = {
        "site": _SITE,
        "op": "project_out",
        "where": "cls",
        "source": {"random": {"seed": 5, "k": 1}},
        "params": {"f_dim": latent_dim},
    }
    add = {
        "site": _SITE,
        "op": "add",
        "where": "cls",
        "source": {"random": {"seed": 6, "k": 1}},
        "params": {"f_dim": latent_dim},
    }

    common = dict(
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
    forward = produce_latents(
        store=ArtifactStore(tmp_path / "forward"),
        interventions=[project, add],
        **common,
    )
    backward = produce_latents(
        store=ArtifactStore(tmp_path / "backward"),
        interventions=[add, project],
        **common,
    )
    assert forward.hash != backward.hash

    low_alpha = produce_latents(
        store=ArtifactStore(tmp_path / "low-alpha"),
        interventions=[{**add, "params": {**add["params"], "alpha": 1.0}}],
        **common,
    )
    high_alpha = produce_latents(
        store=ArtifactStore(tmp_path / "high-alpha"),
        interventions=[{**add, "params": {**add["params"], "alpha": 2.0}}],
        **common,
    )
    assert low_alpha.hash != high_alpha.hash


# -- Scenario "Unchanged ids without interventions" ----------------------------------------------


def test_produce_latents_transitions_rollouts_ids_unchanged_without_interventions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`latents`, `transitions` and `rollouts` requests without `interventions` get the same
    id whether the parameter is omitted entirely or passed as an explicit empty sequence
    (spec.md "a request without interventions SHALL keep the artifact id it had before this
    change") -- the producer must gate on `if resolved:` before folding `interventions` into
    its own identity inputs, not fold an always-present (even if empty) key."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = select_windows(combined, "test", limit=6, rng=np.random.default_rng(0))

    common = dict(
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
    omitted = produce_latents(store=ArtifactStore(tmp_path / "latents-omitted"), **common)
    explicit_empty = produce_latents(
        store=ArtifactStore(tmp_path / "latents-empty"), interventions=[], **common
    )
    assert omitted.hash == explicit_empty.hash

    transitions_omitted = produce_transitions(
        store=ArtifactStore(tmp_path / "transitions-omitted"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=6,
        seed=0,
        placebo_seed=0,
        device=_DEVICE,
    )
    transitions_explicit_empty = produce_transitions(
        store=ArtifactStore(tmp_path / "transitions-empty"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=6,
        seed=0,
        placebo_seed=0,
        device=_DEVICE,
        interventions=[],
    )
    assert transitions_omitted.hash == transitions_explicit_empty.hash

    rollouts_omitted = produce_rollouts(
        store=ArtifactStore(tmp_path / "rollouts-omitted"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=6,
        seed=0,
        max_horizon=1,
        device=_DEVICE,
    )
    rollouts_explicit_empty = produce_rollouts(
        store=ArtifactStore(tmp_path / "rollouts-empty"),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=6,
        seed=0,
        max_horizon=1,
        device=_DEVICE,
        interventions=[],
    )
    assert rollouts_omitted.hash == rollouts_explicit_empty.hash


def test_produce_plans_id_unchanged_without_interventions(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """A model-backed `plans` request without `interventions` keeps the id it had before this
    change added the parameter (spec.md "Unchanged ids without interventions"): omitting
    `interventions` and passing an explicit empty sequence give the same id, and the id
    matches the one `tests/core/test_producers.py::test_produce_plans_id_is_unchanged_
    without_interventions` pins against the pre-change code."""
    helpers = _load_plans_producer_test_helpers()
    artifact, _contract, _windows = helpers._closed_loop_run(
        synthetic_dataset, ArtifactStore(tmp_path)
    )
    assert artifact.hash == "affa2b21ab966fc4e7dad2250ac4a75740a036f91f59738abceebc2836d6ec66"


# =====================================================================================
# Task 2.2: `scale_units` (`add-jspace` design decision 5;
# project rules "Scaling what units explain")
# =====================================================================================
#
# Every scenario below runs on `synthetic:linear`
# (`encoder.blocks.1.resid_post -> projector.out`), whose closed form
# (`synthetic/linear.py`'s own module docstring: "`projector.out = P @ encoder.blocks.1`'s own
# ... CLS", i.e. `out = h @ P.T`) gives an exact expectation to check `scale_units`'s own edit
# against, the same way `tests/core/test_jspace.py::test_closed_form_pullback_on_the_linear_
# fixture` uses `model.model.P` directly.

_SCALE_UNITS_SOURCE = "encoder.blocks.1.resid_post"
_SCALE_UNITS_TARGET = "projector.out"


def _scale_units_composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """`tests/core/test_units.py::_linear_composition`'s own pattern."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-interventions-scale-units-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _scale_units_fixture(tmp_path, synthetic_dataset, *, limit: int = 24, seed: int = 0):
    """A real `jacobian_lens` (`_SCALE_UNITS_SOURCE -> _SCALE_UNITS_TARGET`) and a `train`
    vocabulary activations artifact, both on `synthetic:linear`, in one shared store
    (`tests/core/test_units.py::_jspace_fixture`'s own pattern) -- what `scale_units`'s own
    `jspace` units spec resolves against."""
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    combined, spec = _scale_units_composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    lens = produce_jacobian_lens(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=_DEVICE,
        sources=[_SCALE_UNITS_SOURCE],
        target=_SCALE_UNITS_TARGET,
    )
    vocabulary = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=_DEVICE,
        sites=[_SCALE_UNITS_TARGET],
        tokens="cls",
    )
    units_spec = {
        "kind": "jspace",
        "lens": lens.hash,
        "vocabulary": vocabulary.hash,
        "site": _SCALE_UNITS_SOURCE,
        "n_atoms": 5,
    }
    return model, identity, store, combined, spec, units_spec


def _scale_units_expected(
    model, store, units_spec: dict, h: torch.Tensor, *, a: float, b: float, select=None
) -> torch.Tensor:
    """The closed-form `x' = offset + a*c + b*(x - offset - c)` (design decision 5), computed
    directly from `resolve_units` -- the same units contract `resolve_interventions` itself
    calls -- then pushed through the fixture's own `P` to land at `projector.out`
    (`synthetic/linear.py`'s own module docstring: `projector.out = P @ cls`, i.e.
    `out = cls @ P.T`)."""
    units = resolve_units(units_spec, model=model, store=store)
    coef = units.encode(h)
    if select is not None:
        mask = torch.zeros(coef.shape[-1])
        mask[list(select)] = 1.0
        coef = coef * mask
    c = coef @ units.atoms
    offset = units.offset
    edited = offset + a * c + b * (h - offset - c)
    return edited @ model.model.P.T


def _scale_units_raw_source(model, pixels: torch.Tensor) -> torch.Tensor:
    """The exact (float32, unquantized) `_SCALE_UNITS_SOURCE` CLS `model.encode` computed for
    `pixels` -- read straight off the hooked tensor (`capture_sites`), never through a stored
    `act.<site>` array (`produce_activations` stores those as float16, `activations.py`'s own
    module docstring: "computed in float32 and stored in float16") -- so a comparison against
    the closed-form expectation below is exact, matching the spec's own "within 1e-5"."""
    with capture_sites(model, [_SCALE_UNITS_SOURCE]) as acts:
        model.encode(pixels)
    return acts[_SCALE_UNITS_SOURCE][:, 0, :].clone()


def _scale_units_raw_projector_out(
    model, store, units_spec: dict, pixels: torch.Tensor, *, a: float, b: float, select=None
) -> torch.Tensor:
    """`model.encode(pixels)` under a `scale_units` intervention at `_SCALE_UNITS_SOURCE`,
    `where='cls'` -- `model.encode`'s own return value *is* `projector.out`
    (`synthetic/linear.py::LinearSyntheticModel.encode`'s own body), so no site read is even
    needed for the target."""
    intervention: dict = {
        "site": _SCALE_UNITS_SOURCE,
        "op": "scale_units",
        "where": "cls",
        "units": units_spec,
        "a": a,
        "b": b,
    }
    if select is not None:
        intervention["select"] = list(select)
    resolved = resolve_interventions([intervention], model=model, store=store)
    with apply_interventions(model, resolved):
        with torch.no_grad():
            out = model.encode(pixels)
    batch, length = pixels.shape[:2]
    return out.reshape(batch * length, -1)


def test_scale_units_keeps_only_jspace(tmp_path, synthetic_dataset) -> None:
    """Scenario "Keep only J-space": `a: 1`, `b: 0` -- `projector.out` equals the fixture's
    projector applied to `source_mean + c(h)` within 1e-5."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)
    h = _scale_units_raw_source(model, pixels)

    expected = _scale_units_expected(model, store, units_spec, h, a=1.0, b=0.0)
    actual = _scale_units_raw_projector_out(model, store, units_spec, pixels, a=1.0, b=0.0)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_scale_units_removes_jspace(tmp_path, synthetic_dataset) -> None:
    """Scenario "Remove J-space": `a: 0`, `b: 1` -- `projector.out` equals the projector
    applied to `h - c(h)`."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)
    h = _scale_units_raw_source(model, pixels)

    expected = _scale_units_expected(model, store, units_spec, h, a=0.0, b=1.0)
    actual = _scale_units_raw_projector_out(model, store, units_spec, pixels, a=0.0, b=1.0)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_scale_units_graded_strength_is_the_mean_of_the_extremes(
    tmp_path, synthetic_dataset
) -> None:
    """Scenario "Graded strength": with `b: 1` fixed, the edited site at `a = 0.5` equals the
    mean of the edits at `a = 0` and `a = 1` within 1e-5 -- catches `a`/`b` swapped or applied
    to the wrong part, since a swap would not interpolate linearly in `a` alone."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)

    values = {
        a: _scale_units_raw_projector_out(model, store, units_spec, pixels, a=a, b=1.0)
        for a in (0.0, 0.5, 1.0)
    }
    mean_of_extremes = (values[0.0] + values[1.0]) / 2.0
    torch.testing.assert_close(values[0.5], mean_of_extremes, atol=1e-5, rtol=1e-5)


def test_scale_units_identity_edit_is_not_a_no_op_bug(tmp_path, synthetic_dataset) -> None:
    """Scenario "Identity edit": `a: 1`, `b: 1` leaves the site exactly unchanged (within
    1e-6), the way the design's own formula requires -- `x' = offset + c + (x - offset - c) =
    x` for any `offset`/`c`, so this must hold even though `offset` and `c` are themselves
    never computed to be zero."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)
    h = _scale_units_raw_source(model, pixels)

    baseline = h @ model.model.P.T
    actual = _scale_units_raw_projector_out(model, store, units_spec, pixels, a=1.0, b=1.0)
    torch.testing.assert_close(actual, baseline, atol=1e-6, rtol=1e-6)


def test_scale_units_offset_is_not_scaled_by_a_or_b(tmp_path, synthetic_dataset) -> None:
    """Failure mode: "`offset` scaled". `a: 0`, `b: 0` collapses `x'` to exactly `offset`
    (`source_mean`) regardless of `h`, since neither term multiplying `offset` survives; a bug
    that instead multiplies `offset` by `a` or `b` would send this to 0."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)

    units = resolve_units(units_spec, model=model, store=store)
    expected = units.offset @ model.model.P.T
    actual = _scale_units_raw_projector_out(model, store, units_spec, pixels, a=0.0, b=0.0)
    torch.testing.assert_close(actual, expected.expand_as(actual), atol=1e-5, rtol=1e-5)


def test_scale_units_select_leaves_unselected_atoms_in_place(tmp_path, synthetic_dataset) -> None:
    """Failure mode: "`select` removing unselected atoms". With `a: 0`, `b: 1` and `select`
    naming only one atom the solver actually chose, the edit removes that atom's own
    contribution and leaves every other atom's contribution in the result -- not the full
    `c(h)`."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)
    h = _scale_units_raw_source(model, pixels)

    # An atom the solver actually put weight on for at least one row, so masking it out of
    # `select` is guaranteed to change the result -- not a fixed index that might carry zero
    # weight for every row.
    units = resolve_units(units_spec, model=model, store=store)
    coef = units.encode(h)
    support = torch.nonzero((coef > 1e-8).any(dim=0)).flatten().tolist()
    assert support, "fixture must have at least one atom some test row uses"
    chosen = [support[0]]

    expected = _scale_units_expected(model, store, units_spec, h, a=0.0, b=1.0, select=chosen)
    full_removal = _scale_units_expected(model, store, units_spec, h, a=0.0, b=1.0)
    actual = _scale_units_raw_projector_out(
        model, store, units_spec, pixels, a=0.0, b=1.0, select=chosen
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    # A bug that zeroes every atom regardless of `select` would match `full_removal` instead.
    assert not torch.allclose(actual, full_removal, atol=1e-4)


def test_scale_units_where_all_matches_the_per_row_computation(tmp_path, synthetic_dataset) -> None:
    """Failure mode: "`scale_units` on a multi-token `where`". `_SCALE_UNITS_SOURCE` is a
    `frame_tokens` site (`TOKENS_PER_BLOCK=4`: one real CLS row, three zero patch rows); `where:
    all` sends `op_scale_units`'s `fn` the whole `(B, T, F)` tensor, not the `(B, F)` `cls` slice
    every other `scale_units` scenario here uses. `jspace`'s own `encode` wraps
    `nonneg_matching_pursuit`, which only accepts `(B, d)` (`core/model/jspace.py`'s own
    docstring), so this is the shape `Units.encode`'s contract (`(..., F) -> (..., K)` for any
    leading dims) has to hold for `scale_units` to work at all here. The edited tensor must equal
    the `x' = offset + a*c + b*(x - offset - c)` formula applied independently to each of the
    `B*T` rows of the flattened tensor."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)

    with capture_sites(model, [_SCALE_UNITS_SOURCE]) as acts:
        model.encode(pixels)
    h = acts[_SCALE_UNITS_SOURCE].clone()  # (B, T, F)

    units = resolve_units(units_spec, model=model, store=store)
    b, t, f = h.shape
    flat = h.reshape(b * t, f)
    coef_flat = units.encode(flat)
    c_flat = coef_flat @ units.atoms
    offset = units.offset
    edited_flat = offset + 1.0 * c_flat + 0.5 * (flat - offset - c_flat)
    expected = edited_flat.reshape(b, t, f)

    intervention = {
        "site": _SCALE_UNITS_SOURCE,
        "op": "scale_units",
        "where": "all",
        "units": units_spec,
        "a": 1.0,
        "b": 0.5,
    }
    resolved = resolve_interventions([intervention], model=model, store=store)
    with (
        apply_interventions(model, resolved),
        capture_sites(model, [_SCALE_UNITS_SOURCE]) as edited_acts,
    ):
        with torch.no_grad():
            model.encode(pixels)
    actual = edited_acts[_SCALE_UNITS_SOURCE]

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_scale_units_edits_only_at_where(tmp_path, synthetic_dataset) -> None:
    """Failure mode: "edits applied outside `where`". `where='cls'` on a `frame_tokens` site
    must leave every non-CLS (patch) token exactly as the model produced it, and must actually
    change token 0 (`a=0, b=0` collapses it to `offset`, which differs from the model's own
    unsteered CLS) -- checked at the raw hooked tensor, through `resolve_interventions`/
    `apply_interventions` directly, the way task 1.1's own tests do."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=2, config=config)

    with capture_sites(model, [_SCALE_UNITS_SOURCE]) as acts:
        model.encode(pixels)
    baseline = acts[_SCALE_UNITS_SOURCE].clone()

    intervention = [
        {
            "site": _SCALE_UNITS_SOURCE,
            "op": "scale_units",
            "where": "cls",
            "units": units_spec,
            "a": 0.0,
            "b": 0.0,
        }
    ]
    resolved = resolve_interventions(intervention, model=model, store=store)
    with apply_interventions(model, resolved), capture_sites(model, [_SCALE_UNITS_SOURCE]) as acts:
        model.encode(pixels)
    edited = acts[_SCALE_UNITS_SOURCE]

    # Every non-CLS (patch) token is untouched by a `where='cls'` edit.
    assert torch.equal(edited[:, 1:, :], baseline[:, 1:, :])
    # Token 0 did change: `a=0, b=0` collapses it to `offset`, not the model's own CLS.
    assert not torch.allclose(edited[:, 0, :], baseline[:, 0, :], atol=1e-4)


def test_scale_units_refuses_head_units(tmp_path, synthetic_dataset) -> None:
    """Failure mode: "`head` units accepted" -- `resolve_interventions` itself refuses a
    `head`-kind units spec for `scale_units` (production's own check, on top of preflight's
    static one), naming the op and the kind."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )
    from worldmodel_dx.core.artifacts.heads import produce_head

    train_windows = select_windows(combined, "train", limit=8, rng=np.random.default_rng(0))
    test_windows = select_windows(combined, "test", limit=8, rng=np.random.default_rng(1))
    head = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        site=_SCALE_UNITS_SOURCE,
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
    )
    head_units_spec = {"kind": "head", "artifact": head.hash}

    with pytest.raises(ValueError, match="scale_units"):
        resolve_interventions(
            [
                {
                    "site": _SCALE_UNITS_SOURCE,
                    "op": "scale_units",
                    "where": "cls",
                    "units": head_units_spec,
                    "a": 0.0,
                    "b": 1.0,
                }
            ],
            model=model,
            store=store,
        )


def test_scale_units_identity_reflects_a_b_select_and_units(tmp_path, synthetic_dataset) -> None:
    """Failure mode: "an id that ignores `a`, `b`, `select` or the units identity" --
    `ResolvedIntervention.identity` must differ when only `a`, only `b`, only `select`, or only
    the units spec (via `n_atoms`) differs, so a producer's own artifact id changes too."""
    model, identity, store, combined, spec, units_spec = _scale_units_fixture(
        tmp_path, synthetic_dataset
    )

    def _resolve(**overrides):
        spec_dict = {
            "site": _SCALE_UNITS_SOURCE,
            "op": "scale_units",
            "where": "cls",
            "units": units_spec,
            "a": 1.0,
            "b": 1.0,
        }
        spec_dict.update(overrides)
        return resolve_interventions([spec_dict], model=model, store=store)[0].identity

    base = _resolve()
    assert _resolve(a=0.5) != base
    assert _resolve(b=0.5) != base
    assert _resolve(select=[0, 1]) != base
    other_units_spec = dict(units_spec, n_atoms=3)
    assert _resolve(units=other_units_spec) != base


# =====================================================================================
# Task 3.2: `set_code` (`add-sae` design.md decision 5;
# project rules "Setting unit codes")
# =====================================================================================
#
# Every scenario below runs on `synthetic:layered`/`_SITE`, reads a real (tiny) `sae` artifact
# through `resolve_units` (`tests/core/test_units.py::_sae_fixture`'s own pattern), and edits
# through `resolve_interventions`/`apply_interventions` directly against `model.encode`, the
# same pattern task 1.1's `scale_units`-adjacent tests above already use.


_SET_CODE_K = 2
_SET_CODE_EXPANSION = 2
_SET_CODE_LIMIT = 48
_SET_CODE_SEED = 0
_SET_CODE_STEPS = 20
_SET_CODE_BATCH_SIZE = 32


def _set_code_fixture(tmp_path, synthetic_dataset):
    """A real, tiny `sae` artifact on `synthetic:layered`/`_SITE` plus its resolved `sae`
    units spec -- what every `set_code` scenario below edits through."""
    model, identity = _layered_model(tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "set-code-store")
    artifact = produce_sae(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        site=_SITE,
        tokens="cls",
        k=_SET_CODE_K,
        expansion=_SET_CODE_EXPANSION,
        lrs=(1e-3, 3e-3),
        steps=_SET_CODE_STEPS,
        batch_size=_SET_CODE_BATCH_SIZE,
        limit=_SET_CODE_LIMIT,
        seed=_SET_CODE_SEED,
        device=_DEVICE,
    )
    units_spec = {"kind": "sae", "artifact": artifact.hash}
    return model, identity, store, combined, spec, units_spec


def _orthonormal_sae_units_fixture(
    tmp_path, model, *, n_features: int = 4, topk: int = 2, seed: int = 0
):
    """A hand-built, exactly self-dual `sae` artifact at `_SITE` -- `W_dec` rows orthonormal
    and `W_enc = W_dec^T` exactly
     -- for `test_set_code_fixes_a_feature_to_a_value` below, whose claim ("re-
    encoding the edited activation gives exactly the target code") holds algebraically only
    when the encoder is the exact linear inverse of the atom it reads back and every other
    code's own pre-activation is left undisturbed by the edit; a `produce_sae` artifact
    trained for only a handful of steps (as every other test's fixture is, to stay fast) does
    not tie `W_enc` and `W_dec` tightly enough for that to hold to 1e-3."""
    config = SyntheticConfig(history=model.history)
    with capture_sites(model, [_SITE]) as acts:
        model.encode(_pixels(model, batch=1, config=config))
    f_dim = int(acts[_SITE].shape[-1])

    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(f_dim, f_dim)))
    w_dec = np.ascontiguousarray(q[:, :n_features].T.astype(np.float32))  # (K, F), orthonormal
    w_enc = np.ascontiguousarray(w_dec.T)  # (F, K), exactly tied to `w_dec`
    arrays = {
        "W_enc": w_enc,
        "b_enc": np.zeros(n_features, dtype=np.float32),
        "W_dec": w_dec,
        "b_dec": np.zeros(f_dim, dtype=np.float32),
        "mu": np.zeros(f_dim, dtype=np.float32),
        "scale": np.array(1.0, dtype=np.float32),
        "feature.max_code": np.arange(3.0, 3.0 + n_features, dtype=np.float32),
    }
    store = ArtifactStore(tmp_path / "set-code-orthonormal-store")
    artifact = store.put("test-sae-orthonormal", arrays, {"inputs": {"site": _SITE, "k": topk}})
    units_spec = {"kind": "sae", "artifact": artifact.hash}
    return store, units_spec


def test_set_code_fixes_a_feature_to_a_value(tmp_path, synthetic_dataset) -> None:
    """Spec scenario "A feature fixed to a value": re-encoding the edited activation gives
    code 5 (here, a value well clear of the baseline so `j` stays the top code after the edit)
    for feature `j` within 1e-3, and the edit itself equals `(target - code_j(x)) a_j` --
    failure modes "the edit replacing `x` with the reconstruction" (the edit must be additive,
    not a wholesale swap for the units' own reconstruction) and "the target value missed"."""
    model = _model(tmp_path)
    store, units_spec = _orthonormal_sae_units_fixture(tmp_path, model)
    units = resolve_units(units_spec, model=model, store=store)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=1, config=config)

    with capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    baseline_full = acts[_SITE].clone()
    baseline = baseline_full[:, 0, :]
    baseline_codes = units.encode(baseline)
    j = int(baseline_codes[0].argmax().item())
    target = float(baseline_codes[0, j].item()) + 10.0
    expected_delta = (target - baseline_codes[0, j].item()) * units.atoms[j]

    intervention = {
        "site": _SITE,
        "op": "set_code",
        "where": "cls",
        "units": units_spec,
        "values": {j: target},
    }
    resolved = resolve_interventions([intervention], model=model, store=store)
    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    edited_full = acts[_SITE].clone()
    edited = edited_full[:, 0, :]

    torch.testing.assert_close(edited[0] - baseline[0], expected_delta, atol=1e-4, rtol=1e-4)
    assert torch.equal(edited_full[:, 1:, :], baseline_full[:, 1:, :])  # only cls was edited

    edited_codes = units.encode(edited)
    assert edited_codes[0, j].item() == pytest.approx(target, abs=1e-3)


def test_set_code_switches_a_feature_on(tmp_path, synthetic_dataset) -> None:
    """Spec scenario "Switching a feature on": a feature reading exactly 0 (dead for that
    sample under TopK) set to its stored maximum moves the activation by exactly the maximum
    times its atom."""
    model, identity, store, combined, spec, units_spec = _set_code_fixture(
        tmp_path, synthetic_dataset
    )
    units = resolve_units(units_spec, model=model, store=store)
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=1, config=config)

    with capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    baseline = acts[_SITE][:, 0, :].clone()
    baseline_codes = units.encode(baseline)
    zero_indices = (baseline_codes[0] == 0).nonzero(as_tuple=True)[0]
    assert zero_indices.numel() > 0, "expected at least one dead feature under TopK"
    j = int(zero_indices[0].item())
    target = float(units.code_max[j].item())

    intervention = {
        "site": _SITE,
        "op": "set_code",
        "where": "cls",
        "units": units_spec,
        "values": {j: target},
    }
    resolved = resolve_interventions([intervention], model=model, store=store)
    with apply_interventions(model, resolved), capture_sites(model, [_SITE]) as acts:
        model.encode(pixels)
    edited = acts[_SITE][:, 0, :].clone()

    expected_delta = target * units.atoms[j]
    torch.testing.assert_close(edited[0] - baseline[0], expected_delta, atol=1e-4, rtol=1e-4)


def test_set_code_suppression_by_stored_maximum(tmp_path, synthetic_dataset) -> None:
    """Spec scenario "Suppression by the stored maximum": `{"times_max": -2}` resolves to minus
    twice the unit's own stored maximum, and `ResolvedIntervention.identity` records both the
    multiplier and the resolved value -- failure mode "`times_max` resolved from the wrong
    feature or not recorded in the identity" (checked here against two distinct features, so a
    swapped index would fail)."""
    model, identity, store, combined, spec, units_spec = _set_code_fixture(
        tmp_path, synthetic_dataset
    )
    units = resolve_units(units_spec, model=model, store=store)
    assert units.code_max.shape[0] >= 2
    j, other = 0, 1
    expected_value = -2.0 * float(units.code_max[j].item())
    assert expected_value != -2.0 * float(units.code_max[other].item())

    intervention = {
        "site": _SITE,
        "op": "set_code",
        "where": "cls",
        "units": units_spec,
        "values": {j: {"times_max": -2}},
    }
    resolved = resolve_interventions([intervention], model=model, store=store)[0]

    assert resolved.scalars["values"][j] == pytest.approx(expected_value)
    identity_values = resolved.identity["values"][str(j)]
    assert identity_values["times_max"] == -2
    assert identity_values["value"] == pytest.approx(expected_value)


def test_set_code_refuses_head_units(tmp_path, synthetic_dataset) -> None:
    """Spec scenario "Head units refused": `resolve_interventions` itself refuses a
    `head`-kind units spec for `set_code` (production's own check, on top of preflight's
    static one), naming the op and the kind."""
    model, identity, store, combined, spec, units_spec = _set_code_fixture(
        tmp_path, synthetic_dataset
    )
    from worldmodel_dx.core.artifacts.heads import produce_head

    train_windows = select_windows(combined, "train", limit=8, rng=np.random.default_rng(0))
    test_windows = select_windows(combined, "test", limit=8, rng=np.random.default_rng(1))
    head = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        site=_SITE,
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
    )
    head_units_spec = {"kind": "head", "artifact": head.hash}

    with pytest.raises(ValueError, match="set_code"):
        resolve_interventions(
            [
                {
                    "site": _SITE,
                    "op": "set_code",
                    "where": "cls",
                    "units": head_units_spec,
                    "values": {0: 1.0},
                }
            ],
            model=model,
            store=store,
        )


def test_set_code_refuses_times_max_without_a_stored_maximum(tmp_path, synthetic_dataset) -> None:
    """Failure mode "`times_max` accepted on units without maxima": a randomized `sae` units
    spec (`code_max=None`, `add-sae` design decision 4) refuses `times_max` in production too,
    on top of preflight's static check."""
    model, identity, store, combined, spec, units_spec = _set_code_fixture(
        tmp_path, synthetic_dataset
    )
    randomized_units_spec = dict(units_spec, randomize={"seed": 0})

    with pytest.raises(ValueError, match="code_max"):
        resolve_interventions(
            [
                {
                    "site": _SITE,
                    "op": "set_code",
                    "where": "cls",
                    "units": randomized_units_spec,
                    "values": {0: {"times_max": 1.0}},
                }
            ],
            model=model,
            store=store,
        )


# =====================================================================================
# Task 5.2: the `inlp` source of `set_readout` (`add-inlp` design.md decision 8;
# project rules "Steering with a probe sequence")
# =====================================================================================
#
# Every scenario below runs on `synthetic:linear` (`encoder.blocks.1.resid_post`), the same
# fixture `_scale_units_fixture` above uses for its own exact algebra checks.

_INLP_READOUT_SITE = "encoder.blocks.1.resid_post"


def _inlp_readout_derived_target(min_norm: float = 0.0):
    """A circular `derived:agent_heading` target (`direction` of `agent_x`/`agent_y`,
    `add-derived-targets`'s own op), resolved against the synthetic world's state layout --
    `tests/core/test_heads.py::_derived_target`'s own pattern."""
    return resolve_derived_targets(
        {"agent_heading": {"op": "direction", "of": ["agent_x", "agent_y"], "min_norm": min_norm}},
        SyntheticWorldAdapter.state_layout,
    )[0]


def _inlp_readout_fixture(tmp_path, synthetic_dataset, *, max_rounds: int = 3):
    """A real `inlp` sequence on the circular `derived:agent_heading` benchmark, on
    `synthetic:linear`, run to exactly `max_rounds` rounds (a threshold no round can cross), so
    `rounds` below always selects a real, non-trivial subset of the sequence."""
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    train_windows = select_windows(combined, "train", limit=220, rng=np.random.default_rng(0))
    test_windows = select_windows(combined, "test", limit=60, rng=np.random.default_rng(0))
    target = _inlp_readout_derived_target()
    artifact = produce_inlp(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_INLP_READOUT_SITE],
        benchmark="derived:agent_heading",
        tokens="cls",
        alpha=1.0,
        stop={"metric": "circular_mae_deg", "above": 1e9},
        max_rounds=max_rounds,
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
        derived_target=target,
    )
    return model, identity, store, combined, spec, artifact


def test_set_readout_inlp_source_every_probe_reads_the_target(tmp_path, synthetic_dataset) -> None:
    """Scenario "Every probe reads the target": `set_readout` with an `inlp` source of 3
    rounds on the circular benchmark and `target_angle: 90` makes each of the 3 stacked probes
    read `(sin 90, cos 90) = (1, 0)` within 1e-4 -- the failure mode "the target not tiled per
    probe" would leave rounds 2 and 3 reading something else, and "`target_angle` producing
    `(cos, sin)`" would swap the two components below."""
    model, _identity, store, _combined, _spec, artifact = _inlp_readout_fixture(
        tmp_path, synthetic_dataset, max_rounds=3
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)

    resolved = resolve_interventions(
        [
            {
                "site": _INLP_READOUT_SITE,
                "op": "set_readout",
                "where": "cls",
                "source": {
                    "inlp": {"artifact": artifact.hash, "site": _INLP_READOUT_SITE, "rounds": 3}
                },
                "params": {"target_angle": 90},
            }
        ],
        model=model,
        store=store,
    )
    weight = resolved[0].tensors["weight"]
    bias = resolved[0].tensors["bias"]
    assert weight.shape[0] == 6  # 3 rounds * rank 2 (circular)

    with apply_interventions(model, resolved), capture_sites(model, [_INLP_READOUT_SITE]) as acts:
        model.encode(pixels)
    steered = acts[_INLP_READOUT_SITE][:, 0, :]

    readout = (steered @ weight.T + bias).reshape(steered.shape[0], 3, 2)
    expected = torch.tensor([1.0, 0.0]).expand(steered.shape[0], 2)
    for round_index in range(3):
        assert torch.allclose(readout[:, round_index, :], expected, atol=1e-4)


def test_set_readout_inlp_source_matches_the_papers_reconstruction(
    tmp_path, synthetic_dataset
) -> None:
    """Scenario "Same edit as the paper's reconstruction": `set_readout`'s minimal-norm edit
    for an `inlp` source agrees, within 1e-4, with an independent computation of the paper's
    own `V c* + (x - V Vᵀ x)` (Joseph et al. 2026, app. C.12) -- `V` an orthonormal basis of the
    stacked probe rows' span computed here with `numpy.linalg.qr`, `c*` the least-squares
    coordinates solving `(W V) c* = target - b`. This never calls `op_set_readout` or its own
    `torch.linalg.pinv`; it is a second, independent formula."""
    model, _identity, store, _combined, _spec, artifact = _inlp_readout_fixture(
        tmp_path, synthetic_dataset, max_rounds=2
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=5, config=config)

    with capture_sites(model, [_INLP_READOUT_SITE]) as acts:
        model.encode(pixels)
    x = acts[_INLP_READOUT_SITE][:, 0, :].detach().numpy().astype(np.float64)

    resolved = resolve_interventions(
        [
            {
                "site": _INLP_READOUT_SITE,
                "op": "set_readout",
                "where": "cls",
                "source": {
                    "inlp": {"artifact": artifact.hash, "site": _INLP_READOUT_SITE, "rounds": 2}
                },
                "params": {"target_angle": 45},
            }
        ],
        model=model,
        store=store,
    )
    weight = resolved[0].tensors["weight"].detach().numpy().astype(np.float64)
    bias = resolved[0].tensors["bias"].detach().numpy().astype(np.float64)
    target = resolved[0].tensors["target"].detach().numpy().astype(np.float64)

    # Independent computation of the paper's own reconstruction (C.12): never `op_set_readout`.
    v_basis, _ = np.linalg.qr(weight.T)  # (F, r) orthonormal columns, r = weight.shape[0]
    v_basis = v_basis[:, : weight.shape[0]]
    w_v = weight @ v_basis  # (out, r), square since every row lies in span(v_basis)
    c_star, *_ = np.linalg.lstsq(w_v, target - bias, rcond=None)
    x_perp = x - x @ v_basis @ v_basis.T
    expected_edited = x_perp + c_star[np.newaxis, :] @ v_basis.T

    with apply_interventions(model, resolved), capture_sites(model, [_INLP_READOUT_SITE]) as acts2:
        model.encode(pixels)
    actual_edited = acts2[_INLP_READOUT_SITE][:, 0, :].detach().numpy().astype(np.float64)

    assert np.allclose(actual_edited, expected_edited, atol=1e-4)


def test_set_readout_inlp_source_edit_stays_in_the_removed_subspace(
    tmp_path, synthetic_dataset
) -> None:
    """Scenario "Edit stays in the removed subspace": with a 3-round sequence but `rounds: 2`,
    `set_readout`'s edit `x' - x` has no component outside the span of *those 2 rounds'* own
    basis columns -- the failure mode "rows of later rounds applied to projected instead of raw
    activations" and "an edit leaving the used subspace" would both leak a component along
    round 3's own removed directions, which this basis (only the first 2 rounds' columns)
    excludes."""
    model, _identity, store, _combined, _spec, artifact = _inlp_readout_fixture(
        tmp_path, synthetic_dataset, max_rounds=3
    )
    config = SyntheticConfig(history=model.history)
    pixels = _pixels(model, batch=4, config=config)

    with capture_sites(model, [_INLP_READOUT_SITE]) as acts:
        model.encode(pixels)
    baseline = acts[_INLP_READOUT_SITE][:, 0, :].clone()

    ranks = np.asarray(artifact.arrays[f"rank.{_INLP_READOUT_SITE}"])
    used_rounds = 2
    k = int(ranks[:used_rounds].sum())
    basis = torch.as_tensor(
        np.asarray(artifact.arrays[f"basis.{_INLP_READOUT_SITE}"], dtype=np.float32)[:, :k]
    )

    resolved = resolve_interventions(
        [
            {
                "site": _INLP_READOUT_SITE,
                "op": "set_readout",
                "where": "cls",
                "source": {
                    "inlp": {
                        "artifact": artifact.hash,
                        "site": _INLP_READOUT_SITE,
                        "rounds": used_rounds,
                    }
                },
                "params": {"target_angle": 30},
            }
        ],
        model=model,
        store=store,
    )
    with apply_interventions(model, resolved), capture_sites(model, [_INLP_READOUT_SITE]) as acts2:
        model.encode(pixels)
    steered = acts2[_INLP_READOUT_SITE][:, 0, :]

    delta = steered - baseline
    outside = delta - (delta @ basis) @ basis.T
    assert torch.linalg.norm(outside) <= 1e-5 * torch.linalg.norm(delta)


def test_set_readout_inlp_source_angle_on_a_linear_target_is_refused(
    tmp_path, synthetic_dataset
) -> None:
    """Scenario "Angle on a linear target": `target_angle` against an `inlp` artifact whose
    benchmark is not circular fails naming the benchmark, matching preflight's own static
    check (`validate_interventions_declaration`)."""
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")
    train_windows = select_windows(combined, "train", limit=220, rng=np.random.default_rng(0))
    test_windows = select_windows(combined, "test", limit=60, rng=np.random.default_rng(0))
    artifact = produce_inlp(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_INLP_READOUT_SITE],
        benchmark="column:state",
        tokens="cls",
        alpha=1.0,
        stop={"metric": "r2", "below": -1e9},
        max_rounds=2,
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
    )

    with pytest.raises(ValueError, match="column:state"):
        resolve_interventions(
            [
                {
                    "site": _INLP_READOUT_SITE,
                    "op": "set_readout",
                    "where": "cls",
                    "source": {
                        "inlp": {
                            "artifact": artifact.hash,
                            "site": _INLP_READOUT_SITE,
                            "rounds": 1,
                        }
                    },
                    "params": {"target_angle": 30},
                }
            ],
            model=model,
            store=store,
        )
