"""Tests for the `activations` producer (`add-model-sites` design.md decision 6;
`specs/activations-artifact/spec.md`).

Task 2.1's own red phase: `src/worldmodel_dx/core/artifacts/activations.py` does not exist
yet when this file is written, so every test below fails on import until
`produce_activations`, `output_schema` and `ACTIVATIONS_REQUIRES` are implemented.

Builds a one-source composition of `SyntheticSource(synthetic_dataset, ...)`, the same
pattern `tests/core/test_producers.py::_composition` already uses -- `synthetic_dataset`'s
default composition fixes every window to `T = 4` frames (`test_producers.py`'s own module
docstring), and `resolve_model("synthetic:layered", ...)` builds a model of history 3, so
`T - history == 1`, exactly the "one degree of freedom" a predictor context test needs.

Each test names the spec.md scenario it covers.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import (
    ACTIVATIONS_REQUIRES,
    compute_activations,
    output_schema,
    produce_activations,
)
from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.windows import select_windows, window_loader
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
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.data import SyntheticDataset

_DEVICE = torch.device("cpu")
_MODEL_IDENTITY = {"kind": "test-fixture"}
_LIMIT = 8

# Same tiny, depth-2 LeWM graph `tests/core/test_sites.py` builds for the LeWM site-map
# scenarios (task 1.2), reused here for "CLS and mean on LeWM encoder blocks".
_EMBED_DIM = 16
_DEPTH = 2
_HEADS = 2
_IMG_SIZE = 32
_PATCH_SIZE = 16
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
    action_encoder = Embedder(input_dim=_ACTION_DIM, smoothed_dim=_EMBED_DIM, emb_dim=_EMBED_DIM)
    projector = MLP(
        input_dim=_EMBED_DIM,
        hidden_dim=_EMBED_DIM * 2,
        output_dim=_EMBED_DIM,
        norm_fn=torch.nn.BatchNorm1d,
    )
    pred_proj = MLP(
        input_dim=_EMBED_DIM,
        hidden_dim=_EMBED_DIM * 2,
        output_dim=_EMBED_DIM,
        norm_fn=torch.nn.BatchNorm1d,
    )
    jepa = JEPA(encoder, predictor, action_encoder, projector=projector, pred_proj=pred_proj)
    return LewmModel(jepa, img_size=_IMG_SIZE, history=_HISTORY, action_dim=_ACTION_DIM)


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource` (same pattern as
    `test_producers.py::_composition`)."""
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


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    return model, identity


def _select(dataset: CombinedDataset, *, limit: int = _LIMIT, seed: int = 0) -> list[int]:
    return select_windows(dataset, "test", limit=limit, rng=np.random.default_rng(seed))


# -- "Encoder and predictor sites on the layered fixture" ------------------------------------


def test_encoder_and_predictor_sites_on_the_layered_fixture(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Wrong or missing array names; encode-stage arrays not reshaped to `(N, T, ...)`;
    predictor context shape wrong."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined)

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[
            "encoder.blocks.0.resid_post",
            "projector.out",
            "predictor.blocks.0.resid_post",
        ],
        targets=("state",),
        selected_windows=windows,
    )

    assert set(artifact.arrays) == {
        "act.encoder.blocks.0.resid_post",
        "act.projector.out",
        "act.predictor.blocks.0.resid_post",
        "window_episodes",
        "window_indices",
        "targets_state",
    }

    n = len(windows)
    latent_dim = model.model.latent_dim
    assert artifact.arrays["act.encoder.blocks.0.resid_post"].shape == (n, 4, latent_dim)
    assert artifact.arrays["act.projector.out"].shape == (n, 4, latent_dim)
    assert artifact.arrays["act.predictor.blocks.0.resid_post"].shape == (
        n,
        model.history,
        latent_dim,
    )
    for array in artifact.arrays.values():
        assert not np.isnan(array.astype(np.float64)).any()


# -- "Consistency with the latents artifact" --------------------------------------------------


def test_projector_out_activation_matches_the_latents_artifact(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`act.projector.out` drifting from `latents`."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined)

    activations_store = ArtifactStore(tmp_path / "activations-store")
    latents_store = ArtifactStore(tmp_path / "latents-store")

    activations_artifact = produce_activations(
        store=activations_store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
        selected_windows=windows,
    )
    latents_artifact = produce_latents(
        store=latents_store,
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

    np.testing.assert_array_equal(
        activations_artifact.arrays["act.projector.out"], latents_artifact.arrays["latents"]
    )


# -- "Context of a four-frame window with history three" -------------------------------------


def test_predictor_context_is_the_three_frames_before_the_windows_last_frame(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """The predictor context is shifted by one frame or uses mismatched actions."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined)

    loader = window_loader(combined, windows, batch_size=len(windows))
    batch = next(iter(loader))
    assert batch["pixels"].shape[1] == 4  # T = 4, model.history == 3

    with torch.no_grad():
        full_latents = model.encode(batch["pixels"]).to(torch.float32)
    expected_context = full_latents[:, 0:3].to(torch.float16).numpy()

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["predictor.blocks.0.resid_post"],
        selected_windows=windows,
    )

    np.testing.assert_array_equal(
        artifact.arrays["act.predictor.blocks.0.resid_post"], expected_context
    )


def test_window_shorter_than_history_plus_one_is_rejected(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """A window shorter than `history + 1` frames SHALL be rejected."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined, limit=2)
    loader = window_loader(combined, windows, batch_size=len(windows))

    site_map = model.sites()
    resolved = {"predictor.blocks.0.resid_post": site_map["predictor.blocks.0.resid_post"]}

    # Truncate every window's frames below history + 1 (= 4) to exercise the guard directly
    # against `compute_activations`, without needing a differently-windowed dataset.
    def _short_loader():
        for entry in loader:
            entry = dict(entry)
            entry["pixels"] = entry["pixels"][:, :3]
            entry["action"] = entry["action"][:, :3]
            yield entry

    with pytest.raises(ValueError, match="history"):
        compute_activations(
            model, _short_loader(), resolved_sites=resolved, tokens="cls", device=_DEVICE
        )


# -- "CLS and mean on LeWM encoder blocks" ----------------------------------------------------


def test_cls_and_mean_token_reduction_on_lewm_encoder_block(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """`tokens` averaged over CLS, or applied to a non-token site."""
    combined, spec = _composition(synthetic_dataset)
    model = _build_lewm_model()
    identity = _MODEL_IDENTITY
    windows = _select(combined, limit=4)

    store_cls = ArtifactStore(tmp_path / "store-cls")
    store_mean = ArtifactStore(tmp_path / "store-mean")

    cls_artifact = produce_activations(
        store=store_cls,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post"],
        tokens="cls",
        selected_windows=windows,
    )
    mean_artifact = produce_activations(
        store=store_mean,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post"],
        tokens="mean",
        selected_windows=windows,
    )

    loader = window_loader(combined, windows, batch_size=len(windows))
    batch = next(iter(loader))
    from worldmodel_dx.core.model.sites import capture_sites

    with torch.no_grad(), capture_sites(model, ["encoder.blocks.0.resid_post"]) as acts:
        model.encode(batch["pixels"])
    raw = acts["encoder.blocks.0.resid_post"]  # (N*T, K, F)
    n, t = len(windows), batch["pixels"].shape[1]
    reshaped = raw.reshape(n, t, raw.shape[1], raw.shape[2])
    expected_cls = reshaped[:, :, 0, :].to(torch.float16).numpy()
    expected_mean = reshaped[:, :, 1:, :].mean(dim=2).to(torch.float16).numpy()

    np.testing.assert_array_equal(
        cls_artifact.arrays["act.encoder.blocks.0.resid_post"], expected_cls
    )
    np.testing.assert_array_equal(
        mean_artifact.arrays["act.encoder.blocks.0.resid_post"], expected_mean
    )
    assert not np.array_equal(
        cls_artifact.arrays["act.encoder.blocks.0.resid_post"],
        mean_artifact.arrays["act.encoder.blocks.0.resid_post"],
    )


# -- "Token reduction and positions respect the declared prefix" (backbone-adapter design.md
# decision 5) -----------------------------------------------------------------------------------


class _TokenSiteModel(torch.nn.Module):
    """A minimal `Encodes`+`Hookable` double whose single site is a `frame_tokens` tensor with
    a declared `prefix`/`cls` -- so token reduction can be exercised at a prefix other than the
    default 1, without building a real backbone (backbone-adapter design.md decision 5)."""

    def __init__(self, *, n_tokens: int, width: int, prefix: int, cls: bool) -> None:
        super().__init__()
        self.tokens = torch.nn.Identity()
        self._n_tokens = n_tokens
        self._width = width
        self._site = Site("tokens", stage="encode", layout="frame_tokens", prefix=prefix, cls=cls)
        self.history = 0

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        b, t = pixels.shape[0], pixels.shape[1]
        raw = torch.arange(b * t * self._n_tokens * self._width, dtype=torch.float32).reshape(
            b * t, self._n_tokens, self._width
        )
        out = self.tokens(raw)
        return out.reshape(b, t, self._n_tokens, self._width)[:, :, 0, :]

    def sites(self, mode: str | None = None) -> dict[str, Site]:
        return {"tokens.value": self._site}

    def slot_frames(self, mode: str | None, n_frames: int) -> tuple[int, ...]:
        return tuple(range(n_frames))


def _token_site_loader(batch: int, frames: int) -> list[dict[str, torch.Tensor]]:
    return [
        {
            "pixels": torch.zeros(batch, frames, 3, 4, 4, dtype=torch.uint8),
            "action": torch.zeros(batch, frames, 1),
            "window_episode": torch.arange(batch),
            "window_index": torch.arange(batch),
        }
    ]


def test_mean_and_patches_reduction_start_at_the_sites_declared_prefix() -> None:
    """`tokens: mean` on a site declared with `prefix=3` covers tokens `3:`, not a hardcoded
    `1:` (backbone-adapter design.md decision 5)."""
    n_tokens, width, prefix = 6, 2, 3
    model = _TokenSiteModel(n_tokens=n_tokens, width=width, prefix=prefix, cls=True)
    resolved = {"tokens.value": model.sites()["tokens.value"]}
    loader = _token_site_loader(batch=2, frames=2)

    arrays, _episodes, _indices, _permutation, _slot_frames = compute_activations(
        model, loader, resolved_sites=resolved, tokens="mean", device=_DEVICE
    )

    raw = torch.arange(2 * 2 * n_tokens * width, dtype=torch.float32).reshape(4, n_tokens, width)
    expected = (
        raw.reshape(2, 2, n_tokens, width)[:, :, prefix:, :].mean(dim=2).to(torch.float16).numpy()
    )
    np.testing.assert_array_equal(arrays["act.tokens.value"], expected)


def test_cls_rejected_on_a_site_without_a_cls_token() -> None:
    """Scenario "CLS requested where none exists": `tokens: cls` on a site declared with
    `prefix=0, cls=False` is rejected naming the site, not a silent read of token 0."""
    model = _TokenSiteModel(n_tokens=4, width=2, prefix=0, cls=False)
    resolved = {"tokens.value": model.sites()["tokens.value"]}
    loader = _token_site_loader(batch=2, frames=2)

    with pytest.raises(ValueError, match="tokens.value") as excinfo:
        compute_activations(model, loader, resolved_sites=resolved, tokens="cls", device=_DEVICE)

    assert "cls" in str(excinfo.value).lower()


# -- "Reordered sites" -------------------------------------------------------------------------


def test_reordered_sites_change_the_artifact_id(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Identity blind to site order."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined, limit=4)

    store = ArtifactStore(tmp_path / "store")
    forward = produce_activations(
        store=store,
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
    reversed_ = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out", "encoder.blocks.0.resid_post"],
        selected_windows=windows,
    )

    assert forward.hash != reversed_.hash


# -- "Site the model does not declare" ---------------------------------------------------------


def test_unknown_site_raises_before_any_forward_pass(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Site the model does not declare: production raises `ValueError` naming the site and
    listing the declared ones, before any forward pass."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined, limit=2)

    calls = 0
    real_encode = model.encode

    def _spy_encode(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_encode(*args, **kwargs)

    model.encode = _spy_encode  # type: ignore[assignment]

    store = ArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError, match="typo.does.not.exist") as excinfo:
        produce_activations(
            store=store,
            model=model,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split="test",
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=["typo.does.not.exist"],
            selected_windows=windows,
        )

    assert "declared sites" in str(excinfo.value)
    assert calls == 0


# -- missing Predicts capability ---------------------------------------------------------------


def test_missing_predicts_capability_is_refused_before_touching_the_model(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """A missing `Predicts` capability surfacing mid-production -- refused up front."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined, limit=2)

    class _NoPredict:
        """Wraps the layered model, dropping `predict` so `Predicts` is structurally false,
        while keeping `Encodes`/`Hookable`."""

        def __init__(self, inner):
            self._inner = inner
            self.history = inner.history

        def encode(self, pixels):
            raise AssertionError("encode must not run before the capability check")

        def sites(self):
            return self._inner.sites()

    wrapped = _NoPredict(model)

    store = ArtifactStore(tmp_path / "store")
    with pytest.raises(TypeError, match="Predicts"):
        produce_activations(
            store=store,
            model=wrapped,
            model_identity=identity,
            dataset=combined,
            spec=spec,
            split="test",
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=["predictor.blocks.0.resid_post"],
            selected_windows=windows,
        )


# -- output_schema / ACTIVATIONS_REQUIRES -------------------------------------------------------


def test_output_schema_declares_act_names_in_request_order() -> None:
    schema = output_schema(sites=["b.site", "a.site"], targets=("state",))
    assert schema.names == (
        "act.b.site",
        "act.a.site",
        "window_episodes",
        "window_indices",
        "targets_state",
    )


def test_output_schema_rejects_empty_sites() -> None:
    with pytest.raises(ValueError, match="sites"):
        output_schema(sites=[])


def test_output_schema_rejects_unknown_tokens() -> None:
    with pytest.raises(ValueError, match="tokens"):
        output_schema(sites=["a"], tokens="bogus")


def test_activations_requires_encodes_and_hookable() -> None:
    assert ACTIVATIONS_REQUIRES == frozenset({"Encodes", "Hookable"})


# -- "Shuffled context on the layered fixture" (this change's spec.md) -------------------------


def test_shuffled_context_on_the_layered_fixture(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """The permutation keeps the last position; actions are not permuted with frames;
    encode-stage arrays change between the natural and shuffled artifacts."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined, limit=6)

    store = ArtifactStore(tmp_path / "store")
    natural = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post", "predictor.blocks.0.resid_post"],
        selected_windows=windows,
        context_order="natural",
    )
    shuffled = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post", "predictor.blocks.0.resid_post"],
        selected_windows=windows,
        context_order="shuffled",
        order_seed=1,
    )

    # Encode-stage arrays are bitwise equal between the two.
    np.testing.assert_array_equal(
        natural.arrays["act.encoder.blocks.0.resid_post"],
        shuffled.arrays["act.encoder.blocks.0.resid_post"],
    )

    permutation = shuffled.arrays["context_permutation"]
    n, context_len = permutation.shape
    assert n == len(windows)
    assert context_len == model.history

    # No permutation keeps the last context position fixed.
    assert not np.any(permutation[:, -1] == context_len - 1)

    natural_context = natural.arrays["act.predictor.blocks.0.resid_post"].astype(np.float64)
    shuffled_context = shuffled.arrays["act.predictor.blocks.0.resid_post"].astype(np.float64)
    expected = np.take_along_axis(natural_context, permutation[:, :, None], axis=1)
    np.testing.assert_allclose(shuffled_context, expected, rtol=1e-2, atol=1e-2)

    # The shuffled predictor context actually differs from the natural one somewhere.
    assert not np.allclose(natural_context, shuffled_context, rtol=1e-2, atol=1e-2)


# -- "Order enters identity" (this change's spec.md) --------------------------------------------


def test_order_enters_identity(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """The same request resolved with `natural` and with `shuffled` gets different ids, and
    natural/shuffled never collide."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined, limit=4)

    store = ArtifactStore(tmp_path / "store")
    natural = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["predictor.blocks.0.resid_post"],
        selected_windows=windows,
        context_order="natural",
    )
    shuffled = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["predictor.blocks.0.resid_post"],
        selected_windows=windows,
        context_order="shuffled",
        order_seed=0,
    )

    assert natural.hash != shuffled.hash


# -- natural artifact ids are unchanged by this change -------------------------------------------


def test_natural_request_keeps_the_artifact_id_it_had_before_this_change(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Adding `context_order`/`order_seed` must not perturb the id of a natural request:
    identity carries them only when `shuffled` (design decision 5)."""
    from worldmodel_dx.core.artifacts.identity import (
        artifact_id,
        dataset_identity_of,
        producer_execution_identity,
    )

    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined, limit=4)

    site_map = model.sites()
    site_name = "projector.out"
    site_records = [
        {
            "name": site_name,
            "module": site_map[site_name].module,
            "stage": site_map[site_name].stage,
            "layout": site_map[site_name].layout,
        }
    ]
    pre_change_inputs = {
        "model": identity,
        "dataset": dataset_identity_of(combined, spec),
        "split": "test",
        "sites": [site_name],
        "tokens": "cls",
        "site_records": site_records,
        "targets": [],
        "execution": producer_execution_identity(
            model, _DEVICE, storage_dtype=np.dtype(np.float16)
        ),
        "selected_windows": windows,
    }
    expected_hash = artifact_id("activations", 1, pre_change_inputs)

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[site_name],
        selected_windows=windows,
    )

    assert artifact.hash == expected_hash
