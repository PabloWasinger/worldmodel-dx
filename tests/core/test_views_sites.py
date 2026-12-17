"""Tests for `view`/`clip_tokens` handling in the encode-stage producers (`add-input-views`
task 3.1; `specs/input-views/spec.md` "Clip-token sites" (first scenario, "Readouts of a clip
site") and "Targets follow slot frames" (benchmark labels/frame indices)).

Covers this task's own named failure modes:

- a `clip_tokens` capture reshaped as `frame_tokens`, or `tokens: cls`/`mean` on a clip site
  giving the wrong slot count or including the clip token
  (`test_activations_clip_cls_readout_equals_the_mean_of_per_frame_latents`,
  `test_activations_clip_mean_readout_matches_the_per_frame_mean_at_every_slot`);
- benchmark `frame_indices` ignoring `slot_frames` under a non-default view
  (`test_benchmark_activations_diff_view_aligns_frame_indices_to_slot_frames`);
- `head` reading a slot other than the last
  (`test_head_on_a_clip_mean_site_reads_the_same_slots_as_per_frame`);
- `where: patches` on a clip site editing the prefix
  (`test_where_patches_on_a_clip_site_leaves_the_clip_token_unchanged`).
"""

from __future__ import annotations

import numpy as np
import torch

from worldmodel_dx.benchmarks.synthetic import SyntheticBenchmarkAdapter, write_synthetic_benchmark
from worldmodel_dx.core.artifacts.activations import (
    produce_activations,
    produce_benchmark_activations,
)
from worldmodel_dx.core.artifacts.heads import produce_head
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
from worldmodel_dx.core.model.adapters.synthetic import LayeredSyntheticModelAdapter
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.sites import capture_sites
from worldmodel_dx.core.model.views import View
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.layered import LayeredSyntheticModel

_DEVICE = torch.device("cpu")
_LIMIT = 8

# The site this file exercises throughout: a `frame_tokens` site whose per-frame layout carries
# the model's own latent at token 0 (`synthetic/layered.py`'s own module docstring), so its
# `clip_tokens` capture assembles a clip token from exactly that per-frame value.
_SITE = "encoder.blocks.1.resid_post"


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (same pattern `test_activations.py::_composition`
    and `test_views.py::_composition` already use)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-views-sites-salt",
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


# =====================================================================================
# "Clip-token sites": "Readouts of a clip site"
# =====================================================================================


def test_activations_clip_cls_readout_equals_the_mean_of_per_frame_latents(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Readouts of a clip site" (`tokens: cls` half): `activations` at `_SITE` under
    `view: {mode: clip}` with `tokens: cls` gives one slot (failure mode: "gives more than one
    slot"), equal to the mean over every frame of the per-frame CLS token (failure mode:
    "`tokens: mean` or `all` include the clip token" -- guarded separately below; this checks
    `cls` itself is not the per-frame value of a single frame, but the assembled clip token)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined)
    store = ArtifactStore(tmp_path / "store")

    cls_artifact = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        tokens="cls",
        selected_windows=windows,
        view=View(mode="clip"),
    )
    per_frame_all = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        tokens="all",
        selected_windows=windows,
    )

    cls_array = cls_artifact.arrays[f"act.{_SITE}"]
    per_frame_raw = per_frame_all.arrays[f"act.{_SITE}"].astype(np.float32)  # (N, T, K, F)

    assert cls_array.shape[1] == 1  # one slot, not `T`
    expected = per_frame_raw[:, :, 0, :].mean(axis=1, keepdims=True)  # (N, 1, F)
    np.testing.assert_allclose(cls_array.astype(np.float32), expected, atol=5e-3, rtol=5e-3)

    assert cls_artifact.meta["view"] == {"transform": "raw", "mode": "clip"}
    n_frames = per_frame_raw.shape[1]
    assert cls_artifact.meta["slot_frames"] == list(range(n_frames))


def test_activations_clip_mean_readout_matches_the_per_frame_mean_at_every_slot(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Scenario "Readouts of a clip site" (`tokens: mean` half): the `mean` array equals the
    per-frame mode's own mean of tokens 1 to 3 at every slot -- every slot's patch tokens are
    exactly that frame's own tokens 1 to 3 (design.md decision 7), so `clip`'s `tokens: mean`
    must equal a `per_frame` request's own `tokens: mean`, slot for slot (failure mode:
    `tokens: mean` including the clip token would shift or corrupt this)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = _select(combined)
    store = ArtifactStore(tmp_path / "store")

    clip_mean = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        tokens="mean",
        selected_windows=windows,
        view=View(mode="clip"),
    )
    per_frame_mean = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        tokens="mean",
        selected_windows=windows,
    )

    clip_array = clip_mean.arrays[f"act.{_SITE}"]
    per_frame_array = per_frame_mean.arrays[f"act.{_SITE}"]
    assert clip_array.shape == per_frame_array.shape  # (N, T, F): S == T (design decision 7)
    np.testing.assert_array_equal(clip_array, per_frame_array)
    assert clip_mean.hash != per_frame_mean.hash  # the view enters identity


# =====================================================================================
# "Targets follow slot frames": benchmark frame indices under a non-default view
# =====================================================================================


def _write_benchmark(tmp_path, name: str, **overrides) -> str:
    root = tmp_path / name
    params = {
        "label": "above",
        "n_groups": 4,
        "clips_per_group": 2,
        "clip_lengths": (6,),
        "seed": 0,
    }
    params.update(overrides)
    write_synthetic_benchmark(root, **params)
    return str(root)


def test_benchmark_activations_diff_view_aligns_frame_indices_to_slot_frames(tmp_path) -> None:
    """Failure mode: benchmark `frame_indices` ignore `slot_frames`. Under `view: {transform:
    diff}` over a 4-frame sample, the stored `frame_indices` are the raw sample's own columns
    `1, 2, 3` (`diff`'s `source_frames`/`slot_frames`), not the full 4-column raw sample."""
    root = _write_benchmark(tmp_path, "bench")
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    raw = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="test",
        frames=4,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
        tokens="cls",
    )
    diff = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="test",
        frames=4,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
        tokens="cls",
        view=View(transform="diff"),
    )

    assert raw.arrays["frame_indices"].shape[1] == 4
    assert diff.arrays["frame_indices"].shape[1] == 3
    np.testing.assert_array_equal(diff.arrays["frame_indices"], raw.arrays["frame_indices"][:, 1:])
    assert diff.meta["slot_frames"] == [1, 2, 3]
    assert diff.hash != raw.hash


# =====================================================================================
# "head reads a slot other than the last"
# =====================================================================================


def test_head_on_a_clip_mean_site_reads_the_same_slots_as_per_frame(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode: `head` reads a slot other than the last. `clip`'s `tokens: mean` array is
    slot-for-slot identical to a `per_frame` request's own (previous scenario), so a head
    trained on either must read the exact same last-position values and produce the exact same
    test predictions -- a head that instead read some other slot (e.g. the first) would
    diverge, since `per_frame`'s own first slot differs from its last."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    clip_head = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
        site=_SITE,
        benchmark="column:state",
        kind="linear",
        tokens="mean",
        view=View(mode="clip"),
    )
    per_frame_head = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=_LIMIT,
        seed=0,
        device=_DEVICE,
        site=_SITE,
        benchmark="column:state",
        kind="linear",
        tokens="mean",
    )

    assert clip_head.hash != per_frame_head.hash
    np.testing.assert_allclose(
        clip_head.arrays["test_pred"], per_frame_head.arrays["test_pred"], atol=1e-4, rtol=1e-4
    )
    np.testing.assert_array_equal(
        clip_head.arrays["test_target"], per_frame_head.arrays["test_target"]
    )


# =====================================================================================
# "where: patches on a clip site edits the prefix"
# =====================================================================================


def _layered_adapter(seed: int = 0) -> LayeredSyntheticModelAdapter:
    config = SyntheticConfig()
    return LayeredSyntheticModelAdapter(LayeredSyntheticModel(config, seed=seed))


def _pixels(batch: int, n_frames: int) -> torch.Tensor:
    config = SyntheticConfig()
    shape = (batch, n_frames, 3, config.canvas_size, config.canvas_size)
    return torch.randint(0, 256, shape, dtype=torch.uint8)


def test_where_patches_on_a_clip_site_leaves_the_clip_token_unchanged() -> None:
    """Failure mode: `where: patches` on a clip site edits the prefix. An `add` intervention
    with `where: "patches"` at `_SITE` in clip mode must change every slot's own patch tokens
    (index 1 onward) and leave the clip token (index 0) untouched -- `interventions.py`'s own
    `where` abstraction, built on the same mechanism `test_views_clip.py`'s
    `test_cls_edit_in_clip_mode_shifts_only_the_clip_token` exercises directly for `where:
    cls`."""
    model = _layered_adapter()
    pixels = _pixels(batch=2, n_frames=4)

    with capture_sites(model, [_SITE], mode="clip") as acts:
        model.encode(pixels, mode="clip")
    baseline = acts[_SITE].clone()

    v = torch.randn(baseline.shape[-1])
    specs = [
        {
            "site": _SITE,
            "op": "add",
            "where": "patches",
            "source": {"vector": v.tolist()},
        }
    ]
    resolved = resolve_interventions(specs, model=model, mode="clip")

    with (
        apply_interventions(model, resolved, "clip"),
        capture_sites(model, [_SITE], mode="clip") as acts,
    ):
        model.encode(pixels, mode="clip")
    edited = acts[_SITE]

    assert torch.allclose(edited[:, 0, :], baseline[:, 0, :], atol=1e-6)
    assert torch.allclose(
        edited[:, 1:, :] - baseline[:, 1:, :], v.expand_as(baseline[:, 1:, :]), atol=1e-5
    )


# =====================================================================================
# review fix: an `ablate: mean` source at a `clip_tokens` site must exclude the clip token
# =====================================================================================


def test_ablate_mean_source_under_clip_mode_excludes_the_clip_token(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Failure mode (task 3.1 review): `resolve_interventions(..., mode="clip")` resolves an
    `ablate: mean` source's own site as `clip_tokens`, but if the mean's own re-fetch of
    activations (`interventions.py::_resolve_mean`) is not itself captured under that same
    mode, it comes back as a `frame_tokens` capture that still carries the clip token -- so
    `_reduce_mean_positions`'s `clip_tokens` branch (which assumes the prefix is already
    stripped) averages it in by mistake. The correct mean -- computed directly from
    `produce_activations(..., view=View(mode="clip"), tokens="all")`, the same call
    `_resolve_mean` must make -- must equal `resolve_interventions`'s own resolved `mu`."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    ablate_spec = [{"site": _SITE, "op": "ablate", "where": "patches", "params": {"mode": "mean"}}]
    resolved = resolve_interventions(
        ablate_spec,
        model=model,
        store=store,
        dataset=combined,
        composition=spec,
        model_identity=identity,
        device=_DEVICE,
        mode="clip",
    )
    mu = resolved[0].tensors["mu"].numpy()

    reference = produce_activations(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="train",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        tokens="all",
        view=View(mode="clip"),
    )
    raw = np.asarray(reference.arrays[f"act.{_SITE}"], dtype=np.float32)
    expected_mean = raw.reshape(-1, raw.shape[-1]).mean(axis=0)

    np.testing.assert_allclose(mu, expected_mean, atol=1e-4, rtol=1e-4)
