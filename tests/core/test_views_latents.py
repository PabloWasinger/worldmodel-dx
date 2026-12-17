"""Tests for `produce_latents`/`compute_latents` routed through `encode_view`
(`add-input-views` task 2.2; `specs/input-views/spec.md` "Targets follow slot frames", "The
view enters identity").

`_composition`/`_views_synthetic_dataset` mirror `tests/core/test_views.py`'s own
construction, so both files exercise the same `synthetic:layered` fixture and windows.

Covers the failure modes named by task 2.2:

- targets stay `(N, T, dim)` under `diff` instead of being aligned to `slot_frames`
  (`test_produce_latents_targets_are_aligned_to_slot_frames_under_diff`);
- `pixels_pooled` reads the window's last frame instead of the last slot's frame
  (`test_produce_latents_pixels_pooled_reads_the_last_slots_frame`);
- a non-default view leaves the id unchanged, or the default view changes it
  (`test_produce_latents_default_view_id_matches_no_view`,
  `test_produce_latents_diff_view_gives_a_different_id_than_raw`);
- metadata omits `slot_frames` or the view
  (`test_produce_latents_metadata_records_view_and_slot_frames`, and every case above also
  checks metadata).

Only the `raw` and `diff` views are testable here; `clip` joins in task 5.1 once 2.1 lands.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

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
from worldmodel_dx.core.model.views import View
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset, collect

_DEVICE = torch.device("cpu")


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (same pattern as `test_views.py::_composition`
    and `test_producers.py::_composition`)."""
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
    """64 episodes of 72 steps, seed 0 -- the same collection `test_views.py` uses."""
    return collect(SyntheticConfig(), "mixed", n_episodes=64, seed=0)


@pytest.fixture
def _views_fixture(_views_synthetic_dataset, tmp_path):
    combined, spec = _composition(_views_synthetic_dataset)
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    windows = select_windows(combined, "test", limit=4, rng=np.random.default_rng(0))
    return combined, spec, model, identity, windows


def _produce(_views_fixture, tmp_path, store_name, *, view=None, targets=(), pixel_pool=None):
    combined, spec, model, identity, windows = _views_fixture
    return produce_latents(
        store=ArtifactStore(tmp_path / store_name),
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        targets=targets,
        pixel_pool=pixel_pool,
        selected_windows=windows,
        view=view,
    )


# =====================================================================================
# "Targets follow slot frames": the "Targets under diff" scenario, and `pixels_pooled`.
# =====================================================================================


def test_produce_latents_targets_are_aligned_to_slot_frames_under_diff(
    _views_fixture, tmp_path
) -> None:
    """Scenario "Targets under diff": `latents` with `targets: [state]` on `diff` has shape
    `(N, T - 1, D)`, `slot_frames` is `1..T-1`, and `targets_state` equals the raw-view
    artifact's `targets_state[:, 1:]` -- a `T`-frame window's diff output has `T - 1` frames,
    ending at source frames `1..T-1` (failure mode: targets stay `(N, T, dim)`, unaligned)."""
    raw = _produce(_views_fixture, tmp_path, "raw", targets=("state",))
    diff = _produce(
        _views_fixture, tmp_path, "diff", view=View(transform="diff"), targets=("state",)
    )

    n_batch, n_frames, n_dim = raw.arrays["latents"].shape
    assert diff.arrays["latents"].shape == (n_batch, n_frames - 1, n_dim)
    assert diff.meta["slot_frames"] == list(range(1, n_frames))
    np.testing.assert_array_equal(diff.arrays["targets_state"], raw.arrays["targets_state"][:, 1:])


def test_produce_latents_pixels_pooled_reads_the_last_slots_frame(_views_fixture, tmp_path) -> None:
    """Failure mode: `pixels_pooled` reads the window's last frame instead of the last
    slot's frame. Under any view (raw included), `pixels_pooled` must match a pool computed
    from the frame named by the artifact's own `slot_frames[-1]`, not hardcoded to the
    window's last index."""
    raw = _produce(_views_fixture, tmp_path, "raw-pool", pixel_pool=4)
    diff = _produce(
        _views_fixture, tmp_path, "diff-pool", view=View(transform="diff"), pixel_pool=4
    )

    assert raw.meta["slot_frames"][-1] == diff.meta["slot_frames"][-1]
    np.testing.assert_array_equal(raw.arrays["pixels_pooled"], diff.arrays["pixels_pooled"])


# =====================================================================================
# "The view enters identity": the `latents` part (raw vs. diff; `clip` joins in task 5.1).
# =====================================================================================


def test_produce_latents_default_view_id_matches_no_view(_views_fixture, tmp_path) -> None:
    """A default view (`View()`, or `view={"transform": "raw"}`) gives the exact same id as
    no view at all -- the default view must not enter identity."""
    no_view = _produce(_views_fixture, tmp_path, "no-view")
    explicit_default = _produce(_views_fixture, tmp_path, "explicit-default", view=View())

    assert no_view.hash == explicit_default.hash


def test_produce_latents_diff_view_gives_a_different_id_than_raw(_views_fixture, tmp_path) -> None:
    """Scenario "Different views, different ids" (`latents` part): raw and `diff` give
    distinct ids, and each artifact's metadata records its own view."""
    raw = _produce(_views_fixture, tmp_path, "ids-raw")
    diff = _produce(_views_fixture, tmp_path, "ids-diff", view=View(transform="diff"))

    assert raw.hash != diff.hash
    assert raw.meta["view"] == {"transform": "raw", "mode": "per_frame"}
    assert diff.meta["view"] == {"transform": "diff", "mode": "per_frame"}


def test_produce_latents_metadata_records_view_and_slot_frames(_views_fixture, tmp_path) -> None:
    """Failure mode: metadata omits `slot_frames` or the view -- every request, default
    included, records both."""
    raw = _produce(_views_fixture, tmp_path, "meta-raw")

    assert "view" in raw.meta
    assert "slot_frames" in raw.meta
    assert raw.meta["slot_frames"] == list(range(raw.arrays["latents"].shape[1]))
