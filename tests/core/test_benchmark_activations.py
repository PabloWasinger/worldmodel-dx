"""Tests for `produce_benchmark_activations` (`add-benchmarks` design.md decision 4;
`specs/benchmark-contract/spec.md`, "Encode-stage activations over benchmark clips" and
"Benchmark identity").

Task 2.1's own red phase: `produce_benchmark_activations`, `compute_benchmark_activations`
and `benchmark_output_schema` do not exist yet in
`src/worldmodel_dx/core/artifacts/activations.py` when this file is written, so every test
below fails on import until they are implemented as a sibling of `produce_activations`,
sharing its encode-stage capture and `tokens` reduction helper.

Every benchmark used here is written by `write_synthetic_benchmark` (task 1.2, already
committed) to `tmp_path`, and read back through `SyntheticBenchmarkAdapter`. The model is
`synthetic:layered` (`resolve_model`, task 1.1 of `add-model-sites`), whose `projector.out`
site is a plain `"frame"`-layout vector and whose `encoder.blocks.0.resid_post` site is a
`"frame_tokens"` layout of 4 tokens -- the same fixture `tests/core/test_activations.py`
already relies on.

Each test names the failure mode(s) it guards, from `tasks.md` task 2.1.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.benchmarks.synthetic import SyntheticBenchmarkAdapter, write_synthetic_benchmark
from worldmodel_dx.core.artifacts.activations import (
    benchmark_output_schema,
    produce_activations,
    produce_benchmark_activations,
)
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
from worldmodel_dx.core.model.interventions import resolve_interventions
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.data import SyntheticDataset

_DEVICE = torch.device("cpu")

# The exact artifact id `produce_activations` computed for the window-source scenario below,
# on the pre-task-2.1 implementation (recorded before any edit to `activations.py`, by running
# the same call against the unmodified module) -- "Window artifacts unchanged".
_BASELINE_WINDOW_ACTIVATIONS_HASH = (
    "eba319868a1d33eacada5d637dc37b7450bef0bb22ed257e67d18f91c06e819b"
)


def _write_benchmark(tmp_path, name: str, **overrides) -> str:
    """Write a synthetic benchmark under `tmp_path / name` and return its root as a string."""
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


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path / "model")
    return model, identity


def _window_composition(
    synthetic_dataset: SyntheticDataset,
) -> tuple[CombinedDataset, CompositionSpec]:
    """Same one-source composition pattern `test_activations.py::_composition` uses, for the
    "Window artifacts unchanged" scenario, which needs a real dataset-window request."""
    source = SyntheticSource(synthetic_dataset, dataset_uid="A", name="A")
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


# -- "Frames inside the readout window" -------------------------------------------------------


def test_frames_inside_the_readout_window(tmp_path) -> None:
    """Frame indices falling outside the clip's own readout window, or repeating; `act.<site>`
    drifting from a direct `encode()` call on the sampled frames."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
        tokens="cls",
    )

    clip_ids = adapter.clip_ids("train")
    n = len(clip_ids)
    frame_indices = artifact.arrays["frame_indices"]
    assert frame_indices.shape == (n, 3)

    for i, clip_id in enumerate(clip_ids):
        start, end = adapter.readout_window(clip_id)
        indices = frame_indices[i].tolist()
        assert indices == sorted(set(indices)), f"clip {clip_id} indices not strictly increasing"
        assert all(start <= idx < end for idx in indices), f"clip {clip_id} indices outside window"

    # `act.projector.out` equals `encode()` on exactly the sampled frames.
    expected_batch = adapter.load(clip_ids, [row.tolist() for row in frame_indices])
    with torch.no_grad():
        expected = model.encode(torch.from_numpy(expected_batch.pixels)).to(torch.float16).numpy()
    np.testing.assert_array_equal(artifact.arrays["act.projector.out"], expected)


def test_frame_indices_are_stored_per_clip_not_shared(tmp_path) -> None:
    """Frame indices computed once and broadcast across clips instead of per clip."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6, 9))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
    )
    frame_indices = artifact.arrays["frame_indices"]
    # With clips of different lengths, at least two rows must differ -- a bug that computes
    # one window's indices and reuses them for every clip would make every row identical.
    assert len({tuple(row.tolist()) for row in frame_indices}) > 1


# -- "Clips of different lengths" -------------------------------------------------------------


def test_clips_of_different_lengths(tmp_path) -> None:
    """Each clip's frame indices lie inside its own window, and the last index is that
    window's last frame, even when readout windows differ in start (never in length, for this
    adapter: `min_readout_length` is shared, but the window's start shifts with clip length)."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6, 9, 12))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)

    # Confirm the fixture actually varies window starts before trusting the assertions below.
    starts = {adapter.readout_window(cid)[0] for cid in adapter.clip_ids("train")}
    assert len(starts) > 1, "fixture did not produce clips of different lengths"

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
    )

    clip_ids = adapter.clip_ids("train")
    frame_indices = artifact.arrays["frame_indices"]
    for i, clip_id in enumerate(clip_ids):
        start, end = adapter.readout_window(clip_id)
        indices = frame_indices[i].tolist()
        assert indices[-1] == end - 1
        assert indices[0] >= start


# -- "Per-frame layout keeps a frame axis" ------------------------------------------------------


def test_per_frame_layout_keeps_a_frame_axis(tmp_path) -> None:
    """`act.<site>` losing or reordering an axis of the site's layout: `encoder.blocks.0
    .resid_post` is `frame_tokens` (4 tokens), so with `tokens: all` and `frames = 3` the
    stored array must keep shape `(N, 3, 4, D)`, exactly as a window request stores for that
    site (spec.md scenario)."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["encoder.blocks.0.resid_post"],
        tokens="all",
    )

    n = len(adapter.clip_ids("train"))
    latent_dim = model.model.latent_dim
    assert artifact.arrays["act.encoder.blocks.0.resid_post"].shape == (n, 3, 4, latent_dim)

    # Compare against a direct capture, the same way `test_activations.py`'s own
    # "CLS and mean" test cross-checks token reduction.
    from worldmodel_dx.core.model.sites import capture_sites

    clip_ids = adapter.clip_ids("train")
    frame_indices = artifact.arrays["frame_indices"]
    batch = adapter.load(clip_ids, [row.tolist() for row in frame_indices])
    pixels = torch.from_numpy(batch.pixels)
    with torch.no_grad(), capture_sites(model, ["encoder.blocks.0.resid_post"]) as acts:
        model.encode(pixels)
    raw = acts["encoder.blocks.0.resid_post"]  # (N*T, K, F)
    reshaped = raw.reshape(n, 3, raw.shape[1], raw.shape[2]).to(torch.float16).numpy()
    np.testing.assert_array_equal(artifact.arrays["act.encoder.blocks.0.resid_post"], reshaped)


# -- "Labels and groups stay aligned with activations" ------------------------------------------


def test_labels_and_groups_are_aligned_with_activations(tmp_path) -> None:
    """Labels or groups misaligned with activations: `labels[i]`/`groups[i]`/`clip_index[i]`
    must all describe the same clip as `act.<site>[i]`."""
    root = _write_benchmark(tmp_path, "bench", label="state", clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
    )

    clip_ids = adapter.clip_ids("train")
    frame_indices = artifact.arrays["frame_indices"]
    full_batch = adapter.load(clip_ids, [row.tolist() for row in frame_indices])
    # `load`'s own labels/groups are keyed by clip id order -- reuse it directly as the ground
    # truth for this split's full clip order (no `limit`, so `clip_index` is `0..N-1`).
    assert list(artifact.arrays["clip_index"]) == list(range(len(clip_ids)))
    np.testing.assert_array_equal(artifact.arrays["groups"], full_batch.groups)
    np.testing.assert_array_equal(artifact.arrays["labels"], full_batch.labels)


def test_metadata_group_names_maps_exactly_the_codes_present_in_groups(tmp_path) -> None:
    """`group_names` in the artifact's metadata must map exactly the group codes present in
    `groups`, using the adapter's own names -- neither missing a present code nor carrying an
    absent one (e.g. from a `limit` that drops some groups' clips entirely)."""
    root = _write_benchmark(tmp_path, "bench", n_groups=6, clips_per_group=3, clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=3,
        seed=11,
        device=_DEVICE,
        sites=["projector.out"],
    )

    present_codes = {int(code) for code in artifact.arrays["groups"].tolist()}
    group_names = artifact.meta["group_names"]

    assert set(group_names) == {str(code) for code in present_codes}
    all_names = adapter.group_names()
    for code in present_codes:
        assert group_names[str(code)] == all_names[code]


# -- "Limit selection is independent of batch order" --------------------------------------------


def test_limit_selection_is_independent_of_batch_order(tmp_path) -> None:
    """`limit` selection depending on batch order: the selected clip ids (and hence
    `clip_index`, which names positions in the *full* split's ordered clip list) must be the
    same regardless of how many clips are grouped per forward pass."""
    root = _write_benchmark(tmp_path, "bench", n_groups=6, clips_per_group=3, clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)

    full_clip_ids = adapter.clip_ids("train")
    assert len(full_clip_ids) > 3, "fixture must offer more clips than the limit to be useful"

    store = ArtifactStore(tmp_path / "store")
    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=3,
        seed=7,
        device=_DEVICE,
        sites=["projector.out"],
    )

    clip_index = artifact.arrays["clip_index"].tolist()
    assert len(clip_index) == 3
    # Positions in the *full* split order, strictly increasing (design decision 4: "sorted
    # back to adapter order"), and every position is a valid index into `full_clip_ids`.
    assert clip_index == sorted(clip_index)
    assert len(set(clip_index)) == 3
    assert all(0 <= i < len(full_clip_ids) for i in clip_index)


# -- "Limit and seed stay out of identity" (design.md decision 4, updated) ----------------------


def test_limit_and_seed_do_not_enter_identity_when_selection_is_unchanged(tmp_path) -> None:
    """`clip_ids_hash` already records the selection, so two requests that select the same
    clips must share an artifact id even when `limit`/`seed` differ textually: `limit=None`
    and `limit=<n_clips_in_split>` (which select every clip, identically to no limit), and two
    different seeds when no `limit` is set (seed is irrelevant without subsampling)."""
    root = _write_benchmark(tmp_path, "bench", n_groups=4, clips_per_group=2, clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    n_clips = len(adapter.clip_ids("train"))

    def _produce(**overrides):
        params = dict(
            store=store,
            model=model,
            model_identity=identity,
            adapter=adapter,
            split="train",
            frames=3,
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=["projector.out"],
        )
        params.update(overrides)
        return produce_benchmark_activations(**params)

    no_limit = _produce(limit=None, seed=0)
    full_limit = _produce(limit=n_clips, seed=0)
    assert no_limit.hash == full_limit.hash

    seed_a = _produce(limit=None, seed=1)
    seed_b = _produce(limit=None, seed=2)
    assert seed_a.hash == no_limit.hash
    assert seed_b.hash == no_limit.hash


# -- "Content hash reaches the artifact" --------------------------------------------------------


def test_content_hash_reaches_the_artifact(tmp_path) -> None:
    """Identity blind to the content hash: two benchmark copies with different content
    (different seeds, so different clip pixels/labels) must yield different artifact ids for
    the same request."""
    root_a = _write_benchmark(tmp_path, "bench_a", seed=0)
    root_b = _write_benchmark(tmp_path, "bench_b", seed=1)
    adapter_a = SyntheticBenchmarkAdapter(root_a)
    adapter_b = SyntheticBenchmarkAdapter(root_b)
    assert adapter_a.manifest().content_hash != adapter_b.manifest().content_hash

    model, identity = _layered_model(tmp_path)

    store = ArtifactStore(tmp_path / "store")
    artifact_a = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter_a,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
    )
    artifact_b = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter_b,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=["projector.out"],
    )
    assert artifact_a.hash != artifact_b.hash


def test_identity_is_sensitive_to_split_selected_clips_and_frames(tmp_path) -> None:
    """Identity blind to the split, the selected clips or `frames`."""
    root = _write_benchmark(tmp_path, "bench", n_groups=6, clips_per_group=3, clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    def _produce(**overrides):
        params = dict(
            store=store,
            model=model,
            model_identity=identity,
            adapter=adapter,
            split="train",
            frames=3,
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=["projector.out"],
        )
        params.update(overrides)
        return produce_benchmark_activations(**params)

    base = _produce()
    by_split = _produce(split="test")
    by_frames = _produce(frames=2)
    by_limit = _produce(limit=3, seed=0)

    hashes = {base.hash, by_split.hash, by_frames.hash, by_limit.hash}
    assert len(hashes) == 4, "every varied input should produce a distinct artifact id"


# -- "Window artifacts unchanged" ---------------------------------------------------------------


def test_window_artifacts_unchanged(synthetic_dataset: SyntheticDataset, tmp_path) -> None:
    """A dataset-window `activations` request from before this change keeps its artifact id:
    `produce_benchmark_activations` existing as a sibling must add nothing to `produce_
    activations`'s own identity."""
    combined, spec = _window_composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    windows = select_windows(combined, "test", limit=4, rng=np.random.default_rng(0))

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
        sites=["projector.out"],
        selected_windows=windows,
    )

    assert artifact.hash == _BASELINE_WINDOW_ACTIVATIONS_HASH


# -- `benchmark_output_schema` -------------------------------------------------------------------


def test_benchmark_output_schema_names() -> None:
    """The declared array names for a bound `produce_benchmark_activations` call."""
    schema = benchmark_output_schema(sites=["projector.out", "encoder.blocks.0.resid_post"])
    assert tuple(schema.names) == (
        "act.projector.out",
        "act.encoder.blocks.0.resid_post",
        "clip_index",
        "groups",
        "labels",
        "frame_indices",
    )


def test_benchmark_output_schema_rejects_empty_sites() -> None:
    with pytest.raises(ValueError, match="sites"):
        benchmark_output_schema(sites=[])


# -- "Encode-stage sites only" (design decision 4) -----------------------------------------------


def test_predict_stage_site_is_rejected(tmp_path) -> None:
    """Benchmark clips carry no actions: a predict-stage site must be rejected rather than
    silently accepted (spec.md "Predict-stage site on a benchmark")."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    with pytest.raises(ValueError, match="encode-stage|action"):
        produce_benchmark_activations(
            store=store,
            model=model,
            model_identity=identity,
            adapter=adapter,
            split="train",
            frames=3,
            limit=None,
            seed=0,
            device=_DEVICE,
            sites=["predictor.blocks.0.resid_post"],
        )


# == Interventions on benchmark activations (task 2.2; design.md decision 10; ====================
# == `specs/benchmark-contract/spec.md` "Interventions on benchmark activations") =================

_INTERVENTION_SITE = "encoder.blocks.1.resid_post"

# The exact `resolve_interventions` identity for an `ablate: mean` spec over
# `_INTERVENTION_SITE`, `where: cls`, resolved against a dataset-window `mean` source (the
# `_window_composition` construction below), recorded before any edit to
# `core/model/interventions.py` for this task -- "a window `mean` identity changes".
_PINNED_WINDOW_MEAN_IDENTITY = {
    "mode": "mean",
    "op": "ablate",
    "site": "encoder.blocks.1.resid_post",
    "source": {
        "activations": "eec9a709e1582401546d3f445ab4345b0c7c383899a44b5804cc564048623090",
        "kind": "mean",
        "split": "train",
    },
    "tensor_sha256": {"mu": "f0b2623767a0855b10f4af1af20e0a1d2bfdbdd029e5c4673c725454250cb570"},
    "where": "cls",
}


def test_additive_edit_on_benchmark_clips(tmp_path) -> None:
    """Spec scenario "Additive edit on benchmark clips": the stored CLS activations minus the
    unintervened ones equal `v` within float16 rounding, and the two artifact ids differ. Also
    guards "an intervention skips the benchmark encode call" and "benchmark identity ignores
    interventions, or changes without them"."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)
    latent_dim = model.model.latent_dim

    store = ArtifactStore(tmp_path / "store")
    common = dict(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="train",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_INTERVENTION_SITE],
        tokens="cls",
    )
    baseline = produce_benchmark_activations(**common)

    v = [0.1 * (i + 1) for i in range(latent_dim)]
    add_spec = [
        {
            "site": _INTERVENTION_SITE,
            "op": "add",
            "where": "cls",
            "source": {"vector": v},
            "params": {"alpha": 1.0},
        }
    ]
    intervened = produce_benchmark_activations(interventions=add_spec, **common)

    assert baseline.hash != intervened.hash

    baseline_cls = baseline.arrays[f"act.{_INTERVENTION_SITE}"].astype(np.float32)
    intervened_cls = intervened.arrays[f"act.{_INTERVENTION_SITE}"].astype(np.float32)
    diff = intervened_cls - baseline_cls
    expected = np.asarray(v, dtype=np.float32)
    np.testing.assert_allclose(diff, np.broadcast_to(expected, diff.shape), atol=5e-3)


def test_mean_ablation_over_the_benchmark(tmp_path) -> None:
    """Spec scenario "Mean ablation over the benchmark": every stored CLS vector of the test
    split equals the mean over the benchmark's train split within float16 rounding. Also guards
    "the mean source averages over a dataset, or over the test split" and "the benchmark mean
    recurses into interventions" (a recursive resolution would need a `store`/`model_identity`
    it does not have here, or would loop; either fails this test cleanly)."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    ablate_spec = [
        {"site": _INTERVENTION_SITE, "op": "ablate", "where": "cls", "params": {"mode": "mean"}}
    ]
    resolved = resolve_interventions(
        ablate_spec,
        model=model,
        store=store,
        model_identity=identity,
        device=_DEVICE,
        benchmark_adapter=adapter,
        benchmark_frames=3,
    )
    assert resolved[0].identity["source"]["source"] == "benchmark"
    assert resolved[0].identity["source"]["split"] == "train"
    expected_mean = resolved[0].tensors["mu"].numpy()

    artifact = produce_benchmark_activations(
        store=store,
        model=model,
        model_identity=identity,
        adapter=adapter,
        split="test",
        frames=3,
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_INTERVENTION_SITE],
        tokens="cls",
        interventions=ablate_spec,
    )

    cls_values = artifact.arrays[f"act.{_INTERVENTION_SITE}"].astype(np.float32)
    np.testing.assert_allclose(
        cls_values, np.broadcast_to(expected_mean, cls_values.shape), atol=5e-3
    )


def test_mean_source_ignores_the_runs_dataset(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Spec scenario "Mean source ignores the run's dataset": the mean's recorded identity
    names the benchmark activations artifact, and the stored activations equal those of the run
    without a dataset, even when `resolve_interventions` is also given a dataset."""
    root = _write_benchmark(tmp_path, "bench", clip_lengths=(6,))
    adapter = SyntheticBenchmarkAdapter(root)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")
    combined, spec = _window_composition(synthetic_dataset)

    ablate_spec = [
        {"site": _INTERVENTION_SITE, "op": "ablate", "where": "cls", "params": {"mode": "mean"}}
    ]

    without_dataset = resolve_interventions(
        ablate_spec,
        model=model,
        store=store,
        model_identity=identity,
        device=_DEVICE,
        benchmark_adapter=adapter,
        benchmark_frames=3,
    )
    with_dataset = resolve_interventions(
        ablate_spec,
        model=model,
        store=store,
        dataset=combined,
        composition=spec,
        model_identity=identity,
        device=_DEVICE,
        benchmark_adapter=adapter,
        benchmark_frames=3,
    )

    assert with_dataset[0].identity["source"] == without_dataset[0].identity["source"]
    assert with_dataset[0].identity["source"]["source"] == "benchmark"
    torch.testing.assert_close(with_dataset[0].tensors["mu"], without_dataset[0].tensors["mu"])


def test_window_mean_intervention_identity_unchanged(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """ "A window `mean` identity changes": `resolve_interventions`'s identity for an
    `ablate: mean` spec over a dataset window must equal the literal pinned above, computed on
    the pre-task-2.2 code."""
    combined, spec = _window_composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path / "store")

    ablate_spec = [
        {"site": _INTERVENTION_SITE, "op": "ablate", "where": "cls", "params": {"mode": "mean"}}
    ]
    resolved = resolve_interventions(
        ablate_spec,
        model=model,
        store=store,
        dataset=combined,
        composition=spec,
        model_identity=identity,
        device=_DEVICE,
    )
    assert resolved[0].identity == _PINNED_WINDOW_MEAN_IDENTITY
