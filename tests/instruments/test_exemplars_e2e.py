"""Known-answer and runner-integration tests for `features/exemplars`.

Task 4.1's own red phase: `instruments/features/exemplars/` does not exist yet when this file
is written, so every test below fails on import until `measure.py`/`requires.yaml`/`report.py`
are implemented.

The known-answer tests call `measure` directly over a hand-built `exemplar`/`unit` array set
(the same convention `tests/instruments/test_dummy_latent_norm.py` and `tests/instruments/
probing/test_layerwise.py` use: call `measure` over arrays built by the test, not through the
runner) -- one scenario per task 4.1 failure mode. The final test runs the real instrument
through `run_resolved` on `synthetic:layered`, the way `tests/instruments/test_lenses_e2e.py`
runs its own three lenses, and checks the run directory's own PNG files decode to the expected
grid shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.exemplars import produce_exemplars
from worldmodel_dx.core.artifacts.heads import produce_head
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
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
from worldmodel_dx.core.runner.resolve import resolve_data, resolve_model
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.instruments.features.exemplars.measure import measure

_SITE = "encoder.blocks.1.resid_post"
_DEVICE = "cpu"

#: `exemplar.group` codes (`core/artifacts/exemplars.py`'s own `_GROUP_TOP`/`_GROUP_BOTTOM`/
#: `_GROUP_QUANTILE`), reproduced here as plain ints since the test builds arrays by hand.
_GROUP_TOP = 0
_GROUP_BOTTOM = 1


def _unit_block(
    *,
    index: int,
    frequency: float = 0.5,
    maximum: float = 1.0,
    quantiles: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    signed: bool = True,
) -> dict[str, np.ndarray]:
    return {
        "index": np.asarray([index], dtype=np.int64),
        "frequency": np.asarray([frequency], dtype=np.float32),
        "max": np.asarray([maximum], dtype=np.float32),
        "quantiles": np.asarray([quantiles], dtype=np.float32),
        "signed": np.asarray([signed], dtype=np.bool_),
    }


def _exemplar_row(
    *,
    unit_index: int,
    group: int,
    rank: int,
    n_frames: int,
    height: int,
    width: int,
    peak_step: int = 0,
    fill: int = 100,
    n_tokens: int = 1,
    episode: int = 0,
    window: int = 0,
    score: float = 0.0,
    state_dim: int = 2,
) -> dict[str, Any]:
    pixels = np.full((n_frames, 3, height, width), fill, dtype=np.uint8)
    return {
        "unit": unit_index,
        "group": group,
        "rank": rank,
        "window": window,
        "episode": episode,
        "step": peak_step,
        "score": score,
        "pixels": pixels,
        "state": np.zeros((n_frames, state_dim), dtype=np.float32),
        "token_map": np.zeros((n_tokens,), dtype=np.float32),
    }


def _stack_rows(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "unit": np.asarray([r["unit"] for r in rows], dtype=np.int64),
        "group": np.asarray([r["group"] for r in rows], dtype=np.int64),
        "rank": np.asarray([r["rank"] for r in rows], dtype=np.int64),
        "window": np.asarray([r["window"] for r in rows], dtype=np.int64),
        "episode": np.asarray([r["episode"] for r in rows], dtype=np.int64),
        "step": np.asarray([r["step"] for r in rows], dtype=np.int64),
        "score": np.asarray([r["score"] for r in rows], dtype=np.float32),
        "pixels": np.stack([r["pixels"] for r in rows], axis=0),
        "state": np.stack([r["state"] for r in rows], axis=0),
        "token_map": np.stack([r["token_map"] for r in rows], axis=0),
    }


def _params(*, layout: str = "frame_tokens", prefix: int = 1) -> dict[str, Any]:
    return {"meta": {"exemplars": {"site": {"name": _SITE, "layout": layout, "prefix": prefix}}}}


# =====================================================================================
# "Grid dimensions"
# =====================================================================================


def test_grid_dimensions_match_rows_frames_and_fixed_separators() -> None:
    """spec.md "Grid dimensions": 2 units, k=4, signed units, windows of 3 frames of 64x64 ->
    2 figures of 8 rows by 3 frames of 64x64 plus fixed separators; `metrics.json` (here,
    `measure`'s own returned dict) names both figures, and each figure's row captions
    (`rows`) list the rows in figure order (task 4.1: "grid rows out of group order")."""
    height = width = 64
    n_frames = 3
    k = 4
    rows: list[dict[str, Any]] = []
    for unit_index in (0, 1):
        for group in (_GROUP_TOP, _GROUP_BOTTOM):
            for rank in range(k):
                rows.append(
                    _exemplar_row(
                        unit_index=unit_index,
                        group=group,
                        rank=rank,
                        n_frames=n_frames,
                        height=height,
                        width=width,
                        peak_step=1,
                        n_tokens=1,  # cls-only: no heatmap, isolates the grid math
                        score=float(-rank if group == _GROUP_BOTTOM else rank),
                    )
                )
    exemplar = _stack_rows(rows)
    unit = {
        "index": np.asarray([0, 1], dtype=np.int64),
        "frequency": np.asarray([0.1, 0.2], dtype=np.float32),
        "max": np.asarray([1.0, 2.0], dtype=np.float32),
        "quantiles": np.asarray([[0, 0.25, 0.5, 0.75, 1]] * 2, dtype=np.float32),
        "signed": np.asarray([True, True], dtype=np.bool_),
    }

    result = measure(exemplar, unit, params=_params())

    assert set(result["figures"]) == {"unit_0", "unit_1"}
    expected_height = 8 * height + 7 * 2
    expected_width = n_frames * width + (n_frames - 1) * 2
    for figure in result["figures"].values():
        assert figure.shape == (expected_height, expected_width, 3)
        assert figure.dtype == np.uint8

    for unit_key in ("0", "1"):
        row_records = result["units"][unit_key]["rows"]
        assert len(row_records) == 8
        # Group order: all 4 top rows (rank 0..3) before all 4 bottom rows (rank 0..3).
        assert [r["group"] for r in row_records] == [_GROUP_TOP] * 4 + [_GROUP_BOTTOM] * 4
        assert [r["rank"] for r in row_records] == [0, 1, 2, 3, 0, 1, 2, 3]


# =====================================================================================
# "Border pixels"
# =====================================================================================


def test_peak_frame_gets_a_border_and_no_other_frame_does() -> None:
    """task 4.1: "the peak frame not marked" -- the peak frame's own outer 2-pixel ring is
    the border color; a non-peak frame keeps its own fill color everywhere, and the peak
    frame's own interior (away from the border ring) keeps its fill color too."""
    height = width = 16
    n_frames = 2
    fill = 50
    rows = [
        _exemplar_row(
            unit_index=0,
            group=_GROUP_TOP,
            rank=0,
            n_frames=n_frames,
            height=height,
            width=width,
            peak_step=1,
            fill=fill,
            n_tokens=1,
        )
    ]
    exemplar = _stack_rows(rows)
    unit = _unit_block(index=0)

    result = measure(exemplar, unit, params=_params())
    figure = result["figures"]["unit_0"]

    peak_cell = figure[:, width + 2 : 2 * width + 2, :]
    other_cell = figure[:, :width, :]

    border = np.array([255, 0, 0], dtype=np.uint8)
    np.testing.assert_array_equal(peak_cell[0, :, :], np.tile(border, (width, 1)))
    np.testing.assert_array_equal(peak_cell[-1, :, :], np.tile(border, (width, 1)))
    np.testing.assert_array_equal(peak_cell[:, 0, :], np.tile(border, (height, 1)))
    np.testing.assert_array_equal(peak_cell[:, -1, :], np.tile(border, (height, 1)))
    # Interior of the peak cell (away from the 2px ring) is untouched.
    np.testing.assert_array_equal(peak_cell[4:-4, 4:-4, :], fill)
    # The non-peak cell has no border anywhere.
    np.testing.assert_array_equal(other_cell, fill)


# =====================================================================================
# "No heatmap on a CLS site"
# =====================================================================================


def test_cls_site_gets_no_heatmap() -> None:
    """spec.md "No heatmap on a CLS site": `tokens: cls` stores a single-token map
    (`n_tokens == 1`); the figure marks the peak frame without a heatmap (task 4.1: "a
    heatmap drawn on a CLS-only artifact")."""
    height = width = 16
    fill = 77
    rows = [
        _exemplar_row(
            unit_index=0,
            group=_GROUP_TOP,
            rank=0,
            n_frames=1,
            height=height,
            width=width,
            peak_step=0,
            fill=fill,
            n_tokens=1,
        )
    ]
    exemplar = _stack_rows(rows)
    unit = _unit_block(index=0)

    result = measure(exemplar, unit, params=_params(layout="frame_tokens", prefix=1))
    figure = result["figures"]["unit_0"]

    # Interior (away from the border ring) is exactly the fill color: no heatmap overlay.
    np.testing.assert_array_equal(figure[4:-4, 4:-4, :], fill)


def test_non_square_patch_grid_gets_no_heatmap() -> None:
    """task 4.1: "a heatmap drawn on ... a non-square patch grid" -- 3 non-prefix tokens
    (not a perfect square) leaves the peak frame unheatmapped."""
    height = width = 16
    fill = 60
    rows = [
        _exemplar_row(
            unit_index=0,
            group=_GROUP_TOP,
            rank=0,
            n_frames=1,
            height=height,
            width=width,
            peak_step=0,
            fill=fill,
            n_tokens=4,  # prefix=1 -> 3 patch tokens, not a perfect square
        )
    ]
    exemplar = _stack_rows(rows)
    unit = _unit_block(index=0)

    result = measure(exemplar, unit, params=_params(layout="frame_tokens", prefix=1))
    figure = result["figures"]["unit_0"]

    np.testing.assert_array_equal(figure[4:-4, 4:-4, :], fill)


# =====================================================================================
# "2x2 patch grid painting known blocks"
# =====================================================================================


def test_square_patch_grid_paints_known_blocks() -> None:
    """task 4.1's own known-answer heatmap scenario: a 2x2 patch grid (`prefix=1`, 4 patch
    tokens) paints each quadrant of the peak frame's own interior (away from the border ring)
    with the heatmap color for its own normalized reading. Using only the two extreme values
    (min -> black, max -> white in the fixed colormap, `measure.py::_colormap`'s own first and
    last rows) keeps the known answer independent of the colormap's own middle ramp: the top
    half normalizes to 0 (black overlay) and the bottom half to 1 (white overlay)."""
    height = width = 16  # divisible by grid_size=2, with room for the border ring
    fill = 128
    # token_map: [cls, top_left, top_right, bottom_left, bottom_right] (row-major patch grid).
    token_map = np.asarray([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    row = _exemplar_row(
        unit_index=0,
        group=_GROUP_TOP,
        rank=0,
        n_frames=1,
        height=height,
        width=width,
        peak_step=0,
        fill=fill,
        n_tokens=len(token_map),
    )
    row["token_map"] = token_map
    exemplar = _stack_rows([row])
    unit = _unit_block(index=0)

    result = measure(exemplar, unit, params=_params(layout="frame_tokens", prefix=1))
    figure = result["figures"]["unit_0"]

    alpha = 0.4
    expected_black = round(fill * (1 - alpha) + 0 * alpha)
    expected_white = round(fill * (1 - alpha) + 255 * alpha)

    # Check the interior of each quadrant (2px in from every edge, clear of the border ring
    # and of the block boundary itself).
    top_left = figure[2:6, 2:6, :]
    top_right = figure[2:6, 10:14, :]
    bottom_left = figure[10:14, 2:6, :]
    bottom_right = figure[10:14, 10:14, :]

    np.testing.assert_array_equal(top_left, expected_black)
    np.testing.assert_array_equal(top_right, expected_black)
    np.testing.assert_array_equal(bottom_left, expected_white)
    np.testing.assert_array_equal(bottom_right, expected_white)


# =====================================================================================
# `jspace` units: "Windows view" and "Atom clip in the units view" (`add-jspace` design.md
# decision 6; project rules) -- figure rows over
# the real `exemplars` producer's own output, real `jspace` units on `synthetic:linear`
# (`tests/core/test_units.py::_jspace_fixture`'s own pattern).
# =====================================================================================

_JSPACE_SOURCE = "encoder.blocks.1.resid_post"
_JSPACE_TARGET = "projector.out"


def _jspace_composition(dataset):
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-exemplars-e2e-jspace-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _jspace_units_fixture(tmp_path: Path, synthetic_dataset, *, limit: int = 24, seed: int = 0):
    model, identity, _scaler = resolve_model("synthetic:linear", outputs_root=tmp_path)
    combined, spec = _jspace_composition(synthetic_dataset)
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
        sources=[_JSPACE_SOURCE],
        target=_JSPACE_TARGET,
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
        sites=[_JSPACE_TARGET],
        tokens="cls",
    )
    units_spec = {
        "kind": "jspace",
        "lens": lens.hash,
        "vocabulary": vocabulary.hash,
        "site": _JSPACE_SOURCE,
        "n_atoms": 5,
    }
    return model, identity, store, combined, spec, units_spec


def _grouped(arrays: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    """`arrays`' own names starting with `f"{prefix}."`, keyed by the part after the first dot
    (`core/runner/run.py::_named_arrays`'s own grouping, reproduced for a direct `measure`
    call, the way this file's other known-answer tests call `measure` directly)."""
    return {
        name.split(".", 1)[1]: value
        for name, value in arrays.items()
        if name.startswith(prefix + ".")
    }


def test_windows_view_figures_have_a_window_row_and_m_unit_rows(
    tmp_path: Path, synthetic_dataset
) -> None:
    """Scenario "Windows view": the instrument returns 2 figures of 4 rows -- the window's own
    frames, then `m=3` unit rows -- for `n_windows: 2`, `m: 3` (task 4.1's own "figures with
    the wrong row count")."""
    model, identity, store, combined, spec, units_spec = _jspace_units_fixture(
        tmp_path, synthetic_dataset
    )
    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=40,
        seed=0,
        device=_DEVICE,
        units=units_spec,
        tokens="cls",
        view="windows",
        n_windows=2,
        m=3,
    )
    params = {"meta": {"exemplars": {"site": artifact.meta["site"]}}}

    result = measure(
        window=_grouped(artifact.arrays, "window"),
        window_unit=_grouped(artifact.arrays, "window_unit"),
        atom=_grouped(artifact.arrays, "atom"),
        params=params,
    )

    assert len(result["figures"]) == 2
    assert len(result["windows"]) == 2
    for entry in result["windows"].values():
        assert len(entry["rows"]) == 4


def test_units_view_header_row_for_jspace_units(tmp_path: Path, synthetic_dataset) -> None:
    """Scenario "Header row": each figure has 9 rows for `k: 4` non-signed `jspace` units --
    the unit's own clip, then 4 top rows, then 4 quantile rows. Needs enough test windows
    (`limit`) for 4 *distinct-episode* quantile rows to exist alongside the 4 top rows."""
    model, identity, store, combined, spec, units_spec = _jspace_units_fixture(
        tmp_path, synthetic_dataset
    )
    artifact = produce_exemplars(
        store,
        model,
        identity,
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        units=units_spec,
        tokens="cls",
        k=4,
        # This fixture's own test split has only 4 distinct episodes; unit 17 fires (non-zero)
        # on every one of them -- enough for 4 *distinct-episode* quantile rows alongside the
        # 4 top rows (task 4.1's own "the header row" scenario needs a unit with enough data
        # diversity, not a units-kind property, so the choice of unit is this test's own, not
        # `jspace`'s).
        select=[17],
    )
    params = {"meta": {"exemplars": {"site": artifact.meta["site"]}}}

    result = measure(
        exemplar=_grouped(artifact.arrays, "exemplar"),
        unit=_grouped(artifact.arrays, "unit"),
        atom=_grouped(artifact.arrays, "atom"),
        params=params,
    )

    for entry in result["units"].values():
        rows = entry["rows"]
        assert len(rows) == 9
        assert rows[0]["group"] not in (_GROUP_TOP, _GROUP_BOTTOM, 2)  # the atom-clip header
        assert [r["group"] for r in rows[1:5]] == [_GROUP_TOP] * 4
        assert [r["group"] for r in rows[5:9]] == [2] * 4  # quantile group


# =====================================================================================
# Integration run through the runner
# =====================================================================================


def _train_head(tmp_path: Path):
    model, identity, _scaler = resolve_model("synthetic:layered", outputs_root=tmp_path)
    dataset, spec = resolve_data("synthetic")
    store = ArtifactStore(tmp_path)
    rng = np.random.default_rng(0)
    train_windows = select_windows(dataset, "train", limit=220, rng=rng)
    test_windows = select_windows(dataset, "test", limit=60, rng=rng)
    head = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=dataset,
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
    sample_pixels = np.asarray(dataset[0]["pixels"])
    frame_shape = (
        int(sample_pixels.shape[0]),
        int(sample_pixels.shape[-2]),
        int(sample_pixels.shape[-1]),
    )
    return head, frame_shape


def test_integration_run_leaves_an_indexed_metrics_json_and_png_files(tmp_path: Path) -> None:
    """task 4.1: "a run through the runner leaving no PNG files" -- `run_resolved` on
    `synthetic:layered` with an `exemplars` mapping for a `head` unit leaves an indexed
    `metrics.json` and PNG files whose decoded shape matches the expected grid."""
    head, (n_frames, height, width) = _train_head(tmp_path)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "exemplars-e2e",
            "why": "add-unit-exemplars tasks.md 4.1: integration run through the runner",
            "instrument": "features/exemplars",
            "model": "synthetic:layered",
            "dataset": "synthetic",
            "split": "test",
            "params": {
                "exemplars": {
                    "units": {"kind": "head", "artifact": head.hash, "outputs": [0]},
                    "tokens": "cls",
                    "k": 2,
                    "select": [0],
                }
            },
        }
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["features/exemplars"]

    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    figures = metrics["figures"]
    assert figures, "features/exemplars must return at least one figure"

    run_dir = Path(record.run_dir)
    for entry in metrics["units"].values():
        figure_name = entry["figure"]
        figure_path = figures[figure_name]
        decoded = iio.imread(run_dir / figure_path)
        n_rows = len(entry["rows"])
        assert n_rows in (2, 4)  # k=2: top-2, plus bottom-2 for a signed head unit
        expected_height = n_rows * height + (n_rows - 1) * 2
        expected_width = n_frames * width + (n_frames - 1) * 2
        assert decoded.shape == (expected_height, expected_width, 3)
        assert decoded.dtype == np.uint8
