"""`measure(exemplar, unit, *, params) -> {"units": {...}, "figures": {...}}` (design.md
decision 5; `specs/unit-exemplars/spec.md` "Exemplar report"): a pure function over the
`exemplars` producer's own two array groups (`core/artifacts/exemplars.py`'s own
`exemplar.*`/`unit.*` arrays, grouped by the runner's `_named_arrays` into the bare `exemplar`
and `unit` mappings since `exemplars` is this instrument's one alias) and the run's own
`params["meta"]["exemplars"]` (the producer's own recorded `site` metadata: `layout`,
`prefix`, `cls` -- `core/artifacts/exemplars.py::compute_exemplars`'s own `metadata["site"]`).
It imports no model, no environment and no Hydra.

One figure per unit (design.md decision 5): rows in the array's own group-then-rank order
(top, then bottom or quantile -- `_GROUP_TOP`/`_GROUP_BOTTOM`/`_GROUP_QUANTILE` of
`core/artifacts/exemplars.py`), columns are the window's own frames, with a
`_SEPARATOR`-pixel gap between cells (task 4.1's own "grid dimensions" failure mode: rows out
of group order, or columns other than frames). The peak frame (`exemplar.step`) gets a
`_BORDER_WIDTH`-pixel border (task 4.1: "the peak frame not marked"). When the site is
`frame_tokens` and the stored token map holds more than one token whose non-prefix count is a
perfect square, the peak frame also gets a block heatmap of the per-token reading, min-max
normalized per unit and alpha-blended through a fixed 256-entry colormap (task 4.1: "a
heatmap drawn on a CLS-only artifact, or a non-square patch grid accepted" -- neither ever
reaches `_block_heatmap`, since `_heatmap_grid_size` returns `None` for both).

Metrics hold, per unit, its own statistics (`index`, `frequency`, `max`, `quantiles`,
`signed`), the figure's own name, and `rows`: one entry per figure row, in figure order
(task 4.1: "row captions out of figure order"), with `group`, `rank`, `score`, `episode`,
`window`, `step` and `state` (the exemplar's own state at its peak step, not the whole
window).

`add-jspace` design.md decision 6 adds two things, both dispatched on which array groups the
runner hands `measure` (`window`/`window_unit` for the new view, `exemplar`/`unit` for the
original one -- `_named_arrays`' own "bare when unique" rule means only one pair is ever
present for a given run):

- In the units view, a unit with its own clip window (`atom.*`, from a kind with
  `atom_windows`, e.g. `jspace`) gets a first figure row for that clip, ahead of its top/
  bottom/quantile rows (task 4.1: "a header row for units without clips" -- a unit absent
  from `atom.*` gets no such row).
- `view: windows` renders one figure per drawn window instead: the window's own frames first,
  then one row per unit `core/artifacts/exemplars.py::compute_exemplars_windows` recorded for
  it, showing that unit's own clip when it has one (task 4.1: "figures with the wrong row
  count").

Implemented by task 4.1.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

#: Pixel gap between cells (columns within a row, and rows), and its fill color (design.md
#: decision 5: "with 2-pixel separators").
_SEPARATOR = 2
_SEPARATOR_COLOR = (24, 24, 24)

#: Border drawn on the peak frame's own cell (design.md decision 5: "the peak frame gets a
#: 2-pixel border"), painted over the cell's own outer ring rather than growing the cell.
_BORDER_WIDTH = 2
_BORDER_COLOR = (255, 0, 0)

#: Alpha the heatmap overlay is blended at (design.md decision 5: "alpha-blended at 0.4").
_HEATMAP_ALPHA = 0.4

#: `exemplar.group` codes this instrument orders rows by (`core/artifacts/exemplars.py`'s own
#: `_GROUP_TOP`/`_GROUP_BOTTOM`/`_GROUP_QUANTILE`) -- reproduced here only as the sort key's
#: own type hint; the actual values are read from the array, never assumed.

#: The units-view header row's own sort key (`add-jspace` design.md decision 6): never a real
#: `exemplar.group` value (those are `>= 0`), so a header row -- when a unit has its own clip
#: (`atom.*`) -- always sorts first.
_GROUP_ATOM = -1


def _colormap() -> np.ndarray:
    """A fixed 256-entry `(256, 3)` uint8 colormap table (design.md decision 5: "a fixed
    256-entry colormap table"), black at index 0 and white at index 255, ramping through red
    and yellow in between -- deterministic and dependency-free (no matplotlib)."""
    level = np.arange(256, dtype=np.float32) / 255.0
    red = np.clip(level * 3.0, 0.0, 1.0)
    green = np.clip(level * 3.0 - 1.0, 0.0, 1.0)
    blue = np.clip(level * 3.0 - 2.0, 0.0, 1.0)
    table = np.stack([red, green, blue], axis=1) * 255.0
    return np.clip(np.round(table), 0, 255).astype(np.uint8)


def _frame_to_rgb(frame: np.ndarray) -> np.ndarray:
    """One `(C, H, W)` uint8 frame as `(H, W, 3)` uint8: `C == 3` is transposed as-is; `C == 1`
    is tiled across the color axis. Any other channel count fails naming it."""
    if frame.shape[0] == 3:
        return np.ascontiguousarray(np.transpose(frame, (1, 2, 0)))
    if frame.shape[0] == 1:
        return np.repeat(np.transpose(frame, (1, 2, 0)), 3, axis=2)
    raise ValueError(f"exemplars pixels must have 1 or 3 channels, got {frame.shape[0]}")


def _draw_border(cell: np.ndarray) -> np.ndarray:
    """`cell` with its own outer `_BORDER_WIDTH`-pixel ring painted `_BORDER_COLOR` (design.md
    decision 5: "the peak frame gets a 2-pixel border") -- the cell's own shape is unchanged."""
    cell = cell.copy()
    width = _BORDER_WIDTH
    color = np.array(_BORDER_COLOR, dtype=np.uint8)
    cell[:width, :, :] = color
    cell[-width:, :, :] = color
    cell[:, :width, :] = color
    cell[:, -width:, :] = color
    return cell


def _heatmap_grid_size(layout: str | None, prefix: int, n_tokens: int) -> int | None:
    """The square patch grid's own side length, or `None` when no heatmap applies (design.md
    decision 5: "when `P > 1` and the patch count (excluding a CLS token) is a square `g²`").
    `n_tokens` is the stored token map's own length (`P`); a `cls`-only artifact stores
    `P == 1` (task 4.1: "a heatmap drawn on a CLS-only artifact" -- `n_tokens <= 1` returns
    `None` here, before any square check), and a non-square patch count also returns `None`
    (task 4.1: "a non-square patch grid accepted")."""
    if layout != "frame_tokens" or n_tokens <= 1:
        return None
    patches = n_tokens - prefix
    if patches <= 0:
        return None
    side = int(round(patches**0.5))
    if side * side != patches:
        return None
    return side


def _block_heatmap(
    cell: np.ndarray, normalized_patches: np.ndarray, grid_size: int, colormap: np.ndarray
) -> np.ndarray:
    """`cell` with a `grid_size x grid_size` block heatmap of `normalized_patches` (already
    scaled to `[0, 1]`, row-major over the grid) alpha-blended in (design.md decision 5: "the
    per-token reading over the peak frame is block-filled to `H x W`... mapped through a fixed
    256-entry colormap table and alpha-blended at 0.4"). Skips (returns `cell` unchanged) when
    `cell`'s own height or width does not divide evenly by `grid_size`, rather than painting a
    misaligned grid."""
    height, width, _ = cell.shape
    if height % grid_size or width % grid_size:
        return cell
    block_h, block_w = height // grid_size, width // grid_size
    grid = normalized_patches.reshape(grid_size, grid_size)
    overlay = np.zeros_like(cell)
    for row in range(grid_size):
        for col in range(grid_size):
            color_index = int(np.clip(round(float(grid[row, col]) * 255.0), 0, 255))
            overlay[row * block_h : (row + 1) * block_h, col * block_w : (col + 1) * block_w, :] = (
                colormap[color_index]
            )
    blended = (
        cell.astype(np.float32) * (1.0 - _HEATMAP_ALPHA)
        + overlay.astype(np.float32) * _HEATMAP_ALPHA
    )
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _normalize_patches(patches: np.ndarray) -> np.ndarray:
    """`patches` (any shape) linearly rescaled to `[0, 1]` by its own min/max -- an all-equal
    input (`max == min`) normalizes to all-zero rather than dividing by zero."""
    low = float(patches.min())
    high = float(patches.max())
    if high <= low:
        return np.zeros_like(patches, dtype=np.float32)
    return (patches.astype(np.float32) - low) / (high - low)


def _unit_figure(
    rows: list[dict[str, Any]], *, layout: str | None, prefix: int, colormap: np.ndarray
) -> np.ndarray:
    """One unit's own figure: rows (in `rows`' own given order) stacked vertically, each row's
    frames placed left to right, `_SEPARATOR`-pixel gaps between every cell, the peak frame of
    every row bordered and (when eligible) heatmapped (design.md decision 5)."""
    grid_size: int | None = None
    if rows:
        n_tokens = rows[0]["token_map"].shape[0]
        grid_size = _heatmap_grid_size(layout, prefix, n_tokens)

    normalized_by_row: list[np.ndarray | None] = [None] * len(rows)
    if grid_size is not None:
        all_patches = np.stack([row["token_map"][prefix:] for row in rows], axis=0)
        normalized_all = _normalize_patches(all_patches)
        normalized_by_row = list(normalized_all)

    row_images: list[np.ndarray] = []
    for row_index, row in enumerate(rows):
        pixels = row["pixels"]
        peak_step = int(row["peak_step"])
        cells: list[np.ndarray] = []
        for frame_index in range(pixels.shape[0]):
            cell = _frame_to_rgb(pixels[frame_index])
            if frame_index == peak_step:
                if grid_size is not None:
                    cell = _block_heatmap(cell, normalized_by_row[row_index], grid_size, colormap)
                cell = _draw_border(cell)
            cells.append(cell)
        row_image = cells[0]
        for cell in cells[1:]:
            separator = np.full(
                (row_image.shape[0], _SEPARATOR, 3), _SEPARATOR_COLOR, dtype=np.uint8
            )
            row_image = np.concatenate([row_image, separator, cell], axis=1)
        row_images.append(row_image)

    figure = row_images[0]
    for row_image in row_images[1:]:
        separator = np.full((_SEPARATOR, figure.shape[1], 3), _SEPARATOR_COLOR, dtype=np.uint8)
        figure = np.concatenate([figure, separator, row_image], axis=0)
    return figure


#: The note appended to both views' own metrics (design.md decision 5).
_NOTE = (
    "heatmaps show activation, not causal attribution (Han et al. 2025 find "
    "non-local features rise with depth)"
)


def _atom_clip_map(atom: Mapping[str, Any] | None) -> dict[int, dict[str, Any]]:
    """`atom.*` (`add-jspace` design.md decision 6), keyed by unit id -- empty when `atom` is
    absent or its own `unit` array is empty (a kind without `atom_windows`: `neuron`,
    `head`)."""
    if not atom:
        return {}
    atom_unit = np.asarray(atom.get("unit", []))
    if atom_unit.size == 0:
        return {}
    atom_pixels = np.asarray(atom["pixels"])
    atom_state = np.asarray(atom["state"])
    atom_window = np.asarray(atom["window"])
    return {
        int(uid): {
            "pixels": atom_pixels[i],
            "state": atom_state[i],
            "window": int(atom_window[i]),
        }
        for i, uid in enumerate(atom_unit.tolist())
    }


def measure(
    exemplar: Mapping[str, Any] | None = None,
    unit: Mapping[str, Any] | None = None,
    window: Mapping[str, Any] | None = None,
    window_unit: Mapping[str, Any] | None = None,
    atom: Mapping[str, Any] | None = None,
    *,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The `features/exemplars` report (`specs/unit-exemplars/spec.md` "Exemplar report";
    `add-jspace` design.md decision 6), dispatched on which array groups the runner provides:
    `window`/`window_unit` (`view: windows`, `_measure_windows`) or `exemplar`/`unit` (the
    original `view: units`, `_measure_units`) -- `core/runner/run.py::_named_arrays`' own "bare
    when unique" rule means exactly one pair is ever present for a given run."""
    if window is not None:
        return _measure_windows(window, window_unit, atom, params=params)
    if exemplar is None or unit is None:
        raise ValueError(
            "features/exemplars measure needs 'exemplar'/'unit' arrays (view: units) or "
            "'window'/'window_unit' arrays (view: windows)"
        )
    return _measure_units(exemplar, unit, atom, params=params)


def _measure_units(
    exemplar: Mapping[str, Any],
    unit: Mapping[str, Any],
    atom: Mapping[str, Any] | None,
    *,
    params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """One figure per unit plus, in `metrics["units"]`, each unit's own statistics and its
    figure's own rows, in figure order. A unit with its own clip (`atom`, `add-jspace`
    design.md decision 6) gets a first row for it (`_GROUP_ATOM`, sorting ahead of every real
    `exemplar.group`); a unit absent from `atom` gets none (task 4.1: "a header row for units
    without clips")."""
    meta = dict(params or {}).get("meta", {}) if params is not None else {}
    site_meta = dict(meta).get("exemplars", {}).get("site", {}) if meta else {}
    layout = site_meta.get("layout")
    prefix = int(site_meta.get("prefix", 1))

    colormap = _colormap()
    atom_by_unit = _atom_clip_map(atom)

    unit_index = np.asarray(unit["index"])
    frequency = np.asarray(unit["frequency"])
    maxima = np.asarray(unit["max"])
    quantiles = np.asarray(unit["quantiles"])
    signed = np.asarray(unit["signed"])

    ex_unit = np.asarray(exemplar["unit"])
    ex_group = np.asarray(exemplar["group"])
    ex_rank = np.asarray(exemplar["rank"])
    ex_window = np.asarray(exemplar["window"])
    ex_episode = np.asarray(exemplar["episode"])
    ex_step = np.asarray(exemplar["step"])
    ex_score = np.asarray(exemplar["score"])
    ex_pixels = np.asarray(exemplar["pixels"])
    ex_state = np.asarray(exemplar["state"])
    ex_token_map = np.asarray(exemplar["token_map"])
    header_n_tokens = int(ex_token_map.shape[1]) if ex_token_map.ndim > 1 else 1

    units_result: dict[str, Any] = {}
    figures: dict[str, np.ndarray] = {}

    for position, unit_id in enumerate(unit_index.tolist()):
        matching = np.nonzero(ex_unit == unit_id)[0]
        order = sorted(matching.tolist(), key=lambda i: (int(ex_group[i]), int(ex_rank[i])))
        if not order:
            raise ValueError(f"exemplars report: unit {unit_id} has no exemplar rows")

        rows_for_figure: list[dict[str, Any]] = []
        row_records: list[dict[str, Any]] = []

        header = atom_by_unit.get(int(unit_id))
        if header is not None:
            rows_for_figure.append(
                {
                    "pixels": header["pixels"],
                    "peak_step": 0,
                    "token_map": np.zeros((header_n_tokens,), dtype=np.float32),
                }
            )
            row_records.append(
                {
                    "group": _GROUP_ATOM,
                    "rank": 0,
                    "score": None,
                    "episode": None,
                    "window": header["window"],
                    "step": 0,
                    "state": np.asarray(header["state"][0]).tolist(),
                }
            )

        for row in order:
            step = int(ex_step[row])
            rows_for_figure.append(
                {
                    "pixels": ex_pixels[row],
                    "peak_step": step,
                    "token_map": ex_token_map[row],
                }
            )
            row_records.append(
                {
                    "group": int(ex_group[row]),
                    "rank": int(ex_rank[row]),
                    "score": float(ex_score[row]),
                    "episode": int(ex_episode[row]),
                    "window": int(ex_window[row]),
                    "step": step,
                    "state": np.asarray(ex_state[row, step]).tolist(),
                }
            )

        figure = _unit_figure(rows_for_figure, layout=layout, prefix=prefix, colormap=colormap)
        figure_name = f"unit_{int(unit_id)}"
        figures[figure_name] = figure
        units_result[str(int(unit_id))] = {
            "index": int(unit_id),
            "frequency": float(frequency[position]),
            "max": float(maxima[position]),
            "quantiles": np.asarray(quantiles[position]).tolist(),
            "signed": bool(signed[position]),
            "figure": figure_name,
            "rows": row_records,
        }

    return {
        "units": units_result,
        "note": _NOTE,
        "figures": figures,
    }


def _measure_windows(
    window: Mapping[str, Any],
    window_unit: Mapping[str, Any] | None,
    atom: Mapping[str, Any] | None,
    *,
    params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """`view: windows` (`add-jspace` design.md decision 6): one figure per drawn window, the
    window's own frames first, then one row per unit `window_unit` names for it (in `rank`
    order), showing that unit's own clip (`atom`) when it has one -- a unit without one gets a
    blank row of the window's own frame shape, since it has no clip content to show."""
    if window_unit is None:
        raise ValueError("features/exemplars measure: 'window' arrays need 'window_unit'")

    colormap = _colormap()
    atom_by_unit = _atom_clip_map(atom)

    w_index = np.asarray(window["index"])
    w_pixels = np.asarray(window["pixels"])

    wu_window = np.asarray(window_unit["window"])
    wu_unit = np.asarray(window_unit["unit"])
    wu_rank = np.asarray(window_unit["rank"])
    wu_score = np.asarray(window_unit["score"])

    figures: dict[str, np.ndarray] = {}
    windows_result: dict[str, Any] = {}

    for position in range(w_index.shape[0]):
        matching = np.nonzero(wu_window == position)[0]
        order = sorted(matching.tolist(), key=lambda i: int(wu_rank[i]))
        if not order:
            raise ValueError(f"exemplars windows report: window {position} has no unit rows")

        rows_for_figure: list[dict[str, Any]] = [
            {
                "pixels": w_pixels[position],
                "peak_step": 0,
                "token_map": np.zeros((1,), dtype=np.float32),
            }
        ]
        row_records: list[dict[str, Any]] = [{"kind": "window", "window": int(w_index[position])}]
        for row in order:
            unit_id = int(wu_unit[row])
            clip = atom_by_unit.get(unit_id)
            pixels = clip["pixels"] if clip is not None else np.zeros_like(w_pixels[position])
            rows_for_figure.append(
                {"pixels": pixels, "peak_step": 0, "token_map": np.zeros((1,), dtype=np.float32)}
            )
            row_records.append(
                {
                    "kind": "unit",
                    "unit": unit_id,
                    "rank": int(wu_rank[row]),
                    "score": float(wu_score[row]),
                    "has_clip": clip is not None,
                }
            )

        figure = _unit_figure(rows_for_figure, layout=None, prefix=1, colormap=colormap)
        window_index = int(w_index[position])
        figure_name = f"window_{window_index}"
        figures[figure_name] = figure
        windows_result[str(window_index)] = {
            "index": window_index,
            "figure": figure_name,
            "rows": row_records,
        }

    return {
        "windows": windows_result,
        "note": _NOTE,
        "figures": figures,
    }
