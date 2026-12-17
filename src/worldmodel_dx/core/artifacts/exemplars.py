"""Exemplars producer: the dataset windows that most and least activate a unit.

`produce_exemplars` follows the `activations` producer contract (`core/artifacts/
activations.py`'s own module docstring): it reuses `produce_activations` for `units.site`,
`split` and `tokens` (so a repeated exemplars request over the same site/split/tokens shares
one activations artifact), reads a unit's reading through `Units.encode` (`core/model/
units.py`), and scores every window by the maximum of that reading over the window's own
steps, aggregated over tokens first (`aggregate`: `max` | `mean`).

Per selected unit, the `k` highest-scoring windows are kept, walking the sorted order and
keeping only the first window of each episode (`_rank_windows`) -- the same "one window per
episode" rule the top-k and (for a signed unit) bottom-k share. A non-negative unit has no
informative low end (`_rank_windows` ascending would return only zeros), so its low end is
instead `k` windows whose scores are nearest the quantiles `j / (k + 1)` of the unit's
non-zero scores (`_quantile_windows`), again one per episode.

`select` narrows which of the units' own `K` rows (`Units.atoms`' own row count) get a report:
an explicit list of row indices, or `{stratified: n}`, which bins rows by `log10` of their
firing frequency on the split into Prisma's eight intervals and draws `n` per non-empty bin
with the run's own seed (`_select_units`).

The units spec's own site is resolved before any forward pass: `_units_site` reads it directly
off the spec when the kind declares one (`neuron`), or resolves the kind's own `build` with
`f_dim=None` when it does not (`head`, whose site comes from its trained artifact, already in
`store` -- no model call). `resolve_units` (with the real `f_dim`, the activations artifact's
own site width) never re-touches the model either: `neuron`/`head` builds are both pure
tensor/store reads (`core/model/units.py`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.identity import artifact_id
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec
from worldmodel_dx.core.model.units import UNIT_KINDS, Units, resolve_units

#: `artifact_id`'s producer version for `produce_exemplars`.
_VERSION = 1

#: `tokens` values `produce_exemplars` accepts (`activations.py::_TOKEN_MODES`'s own sibling).
_TOKEN_MODES = ("cls", "mean", "all")

#: `aggregate` values (design decision 2: "`aggregate` (`max` | `mean`, default `max`)").
_AGGREGATES = ("max", "mean")

#: Statistic quantile levels every unit records (design decision 2: "quantiles (0.01, 0.25,
#: 0.5, 0.75, 0.99)").
_QUANTILE_LEVELS: tuple[float, ...] = (0.01, 0.25, 0.5, 0.75, 0.99)

#: Prisma's eight `log10(frequency)` bins for a stratified draw (design decision 2), given as
#: `(low, high)` pairs; the last bin's own high end is inclusive (`frequency == 1` gives
#: `log10 == 0`).
_STRATIFIED_BINS: tuple[tuple[float, float], ...] = (
    (float("-inf"), -8.0),
    (-8.0, -6.0),
    (-6.0, -5.0),
    (-5.0, -4.0),
    (-4.0, -3.0),
    (-3.0, -2.0),
    (-2.0, -1.0),
    (-1.0, 0.0),
)

#: `atom.*` arrays (`add-jspace` design.md decision 6): one row per unit shown that has its
#: own clip window (`Units.atom_windows`, e.g. `jspace`), read from `dataset[window]` on the
#: atom split -- present (possibly zero-length) in both views.
_ATOM_ARRAY_NAMES: tuple[str, ...] = (
    "atom.unit",
    "atom.pixels",
    "atom.state",
    "atom.window",
)

#: Output array names (design decision 2, "Arrays"), fixed regardless of the selected unit or
#: exemplar counts; extended by `add-jspace` design.md decision 6 with the `atom.*` clip
#: arrays shared with the `windows` view.
_ARRAY_NAMES: tuple[str, ...] = (
    "exemplar.unit",
    "exemplar.group",
    "exemplar.rank",
    "exemplar.window",
    "exemplar.episode",
    "exemplar.step",
    "exemplar.score",
    "exemplar.pixels",
    "exemplar.state",
    "exemplar.token_map",
    "unit.index",
    "unit.frequency",
    "unit.max",
    "unit.quantiles",
    "unit.signed",
    *_ATOM_ARRAY_NAMES,
)

#: `view: windows` output array names (`add-jspace` design.md decision 6): `n_windows` drawn
#: test windows (`window.*`), each with its own `m` largest units and their readings
#: (`window_unit.*`, `window` holding the position into `window.*`'s own rows), plus the
#: shared `atom.*` clip arrays.
_WINDOW_ARRAY_NAMES: tuple[str, ...] = (
    "window.index",
    "window.pixels",
    "window.state",
    "window_unit.window",
    "window_unit.unit",
    "window_unit.rank",
    "window_unit.score",
    *_ATOM_ARRAY_NAMES,
)

#: `view` values `produce_exemplars` accepts (`add-jspace` design.md decision 6).
_VIEWS = ("units", "windows")

#: `exemplar.group` codes (design decision 2: "0 top, 1 bottom, 2 quantile").
_GROUP_TOP = 0
_GROUP_BOTTOM = 1
_GROUP_QUANTILE = 2


def output_schema(
    *,
    units: Mapping[str, Any],
    tokens: str = "cls",
    aggregate: str = "max",
    k: int = 8,
    select: Any = None,
    view: str = "units",
    n_windows: int = 16,
    m: int = 5,
    **_ignored: Any,
) -> OutputSchema:
    """Declare `produce_exemplars`'s fixed array names, validating everything that can be
    checked without a model or dataset (design decision 3: "Preflight validates the units spec
    ... before any model loads"): `units["kind"]` must be a registered `UNIT_KINDS` entry
    (`resolve.py::_output_schema_for_producer` calls this before `resolve_model`, so an unknown
    kind fails here -- task 3.1's own "a bad units spec loading a model before failing" failure
    mode), `tokens`/`aggregate` must have valid shapes, `view` must be `units` or `windows`
    (`add-jspace` design.md decision 6), and `n_windows`/`m` must be positive ints -- always,
    since both enter the identity regardless of view. `view: units` additionally requires `k` a
    positive int and `select` either a non-empty list or `{stratified: <positive int>}`;
    `view: windows` needs neither (it ranks every unit's own reading per drawn window, not a
    `select`ed subset's top-`k`). Kind-specific checks that need the model or the store (an
    out-of-range neuron index, a missing or non-linear head artifact) are `UnitKind.validate`'s
    own job, run by `resolve_units` at production time, not here."""
    if not isinstance(units, Mapping) or "kind" not in units:
        raise ValueError("exemplars units spec must be a mapping with 'kind'")
    kind = units.get("kind")
    if kind not in UNIT_KINDS:
        raise ValueError(f"unknown units kind {kind!r}; kinds must be one of {sorted(UNIT_KINDS)}")
    if tokens not in _TOKEN_MODES:
        raise ValueError(f"exemplars tokens must be one of {_TOKEN_MODES}, got {tokens!r}")
    if aggregate not in _AGGREGATES:
        raise ValueError(f"exemplars aggregate must be one of {_AGGREGATES}, got {aggregate!r}")
    if view not in _VIEWS:
        raise ValueError(f"exemplars view must be one of {_VIEWS}, got {view!r}")
    _validate_positive_int(n_windows, "n_windows")
    _validate_positive_int(m, "m")
    if view == "windows":
        return OutputSchema.from_names(_WINDOW_ARRAY_NAMES)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"exemplars k must be a positive integer, got {k!r}")
    _validate_select(select)
    return OutputSchema.from_names(_ARRAY_NAMES)


def _validate_positive_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"exemplars {name} must be a positive integer, got {value!r}")


def _validate_select(select: Any) -> None:
    if isinstance(select, Mapping):
        n = select.get("stratified")
        if "stratified" not in select or isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(
                "exemplars 'select' stratified mapping needs a positive integer 'stratified'"
            )
        return
    if isinstance(select, Sequence) and not isinstance(select, (str, bytes)):
        if not select:
            raise ValueError("exemplars 'select' list must be non-empty")
        return
    raise ValueError(
        "exemplars 'select' must be a list of unit indices or {'stratified': <int>}, "
        f"got {select!r}"
    )


def _units_site(units_spec: Mapping[str, Any], *, model: Any, store: Any) -> str:
    """The units spec's own site, resolved before any forward pass (module docstring):
    `neuron`'s own spec already names it; a kind that does not (`head`) is resolved with
    `f_dim=None` -- `_build_head` never needs it, so this never fails for a missing width, and
    never touches the model (it only reads `store`)."""
    site = units_spec.get("site")
    if site is not None:
        return str(site)
    return resolve_units(units_spec, model=model, store=store, f_dim=None).site


def _token_readings(act: np.ndarray, units: Units, *, tokens: str, device: Any) -> np.ndarray:
    """`(N, T, P, K)` float32 -- `units.encode` applied to `act` on `device`, in batches over
    the window axis (design decision 2, step 2). `P` is `1` unless `tokens == 'all'`, in which
    case `act` is already `(N, T, P, F)`.

    `Units.encode`'s own contract is `(..., F) -> (..., K)` for any leading dims
    (`core/model/units.py`'s own docstring); every kind honors it at its own boundary (a
    plain-matching-pursuit `encode`, `jspace`, flattens and restores leading dims itself now,
    `add-jspace`'s own follow-up fix), so this caller passes each chunk straight through
    without flattening it first."""
    array = torch.as_tensor(np.asarray(act, dtype=np.float32))
    if tokens != "all":
        array = array.unsqueeze(2)  # (N, T, 1, F)
    n_windows = array.shape[0]
    parts: list[torch.Tensor] = []
    batch_size = 64
    for start in range(0, n_windows, batch_size):
        chunk = array[start : start + batch_size].to(device)
        with torch.no_grad():
            encoded = units.encode(chunk)
        parts.append(encoded.detach().cpu().to(torch.float32))
    return torch.cat(parts, dim=0).numpy()


def _aggregate_tokens(readings: np.ndarray, aggregate: str) -> np.ndarray:
    """`(N, T, K)` -- `readings` (`N, T, P, K`) reduced over its own token axis (design
    decision 2, step 2: "Token aggregation")."""
    if aggregate == "max":
        return readings.max(axis=2)
    return readings.mean(axis=2)


def _unit_statistics(readings_agg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(frequency, max, quantiles)` over every window-step, per unit (design decision 2, step
    3): `frequency` is the fraction of `(N, T)` positions with a positive reading; `quantiles`
    is `(K, len(_QUANTILE_LEVELS))`."""
    flat = readings_agg.reshape(-1, readings_agg.shape[-1])
    frequency = (flat > 0).mean(axis=0)
    maxima = flat.max(axis=0)
    quantiles = np.quantile(flat, _QUANTILE_LEVELS, axis=0).T
    return frequency, maxima, quantiles


def _select_units(frequency: np.ndarray, select: Any, seed: int) -> list[int]:
    """The unit row indices (into `frequency`'s own `K` axis) a report is built for (design
    decision 2, step 3): an explicit list, taken as given; or, under `{stratified: n}`, `n`
    units drawn with `seed` from each non-empty `log10(frequency)` bin of `_STRATIFIED_BINS`,
    in bin order -- reproducible for a fixed seed (spec.md "Reproducible draw"), and a bin with
    no units contributes nothing rather than raising (task 3.1's own "ignores empty bins")."""
    if isinstance(select, Mapping):
        n = int(select["stratified"])
        with np.errstate(divide="ignore"):
            log_frequency = np.where(frequency > 0, np.log10(frequency), float("-inf"))
        rng = np.random.default_rng(seed)
        chosen: list[int] = []
        for low, high in _STRATIFIED_BINS:
            if high == _STRATIFIED_BINS[-1][1]:
                mask = (log_frequency >= low) & (log_frequency <= high)
            else:
                mask = (log_frequency >= low) & (log_frequency < high)
            candidates = np.nonzero(mask)[0]
            if candidates.size == 0:
                continue
            take = min(n, candidates.size)
            drawn = rng.choice(candidates, size=take, replace=False)
            chosen.extend(int(index) for index in drawn)
        return sorted(chosen)
    return [int(index) for index in select]


def _rank_windows(
    scores: np.ndarray, window_episodes: np.ndarray, k: int, *, descending: bool
) -> list[int]:
    """The row indices of up to `k` windows, sorted by `scores` (descending or ascending),
    keeping only the first (best-ranked) window of each episode (spec.md "One window per
    episode"; task 3.1's own "two windows of one episode kept for one unit")."""
    order = np.argsort(-scores if descending else scores, kind="stable")
    seen_episodes: set[int] = set()
    picked: list[int] = []
    for index in order:
        episode = int(window_episodes[index])
        if episode in seen_episodes:
            continue
        seen_episodes.add(episode)
        picked.append(int(index))
        if len(picked) >= k:
            break
    return picked


def _quantile_windows(scores: np.ndarray, window_episodes: np.ndarray, k: int) -> list[int]:
    """`k` windows nearest the quantiles `j / (k + 1)`, `j = 1..k`, of `scores`' own non-zero
    values, one per episode (spec.md "Low end by sign", "Non-negative unit"; task 3.1's own
    "the bottom-k of a non-negative unit filled with zeros" -- a zero-score window is never a
    candidate here)."""
    nonzero_index = np.nonzero(scores > 0)[0]
    if nonzero_index.size == 0:
        return []
    nonzero_scores = scores[nonzero_index]
    seen_episodes: set[int] = set()
    picked: list[int] = []
    for rank in range(1, k + 1):
        target = np.quantile(nonzero_scores, rank / (k + 1))
        order = np.argsort(np.abs(nonzero_scores - target), kind="stable")
        for position in order:
            index = int(nonzero_index[position])
            episode = int(window_episodes[index])
            if episode in seen_episodes:
                continue
            seen_episodes.add(episode)
            picked.append(index)
            break
    return picked


def _as_uint8_pixels(pixels: Any) -> np.ndarray:
    """`pixels` as a `uint8` array, unchanged if already stored that way (design decision 2,
    step 5: "converted to uint8 if stored otherwise")."""
    array = (
        pixels.detach().cpu().numpy() if isinstance(pixels, torch.Tensor) else np.asarray(pixels)
    )
    if array.dtype == np.uint8:
        return array
    return np.clip(np.round(array), 0, 255).astype(np.uint8)


def compute_exemplars(
    act: np.ndarray,
    window_episodes: np.ndarray,
    window_indices: np.ndarray,
    dataset: CombinedDataset,
    units_spec: Mapping[str, Any],
    *,
    model: Any,
    store: ArtifactStore,
    tokens: str,
    aggregate: str,
    k: int,
    select: Any,
    seed: int,
    device: Any,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The exemplars arrays and metadata for one already-produced `activations` artifact's own
    `act`/`window_episodes`/`window_indices` (design decision 2, steps 1-5). Building `Units`
    here, with `f_dim = act.shape[-1]`, never runs a forward pass: `neuron`/`head` both build
    from tensors/the store alone (module docstring)."""
    f_dim = int(act.shape[-1])
    units = resolve_units(units_spec, model=model, store=store, f_dim=f_dim)

    readings = _token_readings(act, units, tokens=tokens, device=device)  # (N, T, P, K)
    readings_agg = _aggregate_tokens(readings, aggregate)  # (N, T, K)
    scores = readings_agg.max(axis=1)  # (N, K)
    peak_steps = readings_agg.argmax(axis=1)  # (N, K)
    frequency, maxima, quantiles = _unit_statistics(readings_agg)

    selected = _select_units(frequency, select, seed)
    if not selected:
        raise ValueError("exemplars selection produced no units")

    exemplar_unit: list[int] = []
    exemplar_group: list[int] = []
    exemplar_rank: list[int] = []
    exemplar_window: list[int] = []
    exemplar_episode: list[int] = []
    exemplar_step: list[int] = []
    exemplar_score: list[float] = []
    exemplar_pixels: list[np.ndarray] = []
    exemplar_state: list[np.ndarray] = []
    exemplar_token_map: list[np.ndarray] = []

    for unit_index in selected:
        unit_scores = scores[:, unit_index]
        top = _rank_windows(unit_scores, window_episodes, k, descending=True)
        if units.signed:
            low = _rank_windows(unit_scores, window_episodes, k, descending=False)
            low_group = _GROUP_BOTTOM
        else:
            low = _quantile_windows(unit_scores, window_episodes, k)
            low_group = _GROUP_QUANTILE

        for group, rows in ((_GROUP_TOP, top), (low_group, low)):
            for rank, row in enumerate(rows):
                window_index = int(window_indices[row])
                episode = int(window_episodes[row])
                peak_step = int(peak_steps[row, unit_index])
                sample = dataset[window_index]
                exemplar_unit.append(unit_index)
                exemplar_group.append(group)
                exemplar_rank.append(rank)
                exemplar_window.append(window_index)
                exemplar_episode.append(episode)
                exemplar_step.append(peak_step)
                exemplar_score.append(float(unit_scores[row]))
                exemplar_pixels.append(_as_uint8_pixels(sample["pixels"]))
                exemplar_state.append(np.asarray(sample["state"], dtype=np.float32))
                exemplar_token_map.append(
                    np.asarray(readings[row, peak_step, :, unit_index], dtype=np.float32)
                )

    if not exemplar_unit:
        raise ValueError("exemplars produced no exemplar windows for any selected unit")

    arrays: dict[str, np.ndarray] = {
        "exemplar.unit": np.asarray(exemplar_unit, dtype=np.int64),
        "exemplar.group": np.asarray(exemplar_group, dtype=np.int64),
        "exemplar.rank": np.asarray(exemplar_rank, dtype=np.int64),
        "exemplar.window": np.asarray(exemplar_window, dtype=np.int64),
        "exemplar.episode": np.asarray(exemplar_episode, dtype=np.int64),
        "exemplar.step": np.asarray(exemplar_step, dtype=np.int64),
        "exemplar.score": np.asarray(exemplar_score, dtype=np.float32),
        "exemplar.pixels": np.stack(exemplar_pixels, axis=0),
        "exemplar.state": np.stack(exemplar_state, axis=0),
        "exemplar.token_map": np.stack(exemplar_token_map, axis=0),
        "unit.index": np.asarray(selected, dtype=np.int64),
        "unit.frequency": frequency[selected].astype(np.float32),
        "unit.max": maxima[selected].astype(np.float32),
        "unit.quantiles": quantiles[selected].astype(np.float32),
        "unit.signed": np.full((len(selected),), units.signed, dtype=np.bool_),
    }
    arrays.update(
        _atom_clip_arrays(
            units,
            selected,
            dataset,
            fallback_pixels_shape=arrays["exemplar.pixels"].shape[1:],
            fallback_state_shape=arrays["exemplar.state"].shape[1:],
        )
    )

    site_map = model.sites()
    site = site_map[units.site]
    metadata: dict[str, Any] = {
        "site": {
            "name": units.site,
            "layout": site.layout,
            "prefix": int(site.prefix),
            "cls": bool(site.cls),
        },
        "units_identity": units.identity,
    }
    return arrays, metadata


def _atom_clip_arrays(
    units: Units,
    unit_indices: Sequence[int],
    dataset: CombinedDataset,
    *,
    fallback_pixels_shape: tuple[int, ...],
    fallback_state_shape: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """`atom.*` (`add-jspace` design.md decision 6): one row per entry of `unit_indices` that
    has its own clip window (`units.atom_windows`), read from `dataset[window]` on the atom
    split -- `units.atom_windows.indices` is indexed by the *unit's own row*, not by position
    in `unit_indices` (task 4.1's own "an atom clip read from the test split instead of the
    atom split": a kind's `atom_windows` always names train-split windows, so indexing it
    directly, rather than re-deriving a window from the caller's own `split`, is what keeps
    this correct). Zero-length (but present) when `units.atom_windows` is `None` (`neuron`,
    `head`: task 4.1's own "a header row for units without clips")."""
    if units.atom_windows is None:
        return {
            "atom.unit": np.zeros((0,), dtype=np.int64),
            "atom.pixels": np.zeros((0, *fallback_pixels_shape), dtype=np.uint8),
            "atom.state": np.zeros((0, *fallback_state_shape), dtype=np.float32),
            "atom.window": np.zeros((0,), dtype=np.int64),
        }
    atom_unit: list[int] = []
    atom_pixels: list[np.ndarray] = []
    atom_state: list[np.ndarray] = []
    atom_window: list[int] = []
    for unit_index in unit_indices:
        window_index = int(units.atom_windows.indices[unit_index])
        sample = dataset[window_index]
        atom_unit.append(int(unit_index))
        atom_pixels.append(_as_uint8_pixels(sample["pixels"]))
        atom_state.append(np.asarray(sample["state"], dtype=np.float32))
        atom_window.append(window_index)
    return {
        "atom.unit": np.asarray(atom_unit, dtype=np.int64),
        "atom.pixels": np.stack(atom_pixels, axis=0),
        "atom.state": np.stack(atom_state, axis=0),
        "atom.window": np.asarray(atom_window, dtype=np.int64),
    }


def compute_exemplars_windows(
    act: np.ndarray,
    window_indices: np.ndarray,
    dataset: CombinedDataset,
    units_spec: Mapping[str, Any],
    *,
    model: Any,
    store: ArtifactStore,
    tokens: str,
    aggregate: str,
    n_windows: int,
    m: int,
    seed: int,
    device: Any,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The `view: windows` exemplars arrays and metadata (`add-jspace` design.md decision 6):
    `n_windows` test windows, drawn reproducibly from `seed` (task 4.1's own "the windows view
    drawing windows non-reproducibly"), each with its own frames/state (`window.*`) and its
    `m` largest units by reading (`window_unit.*`, `window` holding the position into
    `window.*`'s own rows, not a raw window index). Every unit shown that has its own clip
    (`units.atom_windows`) also gets it, stored once per unique unit (`atom.*`, shared with
    the units view's own header row)."""
    f_dim = int(act.shape[-1])
    units = resolve_units(units_spec, model=model, store=store, f_dim=f_dim)

    readings = _token_readings(act, units, tokens=tokens, device=device)  # (N, T, P, K)
    readings_agg = _aggregate_tokens(readings, aggregate)  # (N, T, K)
    scores = readings_agg.max(axis=1)  # (N, K)

    n_available = int(act.shape[0])
    if n_available == 0:
        raise ValueError("exemplars windows view: no test windows available to draw from")
    n_draw = min(int(n_windows), n_available)
    rng = np.random.default_rng(seed)
    drawn_rows = np.sort(rng.choice(n_available, size=n_draw, replace=False))

    n_units = int(scores.shape[1])
    top_m = min(int(m), n_units)

    window_index_list: list[int] = []
    window_pixels: list[np.ndarray] = []
    window_state: list[np.ndarray] = []
    wu_window: list[int] = []
    wu_unit: list[int] = []
    wu_rank: list[int] = []
    wu_score: list[float] = []
    seen_atom_units: set[int] = set()
    atom_unit_indices: list[int] = []

    for position, row in enumerate(drawn_rows.tolist()):
        window_index = int(window_indices[row])
        sample = dataset[window_index]
        window_index_list.append(window_index)
        window_pixels.append(_as_uint8_pixels(sample["pixels"]))
        window_state.append(np.asarray(sample["state"], dtype=np.float32))

        row_scores = scores[row]
        order = np.argsort(-row_scores, kind="stable")[:top_m]
        for rank, unit_index in enumerate(order.tolist()):
            wu_window.append(position)
            wu_unit.append(unit_index)
            wu_rank.append(rank)
            wu_score.append(float(row_scores[unit_index]))
            if units.atom_windows is not None and unit_index not in seen_atom_units:
                seen_atom_units.add(unit_index)
                atom_unit_indices.append(unit_index)

    arrays: dict[str, np.ndarray] = {
        "window.index": np.asarray(window_index_list, dtype=np.int64),
        "window.pixels": np.stack(window_pixels, axis=0),
        "window.state": np.stack(window_state, axis=0),
        "window_unit.window": np.asarray(wu_window, dtype=np.int64),
        "window_unit.unit": np.asarray(wu_unit, dtype=np.int64),
        "window_unit.rank": np.asarray(wu_rank, dtype=np.int64),
        "window_unit.score": np.asarray(wu_score, dtype=np.float32),
    }
    arrays.update(
        _atom_clip_arrays(
            units,
            atom_unit_indices,
            dataset,
            fallback_pixels_shape=arrays["window.pixels"].shape[1:],
            fallback_state_shape=arrays["window.state"].shape[1:],
        )
    )

    site_map = model.sites()
    site = site_map[units.site]
    metadata: dict[str, Any] = {
        "site": {
            "name": units.site,
            "layout": site.layout,
            "prefix": int(site.prefix),
            "cls": bool(site.cls),
        },
        "units_identity": units.identity,
    }
    return arrays, metadata


def produce_exemplars(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    split: str = "test",
    limit: int | None = None,
    seed: int = 0,
    device: Any,
    units: Mapping[str, Any],
    tokens: str = "cls",
    aggregate: str = "max",
    k: int = 8,
    select: Any = None,
    view: str = "units",
    n_windows: int = 16,
    m: int = 5,
) -> Artifact:
    """The exemplars artifact for `units`/`dataset`/`spec`/`split`, produced or reused through
    `store` (module docstring; design decision 2). Reuses `produce_activations` for
    `units["site"]`/`split`/`tokens` (its own identity and cache apply unchanged); the units
    spec's own site is resolved before that call, and before any forward pass, by `_units_site`.

    `view` (`units` | `windows`, default `units`), `n_windows` (default 16) and `m` (default
    5) are `add-jspace` design.md decision 6's own extension: `view: windows` draws `n_windows`
    test windows and, for each, its `m` largest units, instead of `k`'s per-unit top/bottom-k
    over a `select`ed subset.

    Identity covers the activations artifact's own hash, the resolved `Units`' own identity,
    `tokens`, `aggregate`, `view`, `n_windows`, `m`, `seed`, and (`view: units` only) `k` and
    `select` (spec.md "Exemplars identity"; design.md decision 6: "all of which enter the
    identity") -- two requests differing only in `aggregate` (or any of the others) get
    different ids (spec.md "Aggregation changes the id")."""
    output_schema(
        units=units,
        tokens=tokens,
        aggregate=aggregate,
        k=k,
        select=select,
        view=view,
        n_windows=n_windows,
        m=m,
    )

    site = _units_site(units, model=model, store=store)
    activations = produce_activations(
        store,
        model,
        model_identity,
        dataset,
        spec,
        split=split,
        limit=limit,
        seed=seed,
        device=device,
        sites=[site],
        tokens=tokens,
    )

    # A cheap, model/forward-pass-free resolution just to read `Units.identity` for the
    # artifact hash -- `f_dim` comes straight from the already-produced activations array, so
    # this never runs the model a second time (module docstring).
    act_for_identity = np.asarray(activations.arrays[f"act.{site}"])
    resolved_units = resolve_units(
        units, model=model, store=store, f_dim=int(act_for_identity.shape[-1])
    )

    inputs: dict[str, Any] = {
        "activations": activations.hash,
        "units": resolved_units.identity,
        "tokens": tokens,
        "aggregate": aggregate,
        "view": view,
        "n_windows": int(n_windows),
        "m": int(m),
        "seed": int(seed),
    }
    if view == "units":
        inputs["k"] = int(k)
        inputs["select"] = (
            select
            if isinstance(select, list)
            else dict(select)
            if isinstance(select, Mapping)
            else list(select)
        )
    artifact_hash = artifact_id("exemplars", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        act = np.asarray(activations.arrays[f"act.{site}"])
        window_indices = np.asarray(activations.arrays["window_indices"], dtype=np.int64)
        if view == "windows":
            arrays, computed_metadata = compute_exemplars_windows(
                act,
                window_indices,
                dataset,
                units,
                model=model,
                store=store,
                tokens=tokens,
                aggregate=aggregate,
                n_windows=int(n_windows),
                m=int(m),
                seed=int(seed),
                device=device,
            )
        else:
            window_episodes = np.asarray(activations.arrays["window_episodes"], dtype=np.int64)
            arrays, computed_metadata = compute_exemplars(
                act,
                window_episodes,
                window_indices,
                dataset,
                units,
                model=model,
                store=store,
                tokens=tokens,
                aggregate=aggregate,
                k=int(k),
                select=select,
                seed=int(seed),
                device=device,
            )
        metadata: dict[str, Any] = {"inputs": inputs, **computed_metadata}
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
