"""Tests for the transitions producer on the synthetic fixture (design "Contracts":
transitions.py; spec.md "Transitions artifact"; decisions 1-3).

Ported from `tests/test_checkpoint_analysis.py` at `2e5abcb` (`WMDX_LEGACY_REPO`), scoped to
what now lives in the producer (tasks.md 2.1):

- `test_compute_global_transition_errors_uses_cross_episode_placebos` -- the cross-episode
  placebo mechanism it exercises is `placebo_indices` here (promoted from
  `checkpoint.py::_placebo_indices`, design decision 3); ported directly as a unit test of
  that function (`test_placebo_indices_draws_rows_from_other_episodes`), plus the same
  behaviour at the level `compute_transition_errors` now offers it (a `loader` of pixel
  batches, decision 2, not pre-encoded tensors) and at the `produce_transitions` artifact
  level: the placebo protocol dict landing in `meta` and being the cross-episode branch are
  exactly tasks.md 2.1's "placebo rows come from other episodes" / "the protocol dict lands
  in `meta`".
- `test_per_transition_mse_flattens_batch_and_time` -- `per_transition_mse` moves into this
  module too (decision 1: "the squared error per transition is arithmetic on its own
  outputs"); ported verbatim, unit-level, independent of any model or loader.
- `test_error_summary_reports_effect_ratios_and_auroc` -- `error_summary` becomes
  `instruments/prediction/placebos/measure.py::measure`, a pure reduction over the four error
  arrays this producer stores (design "Contracts": instruments/prediction/placebos/
  measure.py) -- an instrument concern, not a producer one. Its test
  belongs to `tests/instruments/prediction/test_placebos.py` (tasks.md 3.1); what *does*
  concern the producer from it -- that a placebo distribution is meaningfully worse than
  `real` -- is exercised below through `compute_transition_errors`'s own cross-episode
  placebos, the same shape of assertion the legacy test made
  (`errors["action_shuffle"].mean() > errors["real"].mean()`).

`transitions.py` is still task 1.2's docstring-only skeleton (`TRANSITIONS_REQUIRES`,
`placebo_indices`, `compute_transition_errors`, `produce_transitions`, all raising
`NotImplementedError`); it does not define `per_transition_mse` yet -- task 2.2 adds it,
porting "the error arithmetic" from `analysis/checkpoint.py` alongside `placebo_indices`
(tasks.md 2.2). Importing it below is this file's red phase (tasks.md 2.1's own verification:
`uv run pytest tests/core/test_transitions.py` fails on import).

`produce_transitions`'s placebo protocol dict is asserted under `meta["placebo_protocol"]`
below: design decision 3 only says "the protocol dict lands in `meta`", so the exact key is
this test's own choice for task 2.2 to satisfy, not one fixed elsewhere in design.md.

## tasks.md "4b" (task 2.3): every position of the window (ADR-0020)

`transitions.py` above is still task 2.2's implementation: fixed-length `model.history`-frame
sliding windows, `steps - history` transitions per window (its own module docstring). Design
decision 1 was amended (ADR-0020, after the reference test found the gap `test_reference.py`'s
own docstring records): the producer must instead run one `predict` call per *position* over
the growing prefix `latents[:, :t]`, truncated to the model's last `history` frames when the
prefix is longer, giving `num_steps - 1` transitions per window (not `steps - history`) and a
`meta["steps_per_window"]` entry -- `steps_per_window` is the origin's own name for the
window's frame count (`analysis/extraction.py::steps_per_window = emb.shape[1]` at `2e5abcb`,
confirmed by `WMDX_LEGACY_REPO`), not the transition count.

Three additions below, all exercising a fixture window of `num_steps = history + 3` frames
(long enough that both branches of `min(t, history)` fire: un-truncated for `t <= history`,
truncated for `t > history` -- the source run's own `num_steps = history + 1` never truncates,
design decision 1's own note):

- `test_produce_transitions_stores_num_steps_minus_one_transitions_per_window`: the producer
  (not just `compute_transition_errors`) stores `num_steps - 1` transitions per window,
  window-major, `transition_episodes` repeated accordingly, `meta["steps_per_window"] ==
  num_steps`. Needs windows longer than the fixture's regular composition gives (`SyntheticSource`
  fixes `num_steps=4`, `core/data/adapters/synthetic.py`), so `_VariableStepsSource` /
  `_composition_with_steps` below build one with a configurable window length, through the
  same `CombinedDataset` seam `_composition` already uses.
- `test_compute_transition_errors_real_matches_hand_computed_predict_per_position`
  (`perfect` and `copy` presets): `real[window, t]` equals `per_transition_mse` of a
  `model.predict` call this test makes itself, sliced exactly as the amended contract
  describes -- pins position/target alignment even though `SyntheticModel.predict` reads only
  the last frame of whatever context it is given (`synthetic/model.py`'s own docstring), so it
  cannot by itself tell a correctly-truncated context from an incorrectly-sized one.
- `test_action_shuffle_uses_partner_actions_at_every_position_up_to_t`: the truncation-
  sensitive counterpart, since `perfect`/`copy` cannot expose it. A custom `_ActionSpyModel`
  (`Encodes` is the identity, `predict` only records `actions`) run over two single-episode,
  constant-marked windows -- `placebo_indices`'s cross-episode draw then always lands on the
  other window (asserted directly, above, by
  `test_placebo_indices_draws_rows_from_other_episodes`), so every `predict` call's `actions`
  rows are traceable to exactly one window's marker regardless of the call's own batching
  shape. Checks: predict is called with contexts shorter than `history` (`1`, `2` observed,
  never possible from task 2.2's always-full-history implementation), never longer than
  `history`, and no call ever mixes a window's own marker with its partner's -- the design's
  "the shuffled action sequence of a window replaces each position's action by its partner's"
  (decision 3, amended), not just the position `t` itself.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.transitions import (
    compute_transition_errors,
    per_transition_mse,
    placebo_indices,
    produce_transitions,
)
from worldmodel_dx.core.artifacts.windows import subsample, window_loader
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.data.windows import composition_split_indices
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
# `synthetic_dataset` has more than this many test windows (64 episodes, ~10% test split); every
# fixture-level test below relies on `limit` actually truncating the pool, matching the pattern
# `tests/core/test_producers.py` already uses for `produce_latents`/`produce_rollouts`.
_LIMIT = 12


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` through `SyntheticSource` (same pattern as
    `tests/core/test_producers.py::_composition`: two sources make the seam real, but a
    producer test only needs one)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-transitions-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _model(dataset: SyntheticDataset, preset: str) -> SyntheticModelAdapter:
    """A `preset`-named model over the same config `dataset` was collected with, so pixel
    shapes match."""
    return SyntheticModelAdapter(SyntheticModel.from_preset(preset, dataset.config, seed=0))


class _VariableStepsSource:
    """`SyntheticSource`-alike (`core/data/adapters/synthetic.py`) but with a configurable
    window length instead of that adapter's fixed `num_steps=4`, `frameskip=1` -- lets this
    file build a composition of `num_steps = history + 3` frame windows (tasks.md "4b": "a
    fixture window of num_steps = history + 3 frames") through the real `CombinedDataset` /
    `produce_transitions` path, presenting the same `clip_indices`/`lengths`/`get_col_data`/
    `__getitem__` interface `composition.py::LoadedSource`'s own docstring names as the
    minimum a source must offer."""

    def __init__(self, dataset: SyntheticDataset, *, num_steps: int, frameskip: int = 1) -> None:
        self._dataset = dataset
        self._windows = dataset.windows(num_steps, frameskip)
        max_steps = dataset.config.max_steps
        n_rows = dataset.state.shape[0]
        n_episodes = n_rows // max_steps if max_steps else 0
        self.lengths: list[int] = [max_steps] * n_episodes
        self.clip_indices: list[tuple[int, int]] = [
            (int(episode), int(steps[0]))
            for episode, steps in zip(
                self._windows.episode_idx, self._windows.step_idx, strict=True
            )
        ]

    def __len__(self) -> int:
        return len(self.clip_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        action = np.ascontiguousarray(self._windows.action[index, :, 0, :], dtype=np.float32)
        return {
            "pixels": torch.from_numpy(np.ascontiguousarray(self._windows.pixels[index])),
            "action": torch.from_numpy(action),
            "state": torch.from_numpy(
                np.ascontiguousarray(self._windows.state[index], dtype=np.float32)
            ),
        }

    def get_col_data(self, column: str) -> np.ndarray:
        return np.asarray(getattr(self._dataset, column))


def _composition_with_steps(
    dataset: SyntheticDataset, *, num_steps: int, frameskip: int = 1
) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` with windows of `num_steps` frames (`_composition`'s
    own one-source pattern, through `_VariableStepsSource` instead of the fixture's fixed-
    4-frame `SyntheticSource`; tasks.md "4b")."""
    source = _VariableStepsSource(dataset, num_steps=num_steps, frameskip=frameskip)
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-transitions-steps-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(
        sources=[SourceSpec("A", "all")], num_steps=num_steps, frameskip=frameskip
    )
    return combined, spec


class _EncodeOnlyModel:
    """A model declaring only `Encodes`: no `predict` method at all, so `isinstance(self,
    Predicts)` is structurally `False` -- exactly what `produce_transitions` must refuse
    before it ever calls `encode` (mirrors `tests/core/test_producers.py::_EncodeOnlyModel`,
    which pins the same refusal for `produce_rollouts`)."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        batch, length = pixels.shape[:2]
        return torch.zeros(batch, length, 6)


# ---------------------------------------------------------------------------
# per_transition_mse: ported verbatim (`test_per_transition_mse_flattens_batch_and_time`)
# ---------------------------------------------------------------------------


def test_per_transition_mse_flattens_batch_and_time() -> None:
    """Ported verbatim from `2e5abcb`: batch and time collapse into one axis of
    per-transition scalars, mean squared error over the last (feature) dimension."""
    pred = torch.tensor([[[1.0, 3.0], [2.0, 4.0]]])
    target = torch.tensor([[[0.0, 1.0], [2.0, 1.0]]])

    scores = per_transition_mse(pred, target)

    assert torch.allclose(scores, torch.tensor([2.5, 4.5]))


# ---------------------------------------------------------------------------
# placebo_indices: ported verbatim from `_placebo_indices`, exercising the cross-episode
# branch `test_compute_global_transition_errors_uses_cross_episode_placebos` relied on
# ---------------------------------------------------------------------------


def test_placebo_indices_draws_rows_from_other_episodes() -> None:
    """For every transition, the drawn row comes from a *different* episode than its own,
    with replacement, and the protocol dict names the global cross-episode scope (design
    decision 3; ported from `checkpoint.py::_placebo_indices`'s `>= 2` episodes branch, the
    one `test_compute_global_transition_errors_uses_cross_episode_placebos` exercised)."""
    episodes = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
    generator = torch.Generator().manual_seed(0)

    indices, protocol = placebo_indices(episodes, generator=generator)

    assert protocol == {
        "scope": "global",
        "cross_episode": True,
        "sampling": "with_replacement",
        "fallback_reason": None,
        "n_episodes": 3,
    }
    assert indices.shape == episodes.shape
    for row, drawn in enumerate(indices.tolist()):
        assert episodes[drawn] != episodes[row]


# ---------------------------------------------------------------------------
# compute_transition_errors: the loader-based form of `compute_global_transition_errors`
# ---------------------------------------------------------------------------


def test_compute_transition_errors_cross_episode_placebos_exceed_real(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """Ported from `test_compute_global_transition_errors_uses_cross_episode_placebos` at the
    level this producer now offers it: `compute_transition_errors` takes a `loader` of pixel
    batches (as `compute_latents` does, decision 2), encoding the split itself rather than
    receiving pre-encoded tensors. The legacy test's own cross-episode assertion --
    `errors["action_shuffle"].mean() > errors["real"].mean()` -- is what is checked here,
    against the `perfect` preset so `real` is near zero (spec.md "Perfect and copy presets")
    and any cross-episode placebo is, almost certainly, worse."""
    combined, _spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "perfect")

    pool = composition_split_indices(combined, "test")
    windows = subsample(pool, limit=_LIMIT, rng=np.random.default_rng(0))
    loader = window_loader(combined, windows, batch_size=4)

    errors = compute_transition_errors(model, loader, placebo_seed=0, device=_DEVICE)

    assert set(errors) == {
        "real",
        "action_shuffle",
        "target_shuffle",
        "copy_last",
        "transition_episodes",
    }
    n = len(errors["real"])
    assert n > 0
    for key in ("real", "action_shuffle", "target_shuffle", "copy_last"):
        assert errors[key].shape == (n,)
        assert errors[key].dtype == np.float32
    assert errors["transition_episodes"].shape == (n,)
    assert np.all(errors["real"] < 1e-6)
    assert errors["action_shuffle"].mean() > errors["real"].mean()
    assert errors["target_shuffle"].mean() > errors["real"].mean()


# ---------------------------------------------------------------------------
# produce_transitions: perfect/copy presets, the placebo protocol in meta, refusal
# (spec.md "Transitions artifact" / "Perfect and copy presets"; tasks.md 2.1)
# ---------------------------------------------------------------------------


def test_produce_transitions_perfect_preset_gives_real_below_threshold(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "Perfect and copy presets": `real` is below 1e-6 everywhere for `perfect`."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "perfect")
    store = ArtifactStore(tmp_path)

    artifact = produce_transitions(
        store=store,
        model=model,
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        placebo_seed=0,
        device=_DEVICE,
    )

    real = artifact.arrays["real"]
    assert real.dtype == np.float32
    assert np.all(real < 1e-6)


def test_produce_transitions_copy_preset_gives_real_equal_to_copy_last(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "Perfect and copy presets": `real` equals `copy_last` for `copy` -- the `copy`
    predictor returns the last observed latent bitwise (`synthetic/model.py`), exactly the
    value `copy_last` is itself built from."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "copy")
    store = ArtifactStore(tmp_path)

    artifact = produce_transitions(
        store=store,
        model=model,
        model_identity={"preset": "copy", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        placebo_seed=0,
        device=_DEVICE,
    )

    np.testing.assert_array_equal(artifact.arrays["real"], artifact.arrays["copy_last"])


def test_produce_transitions_placebo_protocol_lands_in_meta_and_is_cross_episode(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """design decision 3: "the protocol dict lands in `meta`"; tasks.md 2.1: "placebo rows
    come from other episodes" -- `synthetic_dataset`'s test split spans several episodes, so
    the protocol is the cross-episode branch, and every drawn placebo row is, by that
    protocol's own definition (`placebo_indices`, tested directly above), from another
    episode than the transition it stands in for."""
    combined, spec = _composition(synthetic_dataset)
    model = _model(synthetic_dataset, "perfect")
    store = ArtifactStore(tmp_path)

    artifact = produce_transitions(
        store=store,
        model=model,
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=0,
        placebo_seed=0,
        device=_DEVICE,
    )

    protocol = artifact.meta["placebo_protocol"]
    assert protocol["scope"] == "global"
    assert protocol["cross_episode"] is True
    assert protocol["n_episodes"] > 1


def test_produce_transitions_refuses_a_model_without_predicts(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Mirrors `tests/core/test_producers.py::test_produce_rollouts_refuses_a_model_without_
    predicts`: `TRANSITIONS_REQUIRES` (`Encodes`, `Predicts`) is checked before the model is
    ever touched."""
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path)

    with pytest.raises(TypeError, match="Predicts"):
        produce_transitions(
            store=store,
            model=_EncodeOnlyModel(),
            model_identity={"preset": "encode-only"},
            dataset=combined,
            spec=spec,
            split="test",
            limit=4,
            seed=0,
            placebo_seed=0,
            device=_DEVICE,
        )


# ---------------------------------------------------------------------------
# tasks.md "4b" (task 2.3), design decision 1 amended (ADR-0020): on a fixture window of
# num_steps = history + 3 frames, the producer stores num_steps - 1 transitions per window,
# window-major, transition_episodes repeated accordingly, meta["steps_per_window"] set.
#
# `transitions.py` is still task 2.2's implementation (fixed-length `history`-frame sliding
# windows, `steps - history` transitions per window, its own module docstring): for this
# fixture's num_steps = history + 3 = 6, that is 3 transitions, not the 5 (num_steps - 1) the
# amended contract requires -- the shape mismatch below is this file's red phase for task 2.3;
# task 2.4 implements the growing/truncated-prefix scheme.
# ---------------------------------------------------------------------------

_STEPS_LIMIT = 12


def test_produce_transitions_stores_num_steps_minus_one_transitions_per_window(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """tasks.md "4b": "on a fixture window of num_steps = history + 3 frames the producer
    stores num_steps - 1 transitions per window, window-major, transition_episodes repeated
    accordingly and meta['steps_per_window'] set" -- `steps_per_window` is the window's own
    frame count, the origin's own name for the same quantity (`analysis/extraction.py::
    steps_per_window = emb.shape[1]` at `2e5abcb`, `WMDX_LEGACY_REPO`), not the transition
    count `steps_per_window - 1`."""
    model = _model(synthetic_dataset, "perfect")
    history = model.history
    num_steps = history + 3
    combined, spec = _composition_with_steps(synthetic_dataset, num_steps=num_steps)
    store = ArtifactStore(tmp_path)

    pool = composition_split_indices(combined, "test")
    assert len(pool) > _STEPS_LIMIT  # limit actually truncates, `_LIMIT`'s own rationale above
    expected_windows = subsample(pool, limit=_STEPS_LIMIT, rng=np.random.default_rng(0))

    artifact = produce_transitions(
        store=store,
        model=model,
        model_identity={"preset": "perfect", "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_STEPS_LIMIT,
        seed=0,
        placebo_seed=0,
        device=_DEVICE,
    )

    transitions_per_window = num_steps - 1
    n_windows = len(expected_windows)
    for key in ("real", "action_shuffle", "target_shuffle", "copy_last"):
        assert artifact.arrays[key].shape == (n_windows * transitions_per_window,), key

    expected_episodes = np.repeat(
        np.array([combined.clip_indices[w][0] for w in expected_windows], dtype=np.int64),
        transitions_per_window,
    )
    np.testing.assert_array_equal(artifact.arrays["transition_episodes"], expected_episodes)

    assert artifact.meta["steps_per_window"] == num_steps


# ---------------------------------------------------------------------------
# tasks.md "4b": position t of `real` equals the error of `predict` over the last
# min(t, history) frames of the prefix, hand-computed with the perfect and copy presets.
# ---------------------------------------------------------------------------

_HAND_COMPUTED_LIMIT = 3


@pytest.mark.parametrize("preset", ["perfect", "copy"])
def test_compute_transition_errors_real_matches_hand_computed_predict_per_position(
    synthetic_dataset: SyntheticDataset, preset: str
) -> None:
    """tasks.md "4b": "position t of real equals the error of predict over the last
    min(t, history) frames of the prefix (hand-computed with the perfect and copy presets)".
    `real[window, t]` (1-indexed position, t = 1..num_steps-1) is compared directly against
    `per_transition_mse(model.predict(latents[:, max(0,t-history):t],
    actions[:, max(0,t-history):t]), latents[:, t:t+1])`, called independently of
    `compute_transition_errors`'s own internals -- pins the position/target alignment
    (`SyntheticModel.predict` reads only the last frame of whatever context it is given,
    `synthetic/model.py`'s own docstring, so this alone cannot distinguish a correctly-
    truncated context from an incorrectly-sized one; that is
    `test_action_shuffle_uses_partner_actions_at_every_position_up_to_t`'s job, below)."""
    model = _model(synthetic_dataset, preset)
    history = model.history
    num_steps = history + 3
    combined, _spec = _composition_with_steps(synthetic_dataset, num_steps=num_steps)

    pool = composition_split_indices(combined, "test")
    windows = subsample(pool, limit=_HAND_COMPUTED_LIMIT, rng=np.random.default_rng(0))
    loader = window_loader(combined, windows, batch_size=len(windows))

    errors = compute_transition_errors(model, loader, placebo_seed=0, device=_DEVICE)

    transitions_per_window = num_steps - 1
    assert errors["real"].shape == (len(windows) * transitions_per_window,)
    real = errors["real"].reshape(len(windows), transitions_per_window)

    with torch.no_grad():
        for row, w in enumerate(windows):
            sample = combined[w]
            pixels = sample["pixels"].unsqueeze(0)
            actions = sample["action"].unsqueeze(0)
            latents = model.encode(pixels)
            for t in range(1, num_steps):
                start = max(0, t - history)
                prediction = model.predict(latents[:, start:t], actions[:, start:t])
                target = latents[:, t : t + 1]
                expected = per_transition_mse(prediction, target).item()
                assert real[row, t - 1] == pytest.approx(expected, abs=1e-6), (
                    f"window {w}, position {t} (context length {t - start})"
                )


# ---------------------------------------------------------------------------
# tasks.md "4b": the action-shuffle at position t uses the partner actions at every position
# <= t (a spy model records the actions it receives).
# ---------------------------------------------------------------------------


class _ActionSpyModel:
    """A minimal `Encodes`/`Predicts` model for one purpose: recording the `actions` tensor of
    every `predict` call (tasks.md "4b": "a spy model records the actions it receives").
    `encode` is the identity -- callers hand it the desired latents directly as `pixels`, so
    the fixture's action content is the only thing under test. `predict` returns an arbitrary
    fixed-shape next latent; no test below reads it."""

    def __init__(self, history: int) -> None:
        self.history = history
        self.action_dim = 1
        self.calls: list[torch.Tensor] = []

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return pixels.to(torch.float32)

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        self.calls.append(actions.detach().clone())
        batch, _context_length, latent_dim = latent_history.shape
        return torch.zeros(batch, 1, latent_dim, dtype=torch.float32)


# Two single-episode windows, each action entry set to a per-window-constant marker: every
# `predict` call's `actions` rows are then traceable, entry by entry, to exactly one of the
# two windows, whatever the call's own batching shape turns out to be.
_MARKER_A = 111.0
_MARKER_B = 222.0
_SPY_HISTORY = 3


def test_action_shuffle_uses_partner_actions_at_every_position_up_to_t() -> None:
    """tasks.md "4b": "the action-shuffle at position t uses the partner actions at every
    position <= t". Two single-episode windows, so `placebo_indices`'s cross-episode draw
    always lands on the other window regardless of its random choice of *position* within it
    (the cross-episode guarantee `test_placebo_indices_draws_rows_from_other_episodes` pins
    directly, above); every action of a window carries the same marker, so a `predict` call
    that mixes a window's own marker with its partner's -- an action-shuffle context that
    substituted only its last position, not every position up to t (design decision 3
    amended: "the shuffled action sequence of a window replaces each position's action by its
    partner's") -- shows up below as a non-uniform row, regardless of how the implementation
    batches windows or positions into calls."""
    num_steps = _SPY_HISTORY + 3
    latent_dim = 2
    action_dim = 1

    pixels = torch.zeros(2, num_steps, latent_dim)  # `_ActionSpyModel.encode` is the identity
    action = torch.empty(2, num_steps, action_dim)
    action[0] = _MARKER_A
    action[1] = _MARKER_B
    window_episode = torch.tensor([0, 1], dtype=torch.long)
    loader = [{"pixels": pixels, "action": action, "window_episode": window_episode}]

    spy = _ActionSpyModel(_SPY_HISTORY)
    compute_transition_errors(spy, loader, placebo_seed=0, device=_DEVICE)

    assert spy.calls, "compute_transition_errors made no predict call"

    observed_lengths = {int(call.shape[1]) for call in spy.calls}
    # Growing, then capped at history (design decision 1 amended): a length below history can
    # only come from an un-truncated short prefix (t <= history); task 2.2's still-fixed-
    # length-history implementation never produces one (always exactly `history`).
    assert 1 in observed_lengths, f"no length-1 (t=1) predict call observed: {observed_lengths}"
    assert 2 in observed_lengths, f"no length-2 (t=2) predict call observed: {observed_lengths}"
    assert max(observed_lengths) == _SPY_HISTORY, (
        f"a context longer than history={_SPY_HISTORY} was passed to predict: {observed_lengths}"
    )

    for call in spy.calls:
        for row in call:
            values = torch.unique(row)
            assert values.numel() == 1, (
                "a predict call mixed a window's own action with its partner's at some "
                f"position < t instead of every position <= t: {row.flatten().tolist()}"
            )
            assert values.item() in (_MARKER_A, _MARKER_B)


def test_transition_rejects_non_finite_actions_before_prediction() -> None:
    model = _ActionSpyModel(history=2)
    loader = [
        {
            "pixels": torch.zeros(1, 3, 2),
            "action": torch.tensor([[[0.0], [float("nan")], [0.0]]]),
            "window_episode": torch.tensor([0], dtype=torch.long),
        }
    ]

    with pytest.raises(ValueError, match="action"):
        compute_transition_errors(model, loader, placebo_seed=0, device=_DEVICE)

    assert model.calls == []


# ---------------------------------------------------------------------------
# tasks.md "4b": `one_step` on the fixture averages over all positions.
# ---------------------------------------------------------------------------


def test_one_step_measure_on_the_fixture_averages_over_all_positions(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """tasks.md "4b": "one_step on the fixture averages over all positions" -- `one_step.
    measure`'s `mse_pred` is the plain mean of every entry of `real` (design decision 4: "one_
    step reports mse_pred ... derives skill"), so once `real` holds `num_steps - 1` entries per
    window (this file's own red phase above), a copy-preset window average is unaffected
    (`real == copy_last` position by position, spec.md "Perfect and copy presets"), but a
    perfect-preset one is not merely "close to zero" -- it is compared here against a
    hand-computed mean over the *correct* number of positions, so a still-wrong transition
    count (task 2.2's 3, not 5) changes the averaging denominator and this assertion with it."""
    from worldmodel_dx.instruments.prediction.one_step.measure import measure as one_step_measure

    model = _model(synthetic_dataset, "perfect")
    history = model.history
    num_steps = history + 3
    combined, _spec = _composition_with_steps(synthetic_dataset, num_steps=num_steps)

    pool = composition_split_indices(combined, "test")
    windows = subsample(pool, limit=_HAND_COMPUTED_LIMIT, rng=np.random.default_rng(0))
    loader = window_loader(combined, windows, batch_size=len(windows))

    errors = compute_transition_errors(model, loader, placebo_seed=0, device=_DEVICE)

    transitions_per_window = num_steps - 1
    assert errors["real"].shape == (len(windows) * transitions_per_window,)

    result = one_step_measure(
        errors["real"],
        errors["copy_last"],
        errors["transition_episodes"],
        n_resamples=100,
        confidence=0.95,
        seed=0,
    )

    assert result["n_transitions"] == len(windows) * transitions_per_window
    assert result["mse_pred"] == pytest.approx(float(errors["real"].mean()), abs=1e-6)
