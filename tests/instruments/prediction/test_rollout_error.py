"""Known-answer tests for `prediction/rollout_error`.

`measure(predicted, real, copy_last, window_episodes, *, horizons, n_resamples, confidence,
seed) -> {"per_horizon": {h: {"mse_real", "mse_copy_last", "skill", "skill_ci"}}}` reduces the
`rollouts` artifact's own `predicted`/`real`/`copy_last`, produced on the synthetic fixture
with the `perfect` and `copy` model presets -- spec.md's own scenario language ("rollouts of
the `perfect` preset are measured", "the `copy` preset"). `SyntheticSource` fixes every window
to `T = 4` observations and the fixture's default `history` is 3
(`tests/core/test_transitions.py`'s own note), so `T - history == 1`: every rollout on this
fixture has exactly one horizon, `_HORIZONS = [1]` below, whatever `max_horizon` is requested.

The `rollouts` artifact itself stores no `window_episodes` (unlike `transitions`, `latents`):
`_rollouts` below reconstructs it the same way `tests/core/test_producers.py` already checks
it against `produce_latents`'s own stored array -- replaying `select_windows` with the exact
`seed` `produce_rollouts` was called with reproduces the same window order (`windows.py`'s own
`select_windows` is a pure function of `(dataset, split, limit, rng)`, and `produce_rollouts`
seeds its `rng` from nothing but that same `seed`).

At this file's fixed `_LIMIT`/`_SEED`, the produced rollout is bitwise zero error for
`perfect` (the underlying transitions are bitwise zero on this fixture slice,
`test_one_step.py`'s own note) and the `copy` predictor's free-running rollout never leaves
the persistence anchor it started from (`synthetic/model.py`: "copy": the last latent,
bitwise, ignoring actions -- fed back, it reproduces itself at every horizon), so `predicted`
equals `copy_last` bitwise too. `skill` therefore comes out exactly 1 and exactly 0
respectively -- spec.md's "skill is 1 ... at every horizon ... skill 0" holds without a
tolerance.

`measure` still raises `NotImplementedError` (task 1.2's skeleton); this file is task 3.1's
red phase, made green by task 3.2.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.rollouts import produce_rollouts
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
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
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.instruments.prediction.rollout_error.measure import measure
from worldmodel_dx.instruments.prediction.rollout_error.report import report
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
_LIMIT = 12
_SEED = 0
_MAX_HORIZON = 5
# module docstring: T - history == 1 on this fixture regardless of `_MAX_HORIZON`, so the
# only horizon the produced arrays ever carry is 1.
_HORIZONS = [1]


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (same pattern as `tests/core/
    test_transitions.py::_composition`)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-rollout-error-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _rollouts(dataset: SyntheticDataset, tmp_path, preset: str) -> tuple[Artifact, np.ndarray]:
    """The `rollouts` artifact of `preset` over `dataset`'s test split, at this file's fixed
    `_LIMIT`/`_SEED`/`_MAX_HORIZON`, plus the `window_episodes` array reconstructed for the
    same inputs (module docstring)."""
    combined, spec = _composition(dataset)
    model = SyntheticModelAdapter(SyntheticModel.from_preset(preset, dataset.config, seed=0))
    store = ArtifactStore(tmp_path)
    artifact = produce_rollouts(
        store=store,
        model=model,
        model_identity={"preset": preset, "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=_SEED,
        max_horizon=_MAX_HORIZON,
        device=_DEVICE,
    )
    windows = select_windows(combined, "test", limit=_LIMIT, rng=np.random.default_rng(_SEED))
    window_episodes = np.array([combined.clip_indices[w][0] for w in windows], dtype=np.int64)
    return artifact, window_episodes


def test_measure_reports_zero_error_and_skill_one_for_the_perfect_preset(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "Rollout error instrument", "Perfect rollout": "`mse_real` is below 1e-6 and
    skill is 1 at every horizon" -- exact, since the underlying rollout is bitwise zero error
    on this fixture slice (module docstring)."""
    artifact, window_episodes = _rollouts(synthetic_dataset, tmp_path, "perfect")

    result = measure(
        artifact.arrays["predicted"],
        artifact.arrays["real"],
        artifact.arrays["copy_last"],
        window_episodes,
        horizons=_HORIZONS,
        n_resamples=50,
        confidence=0.95,
        seed=0,
    )

    per_horizon = result["per_horizon"][1]
    assert per_horizon["mse_real"] == pytest.approx(0.0, abs=1e-9)
    assert per_horizon["mse_copy_last"] > 0.0  # otherwise the ratio below is 0/0
    assert per_horizon["skill"] == pytest.approx(1.0)


def test_measure_reports_skill_zero_for_the_copy_preset(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "Rollout error instrument", "Perfect rollout": "the `copy` preset gives skill
    0" -- the `copy` predictor's free-running rollout never leaves the persistence anchor
    (module docstring), so `predicted` equals `copy_last` bitwise and `mse_real` equals
    `mse_copy_last` exactly at every horizon."""
    artifact, window_episodes = _rollouts(synthetic_dataset, tmp_path, "copy")

    result = measure(
        artifact.arrays["predicted"],
        artifact.arrays["real"],
        artifact.arrays["copy_last"],
        window_episodes,
        horizons=_HORIZONS,
        n_resamples=50,
        confidence=0.95,
        seed=0,
    )

    per_horizon = result["per_horizon"][1]
    assert per_horizon["mse_real"] == pytest.approx(per_horizon["mse_copy_last"])
    assert per_horizon["skill"] == pytest.approx(0.0)


def test_measure_partitions_rollouts_and_fails_closed_without_episode_identity() -> None:
    predicted = np.array([[[1.0]], [[1.0]], [[3.0]], [[3.0]]], dtype=np.float32)
    real = np.zeros_like(predicted)
    copy_last = np.array([[2.0], [2.0], [6.0], [6.0]], dtype=np.float32)
    episodes = np.array([10, 11, 20, 21], dtype=np.int64)
    params = {"source_labels_by_alias": {"rollouts": {"window_episodes": ["A", "A", "B", "B"]}}}

    result = measure(
        predicted, real, copy_last, episodes, horizons=[1], params=params, n_resamples=20, seed=0
    )

    assert result["per_horizon"][1]["skill"] == pytest.approx(0.75)
    assert set(result["per_source"]) == {"A", "B"}
    assert result["per_source"]["A"]["per_horizon"][1]["skill"] == pytest.approx(0.75)
    assert result["per_source"]["B"]["per_horizon"][1]["skill"] == pytest.approx(0.75)
    assert "pooled" in report(result)
    assert "B" in report(result)

    missing = measure(predicted, real, copy_last, None, horizons=[1])
    unavailable = missing["per_horizon"][1]
    assert unavailable["skill_ci"] is None
    assert unavailable["uncertainty"] == {
        "status": "unavailable",
        "reason": "episode identities are unavailable",
    }

    one_cluster = measure(
        predicted, real, copy_last, np.zeros(len(predicted), dtype=np.int64), horizons=[1]
    )
    assert one_cluster["per_horizon"][1]["skill_ci"] is None
    assert (
        one_cluster["per_horizon"][1]["uncertainty"]["reason"]
        == "fewer than two unique episode clusters"
    )


@pytest.mark.parametrize(
    "episodes, match",
    [
        (np.array([[0, 1], [2, 3]], dtype=np.int64), "one-dimensional"),
        (np.array([0, np.nan, 2, 3]), "finite"),
        (np.array([0, 1, 2]), "row-aligned"),
    ],
)
def test_measure_rejects_malformed_rollout_episode_ids(episodes: np.ndarray, match: str) -> None:
    values = np.ones((4, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match=match):
        measure(values, np.zeros_like(values), values[:, 0], episodes, horizons=[1])


def test_measure_rejects_misaligned_rollout_source_labels() -> None:
    values = np.ones((2, 1, 1), dtype=np.float32)
    params = {"source_labels_by_alias": {"rollouts": {"window_episodes": ["A"]}}}
    with pytest.raises(ValueError, match="row-aligned"):
        measure(values, np.zeros_like(values), values[:, 0], np.array([0, 1]), params=params)


def test_measure_returns_json_safe_null_skill_for_a_zero_rollout_copy_last_baseline() -> None:
    predicted = np.ones((4, 1, 1), dtype=np.float32)
    real = np.zeros_like(predicted)
    copy_last = np.zeros((4, 1), dtype=np.float32)
    episodes = np.array([0, 1, 2, 3], dtype=np.int64)
    params = {"source_labels_by_alias": {"rollouts": {"window_episodes": ["A", "A", "B", "B"]}}}

    result = measure(predicted, real, copy_last, episodes, horizons=[1], params=params)

    row = result["per_horizon"][1]
    assert row["mse_real"] == pytest.approx(1.0)
    assert row["mse_copy_last"] == pytest.approx(0.0)
    assert row["skill"] is None
    assert row["skill_ci"] is None
    assert row["uncertainty"] == {
        "status": "unavailable",
        "reason": "copy-last MSE is zero",
    }
    assert all(block["per_horizon"][1]["skill"] is None for block in result["per_source"].values())
    assert "copy-last MSE is zero" in report(result)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("copy_last_error", [np.nan, np.inf])
def test_measure_returns_json_safe_null_skill_for_a_nonfinite_rollout_copy_last_baseline(
    copy_last_error: float,
) -> None:
    predicted = np.ones((4, 1, 1), dtype=np.float32)
    real = np.zeros_like(predicted)
    copy_last = np.full((4, 1), copy_last_error, dtype=np.float32)
    episodes = np.array([0, 1, 2, 3], dtype=np.int64)
    params = {"source_labels_by_alias": {"rollouts": {"window_episodes": ["A", "A", "B", "B"]}}}

    result = measure(predicted, real, copy_last, episodes, horizons=[1], params=params)

    row = result["per_horizon"][1]
    assert row["mse_real"] == pytest.approx(1.0)
    assert row["mse_copy_last"] is None
    assert row["skill"] is None
    assert row["skill_ci"] is None
    assert row["uncertainty"] == {
        "status": "unavailable",
        "reason": "copy-last MSE is non-finite",
    }
    source_rows = [block["per_horizon"][1] for block in result["per_source"].values()]
    assert all(source_row["mse_real"] == pytest.approx(1.0) for source_row in source_rows)
    assert all(source_row["mse_copy_last"] is None for source_row in source_rows)
    assert all(source_row["skill"] is None for source_row in source_rows)
    assert all(source_row["skill_ci"] is None for source_row in source_rows)
    assert all(
        source_row["uncertainty"]
        == {"status": "unavailable", "reason": "copy-last MSE is non-finite"}
        for source_row in source_rows
    )
    assert "copy-last MSE is non-finite" in report(result)
    json.dumps(result, allow_nan=False)


def test_measure_rejects_an_interval_when_a_rollout_replicate_has_zero_copy_last_mse() -> None:
    predicted = np.ones((4, 1, 1), dtype=np.float32)
    real = np.zeros_like(predicted)
    copy_last = np.array([[0.0], [0.0], [2.0], [2.0]], dtype=np.float32)
    result = measure(
        predicted,
        real,
        copy_last,
        np.array([0, 0, 1, 1], dtype=np.int64),
        horizons=[1],
        n_resamples=20,
        seed=0,
    )

    row = result["per_horizon"][1]
    assert row["skill"] == pytest.approx(0.5)
    assert row["skill_ci"] is None
    assert row["uncertainty"] == {
        "status": "unavailable",
        "reason": "a clustered bootstrap replicate has undefined copy-last MSE",
    }
    json.dumps(result, allow_nan=False)
