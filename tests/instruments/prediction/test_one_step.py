"""Known-answer tests for `prediction/one_step`.

`measure(real, copy_last, transition_episodes, *, n_resamples, confidence, seed) ->
{"mse_pred", "mse_copy_last", "skill", "skill_ci", "n_transitions", "n_episodes"}` is fed the
`transitions` artifact's own `real`/`copy_last`/`transition_episodes` arrays, produced on the
synthetic fixture with the `perfect` and `copy` model presets -- spec.md's own scenario
language ("the fixture transitions of the `perfect` and `copy` presets"), the same presets
`tests/core/test_transitions.py` (task 2.1) already pins the producer's own known answers
against (`real` below 1e-6 for `perfect`, `real` equal to `copy_last` bitwise for `copy`). At
this file's fixed `_LIMIT`/`_SEED`/`_PLACEBO_SEED` (matching `test_transitions.py`'s own), the
produced `real` is bitwise zero for `perfect` (not merely below 1e-6 on this particular
fixture slice) and bitwise equal to `copy_last` for `copy`, so `skill` comes out exactly 1 and
exactly 0 respectively -- spec.md's "skill is 1 for `perfect` and 0 for `copy`" holds without
a tolerance.

`measure` still raises `NotImplementedError` (task 1.2's skeleton); this file is task 3.1's
red phase, made green by task 3.2.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.transitions import produce_transitions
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
from worldmodel_dx.instruments.prediction.one_step.measure import measure
from worldmodel_dx.instruments.prediction.one_step.report import report
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
# Same fixture geometry `tests/core/test_transitions.py` uses (task 2.1): `_LIMIT` truncates
# the test split's window pool, `_SEED`/`_PLACEBO_SEED` fix which windows and which placebo
# draws the producer picks -- reused here so the known answers (module docstring) hold.
_LIMIT = 12
_SEED = 0
_PLACEBO_SEED = 0


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (same pattern as `tests/core/
    test_transitions.py::_composition`: two sources make the seam real, but an instrument
    test only needs one)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-one-step-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _transitions(dataset: SyntheticDataset, tmp_path, preset: str) -> Artifact:
    """The `transitions` artifact of `preset` over `dataset`'s test split, at this file's
    fixed `_LIMIT`/`_SEED`/`_PLACEBO_SEED` (module docstring)."""
    combined, spec = _composition(dataset)
    model = SyntheticModelAdapter(SyntheticModel.from_preset(preset, dataset.config, seed=0))
    store = ArtifactStore(tmp_path)
    return produce_transitions(
        store=store,
        model=model,
        model_identity={"preset": preset, "seed": 0},
        dataset=combined,
        spec=spec,
        split="test",
        limit=_LIMIT,
        seed=_SEED,
        placebo_seed=_PLACEBO_SEED,
        device=_DEVICE,
    )


def test_measure_reports_skill_one_for_the_perfect_preset(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "One-step instrument", "Known answers": "skill is 1 for `perfect`" -- exact,
    since `real` is bitwise zero on this fixture slice (module docstring)."""
    artifact = _transitions(synthetic_dataset, tmp_path, "perfect")

    result = measure(
        artifact.arrays["real"],
        artifact.arrays["copy_last"],
        artifact.arrays["transition_episodes"],
        n_resamples=200,
        confidence=0.95,
        seed=0,
    )

    assert result["mse_pred"] == pytest.approx(0.0, abs=1e-9)
    assert result["mse_copy_last"] > 0.0  # otherwise the ratio below is 0/0, not the claim
    assert result["skill"] == pytest.approx(1.0)
    assert result["n_transitions"] == len(artifact.arrays["real"])


def test_measure_reports_skill_zero_with_interval_containing_zero_for_the_copy_preset(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "One-step instrument", "Known answers": "0 for `copy`, and the interval of
    `copy` contains 0" -- `real` equals `copy_last` bitwise (`test_transitions.py`'s own known
    answer for the `copy` preset), so every resampled subset's skill is exactly 0 too: the
    interval degenerates to `(0.0, 0.0)`, which still contains 0."""
    artifact = _transitions(synthetic_dataset, tmp_path, "copy")

    result = measure(
        artifact.arrays["real"],
        artifact.arrays["copy_last"],
        artifact.arrays["transition_episodes"],
        n_resamples=200,
        confidence=0.95,
        seed=0,
    )

    assert result["mse_pred"] == pytest.approx(result["mse_copy_last"])
    assert result["skill"] == pytest.approx(0.0)
    low, high = result["skill_ci"]
    assert low <= 0.0 <= high


def test_measure_partitions_sources_and_fails_closed_without_valid_episode_clusters() -> None:
    """Source-local estimates keep the pooled block, while missing or insufficient episode
    identities never become an independent-row confidence interval."""
    real = np.array([1.0, 1.0, 3.0, 3.0])
    copy_last = np.array([2.0, 2.0, 6.0, 6.0])
    episodes = np.array([10, 11, 20, 21], dtype=np.int64)
    source_labels = ["A", "A", "B", "B"]
    params = {"source_labels_by_alias": {"transitions": {"transition_episodes": source_labels}}}

    result = measure(real, copy_last, episodes, params=params, n_resamples=20, seed=0)

    assert result["skill"] == pytest.approx(0.5)
    assert set(result["per_source"]) == {"A", "B"}
    assert result["per_source"]["A"]["mse_pred"] == pytest.approx(1.0)
    assert result["per_source"]["B"]["mse_pred"] == pytest.approx(3.0)
    assert result["per_source"]["A"]["skill_ci"] is not None
    assert "pooled" in report(result)
    assert "A" in report(result)

    missing = measure(real, copy_last, None, n_resamples=20, seed=0)
    assert missing["skill_ci"] is None
    assert missing["uncertainty"] == {
        "status": "unavailable",
        "reason": "episode identities are unavailable",
    }

    one_cluster = measure(real, copy_last, np.zeros(len(real), dtype=np.int64))
    assert one_cluster["skill_ci"] is None
    assert one_cluster["uncertainty"]["reason"] == "fewer than two unique episode clusters"


@pytest.mark.parametrize(
    "episodes, match",
    [
        (np.array([[0, 1], [2, 3]], dtype=np.int64), "one-dimensional"),
        (np.array([0, np.nan, 2, 3]), "finite"),
        (np.array([0, 1, 2]), "row-aligned"),
    ],
)
def test_measure_rejects_malformed_transition_episode_ids(episodes: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        measure(np.ones(4), np.full(4, 2.0), episodes)


def test_measure_rejects_misaligned_or_non_string_source_labels() -> None:
    base_params = {"source_labels_by_alias": {"transitions": {"transition_episodes": ["A"]}}}
    with pytest.raises(ValueError, match="row-aligned"):
        measure(np.ones(2), np.full(2, 2.0), np.array([0, 1]), params=base_params)

    bad_type = {"source_labels_by_alias": {"transitions": {"transition_episodes": ["A", 2]}}}
    with pytest.raises(ValueError, match="nonempty strings"):
        measure(np.ones(2), np.full(2, 2.0), np.array([0, 1]), params=bad_type)


def test_measure_returns_json_safe_null_skill_for_a_zero_copy_last_baseline() -> None:
    episodes = np.array([0, 1, 2, 3], dtype=np.int64)
    source_labels = ["A", "A", "B", "B"]
    params = {"source_labels_by_alias": {"transitions": {"transition_episodes": source_labels}}}

    result = measure(np.ones(4), np.zeros(4), episodes, params=params, n_resamples=20, seed=0)

    assert result["mse_pred"] == pytest.approx(1.0)
    assert result["mse_copy_last"] == pytest.approx(0.0)
    assert result["skill"] is None
    assert result["skill_ci"] is None
    assert result["uncertainty"] == {
        "status": "unavailable",
        "reason": "copy-last MSE is zero",
    }
    assert all(block["skill"] is None for block in result["per_source"].values())
    assert "copy-last MSE is zero" in report(result)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("copy_last_error", [np.nan, np.inf])
def test_measure_returns_json_safe_null_skill_for_a_nonfinite_copy_last_baseline(
    copy_last_error: float,
) -> None:
    episodes = np.array([0, 1, 2, 3], dtype=np.int64)
    params = {
        "source_labels_by_alias": {"transitions": {"transition_episodes": ["A", "A", "B", "B"]}}
    }

    result = measure(
        np.ones(4),
        np.full(4, copy_last_error),
        episodes,
        params=params,
        n_resamples=20,
        seed=0,
    )

    assert result["mse_pred"] == pytest.approx(1.0)
    assert result["mse_copy_last"] is None
    assert result["skill"] is None
    assert result["skill_ci"] is None
    assert result["uncertainty"] == {
        "status": "unavailable",
        "reason": "copy-last MSE is non-finite",
    }
    assert all(block["mse_pred"] == pytest.approx(1.0) for block in result["per_source"].values())
    assert all(block["mse_copy_last"] is None for block in result["per_source"].values())
    assert all(block["skill"] is None for block in result["per_source"].values())
    assert all(block["skill_ci"] is None for block in result["per_source"].values())
    assert all(
        block["uncertainty"] == {"status": "unavailable", "reason": "copy-last MSE is non-finite"}
        for block in result["per_source"].values()
    )
    assert "copy-last MSE is non-finite" in report(result)
    json.dumps(result, allow_nan=False)


def test_measure_rejects_an_interval_when_a_clustered_replicate_has_zero_copy_last_mse() -> None:
    episodes = np.array([0, 0, 1, 1], dtype=np.int64)
    result = measure(
        np.ones(4),
        np.array([0.0, 0.0, 2.0, 2.0]),
        episodes,
        n_resamples=20,
        seed=0,
    )

    assert result["skill"] == pytest.approx(0.0)
    assert result["skill_ci"] is None
    assert result["uncertainty"] == {
        "status": "unavailable",
        "reason": "a clustered bootstrap replicate has undefined copy-last MSE",
    }
    json.dumps(result, allow_nan=False)
