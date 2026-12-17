"""Runner integration for the three prediction instruments (design "Contracts":
instruments/prediction/{one_step,placebos,rollout_error}/{measure,controls,report}.py;
spec.md "Instruments run through the runner" / scenario "Runner integration"; proposal.md
"What Changes": "Each instrument ships ... an integration run through the runner on the
fixture (ADR-0005)"; tasks.md 4.1).

Every test drives `run_resolved` alone (the pattern `tests/core/test_runner.py` -- the
`generalize-runner-dispatch` change's own integration suite -- already established for
`dummy/latent_norm`), on `model: synthetic:perfect`, `dataset: synthetic`, with `tmp_path` as
`outputs_root`: never a Hydra config or a file on disk. `synthetic:perfect`'s predictor is
exact (`synthetic/model.py`'s own docstring: "'exact': ... the model cannot drift from the
world's own physics by accident"), so the transitions/rollouts artifact's `real` error is
below 1e-6 regardless of which composition produced it (spec.md "One-step instrument",
"Known answers": "real is below 1e-6 everywhere for perfect" is stated as a property of the
preset, not of one particular fixture slice -- `tests/core/test_transitions.py` and
`tests/instruments/prediction/test_{one_step,rollout_error}.py` already pin the same fact on
their own hand-built one-source composition; `resolve_data("synthetic")`'s fixed composition
(`resolve.py`, 64 episodes, `num_steps=4`, `frameskip=1`) is a different composition of the
same underlying, exact predictor, so the same near-zero bound holds here too).

`registry.discover()` only finds an instrument directory that carries a `requires.yaml`
(`registry.py`'s own docstring); none of `instruments/prediction/{one_step,placebos,
rollout_error}/` has one yet (task 1.2's skeleton deliberately withheld it -- "no
requires.yaml until 4.2: the registry imports measure from every directory that has one, so
a placeholder breaks discover() for the whole tree"). Every test in this file therefore fails
today with `run_instrument`'s own `ValueError(f"unknown instrument: {spec.instrument!r}")`,
raised before `resolve_model`/`resolve_data` ever runs (task 4.1's red phase, `run.py`'s own
dispatch order) -- not an import failure, since `worldmodel_dx.core.runner.run` and
`.schema` are already implemented (`generalize-runner-dispatch`, merged ahead of this
change). Task 4.2 adds the three `requires.yaml` (design "Contracts": `artifacts:
{transitions: {}}` for `one_step`/`placebos`, `artifacts: {rollouts: {max_horizon: 5}}` for
`rollout_error`) plus `configs/instrument/*.yaml` (not exercised directly by this file, which
never reads a config file) to make `discover()` find them, after which every assertion below
must hold.

One thing 4.2 must additionally get right, beyond writing `requires.yaml`, for the "and its
control" half of every assertion below to pass: the runner's generic dispatch binds a
control's array parameters by NAME against the artifact's own stored array names (`run.py`'s
`_apply_control`/`_dispatch_kwargs`, design decisions 5-7 of `generalize-runner-dispatch`) --
`one_step.controls.copy_last`'s second parameter and `rollout_error.controls.copy_last`'s
second parameter must be named exactly `copy_last` (the `transitions`/`rollouts` artifact's
own array key), not a descriptive alias of it, or the control's own array plumbing never
receives anything and `_dispatch_kwargs` raises naming the mismatched parameter instead.
`placebos.controls.placebos` already borrows its three parameter names verbatim from the
artifact's own array keys, so it needs no such fix.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.synthetic.data import SyntheticDataset

_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"
_ONE_STEP = "prediction/one_step"
_PLACEBOS = "prediction/placebos"
_ROLLOUT_ERROR = "prediction/rollout_error"
#: Small enough to keep every test in this file fast once task 4.2 wires the instruments up
#: (the same role `tests/core/test_runner.py`'s own `Budget(n_windows=6)` plays for
#: `dummy/latent_norm`) -- large enough that `select_windows` draws windows from more than
#: one episode of the 64-episode synthetic fixture, so the placebo protocol's cross-episode
#: branch is exercised rather than its "fewer than two test episodes" fallback.
_N_WINDOWS = 24


def _instrument_mapping(instrument: str, *, name: str) -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": name,
        "why": f"runner integration and known-answer check of {instrument} on the fixture",
        "instrument": instrument,
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "split": "test",
    }


def _artifact_hash_from_inputs(inputs: tuple[str, ...]) -> str:
    """The single `artifact:<hash>` entry of `inputs` (spec.md "Runner integration": "the
    index names the artifact")."""
    artifact_refs = [entry for entry in inputs if entry.startswith("artifact:")]
    assert len(artifact_refs) == 1, f"expected exactly one artifact: input, got {inputs}"
    return artifact_refs[0].removeprefix("artifact:")


def _run(instrument: str, *, name: str, outputs_root: Path):
    spec = parse_run(_instrument_mapping(instrument, name=name))
    return run_resolved(spec, outputs_root=outputs_root, budget=Budget(n_windows=_N_WINDOWS))


def _two_source_dataset(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """A real two-source composition with stable ids A and B for source-partition tests."""
    sources = []
    for name in ("A", "B"):
        source = SyntheticSource(dataset, dataset_uid=name, name=name)
        manifest = DatasetManifest(
            dataset_id=name,
            content_hash=f"sha256:{name}",
            dataset_uid=name,
            n_episodes=len(source.lengths),
            split_salt="two-source-prediction-salt",
            created="2026-09-20T00:00:00+00:00",
        )
        sources.append(
            LoadedSource(
                source,
                manifest,
                parse_selection("all", manifest.n_episodes, manifest=manifest),
            )
        )
    return CombinedDataset(sources), CompositionSpec(sources=[SourceSpec("A"), SourceSpec("B")])


# ---------------------------------------------------------------------------
# One-step: the transitions artifact, metrics.json and its control, the index line
# (spec.md "Runner integration": "prediction/one_step runs through the runner on
# synthetic:perfect ... the transitions artifact is produced once ... metrics.json holds the
# known answer and its control, and the index names the artifact")
# ---------------------------------------------------------------------------


def test_one_step_runs_through_the_runner_and_reports_the_known_answer(tmp_path: Path) -> None:
    record = _run(_ONE_STEP, name="prediction_one_step_on_synthetic_perfect", outputs_root=tmp_path)

    assert record.kind == RunKind.INSTRUMENT
    artifact_hash = _artifact_hash_from_inputs(record.inputs)

    store = ArtifactStore(tmp_path)
    artifact = store.get(artifact_hash)
    assert artifact is not None
    assert set(artifact.arrays) == {
        "real",
        "action_shuffle",
        "target_shuffle",
        "copy_last",
        "transition_episodes",
    }

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    result = metrics[_ONE_STEP]
    # spec.md "One-step instrument", "Known answers": "skill is 1 for perfect".
    assert result["mse_pred"] < 1e-6
    assert result["skill"] == pytest.approx(1.0, abs=1e-6)

    # "metrics.json holds the known answer and its control": the copy_last control
    # substitutes the persistence anchor for both arms of the (real, copy_last) pair, so
    # re-running measure on it reports skill 0 by construction (design "Contracts":
    # instruments/prediction/one_step/controls.py's own docstring).
    assert "copy_last" in result["controls"]
    assert result["controls"]["copy_last"]["skill"] == pytest.approx(0.0, abs=1e-9)

    # "the index names the artifact"
    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert indexed.inputs == record.inputs
    assert f"artifact:{artifact_hash}" in indexed.inputs


# ---------------------------------------------------------------------------
# The transitions artifact is produced once for one_step and placebos
# (tasks.md 4.1: "the transitions artifact is produced once for one_step and placebos")
# ---------------------------------------------------------------------------


def test_transitions_artifact_is_produced_once_for_one_step_and_placebos(tmp_path: Path) -> None:
    one_step_record = _run(_ONE_STEP, name="one_step_first", outputs_root=tmp_path)
    placebos_record = _run(_PLACEBOS, name="placebos_second", outputs_root=tmp_path)

    one_step_hash = _artifact_hash_from_inputs(one_step_record.inputs)
    placebos_hash = _artifact_hash_from_inputs(placebos_record.inputs)
    # Same model, dataset, split, seed and (by requires.yaml, task 4.2) the same
    # placebo_seed: the transitions artifact's content hash matches, so the store reuses it
    # instead of producing a second copy (the same pattern `tests/core/test_runner.py::
    # test_instrument_run_end_to_end_...`'s "a second run reuses the artifact without
    # producing" pins for `latents`).
    assert placebos_hash == one_step_hash
    assert len(list((tmp_path / "artifacts").iterdir())) == 1

    metrics = load_metrics(placebos_record.run_id, outputs_root=tmp_path)[_PLACEBOS]
    # spec.md "Placebos instrument" reports the four error vectors' summaries; `real`'s own
    # mean is unaffected by the placebo protocol and stays below 1e-6 for the perfect preset,
    # the same known answer `one_step.mse_pred` above pins on the identical artifact.
    assert metrics["real"]["mean"] < 1e-6

    # "and its control": `placebos` names the three placebo vectors verbatim (design
    # "Contracts": instruments/prediction/placebos/controls.py's own docstring: "there is
    # nothing left to transform"), so re-running measure on the substituted (= unchanged)
    # arrays reproduces exactly the same summary, keyed by the control's own name.
    assert "placebos" in metrics["controls"]
    unsubstituted = {key: value for key, value in metrics.items() if key != "controls"}
    assert metrics["controls"]["placebos"] == unsubstituted


# ---------------------------------------------------------------------------
# Rollout error: the rollouts artifact, metrics.json and its control, the index line
# ---------------------------------------------------------------------------


def test_rollout_error_runs_through_the_runner_and_reports_the_known_answer(tmp_path: Path) -> None:
    record = _run(
        _ROLLOUT_ERROR, name="prediction_rollout_error_on_synthetic_perfect", outputs_root=tmp_path
    )

    assert record.kind == RunKind.INSTRUMENT
    artifact_hash = _artifact_hash_from_inputs(record.inputs)

    store = ArtifactStore(tmp_path)
    artifact = store.get(artifact_hash)
    assert artifact is not None
    assert set(artifact.arrays) == {
        "predicted",
        "real",
        "copy_last",
        "window_episodes",
        "window_indices",
    }

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    result = metrics[_ROLLOUT_ERROR]
    per_horizon = result["per_horizon"]
    assert per_horizon  # at least one horizon fits on this fixture's window length
    # `metrics.json` round-trips through JSON, so the per_horizon keys this file reads back
    # are strings even though `measure`'s own return uses int keys (design "Contracts":
    # instruments/prediction/rollout_error/measure.py).
    first_horizon_key = min(per_horizon, key=int)
    first_horizon = per_horizon[first_horizon_key]
    # spec.md "Rollout error instrument", "Perfect rollout": "mse_real is below 1e-6 and
    # skill is 1 at every horizon" for the perfect preset.
    assert first_horizon["mse_real"] < 1e-6
    assert first_horizon["skill"] == pytest.approx(1.0, abs=1e-6)

    # "and its control": the copy_last control substitutes the persistence anchor for the
    # rollout's own prediction at every horizon, reporting skill 0 by construction (design
    # "Contracts": instruments/prediction/rollout_error/controls.py's own docstring).
    assert "copy_last" in result["controls"]
    control_per_horizon = result["controls"]["copy_last"]["per_horizon"]
    control_first_horizon = control_per_horizon[min(control_per_horizon, key=int)]
    assert control_first_horizon["skill"] == pytest.approx(0.0, abs=1e-9)

    # "the index names the artifact"
    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert indexed.inputs == record.inputs
    assert f"artifact:{artifact_hash}" in indexed.inputs


@pytest.mark.parametrize("instrument", (_ONE_STEP, _PLACEBOS, _ROLLOUT_ERROR))
def test_prediction_runner_maps_each_artifact_alias_to_two_source_partitions(
    instrument: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_dataset: SyntheticDataset,
) -> None:
    """The runner resolves alias-local episode identities into source labels for every
    prediction family, so source calculations do not borrow labels from another artifact."""
    combined, composition = _two_source_dataset(synthetic_dataset)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.run.resolve_data",
        lambda _reference, **_kwargs: (combined, composition),
    )
    spec = parse_run(_instrument_mapping(instrument, name=f"two_source_{instrument}"))

    record = run_resolved(spec, outputs_root=tmp_path, budget=Budget(n_windows=32))

    result = load_metrics(record.run_id, outputs_root=tmp_path)[instrument]
    assert set(result["per_source"]) == {"A", "B"}
    if instrument == _ROLLOUT_ERROR:
        assert all("per_horizon" in source for source in result["per_source"].values())
    else:
        assert all("per_source" not in source for source in result["per_source"].values())


@pytest.mark.parametrize("instrument", (_ONE_STEP, _PLACEBOS, _ROLLOUT_ERROR))
def test_prediction_runner_metrics_are_strict_json_serializable(
    instrument: str, tmp_path: Path
) -> None:
    record = _run(instrument, name=f"strict_json_{instrument}", outputs_root=tmp_path)

    json.dumps(load_metrics(record.run_id, outputs_root=tmp_path)[instrument], allow_nan=False)
