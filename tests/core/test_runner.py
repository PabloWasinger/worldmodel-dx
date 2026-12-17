"""Integration tests for runner resolution and execution.

Tests use synthetic model and dataset fixtures through the public `run_resolved` entry
point, with temporary output roots. Study tests exercise resolved suite YAMLs and actual
native artifact and metric production.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml

import worldmodel_dx.core.artifacts.plans.producer as plans_producer
import worldmodel_dx.core.runner.resolve as resolve_module
import worldmodel_dx.core.runner.run as run_module
from worldmodel_dx.core.artifacts.identity import artifact_id
from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.goals import GoalSelectionResult, GoalWindow
from worldmodel_dx.core.artifacts.plans.producer import produce_plans
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.model.families.lewm.adapter import LewmModel
from worldmodel_dx.core.runner.resolve import (
    _build_plans_kwargs,
    labels_available,
    producer_for,
    resolve_artifacts,
    resolve_data,
    resolve_model,
)
from worldmodel_dx.core.runner.run import (
    _with_plans_entry_params,
    load_metrics,
    run_resolved,
)
from worldmodel_dx.core.runner.schema import Budget, parse_run
from worldmodel_dx.core.runs.index import append_to_index, find_run, make_run_dir, query_runs
from worldmodel_dx.core.runs.legacy import import_legacy_run
from worldmodel_dx.core.runs.records import RunKind, RunRecord

_MODEL_REF = "synthetic:perfect"
_SECOND_MODEL_REF = "synthetic:noisy"
_DATA_REF = "synthetic"
_INSTRUMENT = "dummy/latent_norm"
_CONTROL_NAME = "shuffled_dims"

#: `random:0@backbone:vit_tiny` (tasks.md 4.2): `configs/backbone/vit_tiny.yaml` declares no
#: weights, so only the random-encoder reference resolves (spec.md "No weights to load").
_BACKBONE_MODEL_REF = "random:0@backbone:vit_tiny"


# ---------------------------------------------------------------------------
# Producer discovery, artifact aliasing and labels
# (spec.md "Producer discovery" / "Labels from the dataset"; design decisions 1-3, 8;
# tasks.md 2.1 -- `producer_for` and `labels_available` do not exist in resolve.py yet, so
# this whole module fails to collect until task 2.2 adds them)
# ---------------------------------------------------------------------------


def test_producer_for_latents_is_produce_latents() -> None:
    assert producer_for("latents") is produce_latents


def test_producer_for_of_an_unknown_name_raises_naming_module_and_attribute() -> None:
    """design decision 1: 'a missing module or attribute raises naming both' -- the message
    must name the module `producer_for` looked for (`worldmodel_dx.core.artifacts.<name>`)
    and the attribute it expected (`produce_<name>`), whichever of the two is actually
    missing."""
    unknown_name = "not_a_real_producer_xyz"

    with pytest.raises(ValueError) as excinfo:
        producer_for(unknown_name)

    message = str(excinfo.value)
    assert f"worldmodel_dx.core.artifacts.{unknown_name}" in message
    assert f"produce_{unknown_name}" in message


def test_resolve_artifacts_with_two_aliases_of_one_producer_yields_two_artifacts_keyed_by_alias(
    tmp_path: Path,
) -> None:
    """spec.md 'Two aliases of one producer': `train: {artifact: latents, split: train}`
    and `test: {artifact: latents}` produce two `latents` artifacts, keyed by their alias --
    `train`'s own `split` overrides the call's default split (`test`'s bare entry falls back
    to it). Different splits select different windows, so the two artifacts' hashes differ
    (`identity.py` hashes `split` into `inputs`)."""
    store = ArtifactStore(tmp_path)
    model, model_identity, _action_scaler = resolve_model(_MODEL_REF, outputs_root=tmp_path)
    dataset, composition_spec = resolve_data(_DATA_REF)
    budget = Budget(n_windows=6)

    requires = {
        "train": {"artifact": "latents", "split": "train"},
        "test": {"artifact": "latents"},
    }

    artifacts = resolve_artifacts(
        requires,
        store=store,
        model=model,
        identity=model_identity,
        dataset=dataset,
        spec=composition_spec,
        budget=budget,
        split="test",
        seed=0,
        device=None,
    )

    assert set(artifacts) == {"train", "test"}
    assert isinstance(artifacts["train"], Artifact)
    assert isinstance(artifacts["test"], Artifact)
    assert "latents" in artifacts["train"].arrays
    assert "latents" in artifacts["test"].arrays
    assert artifacts["train"].hash != artifacts["test"].hash


def test_resolve_artifacts_narrower_producer_signature_receives_only_what_it_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """design decision 3: a producer receives the common arguments (`store, model,
    model_identity, dataset, spec, split, limit, seed, device`) its OWN signature accepts,
    matched by `inspect.signature` -- a producer declaring only `store` and `dataset` must
    never see any of the rest, even though `resolve_artifacts` has all of them to offer.
    Declared here as a module at `worldmodel_dx.core.artifacts.narrow_producer` -- the same
    discovery path `producer_for` uses for a real producer (decision 1) -- injected through
    `sys.modules` so no file is written under `core/artifacts/` (not one of this change's
    protected-surface paths)."""
    captured: dict[str, Any] = {}

    def produce_narrow_producer(store: ArtifactStore, dataset: Any) -> Artifact:
        captured["kwargs"] = {"store": store, "dataset": dataset}
        return Artifact(
            hash="narrow-producer-hash",
            arrays={"narrow": np.zeros(1, dtype=np.float32)},
            meta={},
            path=tmp_path,
        )

    from worldmodel_dx.core.artifacts.output_schema import OutputSchema

    produce_narrow_producer.output_schema = lambda **kwargs: OutputSchema.from_names(("narrow",))

    module_name = "worldmodel_dx.core.artifacts.narrow_producer"
    fake_module = ModuleType(module_name)
    fake_module.produce_narrow_producer = produce_narrow_producer
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    store = ArtifactStore(tmp_path)
    dataset_sentinel = object()

    artifacts = resolve_artifacts(
        {"narrow": {"artifact": "narrow_producer"}},
        store=store,
        model=object(),
        identity={},
        dataset=dataset_sentinel,
        spec=object(),
        budget=Budget(),
        split="test",
        seed=0,
        device=None,
    )

    assert artifacts["narrow"].hash == "narrow-producer-hash"
    assert set(captured["kwargs"]) == {"store", "dataset"}
    assert captured["kwargs"]["store"] is store
    assert captured["kwargs"]["dataset"] is dataset_sentinel


def test_resolve_artifacts_producer_unrecognized_entry_parameter_raises_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """design decision 3's sibling to decision 6's 'an unknown [entry parameter] raises':
    an entry's own parameter that the producer's signature does not declare -- a typo
    (`slpit` for `split`) or a stale name after a rename -- must fail loudly, not vanish.
    Silently dropping it would call the producer with its common-args default instead of
    the author's intended value, and hand back a wrongly-parameterized artifact with no
    error at all."""

    def produce_typo_producer(store: ArtifactStore, split: str) -> Artifact:
        raise AssertionError(
            "must not be called: the unrecognized entry parameter should raise first"
        )

    from worldmodel_dx.core.artifacts.output_schema import OutputSchema

    produce_typo_producer.output_schema = lambda **kwargs: OutputSchema.from_names(("unused",))

    module_name = "worldmodel_dx.core.artifacts.typo_producer"
    fake_module = ModuleType(module_name)
    fake_module.produce_typo_producer = produce_typo_producer
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    store = ArtifactStore(tmp_path)

    with pytest.raises(ValueError) as excinfo:
        resolve_artifacts(
            {"typo_producer": {"slpit": "train"}},
            store=store,
            model=object(),
            identity={},
            dataset=object(),
            spec=object(),
            budget=Budget(),
            split="test",
            seed=0,
            device=None,
        )

    message = str(excinfo.value)
    assert "slpit" in message


def test_labels_available_true_on_the_synthetic_dataset() -> None:
    """design decision 8: 'labels_available is true when every source's get_col_data
    ("state") succeeds' -- the synthetic fixture's own `SyntheticSource.get_col_data`
    exposes `state` (`core/data/adapters/synthetic.py`)."""
    dataset, _composition_spec = resolve_data(_DATA_REF)
    assert labels_available(dataset) is True


class _RaisingSourceDataset:
    """A source dataset whose `get_col_data` always raises -- stands in for a source with no
    `state` column (design decision 8: 'false ... on a source whose get_col_data("state")
    raises')."""

    def get_col_data(self, column: str) -> Any:
        raise KeyError(column)


def test_labels_available_false_when_a_source_get_col_data_state_raises() -> None:
    fake_dataset = SimpleNamespace(sources=[SimpleNamespace(dataset=_RaisingSourceDataset())])
    assert labels_available(fake_dataset) is False


# ---------------------------------------------------------------------------
# Resolved-YAML mapping builders (dicts, never Hydra -- design decision 1)
# ---------------------------------------------------------------------------


def _instrument_mapping() -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": "dummy_latent_norm_on_synthetic",
        "why": "known-answer check of the dummy instrument on the fixture",
        "instrument": _INSTRUMENT,
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "split": "test",
    }


def _eval_suite_mapping(*, reused_run_id: str, needs_sim_instrument: str) -> dict[str, Any]:
    """A `kind: suite` mapping with no `hypothesis` key: dispatches to `EvalSuiteRun`
    (`parse_run`'s own docstring). Its instrument list lives in `params["instruments"]`
    (judgment call 3, module docstring): one entry reuses `reused_run_id` through `use:`,
    the other names a simulator-requiring instrument that `mode: logs` must skip. Neither
    entry needs a suite-level `model`/`dataset`: a reused entry loads metrics, a skipped one
    is never resolved (design decision 6, "a mismatch fails before compute" companion)."""
    return {
        "kind": "suite",
        "name": "eval/dummy_pair",
        "why": "exercise use: reuse and a mode: logs skip in one suite run",
        "params": {
            "instruments": [
                {_INSTRUMENT: {"use": f"run:{reused_run_id}"}},
                {needs_sim_instrument: {}},
            ],
        },
    }


def _mismatched_use_suite_mapping(*, reused_run_id: str, wrong_instrument: str) -> dict[str, Any]:
    """A suite whose one entry's `use:` names a run of a DIFFERENT instrument than the entry
    itself declares (design decision 6: "a mismatch fails before compute")."""
    return {
        "kind": "suite",
        "name": "eval/mismatched_use",
        "why": "a use: entry naming the wrong instrument must fail before any compute",
        "params": {
            "instruments": [
                {wrong_instrument: {"use": f"run:{reused_run_id}"}},
            ],
        },
    }


def _interp_suite_mapping() -> dict[str, Any]:
    """Appendix A.1's `equivariance_so2` interp suite (`docs/design/2026-09-07-scope.md`),
    trimmed to `InterpSuiteRun`'s named fields with its instrument names replaced by the one
    dummy instrument this change ships -- the same shape
    `tests/core/test_runner_schema.py::_valid_interp_suite_mapping` pins for parsing, plus a
    top-level `model`/`dataset` so its one instrument entry can actually run (that
    parsing-only fixture omits them on purpose: `RunSpec` leaves them optional). No `split`
    key: `InterpSuiteRun` declares no such field (judgment call 4, module docstring), so
    resolution falls back to the runner's hardcoded `"test"` split instead."""
    return {
        "kind": "suite",
        "name": "interp/equivariance_so2",
        "why": "first hypothesis of the equivariance line; base for forcing it in the loss",
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "hypothesis": (
            "A LeWM trained on canonical PushT acquires approximate SO(2) equivariance in "
            "the encoder, but the predictor's transition does not, and that gap explains "
            "the zero-shot planning failure on rotated scenes."
        ),
        "predictions": {
            "P1": "mean_norm(trained encoder) < 0.5 * mean_norm(random encoder)",
        },
        "instruments": [
            {_INSTRUMENT: {"controls": ["shuffled_dims"]}},
        ],
        "external_criterion": _INSTRUMENT,
        "verdict": {
            "confirmed": "P1 holds in at least 2 of 3 seeds",
            "refuted": "P1 fails: no equivariance beyond the random encoder",
        },
        "promotion_candidates": [f"{_INSTRUMENT}.mean_norm@source=synthetic"],
    }


def _study_mapping() -> dict[str, Any]:
    return {
        "kind": "study",
        "name": "dummy_preset_sweep",
        "why": "compare two synthetic presets on the dummy eval suite",
        "dataset": _DATA_REF,
        "models": [_MODEL_REF, _SECOND_MODEL_REF],
        "envs": ["synthetic"],
        "seeds": [0],
        "suites": [str(Path("configs/suite/dummy_eval.yaml").resolve())],
    }


# ---------------------------------------------------------------------------
# Instrument directories declared on the fly, under a temporary instruments root
# (task 4.1: "a second dummy instrument declared in the test through a temporary
# instruments root")
# ---------------------------------------------------------------------------


def _write_spy_instrument(root: Path, family: str, name: str, *, capture_path: Path) -> None:
    """A self-contained instrument at `root/family/name/` whose `measure` writes the
    `params` dict it receives to `capture_path` as JSON before returning a trivial metrics
    dict -- lets a test see exactly what task 4.2's `run_instrument` hands to `measure`
    (design decision 2: "instruments never see the budget"; decision 8: "measure receives
    arrays plus ... the source labels"). `descriptive: true` so no `controls.py` is needed."""
    instrument_dir = root / family / name
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(
        "artifacts:\n  latents: {}\nmodel_methods: []\nlabels: false\nsimulator: false\n"
        "cost: 1\ndescriptive: true\n"
    )
    (instrument_dir / "measure.py").write_text(
        "from __future__ import annotations\n"
        "import json\n"
        "from pathlib import Path\n\n"
        f"_CAPTURE_PATH = Path({str(capture_path)!r})\n\n"
        "def measure(latents, *, params=None):\n"
        "    _CAPTURE_PATH.write_text(json.dumps(dict(params or {})))\n"
        "    return {'mean_norm': 0.0, 'per_source': {}}\n"
    )
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")


def _write_needs_simulator_instrument(root: Path, name: str, *, marker_path: Path) -> str:
    """A self-contained `dummy/<name>` instrument requiring a simulator, whose `measure`
    writes `marker_path` if it is ever actually called -- a suite that genuinely skips it
    (instead of quietly running it and discarding the result) must never create this file.
    Returns the instrument's `"<family>/<name>"` key."""
    instrument_dir = root / "dummy" / name
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(
        "artifacts:\n  latents: {}\nmodel_methods: []\nlabels: false\nsimulator: true\n"
        "cost: 1\ndescriptive: true\n"
    )
    (instrument_dir / "measure.py").write_text(
        "from __future__ import annotations\n"
        "from pathlib import Path\n\n"
        f"_MARKER = Path({str(marker_path)!r})\n\n"
        "def measure(latents, *, params=None):\n"
        "    _MARKER.write_text('called')\n"
        "    return {'mean_norm': 0.0, 'per_source': {}}\n"
    )
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return f"dummy/{name}"


def _write_probe_instrument(
    root: Path,
    family: str,
    name: str,
    *,
    artifacts_yaml: str,
    measure_source: str,
    controls_source: str | None = None,
    control_results_yaml: str = "",
    labels: bool = False,
) -> str:
    """A self-contained `<family>/<name>` instrument at `root`, its own `measure.py` and
    optional `controls.py` written verbatim from the given sources (task 3.1's "spy
    instruments under a temporary root") -- unlike `_write_spy_instrument`, `artifacts_yaml`
    and `measure_source` are caller-supplied, so a test can declare exactly the aliases,
    `measure` signature and controls its scenario needs. `descriptive: true` exactly when no
    `controls_source` is given, so `discover` never rejects it for lacking a control. Returns the
    instrument's `"<family>/<name>"` key."""
    instrument_dir = root / family / name
    instrument_dir.mkdir(parents=True)
    descriptive = controls_source is None
    (instrument_dir / "requires.yaml").write_text(
        f"artifacts:\n{artifacts_yaml}"
        f"model_methods: []\nlabels: {'true' if labels else 'false'}\nsimulator: false\n"
        f"cost: 1\ndescriptive: {'true' if descriptive else 'false'}\n"
        f"{control_results_yaml}"
    )
    (instrument_dir / "measure.py").write_text(measure_source)
    if controls_source is not None:
        (instrument_dir / "controls.py").write_text(controls_source)
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return f"{family}/{name}"


def _artifact_hash_from_inputs(inputs: tuple[str, ...]) -> str:
    """The single `artifact:<hash>` entry of `inputs` (spec.md "Instrument run end to end":
    "the index line names artifact:<hash> in inputs")."""
    artifact_refs = [entry for entry in inputs if entry.startswith("artifact:")]
    assert len(artifact_refs) == 1, f"expected exactly one artifact: input, got {inputs}"
    return artifact_refs[0].removeprefix("artifact:")


# ---------------------------------------------------------------------------
# Instrument run end to end, and reuse on a second run
# (spec.md "Instrument run end to end" / scenario "Dummy instrument on the fixture")
# ---------------------------------------------------------------------------


def test_instrument_run_end_to_end_produces_artifact_metrics_config_and_provenance(
    tmp_path: Path,
) -> None:
    spec = parse_run(_instrument_mapping())

    record = run_resolved(spec, outputs_root=tmp_path)

    assert record.kind == RunKind.INSTRUMENT
    artifact_hash = _artifact_hash_from_inputs(record.inputs)

    # "one latents artifact exists in the store"
    store = ArtifactStore(tmp_path)
    artifact = store.get(artifact_hash)
    assert artifact is not None
    assert "latents" in artifact.arrays

    # "the run directory holds the resolved config.yaml and provenance.json"
    run_dir = Path(record.run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["kind"] == "instrument"
    assert config["instrument"] == _INSTRUMENT
    assert config["why"] == spec.why

    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert "seed" in provenance
    assert "command" in provenance

    # "metrics.json holds the known answer and its control" (judgment call 2, module
    # docstring): the shuffled-dims control leaves the L2 norm the mean_norm reports
    # unchanged (tests/instruments/test_dummy_latent_norm.py pins this for measure()
    # itself), regardless of what value the fixture's own encoder happens to produce.
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    instrument_metrics = metrics[_INSTRUMENT]
    assert "mean_norm" in instrument_metrics
    assert instrument_metrics["controls"][_CONTROL_NAME]["mean_norm"] == pytest.approx(
        instrument_metrics["mean_norm"]
    )

    # "the index line names artifact:<hash> in inputs"
    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert indexed.inputs == record.inputs
    assert f"artifact:{artifact_hash}" in indexed.inputs

    # "a second run reuses the artifact without producing"
    second_record = run_resolved(parse_run(_instrument_mapping()), outputs_root=tmp_path)
    assert second_record.run_id != record.run_id
    second_hash = _artifact_hash_from_inputs(second_record.inputs)
    assert second_hash == artifact_hash
    assert len(list((tmp_path / "artifacts").iterdir())) == 1


def test_view_entry_param_reaches_the_latents_producer_and_the_artifact_carries_it(
    tmp_path: Path,
) -> None:
    """`add-input-views` tasks.md 4.1: a run's own top-level `view` reaches the `latents`
    alias through `run.py::_with_plans_entry_params`'s own `with_view_entry_params`
    projection (design decision 8), so the produced artifact's metadata records the
    canonical view and its `slot_frames` (design decisions 4, 9) -- the same fixture and
    instrument `test_instrument_run_end_to_end_produces_artifact_metrics_config_and_provenance`
    uses, with `view: {transform: diff}` added."""
    mapping = _instrument_mapping()
    mapping["params"] = {"view": {"transform": "diff"}}
    spec = parse_run(mapping)

    record = run_resolved(spec, outputs_root=tmp_path)

    artifact_hash = _artifact_hash_from_inputs(record.inputs)
    store = ArtifactStore(tmp_path)
    artifact = store.get(artifact_hash)
    assert artifact is not None
    assert artifact.meta.get("view") == {"transform": "diff", "mode": "per_frame"}
    slot_frames = artifact.meta.get("slot_frames")
    assert slot_frames is not None
    assert list(slot_frames) == list(range(1, artifact.arrays["latents"].shape[1] + 1))

    # A default-view run of the same instrument gives a different artifact (design decision
    # 9: "two different views give different ids").
    default_record = run_resolved(parse_run(_instrument_mapping()), outputs_root=tmp_path)
    default_hash = _artifact_hash_from_inputs(default_record.inputs)
    assert default_hash != artifact_hash


# ---------------------------------------------------------------------------
# A backbone declares only Encodes and Hookable; its reference is recorded among run
# inputs (backbone-adapter spec.md "Backbones declare only what they implement" /
# "Encode-stage instruments run on a backbone end to end"; tasks.md 4.2)
# ---------------------------------------------------------------------------


def test_predicts_instrument_on_a_backbone_skips_before_producing_any_artifact(
    tmp_path: Path,
) -> None:
    """spec.md "Backbones declare only what they implement", scenario "Prediction on a
    backbone": `prediction/one_step` needs `Predicts`, which `BackboneAdapter` never
    declares (design decision 1), so the run names the missing capability and the store
    gains no artifact -- never a `transitions` artifact produced before the check runs."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "one_step_on_backbone",
            "why": "a Predicts instrument must not touch the store on a backbone",
            "instrument": "prediction/one_step",
            "model": _BACKBONE_MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    skip_reason = metrics["prediction/one_step"]["skipped"]
    assert "Predicts" in skip_reason
    artifacts_dir = tmp_path / "artifacts"
    assert not artifacts_dir.exists() or not any(artifacts_dir.iterdir())
    assert not any(entry.startswith("artifact:") for entry in record.inputs)


def test_instrument_run_on_a_backbone_records_its_reference_among_inputs(
    tmp_path: Path,
) -> None:
    """spec.md "Encode-stage instruments run on a backbone end to end": an instrument
    `BackboneAdapter` satisfies (`dummy/latent_norm`, needing neither `Predicts` nor
    labels) succeeds, and the run's index record lists the backbone reference among its
    inputs -- the same place a `run:` model reference is recorded."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "latent_norm_on_backbone",
            "why": "a backbone reference must be recorded among the run's inputs",
            "instrument": _INSTRUMENT,
            "model": _BACKBONE_MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)

    assert _BACKBONE_MODEL_REF in record.inputs
    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert _BACKBONE_MODEL_REF in indexed.inputs


# ---------------------------------------------------------------------------
# Budget limits the artifact; the instrument receives no budget field
# (spec.md "Single budget" / scenario "Budget limits the artifact")
# ---------------------------------------------------------------------------


def test_budget_n_windows_limits_the_artifact_and_the_instrument_receives_no_budget_field(
    tmp_path: Path,
) -> None:
    instruments_root = tmp_path / "extra_instruments"
    capture_path = tmp_path / "spy_params.json"
    _write_spy_instrument(instruments_root, "dummy", "spy", capture_path=capture_path)

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "spy_on_synthetic",
            "why": "the budget must limit the produced artifact, never reach the instrument",
            "instrument": "dummy/spy",
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )
    budget = Budget(n_windows=1)

    record = run_resolved(
        spec, outputs_root=tmp_path, instruments_root=instruments_root, budget=budget
    )

    artifact_hash = _artifact_hash_from_inputs(record.inputs)
    store = ArtifactStore(tmp_path)
    artifact = store.get(artifact_hash)
    assert artifact is not None
    assert len(artifact.arrays["window_indices"]) == budget.n_windows

    # The instrument receives source metadata plus runner-owned provenance, never budget knobs.
    captured = json.loads(capture_path.read_text())
    legacy_keys = {"source_labels", "source_labels_by_alias", "episode_sources", "meta"}
    runner_evidence_keys = {"artifact_refs", "consumer_run_id"}
    assert set(captured) == legacy_keys | runner_evidence_keys
    assert not {"budget", "n_windows", "horizons", "seeds"} & set(captured)
    assert len(captured["source_labels"]) == budget.n_windows
    assert captured["artifact_refs"] == {"latents": f"artifact:{artifact_hash}"}
    assert captured["consumer_run_id"] == record.run_id


def test_yaml_budget_is_overridden_only_by_explicit_api_values_and_is_recorded(
    tmp_path: Path,
) -> None:
    mapping = _instrument_mapping()
    mapping.update(
        {
            "mode": "logs",
            "budget": {
                "n_windows": 2,
                "n_episodes": 3,
                "horizons": [1, 4],
                "seeds": 2,
            },
        }
    )
    spec = parse_run(mapping)

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        mode="sim",
        budget=Budget(n_windows=1, n_episodes=1, horizons=[1, 2], seeds=1),
    )
    config = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())

    assert config["mode"] == "sim"
    assert config["budget"] == {
        "n_windows": 1,
        "n_episodes": 1,
        "horizons": [1, 2],
        "seeds": 1,
    }
    assert config["execution"]["requested"] == {
        "mode": "sim",
        "budget": {
            "n_windows": 1,
            "n_episodes": 1,
            "horizons": [1, 2],
            "seeds": 1,
        },
    }
    assert config["execution"]["yaml"] == {
        "mode": "logs",
        "budget": {
            "n_windows": 2,
            "n_episodes": 3,
            "horizons": [1, 4],
            "seeds": 2,
        },
    }
    assert config["execution"]["effective"]["budget"]["n_windows"] == 1
    assert config["execution"]["realized"]["artifacts"]["latents"]["rows"] == 1


def test_api_mode_override_is_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        run_resolved(parse_run(_instrument_mapping()), outputs_root=tmp_path, mode="invalid")  # type: ignore[arg-type]


def test_producer_receives_all_effective_budget_ceilings_and_cannot_exceed_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def produce_budget_probe(
        store: ArtifactStore,
        *,
        limit: int,
        max_horizon: int,
        n_episodes: int,
    ) -> Artifact:
        captured.update({"limit": limit, "max_horizon": max_horizon, "n_episodes": n_episodes})
        return Artifact(
            hash="budget-probe",
            arrays={"budget": np.zeros(1, dtype=np.float32)},
            meta={},
            path=tmp_path,
        )

    from worldmodel_dx.core.artifacts.output_schema import OutputSchema

    produce_budget_probe.output_schema = lambda **kwargs: OutputSchema.from_names(("budget",))

    module_name = "worldmodel_dx.core.artifacts.budget_probe"
    fake_module = ModuleType(module_name)
    fake_module.produce_budget_probe = produce_budget_probe
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    store = ArtifactStore(tmp_path)
    dataset = object()
    spec = object()
    budget = Budget(n_windows=3, n_episodes=2, horizons=[1, 4], seeds=1)
    resolve_artifacts(
        {"probe": {"artifact": "budget_probe"}},
        store=store,
        model=object(),
        identity={},
        dataset=dataset,
        spec=spec,
        budget=budget,
        split="test",
        seed=0,
    )

    assert captured == {"limit": 3, "max_horizon": 4, "n_episodes": 2}

    with pytest.raises(ValueError, match="n_windows"):
        resolve_artifacts(
            {"probe": {"artifact": "budget_probe", "limit": 4}},
            store=store,
            model=object(),
            identity={},
            dataset=dataset,
            spec=spec,
            budget=budget,
            split="test",
            seed=0,
        )


def test_split_limited_producer_is_budgeted_and_rejected_before_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[tuple[int | None, int | None]] = []

    def produce_split(
        store: ArtifactStore,
        *,
        train_limit: int | None,
        test_limit: int | None,
    ) -> Artifact:
        captured.append((train_limit, test_limit))
        return Artifact(
            hash=f"split-probe-{len(captured)}",
            arrays={"split": np.zeros(1, dtype=np.float32)},
            meta={},
            path=tmp_path,
        )

    from worldmodel_dx.core.artifacts.output_schema import OutputSchema

    produce_split.output_schema = lambda **kwargs: OutputSchema.from_names(("split",))

    module_name = "worldmodel_dx.core.artifacts.split_probe"
    fake_module = ModuleType(module_name)
    fake_module.produce_split_probe = produce_split
    monkeypatch.setitem(sys.modules, module_name, fake_module)

    common = {
        "store": ArtifactStore(tmp_path),
        "model": object(),
        "identity": {},
        "dataset": object(),
        "spec": object(),
        "budget": Budget(n_windows=2, n_episodes=4, horizons=[1, 2], seeds=1),
        "split": "test",
        "seed": 0,
    }
    resolve_artifacts({"erase": {"artifact": "split_probe"}}, **common)
    assert captured == [(2, 2)]

    resolve_artifacts(
        {"erase": {"artifact": "split_probe", "train_limit": 1, "test_limit": 1}},
        **common,
    )
    assert captured == [(2, 2), (1, 1)]

    for field, value in (
        ("train_limit", 3),
        ("test_limit", 3),
        ("train_limit", True),
        ("test_limit", 0),
        ("train_limit", -1),
        ("test_limit", 1.5),
        ("train_limit", "2"),
    ):
        with pytest.raises(ValueError, match=field):
            resolve_artifacts({"erase": {"artifact": "split_probe", field: value}}, **common)
    assert captured == [(2, 2), (1, 1)]


def test_plans_alias_derivation_changes_only_declared_control_policy_fields() -> None:
    """Control aliases share the primary contract except mode and selector."""
    primary_contract = {
        "protocol": "v3",
        "mode": "closed_loop",
        "selector": "latent_mse",
        "seed": 12,
        "planner": {"horizon": 5, "num_samples": 8, "cost": "latent_mse"},
        "task": {"episodes": 3, "goal_offset": 7, "eval_budget": 11},
    }
    requirements = {
        "plans": {"mode": "closed_loop"},
        "oracle_plans": {
            "artifact": "plans",
            "mode": "control",
            "selector": "oracle",
        },
        "random_plans": {
            "artifact": "plans",
            "mode": "control",
            "selector": "random",
        },
    }

    projected = _with_plans_entry_params(requirements, {"contract": primary_contract, "stride": 3})

    assert projected["plans"]["contract"] == primary_contract
    assert projected["oracle_plans"]["contract"] == {
        **primary_contract,
        "mode": "control",
        "selector": "oracle",
    }
    assert projected["random_plans"]["contract"] == {
        **primary_contract,
        "mode": "control",
        "selector": "random",
    }
    assert projected["oracle_plans"]["stride"] == projected["random_plans"]["stride"] == 3
    assert primary_contract["mode"] == "closed_loop"
    assert primary_contract["selector"] == "latent_mse"


def test_plans_bridge_caps_selection_and_separates_warm_cache_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The effective contract must bound selection and make smaller reruns distinct."""
    dataset, composition_spec = resolve_data(_DATA_REF)
    contract = EvaluationContract(
        protocol="v3",
        mode="control",
        selector="oracle",
        seed=0,
        planner=PlannerContract(
            horizon=3,
            num_samples=8,
            n_steps=1,
            topk=2,
            var_scale=1.0,
            receding_horizon=1,
            warm_start=False,
            cost="latent_mse",
            open_loop=True,
        ),
        task=TaskContract(
            episodes=8,
            goal_offset=5,
            eval_budget=2,
            min_block_displacement=0.02,
        ),
    )
    contract.validate()
    selected: list[EvaluationContract] = []

    monkeypatch.setattr(
        resolve_module,
        "build_adapter",
        # `_build_plans_kwargs` resets the adapter once, unconditionally, right after
        # building it (task 4.2: `EnvAdapter.set_state` needs a prior `reset()` on a live
        # PushT env before its pymunk bodies exist) -- this fake stands in for every mode,
        # so it needs a no-op `reset` too, not just `action_dim`.
        lambda world_spec, *, render_size, frameskip: SimpleNamespace(
            action_dim=2,
            state_layout=("x", "y"),
            state_kinds=("linear", "linear"),
            env_id="synthetic/PushWorld-v1",
            reset=lambda **kwargs: None,
            oracle_action=lambda state, goal_state: np.zeros(2),
        ),
    )

    def fake_select_goal_windows(
        dataset: Any,
        manifest: Any,
        adapter: Any,
        *,
        contract: EvaluationContract,
        split: str,
        stride: int,
        rng: np.random.Generator,
    ) -> GoalSelectionResult:
        selected.append(contract)
        episode_uids = dataset.episode_uids()
        cohort = [
            uid
            for uid in episode_uids
            if int(uid.rsplit(":", 1)[1]) in set(manifest.episodes(split))
        ]
        selected_uids = tuple(cohort[: contract.task.episodes])
        windows = tuple(GoalWindow(episode_uids.index(uid), 0, 5, 1.0) for uid in selected_uids)
        visited = selected_uids
        capped = tuple(cohort[len(selected_uids) :])
        candidate_counts = tuple((uid, 1) for uid in visited)
        return GoalSelectionResult(
            windows=windows,
            visited_episode_ids=visited,
            candidate_start_counts=candidate_counts,
            selected_episode_uids=selected_uids,
            screened_out=0,
            already_solved=0,
            eligible_candidates=len(candidate_counts),
            not_visited_due_to_episode_cap=capped,
            split=split,
            stride=stride,
            episode_cap=contract.task.episodes,
        )

    monkeypatch.setattr(resolve_module, "select_goal_windows", fake_select_goal_windows)
    params = {"contract": contract.to_dict(), "mode": "control", "stride": 1}
    larger = _build_plans_kwargs(
        "synthetic",
        params,
        dataset=dataset,
        spec=composition_spec,
        model=object(),
        split="test",
        budget=Budget(n_windows=3, n_episodes=5, horizons=[1, 2], seeds=1),
    )
    smaller = _build_plans_kwargs(
        "synthetic",
        params,
        dataset=dataset,
        spec=composition_spec,
        model=object(),
        split="test",
        budget=Budget(n_windows=1, n_episodes=5, horizons=[1, 2], seeds=1),
    )

    assert [item.task.episodes for item in selected] == [3, 1]
    assert [len(larger["windows"]), len(smaller["windows"])] == [3, 1]
    assert larger["contract"].task.episodes == 3
    assert smaller["contract"].task.episodes == 1
    assert larger["screening_stride"] == smaller["screening_stride"] == 1

    def fake_produce_control(
        adapter: Any,
        dataset: Any,
        windows: list[GoalWindow],
        *,
        contract: EvaluationContract,
        action_low: np.ndarray,
        action_high: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        return {"episodes.episode_ids": np.asarray([window.episode for window in windows])}, {}

    monkeypatch.setattr(plans_producer, "_produce_control", fake_produce_control)
    model = SimpleNamespace(
        encode=lambda pixels: pixels,
        predict=lambda latent_history, actions: latent_history[:, -1:],
    )
    store = ArtifactStore(tmp_path)
    large_kwargs = {key: value for key, value in larger.items() if key != "screening_stride"}
    small_kwargs = {key: value for key, value in smaller.items() if key != "screening_stride"}
    large_artifact = produce_plans(
        store,
        model,
        {"model": "synthetic"},
        dataset,
        composition_spec,
        **large_kwargs,
        screening_stride=larger["screening_stride"],
    )
    small_artifact = produce_plans(
        store,
        model,
        {"model": "synthetic"},
        dataset,
        composition_spec,
        **small_kwargs,
        screening_stride=smaller["screening_stride"],
    )

    assert large_artifact.hash != small_artifact.hash
    assert large_artifact.arrays["episodes.episode_ids"].shape == (3,)
    assert small_artifact.arrays["episodes.episode_ids"].shape == (1,)
    assert large_artifact.meta["contract"]["task"]["episodes"] == 3
    assert small_artifact.meta["contract"]["task"]["episodes"] == 1


def test_horizon_budget_caps_stored_rollout_shape(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    model, model_identity, _action_scaler = resolve_model(_MODEL_REF, outputs_root=tmp_path)
    dataset, composition_spec = resolve_data(_DATA_REF)

    artifacts = resolve_artifacts(
        {"rollouts": {}},
        store=store,
        model=model,
        identity=model_identity,
        dataset=dataset,
        spec=composition_spec,
        budget=Budget(n_windows=2, n_episodes=1, horizons=[1, 2], seeds=1),
        split="test",
        seed=0,
    )

    assert artifacts["rollouts"].arrays["predicted"].shape[0] == 2
    assert artifacts["rollouts"].arrays["predicted"].shape[1] == 2


# ---------------------------------------------------------------------------
# Generalized dispatch: named arrays, entry parameters, several controls, labels
# (spec.md "Two aliases of one producer", "Dispatch errors", "Labels from the dataset";
# design decisions 4-7; tasks.md 3.1 -- `_measure_instrument` still hardcodes a single
# "latents" artifact and a lone callable `controls`, so every test below fails ahead of
# task 3.2's implementation, several of them by raising instead of the ValueError the
# design promises: that mismatch is itself evidence the generalized dispatch does not
# exist yet, not a bug in the test)
# ---------------------------------------------------------------------------


def test_two_aliases_of_one_producer_receive_named_arrays_and_keyed_meta(
    tmp_path: Path,
) -> None:
    """spec.md 'Two aliases of one producer': an instrument requiring `train: {artifact:
    latents, split: train}` and `test: {artifact: latents}`, whose `measure` names
    `train_latents`, `test_latents` and `test_window_episodes`, gets two `latents`
    artifacts produced and all three arrays passed by name; `params['source_labels']` is
    absent (no single `window_episodes` array is unique across the two aliases that each
    store one -- design decision 6) and `params['meta']` is keyed by alias."""
    instruments_root = tmp_path / "extra_instruments"
    capture_path = tmp_path / "two_alias_capture.json"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "two_alias",
        artifacts_yaml=(
            "  train:\n    artifact: latents\n    split: train\n  test:\n    artifact: latents\n"
        ),
        measure_source=(
            "from __future__ import annotations\n"
            "import json\n"
            "from pathlib import Path\n\n"
            f"_CAPTURE_PATH = Path({str(capture_path)!r})\n\n"
            "def measure(train_latents, test_latents, test_window_episodes, *, params=None):\n"
            "    params = params or {}\n"
            "    _CAPTURE_PATH.write_text(json.dumps({\n"
            "        'params_keys': sorted(params.keys()),\n"
            "        'meta_keys': sorted((params.get('meta') or {}).keys()),\n"
            "        'train_ndim': train_latents.ndim,\n"
            "        'test_ndim': test_latents.ndim,\n"
            "        'test_window_episodes_len': len(test_window_episodes),\n"
            "    }))\n"
            "    return {'mean_norm': 0.0, 'per_source': {}}\n"
        ),
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "two_alias_on_synthetic",
            "why": "two aliases of one producer must dispatch by name, not by artifact type",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    artifact_refs = [entry for entry in record.inputs if entry.startswith("artifact:")]
    assert len(artifact_refs) == 2
    assert len(list((tmp_path / "artifacts").iterdir())) == 2

    captured = json.loads(capture_path.read_text())
    assert "source_labels" not in captured["params_keys"]
    assert "source_labels_by_alias" in captured["params_keys"]
    assert "episode_sources" in captured["params_keys"]
    assert "meta" in captured["params_keys"]
    assert captured["meta_keys"] == ["test", "train"]
    assert captured["train_ndim"] == 3
    assert captured["test_ndim"] == 3
    assert captured["test_window_episodes_len"] > 0


def test_controls_run_again_through_measure_dict_and_bare_array_forms(
    tmp_path: Path,
) -> None:
    """design decision 7: 'a control ... returns either a dict of replaced arrays or a bare
    array, which replaces the control's sole array parameter. measure runs again on the
    merged arrays; metrics["controls"][name] holds the result.' One instrument declares two
    controls: `double_dict` returns `{'latents': latents * 2}` (dict form) and `triple_bare`
    returns `latents * 3` directly (bare-array form) -- both must be measured and recorded
    under their own name."""
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "two_controls",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "def measure(latents, *, params=None):\n"
            "    return {'total': float(latents.sum())}\n"
        ),
        controls_source=(
            "from __future__ import annotations\n"
            "def double_dict(latents):\n"
            "    return {'latents': latents * 2}\n\n"
            "def triple_bare(latents):\n"
            "    return latents * 3\n"
        ),
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "two_controls_on_synthetic",
            "why": "both a dict-returning and a bare-array-returning control must run",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]
    assert metrics["controls"]["double_dict"]["total"] == pytest.approx(2 * metrics["total"])
    assert metrics["controls"]["triple_bare"]["total"] == pytest.approx(3 * metrics["total"])


def test_internal_control_results_run_once_and_resolve_source_local_wildcards_strictly(
    tmp_path: Path,
) -> None:
    instruments_root = tmp_path / "extra_instruments"
    calls_path = tmp_path / "measure_calls.txt"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "internal_controls",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "from pathlib import Path\n\n"
            f"_CALLS = Path({str(calls_path)!r})\n\n"
            "def measure(latents, *, params=None):\n"
            "    calls = int(_CALLS.read_text()) if _CALLS.exists() else 0\n"
            "    _CALLS.write_text(str(calls + 1))\n"
            "    return {'source_a': {'scores': {'alpha': {'value': 1.0}, "
            "'beta': {'value': 2.0}}}, 'source_b': {'scores': {'other': {'value': 3.0}}}, "
            "'metadata': 99}\n"
        ),
        controls_source=(
            "def first_control():\n    raise AssertionError('internal control must not execute')\n"
            "\n\n"
            "def second_control():\n    raise AssertionError('internal control must not execute')\n"
        ),
        control_results_yaml=(
            "control_results:\n"
            "  first_control: [source_a, scores, '*', value]\n"
            "  second_control: [source_a, scores, '*', value]\n"
        ),
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "internal_controls_on_synthetic",
            "why": "internal controls must reference one primary measurement",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]
    expected_paths = [
        ["source_a", "scores", "alpha", "value"],
        ["source_a", "scores", "beta", "value"],
    ]
    assert metrics["controls"] == {
        "first_control": {"kind": "internal", "paths": expected_paths},
        "second_control": {"kind": "internal", "paths": expected_paths},
    }
    assert int(calls_path.read_text()) == 1


def test_internal_control_result_keeps_a_present_null_leaf(tmp_path: Path) -> None:
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "null_internal_result",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "def measure(latents, *, params=None):\n"
            "    return {'scores': {'alpha': {'value': None}}}\n"
        ),
        controls_source=(
            "def first_control():\n    raise AssertionError('internal control must not execute')\n"
        ),
        control_results_yaml="control_results:\n  first_control: [scores, alpha, value]\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "null_internal_result_on_synthetic",
            "why": "a present null result leaf is a valid internal reference",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]
    assert metrics["controls"] == {
        "first_control": {
            "kind": "internal",
            "paths": [["scores", "alpha", "value"]],
        }
    }


@pytest.mark.parametrize(
    "control_results_yaml",
    [
        "control_results:\n  first_control: [value]\n",
        "",
    ],
    ids=["internal", "transform"],
)
def test_runner_rejects_primary_controls_key_before_control_wrapper(
    tmp_path: Path, control_results_yaml: str
) -> None:
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "primary_controls_collision",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "def measure(latents, *, params=None):\n"
            "    return {'controls': {'primary': 1}, 'value': 3}\n"
        ),
        controls_source="def first_control(latents):\n    return latents\n",
        control_results_yaml=control_results_yaml,
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "primary_controls_collision",
            "why": "the runner wrapper must not overwrite primary result data",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    with pytest.raises(ValueError, match="top-level.*controls"):
        run_resolved(
            spec,
            outputs_root=tmp_path,
            instruments_root=instruments_root,
            budget=Budget(n_windows=6),
        )


def test_descriptive_instrument_can_return_primary_controls_key(tmp_path: Path) -> None:
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "descriptive_controls_result",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "def measure(latents, *, params=None):\n"
            "    return {'controls': {'primary': 1}, 'value': 3}\n"
        ),
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "descriptive_controls_result",
            "why": "descriptive instruments do not receive a runner controls wrapper",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    assert load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key] == {
        "controls": {"primary": 1},
        "value": 3,
    }


@pytest.mark.parametrize(
    ("result_source", "path", "message"),
    [
        ("{'scores': {}}", "[scores, '*', value]", "empty wildcard"),
        ("{'scores': {'alpha': {}}}", "[scores, '*', value]", "missing"),
        ("{'scores': {'alpha': 1}}", "[scores, 'alpha', value]", "scalar"),
    ],
)
def test_internal_control_result_paths_fail_closed(
    tmp_path: Path, result_source: str, path: str, message: str
) -> None:
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "invalid_internal_result",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "def measure(latents, *, params=None):\n"
            f"    return {result_source}\n"
        ),
        controls_source=(
            "def first_control():\n    raise AssertionError('internal control must not execute')\n"
        ),
        control_results_yaml=f"control_results:\n  first_control: {path}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "invalid_internal_result_on_synthetic",
            "why": "invalid internal result references must fail clearly",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    with pytest.raises(ValueError, match=message):
        run_resolved(
            spec,
            outputs_root=tmp_path,
            instruments_root=instruments_root,
            budget=Budget(n_windows=6),
        )


def test_entry_parameter_reaches_measure_as_a_keyword_argument(tmp_path: Path) -> None:
    """design decision 6: 'The suite entry's parameters ... go to the keyword parameters
    measure declares.' A plain `InstrumentRun`'s own `params` (`RunSpec.params`) is such an
    entry (the same field `run_artifact` already forwards to a producer): `threshold: 0.5`
    must reach `measure`'s `threshold` keyword, not its own code default."""
    instruments_root = tmp_path / "extra_instruments"
    capture_path = tmp_path / "threshold_capture.json"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "keyword_param",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "import json\n"
            "from pathlib import Path\n\n"
            f"_CAPTURE_PATH = Path({str(capture_path)!r})\n\n"
            "def measure(latents, *, threshold=0.0, params=None):\n"
            "    _CAPTURE_PATH.write_text(json.dumps({'threshold': threshold}))\n"
            "    return {'mean_norm': 0.0, 'per_source': {}}\n"
        ),
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "keyword_param_on_synthetic",
            "why": "an entry parameter must reach measure's own keyword, not its default",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
            "params": {"threshold": 0.5},
        }
    )

    run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    captured = json.loads(capture_path.read_text())
    assert captured["threshold"] == 0.5


def test_entry_parameter_measure_does_not_declare_raises_naming_it(tmp_path: Path) -> None:
    """design decision 6's other half: 'an unknown one raises.' `bogus` is not a keyword
    `measure` declares (nor does it take `**kwargs`), so the run must fail rather than
    silently drop it."""
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "unknown_param",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "def measure(latents, *, params=None):\n"
            "    return {'mean_norm': 0.0, 'per_source': {}}\n"
        ),
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "unknown_param_on_synthetic",
            "why": "an entry parameter measure does not declare must fail, not vanish",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
            "params": {"bogus": 1},
        }
    )

    with pytest.raises(ValueError) as excinfo:
        run_resolved(
            spec,
            outputs_root=tmp_path,
            instruments_root=instruments_root,
            budget=Budget(n_windows=6),
        )
    assert "bogus" in str(excinfo.value)


def test_entry_parameter_measure_declares_reaches_control_only_when_the_control_declares_it_too(
    tmp_path: Path,
) -> None:
    """design decision 7: a control receives 'its own keyword parameters from the entry',
    narrower than decision 6's rule for `measure` ('an unknown one raises'). `measure`
    declares `threshold`; its control `shuffled` does not (the ordinary shape: a control
    like `shuffled_dims(latents, *, rng=None)` does not repeat measure's own tunables). The
    entry's `threshold` must still reach `measure` for both the plain metrics and the
    control's re-measure, and the control itself must run rather than raising over a
    parameter it never declared."""
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "threshold_control",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "def measure(latents, *, threshold=0.0, params=None):\n"
            "    return {'threshold_seen': threshold, 'total': float(latents.sum())}\n"
        ),
        controls_source=(
            "from __future__ import annotations\n"
            "def shuffled(latents):\n"
            "    return latents[:, ::-1, :]\n"
        ),
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "threshold_control_on_synthetic",
            "why": (
                "an entry parameter measure declares but a control does not must not raise "
                "for the control"
            ),
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
            "params": {"threshold": 0.5},
        }
    )

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]
    assert metrics["threshold_seen"] == 0.5
    assert metrics["controls"]["shuffled"]["threshold_seen"] == 0.5


def test_measure_naming_an_array_no_artifact_provides_fails_naming_it_and_available_names(
    tmp_path: Path,
) -> None:
    """design decision 5: 'a named array that no artifact provides raises listing the
    available names.' `measure`'s own `ghost` parameter names an array nothing in
    `requires.yaml` produces; the run must fail before writing `metrics.json`, naming
    `ghost` and an array that actually is available (`latents`)."""
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "missing_array",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "def measure(latents, ghost, *, params=None):\n"
            "    return {'mean_norm': 0.0, 'per_source': {}}\n"
        ),
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "missing_array_on_synthetic",
            "why": "an array measure names that no required artifact stores must fail loudly",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    with pytest.raises(ValueError) as excinfo:
        run_resolved(
            spec,
            outputs_root=tmp_path,
            instruments_root=instruments_root,
            budget=Budget(n_windows=6),
        )
    message = str(excinfo.value)
    assert "ghost" in message
    assert "latents" in message


def test_params_carries_source_labels_episode_sources_and_meta_content(
    tmp_path: Path,
) -> None:
    """design decision 6: 'params ... carries source_labels (one per row of the unique
    window_episodes array, when there is one), episode_sources (one per combined episode
    index) and meta (alias to the artifact's meta).' A single-alias instrument makes
    `window_episodes` unique, so all three are populated -- checked against the dataset and
    artifact this run actually produced, not a fixed number."""
    instruments_root = tmp_path / "extra_instruments"
    capture_path = tmp_path / "params_capture.json"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "params_content",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "import json\n"
            "from pathlib import Path\n\n"
            f"_CAPTURE_PATH = Path({str(capture_path)!r})\n\n"
            "def measure(latents, *, params=None):\n"
            "    params = params or {}\n"
            "    _CAPTURE_PATH.write_text(json.dumps({\n"
            "        'latents_n_windows': latents.shape[0],\n"
            "        'source_labels_len': len(params.get('source_labels', [])),\n"
            "        'source_label_aliases': {\n"
            "            alias: sorted(arrays)\n"
            "            for alias, arrays\n"
            "            in (params.get('source_labels_by_alias') or {}).items()\n"
            "        },\n"
            "        'episode_sources': list(params.get('episode_sources', [])),\n"
            "        'meta_keys': sorted((params.get('meta') or {}).keys()),\n"
            "    }))\n"
            "    return {'mean_norm': 0.0, 'per_source': {}}\n"
        ),
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "params_content_on_synthetic",
            "why": "params must carry source_labels, episode_sources and meta with real content",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    dataset, _composition_spec = resolve_data(_DATA_REF)
    captured = json.loads(capture_path.read_text())

    assert captured["source_labels_len"] == captured["latents_n_windows"]
    assert captured["source_label_aliases"] == {"latents": ["window_episodes"]}
    assert len(captured["episode_sources"]) == len(dataset.episode_uids())
    assert set(captured["episode_sources"]) == {"synthetic"}
    assert captured["meta_keys"] == ["latents"]


def test_instrument_declaring_labels_true_runs_on_the_labelled_synthetic_fixture(
    tmp_path: Path,
) -> None:
    """design decision 8 / spec.md 'Labels from the dataset': an instrument declaring
    `labels: true` must actually run on the synthetic fixture -- every source exposes
    `state` (`test_labels_available_true_on_the_synthetic_dataset` pins this) -- instead of
    being skipped as if labels were hard-coded unavailable."""
    instruments_root = tmp_path / "extra_instruments"
    instrument_key = _write_probe_instrument(
        instruments_root,
        "probe",
        "needs_labels",
        artifacts_yaml="  latents: {}\n",
        measure_source=(
            "from __future__ import annotations\n"
            "def measure(latents, *, params=None):\n"
            "    return {'mean_norm': 0.0, 'per_source': {}}\n"
        ),
        labels=True,
    )

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "needs_labels_on_synthetic",
            "why": "labels: true must be judged from the dataset, not hard-coded false",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )

    record = run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=instruments_root,
        budget=Budget(n_windows=6),
    )

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]
    assert "skipped" not in metrics
    assert "mean_norm" in metrics


# ---------------------------------------------------------------------------
# Eval suite: use: reuse plus a mode: logs skip
# (spec.md "Suites, reuse and skips" / scenario "Suite with reuse and a skip")
# ---------------------------------------------------------------------------


def test_eval_suite_reuses_a_run_and_skips_a_simulator_instrument_in_logs_mode(
    tmp_path: Path,
) -> None:
    instruments_root = tmp_path / "extra_instruments"
    marker = tmp_path / "needs_sim_called.marker"
    needs_sim = _write_needs_simulator_instrument(instruments_root, "needs_sim", marker_path=marker)

    reused = run_resolved(parse_run(_instrument_mapping()), outputs_root=tmp_path)

    suite_spec = parse_run(
        _eval_suite_mapping(reused_run_id=reused.run_id, needs_sim_instrument=needs_sim)
    )

    suite_record = run_resolved(
        suite_spec, outputs_root=tmp_path, mode="logs", instruments_root=instruments_root
    )

    assert suite_record.kind == RunKind.SUITE
    # "cited in provenance"
    assert f"run:{reused.run_id}" in suite_record.inputs
    # never actually computed
    assert not marker.exists()

    suite_metrics = load_metrics(suite_record.run_id, outputs_root=tmp_path)
    reused_metrics = load_metrics(reused.run_id, outputs_root=tmp_path)
    assert suite_metrics[_INSTRUMENT] == reused_metrics[_INSTRUMENT]
    assert "skipped" in suite_metrics[needs_sim]
    assert suite_metrics[needs_sim]["skipped"]


def test_suite_invalid_second_member_fails_before_first_native_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid first member must not load a model before a later unknown member has been
    rejected by complete suite preflight."""
    mapping = {
        "kind": "suite",
        "name": "eval/invalid_second_member",
        "why": "preflight must reject every suite member before native work",
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "params": {
            "instruments": [
                {_INSTRUMENT: {}},
                {"missing/not_registered": {}},
            ]
        },
    }
    spec = parse_run(mapping)

    def fail_if_loaded(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("static suite errors must be reported before model/data loading")

    monkeypatch.setattr(run_module, "resolve_model", fail_if_loaded)
    monkeypatch.setattr(run_module, "resolve_data", fail_if_loaded)

    with pytest.raises(ValueError, match="missing/not_registered"):
        run_resolved(spec, outputs_root=tmp_path)

    assert not (tmp_path / "artifacts").exists()


def test_suite_use_naming_a_run_of_another_instrument_fails_before_compute(
    tmp_path: Path,
) -> None:
    instruments_root = tmp_path / "extra_instruments"
    marker = tmp_path / "needs_sim_called.marker"
    needs_sim = _write_needs_simulator_instrument(instruments_root, "needs_sim", marker_path=marker)

    reused = run_resolved(parse_run(_instrument_mapping()), outputs_root=tmp_path)
    artifacts_dir = tmp_path / "artifacts"
    artifacts_before = set(artifacts_dir.iterdir())

    mismatched_spec = parse_run(
        _mismatched_use_suite_mapping(reused_run_id=reused.run_id, wrong_instrument=needs_sim)
    )

    with pytest.raises(ValueError, match=_INSTRUMENT.split("/")[-1]):
        run_resolved(mismatched_spec, outputs_root=tmp_path, instruments_root=instruments_root)

    # "fails before compute": no new artifact, and the mismatched instrument never ran.
    assert not marker.exists()
    assert set(artifacts_dir.iterdir()) == artifacts_before


# ---------------------------------------------------------------------------
# Interp suite from Appendix A, dummy names recorded verbatim
# (spec.md "Interp suite schema" / scenario "Appendix suite validates", run end to end)
# ---------------------------------------------------------------------------


def test_interp_suite_from_appendix_a_runs_with_dummy_names_recorded_verbatim(
    tmp_path: Path,
) -> None:
    mapping = _interp_suite_mapping()
    spec = parse_run(mapping)

    record = run_resolved(spec, outputs_root=tmp_path)

    assert record.kind == RunKind.SUITE

    run_dir = Path(record.run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["hypothesis"] == mapping["hypothesis"]
    assert config["predictions"] == mapping["predictions"]
    assert config["instruments"] == mapping["instruments"]
    assert config["external_criterion"] == mapping["external_criterion"]
    assert config["verdict"] == mapping["verdict"]
    assert config["promotion_candidates"] == mapping["promotion_candidates"]

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    assert "mean_norm" in metrics[_INSTRUMENT]


# ---------------------------------------------------------------------------
# Study of two presets expands to two suite runs citing the study
# (spec.md "Study expansion" / scenario "Two models")
# ---------------------------------------------------------------------------


def test_study_of_two_presets_expands_to_two_suite_runs_citing_the_study(
    tmp_path: Path,
) -> None:
    spec = parse_run(_study_mapping())

    study_record = run_resolved(spec, outputs_root=tmp_path)

    assert study_record.kind == RunKind.STUDY

    suite_records = query_runs(
        tmp_path, kind=RunKind.SUITE, inputs_contain=f"run:{study_record.run_id}"
    )
    assert len(suite_records) == 2
    assert {r.model for r in suite_records} == {_MODEL_REF, _SECOND_MODEL_REF}
    for suite_record in suite_records:
        assert f"run:{study_record.run_id}" in suite_record.inputs
        assert any(item.startswith("artifact:") for item in suite_record.inputs)
        assert (
            load_metrics(suite_record.run_id, outputs_root=tmp_path)[_INSTRUMENT]["mean_norm"] >= 0
        )


# ---------------------------------------------------------------------------
# random:<seed>@<model ref> -- the random-encoder baseline's own model reference
# (change `port-probing-instruments`, task 1.2; design "Contracts": resolve.py, decision 4;
# spec.md "Random encoder baseline" -- resolve_model does not recognize a "random:" prefix
# at all yet, so both tests below fail on the very first `resolve_model` call, with the
# `ValueError` resolve_model's own final `unknown model reference` fallback already raises
# for any unrecognized ref: a true red, not a trivially-already-green assertion, since that
# fallback message never contains the substring "run:" the first test checks for, and the
# second test never wraps its calls in `pytest.raises` at all)
# ---------------------------------------------------------------------------

# The same tiny LeWM graph dims `tests/core/test_lewm_loading.py::_model_config_yaml` fixes
# (embed 32, depth 1, heads 2, image 16, patch 8, action dim 2, history 3) -- fast enough to
# instantiate twice in a unit test (~1s the first time, ~2ms the second: torch's per-process
# op registration is the one-time cost, not the graph itself). Deliberately has no
# `checkpoints/` directory at all: `random:<seed>@run:<id>` (design decision 4) builds the
# graph "without its checkpoint" -- a resolution that mistakenly tried to load one anyway
# would hit `loading.py::resolve_checkpoint`'s own `FileNotFoundError`, not quietly succeed.
_RANDOM_ENCODER_MODEL_CONFIG_YAML = """
model:
  _target_: jepa_interp.models.jepa.JEPA
  encoder:
    _target_: stable_pretraining.backbone.utils.vit_hf
    size: tiny
    patch_size: 8
    image_size: 16
    pretrained: false
    use_mask_token: false
    hidden_size: 32
    num_hidden_layers: 1
    num_attention_heads: 2
    intermediate_size: 128
  predictor:
    _target_: jepa_interp.models.module.ARPredictor
    num_frames: 3
    input_dim: 32
    hidden_dim: 32
    output_dim: 32
    depth: 1
    heads: 2
    mlp_dim: 128
    dim_head: 16
    dropout: 0.1
    emb_dropout: 0.0
  action_encoder:
    _target_: jepa_interp.models.module.Embedder
    input_dim: 2
    emb_dim: 32
  projector:
    _target_: jepa_interp.models.module.MLP
    input_dim: 32
    output_dim: 32
    hidden_dim: 64
    norm_fn:
      _target_: torch.nn.BatchNorm1d
      _partial_: true
  pred_proj:
    _target_: jepa_interp.models.module.MLP
    input_dim: 32
    output_dim: 32
    hidden_dim: 64
    norm_fn:
      _target_: torch.nn.BatchNorm1d
      _partial_: true
"""


def _write_random_encoder_source_run(outputs_root: Path) -> str:
    """A fabricated run directory holding only `config.yaml`'s `model:` section -- no
    `checkpoints/` (module comment above) -- registered in `outputs_root`'s own index
    (`make_run_dir` plus `append_to_index`, the same pair `tests/core/test_runs.py` uses) so
    `find_run` locates it exactly the way `resolve_model("run:<id>", ...)`'s existing branch
    already does. Returns the run id."""
    run_id, run_dir = make_run_dir(outputs_root, "random_encoder_source")
    (run_dir / "config.yaml").write_text(_RANDOM_ENCODER_MODEL_CONFIG_YAML)
    append_to_index(
        outputs_root,
        RunRecord(
            run_id=run_id,
            kind=RunKind.TRAIN,
            run_dir=str(run_dir),
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            why="fixture: a run to derive a random-encoder graph from",
            seed=None,
            model=None,
            env=None,
            dataset_id=None,
            dataset_content_hash=None,
            inputs=(),
            tags={},
            source="native",
            commit=None,
            legacy_dir=None,
        ),
    )
    return run_id


def test_random_encoder_reference_is_refused_for_the_synthetic_fixture(tmp_path: Path) -> None:
    """spec.md "Random encoder baseline" / design decision 4: `random:<seed>@run:<id>` is the
    only form the baseline resolves -- the synthetic fixture's own model reference has no run
    to derive a graph from, so `random:7@synthetic:perfect` must be refused rather than
    silently falling back to a different resolution (or, worse, silently building
    `synthetic:perfect` itself and ignoring `random:7` altogether)."""
    with pytest.raises(ValueError) as excinfo:
        resolve_model("random:7@synthetic:perfect", outputs_root=tmp_path)

    message = str(excinfo.value)
    assert "run:" in message


def test_random_encoder_reference_builds_a_weightless_lewm_graph_with_distinct_hashes_per_seed(
    tmp_path: Path,
) -> None:
    """spec.md "Random encoder baseline" scenario "Three seeds": `random:<seed>@run:<id>`
    builds a `LewmModel` from the run's own config -- structurally the same graph
    `resolve_model("run:<id>", ...)` would load checkpoint weights into -- but weightless
    (module comment above: no `checkpoints/` exists to load). Two seeds give two distinct
    effective model identities that hash to two
    distinct values through `artifact_id`, the same hashing `produce_latents` would apply to
    them -- "three latents artifacts exist with distinct hashes" -- and, since nothing is
    loaded from a checkpoint, two actually different sets of randomly initialized
    parameters, proving the graph really was freshly built per seed rather than shared or
    left at one fixed initialization."""
    run_id = _write_random_encoder_source_run(tmp_path)

    model_a, identity_a, _scaler_a = resolve_model(
        f"random:1729@run:{run_id}", outputs_root=tmp_path
    )
    model_b, identity_b, _scaler_b = resolve_model(
        f"random:1730@run:{run_id}", outputs_root=tmp_path
    )

    assert isinstance(model_a, LewmModel)
    assert isinstance(model_b, LewmModel)

    assert identity_a["initialization"]["seed"] == 1729
    assert identity_b["initialization"]["seed"] == 1730
    assert identity_a != identity_b

    hash_a = artifact_id("random-encoder-identity-test", 0, {"model": identity_a})
    hash_b = artifact_id("random-encoder-identity-test", 0, {"model": identity_b})
    assert hash_a != hash_b

    params_a = dict(model_a.named_parameters())
    params_b = dict(model_b.named_parameters())
    assert params_a.keys() == params_b.keys()
    assert any(not torch.equal(params_a[name], params_b[name]) for name in params_a)


# ---------------------------------------------------------------------------
# Effective LeWM source and identity contract (fix-artifact-identity-and-budget, task 2.1)
# ---------------------------------------------------------------------------

_EFFECTIVE_MODEL_CONFIG = """
model:
  encoder: {image_size: 16}
  predictor: {num_frames: 3}
  action_encoder: {input_dim: 2}
input_norm: false
data:
  format: lance
  num_steps: 4
  frameskip: 1
  sources:
    - name: outputs/data/tiny.lance
      episodes: all
"""


def _record_for_resolution(
    *, run_id: str, run_dir: Path, source: str = "native", legacy_dir: str | None = None
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        kind=RunKind.TRAIN,
        run_dir=str(run_dir),
        created="2026-01-01T00:00:00+00:00",
        why="fixture",
        seed=0,
        model=None,
        env=None,
        dataset_id=None,
        dataset_content_hash=None,
        inputs=(),
        tags={},
        source=source,
        commit=None,
        legacy_dir=legacy_dir,
    )


def _patch_resolution_seams(monkeypatch: pytest.MonkeyPatch, *, scaler=None) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    class FakeModel:
        action_scaler = None

    def fake_load(run_dir, *, checkpoint=None, device="cpu", **_kwargs):
        captured["load"] = (Path(run_dir), Path(checkpoint) if checkpoint else None, device)
        return FakeModel()

    def fake_scaler(run_dir, **kwargs):
        captured.setdefault("scaler_calls", []).append((Path(run_dir), kwargs))
        return "identity" if scaler is None else scaler

    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.load_lewm_run", fake_load)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve._resolve_lewm_action_scaler", fake_scaler
    )
    return captured


def test_imported_resolution_uses_recorded_legacy_source_and_one_exact_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_root = tmp_path / "legacy" / "outputs"
    legacy_run = legacy_root / "train" / "source-run"
    legacy_run.mkdir(parents=True)
    metadata_root = tmp_path / "native" / "runs" / "source-run"
    metadata_root.mkdir(parents=True)
    (legacy_run / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG)
    checkpoint = legacy_run / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint-v1")
    (metadata_root / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG.replace("false", "true"))

    record = _record_for_resolution(
        run_id="source-run",
        run_dir=metadata_root,
        source="legacy",
        legacy_dir=str(legacy_run),
    )
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    captured = _patch_resolution_seams(monkeypatch)

    model, identity, _scaler = resolve_model("run:source-run", outputs_root=tmp_path)

    assert captured["load"][:2] == (legacy_run, checkpoint)
    assert model.resolution_provenance["source_dir"] == str(legacy_run.resolve())
    assert identity["checkpoint"]["sha256"]


def test_imported_resolution_rejects_missing_original_source_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata_root = tmp_path / "native" / "runs" / "source-run"
    metadata_root.mkdir(parents=True)
    (metadata_root / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG)
    record = _record_for_resolution(
        run_id="source-run",
        run_dir=metadata_root,
        source="legacy",
        legacy_dir=str(tmp_path / "missing-original"),
    )
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_lewm_run",
        lambda *_args, **_kwargs: pytest.fail("loader must not run"),
    )

    with pytest.raises(FileNotFoundError, match="legacy_dir"):
        resolve_model("run:source-run", outputs_root=tmp_path)


def test_importer_record_resolves_relative_data_from_recorded_source_context_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_root = tmp_path / "legacy-output"
    legacy_run = source_root / "train" / "source-run"
    legacy_run.mkdir(parents=True)
    data_path = source_root / "data" / "tiny.lance"
    data_path.parent.mkdir()
    data_path.write_bytes(b"dataset")
    (legacy_run / "run_record.json").write_text('{"run_id": "source-run", "seed": 0}')
    (legacy_run / "provenance.json").write_text('{"commit_hash": "abc"}')
    (legacy_run / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG.replace("false", "true"))
    (legacy_run / "checkpoints").mkdir()
    (legacy_run / "checkpoints" / "best.ckpt").write_bytes(b"weights")

    record = import_legacy_run(legacy_run, tmp_path / "imported")
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    captured: dict[str, Any] = {}

    class FakeModel:
        action_scaler = None

    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_lewm_run",
        lambda *_args, **_kwargs: FakeModel(),
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.action_stats",
        lambda dataset, spec: (torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]])),
    )

    def fake_load(spec):
        captured["source"] = spec.sources[0].name
        return object()

    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.load_composition", fake_load)
    different_cwd = tmp_path / "different-cwd"
    different_cwd.mkdir()
    monkeypatch.chdir(different_cwd)

    _model, _identity, scaler = resolve_model("run:source-run", outputs_root=tmp_path)

    assert captured["source"] == str(data_path.resolve())
    assert scaler is not None


def test_imported_legacy_run_and_random_encoder_resolve_original_model_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real metadata import keeps trained and random model inputs at the source run."""
    legacy_root = tmp_path / "legacy-output"
    legacy_run = legacy_root / "train" / "source-run"
    legacy_run.mkdir(parents=True)
    config = (
        _EFFECTIVE_MODEL_CONFIG.replace("input_norm: false", "input_norm: true")
        + """
action_scaler:
  method: zscore
  mean: [1.0, 2.0]
  std: [3.0, 4.0]
"""
    )
    config_path = legacy_run / "config.yaml"
    config_path.write_text(config)
    checkpoint = legacy_run / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"legacy-checkpoint")
    (legacy_run / "run_record.json").write_text('{"run_id": "source-run", "seed": 0}')
    (legacy_run / "provenance.json").write_text('{"commit_hash": "abc"}')

    record = import_legacy_run(legacy_run, tmp_path / "imported")
    metadata_config = Path(record.run_dir) / "config.yaml"
    metadata_config.write_text(
        config.replace("image_size: 16", "image_size: 32").replace(
            "mean: [1.0, 2.0]", "mean: [9.0, 8.0]"
        )
    )
    assert not (Path(record.run_dir) / "checkpoints").exists()
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_args: record)

    loaded: dict[str, Any] = {}

    class FakeModel:
        action_scaler = None

    def fake_load(run_dir, *, checkpoint=None, **kwargs):
        loaded["source"] = Path(run_dir)
        loaded["checkpoint"] = Path(checkpoint)
        loaded["kwargs"] = kwargs
        return FakeModel()

    random_builds: list[tuple[Path, int]] = []

    def fake_random_build(run_dir, *, seed):
        random_builds.append((Path(run_dir), seed))
        return FakeModel()

    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.load_lewm_run", fake_load)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve._build_weightless_lewm", fake_random_build
    )

    _trained_model, trained_identity, trained_scaler = resolve_model(
        "run:source-run", outputs_root=tmp_path / "imported"
    )
    _random_model, random_identity, random_scaler = resolve_model(
        "random:7@run:source-run", outputs_root=tmp_path / "imported"
    )

    assert loaded["source"] == legacy_run.resolve()
    assert loaded["checkpoint"] == checkpoint.resolve()
    assert loaded["kwargs"]["expected_config_sha256"] == hashlib.sha256(config.encode()).hexdigest()
    assert (
        loaded["kwargs"]["expected_checkpoint_sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    assert trained_identity["model_config"]["encoder"]["image_size"] == 16
    assert (
        trained_identity["checkpoint"]["sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    # `resolve_model`'s `run:` branch moves action_scaler tensors to the selected device
    # (spec.md "Model and producers share a device"); compare values, not device.
    assert torch.equal(trained_scaler[0].cpu(), torch.tensor([[1.0, 2.0]]))
    assert torch.equal(trained_scaler[1].cpu(), torch.tensor([[3.0, 4.0]]))

    assert random_builds == [(legacy_run.resolve(), 7)]
    assert random_identity["model_config"]["encoder"]["image_size"] == 16
    assert random_identity["checkpoint"] == {"kind": "random"}
    assert torch.equal(random_scaler[0].cpu(), trained_scaler[0].cpu())
    assert torch.equal(random_scaler[1].cpu(), trained_scaler[1].cpu())


def test_input_norm_false_is_explicit_identity_without_training_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG)
    checkpoint = run_dir / "checkpoints" / "best.ckpt"
    checkpoint.write_bytes(b"weights")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    captured = _patch_resolution_seams(monkeypatch)

    _model, identity, scaler = resolve_model("run:native", outputs_root=tmp_path)

    # `resolve_model` loads a `run:` model on the same device producer preparation selects
    # (task 1.1, `_select_device`), not a hardcoded `"cpu"`.
    assert captured["load"] == (run_dir, checkpoint, str(resolve_module._select_device()))
    assert identity["checkpoint"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert scaler is None
    assert identity["normalizer"] == {"kind": "identity"}
    assert "scaler_calls" not in captured


def test_input_norm_true_fails_when_effective_training_stats_are_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG.replace("false", "true"))
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    captured = _patch_resolution_seams(monkeypatch, scaler="identity")

    with pytest.raises(ValueError, match="input_norm=true"):
        resolve_model("run:native", outputs_root=tmp_path)

    assert captured["scaler_calls"]


def test_equal_effective_inputs_at_different_paths_have_equal_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records: dict[str, RunRecord] = {}
    for run_id in ("a", "b"):
        run_dir = tmp_path / run_id
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG)
        (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"same-weights")
        records[run_id] = _record_for_resolution(run_id=run_id, run_dir=run_dir)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.find_run",
        lambda _root, run_id: records[run_id.removeprefix("run:")],
    )
    _patch_resolution_seams(monkeypatch)

    _model_a, identity_a, _ = resolve_model("run:a", outputs_root=tmp_path)
    _model_b, identity_b, _ = resolve_model("run:b", outputs_root=tmp_path)

    assert identity_a == identity_b
    assert artifact_id("effective-model", 0, {"model": identity_a}) == artifact_id(
        "effective-model", 0, {"model": identity_b}
    )


def test_mutable_run_ref_identity_tracks_config_checkpoint_and_scaler_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "outputs" / "runs" / "native"
    (run_dir / "checkpoints").mkdir(parents=True)
    source = tmp_path / "training-data.lance"
    source.write_bytes(b"training-data-a")
    config_path = run_dir / "config.yaml"
    config_path.write_text(
        _EFFECTIVE_MODEL_CONFIG.replace("input_norm: false", "input_norm: true").replace(
            "outputs/data/tiny.lance", str(source)
        )
    )
    checkpoint = run_dir / "checkpoints" / "best.ckpt"
    checkpoint.write_bytes(b"weights-a")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr(resolve_module, "find_run", lambda *_: record)

    class FakeModel:
        action_scaler = None

    monkeypatch.setattr(resolve_module, "load_lewm_run", lambda *_args, **_kwargs: FakeModel())
    monkeypatch.setattr(resolve_module, "load_composition", lambda _spec: object())

    def stats_from_source(_dataset: object, spec: Any) -> tuple[torch.Tensor, torch.Tensor]:
        source_path = Path(spec.sources[0].name)
        value = 1.0 if source_path.read_bytes() == b"training-data-a" else 10.0
        return torch.tensor([[value, value + 1]]), torch.tensor([[3.0, 4.0]])

    monkeypatch.setattr(resolve_module, "action_stats", stats_from_source)

    def resolve_identity() -> dict[str, Any]:
        _model, identity, _scaler = resolve_model("run:native", outputs_root=tmp_path / "outputs")
        return identity

    original_config = config_path.read_bytes()
    original_checkpoint = checkpoint.read_bytes()
    original_source = source.read_bytes()
    baseline = resolve_identity()
    assert resolve_identity() == baseline

    cache = ArtifactStore(tmp_path / "cache")
    calls = 0

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        nonlocal calls
        calls += 1
        return {"value": np.array([1], dtype=np.int64)}, {"inputs": {"model": baseline}}

    baseline_hash = artifact_id("model-cache", 1, {"model": baseline})
    assert cache.get_or_produce(baseline_hash, produce).hash == baseline_hash
    assert cache.get_or_produce(baseline_hash, produce).hash == baseline_hash
    assert calls == 1

    config_path.write_bytes(original_config.replace(b"image_size: 16", b"image_size: 32"))
    config_changed = resolve_identity()
    assert config_changed != baseline
    assert config_changed["model_config"]["encoder"]["image_size"] == 32
    config_path.write_bytes(original_config)

    checkpoint.write_bytes(b"weights-b")
    checkpoint_changed = resolve_identity()
    assert checkpoint_changed != baseline
    assert checkpoint_changed["checkpoint"]["sha256"] != baseline["checkpoint"]["sha256"]
    checkpoint.write_bytes(original_checkpoint)

    source.write_bytes(b"training-data-b")
    scaler_changed = resolve_identity()
    assert scaler_changed != baseline
    assert scaler_changed["normalizer"] != baseline["normalizer"]
    source.write_bytes(original_source)

    changed_hashes = {
        artifact_id("model-cache", 1, {"model": identity})
        for identity in (baseline, config_changed, checkpoint_changed, scaler_changed)
    }
    assert len(changed_hashes) == 4


def test_changed_checkpoint_bytes_change_effective_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG)
    checkpoint = run_dir / "checkpoints" / "best.ckpt"
    checkpoint.write_bytes(b"weights-a")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    _patch_resolution_seams(monkeypatch)

    _model_a, identity_a, _ = resolve_model("run:native", outputs_root=tmp_path)
    checkpoint.write_bytes(b"weights-b")
    _model_b, identity_b, _ = resolve_model("run:native", outputs_root=tmp_path)

    assert identity_a["checkpoint"]["sha256"] != identity_b["checkpoint"]["sha256"]


def test_normalizer_source_mutation_during_loading_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_file = tmp_path / "dataset.lance"
    source_file.write_bytes(b"dataset-v1")
    run_dir = tmp_path / "outputs" / "runs" / "native"
    (run_dir / "checkpoints").mkdir(parents=True)
    config = _EFFECTIVE_MODEL_CONFIG.replace("false", "true").replace(
        "outputs/data/tiny.lance", str(source_file)
    )
    (run_dir / "config.yaml").write_text(config)
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)

    class FakeModel:
        action_scaler = None

    def fake_load(_run_dir, **_kwargs):
        source_file.write_bytes(b"dataset-v2")
        return FakeModel()

    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.load_lewm_run", fake_load)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_composition", lambda _spec: object()
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.action_stats",
        lambda _dataset, _spec: (torch.tensor([[1.0, 2.0]]), torch.tensor([[2.0, 3.0]])),
    )

    with pytest.raises(RuntimeError, match="normalizer source changed"):
        resolve_model("run:native", outputs_root=tmp_path)


@pytest.mark.parametrize("mutation", ["rewrite", "add", "delete"])
def test_normalizer_directory_content_mutation_during_statistics_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    source_dir = tmp_path / "dataset.lance"
    nested_dir = source_dir / "nested"
    nested_dir.mkdir(parents=True)
    child = nested_dir / "part-0.bin"
    child.write_bytes(b"AAAA")
    run_dir = tmp_path / "outputs" / "runs" / "native"
    (run_dir / "checkpoints").mkdir(parents=True)
    config = _EFFECTIVE_MODEL_CONFIG.replace("false", "true").replace(
        "outputs/data/tiny.lance", str(source_dir)
    )
    (run_dir / "config.yaml").write_text(config)
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_composition", lambda _spec: object()
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_lewm_run",
        lambda *_args, **_kwargs: pytest.fail("model loading must not follow a source mutation"),
    )
    source_stat = source_dir.stat()

    def mutate_during_statistics(_dataset: object, _spec: object):
        if mutation == "rewrite":
            child.write_bytes(b"BBBB")
        elif mutation == "add":
            (nested_dir / "part-1.bin").write_bytes(b"CCCC")
        else:
            child.unlink()
        os.utime(source_dir, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        return torch.tensor([[1.0, 2.0]]), torch.tensor([[2.0, 3.0]])

    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.action_stats", mutate_during_statistics)

    with pytest.raises(RuntimeError, match="normalizer source changed"):
        resolve_model("run:native", outputs_root=tmp_path)


@pytest.mark.parametrize(
    "mean, std",
    [
        ([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]),
        ([[1.0, 2.0], [3.0, 4.0]], [[1.0, 1.0], [1.0, 1.0]]),
    ],
    ids=["wrong-width", "extra-rows"],
)
def test_persisted_normalizer_must_match_effective_model_action_width(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mean: list[float] | list[list[float]],
    std: list[float] | list[list[float]],
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    config = _EFFECTIVE_MODEL_CONFIG.replace("false", "true") + yaml.safe_dump(
        {"action_scaler": {"method": "zscore", "mean": mean, "std": std}},
        sort_keys=False,
    )
    (run_dir / "config.yaml").write_text(config)
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_lewm_run",
        lambda *_args, **_kwargs: pytest.fail("invalid persisted scaler must fail before loading"),
    )

    with pytest.raises(ValueError, match="action input width"):
        resolve_model("run:native", outputs_root=tmp_path)


def test_computed_normalizer_must_match_effective_width_after_frameskip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_file = tmp_path / "dataset.lance"
    source_file.write_bytes(b"dataset")
    run_dir = tmp_path / "outputs" / "runs" / "native"
    (run_dir / "checkpoints").mkdir(parents=True)
    config = (
        _EFFECTIVE_MODEL_CONFIG.replace("false", "true")
        .replace("frameskip: 1", "frameskip: 2")
        .replace("outputs/data/tiny.lance", str(source_file))
    )
    (run_dir / "config.yaml").write_text(config)
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_composition", lambda _spec: object()
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.action_stats",
        lambda _dataset, _spec: (torch.tensor([[1.0, 2.0]]), torch.tensor([[2.0, 3.0]])),
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_lewm_run",
        lambda *_args, **_kwargs: pytest.fail("invalid computed scaler must fail before loading"),
    )

    with pytest.raises(ValueError, match="effective model action width"):
        resolve_model("run:native", outputs_root=tmp_path)


def test_computed_normalizer_tiles_raw_statistics_once_to_model_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_file = tmp_path / "dataset.lance"
    source_file.write_bytes(b"dataset")
    run_dir = tmp_path / "outputs" / "runs" / "native"
    (run_dir / "checkpoints").mkdir(parents=True)
    config = (
        _EFFECTIVE_MODEL_CONFIG.replace("false", "true")
        .replace("action_encoder: {input_dim: 2}", "action_encoder: {input_dim: 4}")
        .replace("outputs/data/tiny.lance", str(source_file))
        .replace("frameskip: 1", "frameskip: 2")
    )
    (run_dir / "config.yaml").write_text(config)
    (run_dir / "checkpoints" / "best.ckpt").write_bytes(b"weights")
    record = _record_for_resolution(run_id="native", run_dir=run_dir)
    monkeypatch.setattr("worldmodel_dx.core.runner.resolve.find_run", lambda *_: record)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_composition", lambda _spec: object()
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.action_stats",
        lambda _dataset, _spec: (torch.tensor([[1.0, 2.0]]), torch.tensor([[2.0, 3.0]])),
    )

    class FakeModel:
        action_scaler = None

    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.load_lewm_run", lambda *_args, **_kwargs: FakeModel()
    )

    _model, _identity, scaler = resolve_model("run:native", outputs_root=tmp_path)

    assert isinstance(scaler, tuple)
    mean, std = scaler
    assert mean.shape == (1, 4)
    assert std.shape == (1, 4)
    # `resolve_model`'s `run:` branch moves action_scaler tensors to the selected device
    # (spec.md "Model and producers share a device"); compare values, not device.
    assert torch.equal(mean.cpu(), torch.tensor([[1.0, 2.0, 1.0, 2.0]]))
    assert torch.equal(std.cpu(), torch.tensor([[2.0, 3.0, 2.0, 3.0]]))


def test_random_identity_includes_architecture_scaler_source_and_initialization_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records: dict[str, RunRecord] = {}
    for run_id in ("a", "b"):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "config.yaml").write_text(_EFFECTIVE_MODEL_CONFIG.replace("false", "true"))
        records[run_id] = _record_for_resolution(run_id=run_id, run_dir=run_dir)
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve.find_run",
        lambda _root, run_id: records[run_id],
    )
    captured = _patch_resolution_seams(
        monkeypatch, scaler=(torch.tensor([[1.0, 2.0]]), torch.tensor([[2.0, 3.0]]))
    )
    monkeypatch.setattr(
        "worldmodel_dx.core.runner.resolve._build_weightless_lewm",
        lambda run_dir, *, seed: type("FakeModel", (), {"action_scaler": None})(),
    )

    _model_a, identity_a, _ = resolve_model("random:7@run:a", outputs_root=tmp_path)
    _model_b, identity_b, _ = resolve_model("random:7@run:b", outputs_root=tmp_path)
    _model_c, identity_c, _ = resolve_model("random:8@run:a", outputs_root=tmp_path)

    assert identity_a == identity_b
    assert identity_a["initialization"]["seed"] == 7
    assert identity_a != identity_c
    assert captured["scaler_calls"]


# Task 4.2: auxiliary features are a structural request, not a probe parameter.
def _auxiliary_feature_pairs() -> list[list[dict[str, str]]]:
    return [
        [
            {"model": f"random:{seed}@primary", "alias": alias, "split": alias}
            for alias in ("train", "test")
        ]
        for seed in (7, 19, 41)
    ]


def _auxiliary_probe_spec(
    *,
    model: str = "run:source",
    pairs: Any = None,
    artifact_sets: Any = None,
    extra_params: dict[str, Any] | None = None,
) -> Any:
    params: dict[str, Any] = {"alpha": 1.0, "scale_targets": False}
    params["artifact_sets"] = (
        artifact_sets
        if artifact_sets is not None
        else {"random_encoder_features": _auxiliary_feature_pairs() if pairs is None else pairs}
    )
    params.update(extra_params or {})
    return parse_run(
        {
            "kind": "instrument",
            "name": "auxiliary_static_probe",
            "why": "prove structural auxiliary preflight before model resolution",
            "model": model,
            "dataset": "synthetic",
            "instrument": "probing/static_probe",
            "params": params,
        }
    )


def test_auxiliary_preflight_accepts_measure_var_keyword_binding() -> None:
    from worldmodel_dx.core.runner.preflight import validate_auxiliary_declaration

    def measure(**kwargs: Any) -> None:
        assert "random_encoder_features" in kwargs

    pairs = validate_auxiliary_declaration(
        {"artifact_sets": {"random_encoder_features": _auxiliary_feature_pairs()}},
        primary_model="run:source",
        requires={
            "train": {"artifact": "latents", "split": "train"},
            "test": {"artifact": "latents", "split": "test"},
        },
        measure=measure,
        default_split="test",
    )
    assert [pair.seed for pair in pairs] == [7, 19, 41]


@pytest.mark.parametrize(
    "replacement,expected",
    [
        ({"model": "random:019@primary"}, "seed"),
        ({"model": "random:-1@primary"}, "seed"),
        ({"model": "random:18446744073709551616@primary"}, "seed"),
        ({"model": "random:7@primary"}, "duplicate"),
        ({"model": "random:19@run:source"}, "primary"),
        ({"split": "test"}, "split"),
        ({"alias": "absent"}, "alias"),
        ({"extra": 1}, "keys"),
    ],
)
def test_auxiliary_member_grammar_fails_before_model_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: dict[str, Any],
    expected: str,
) -> None:
    pairs = _auxiliary_feature_pairs()
    pairs[1][0] = {**pairs[1][0], **replacement}
    if "model" in replacement and replacement["model"] != "random:7@primary":
        pairs[1][1]["model"] = replacement["model"]
    if replacement.get("model") == "random:7@primary":
        pairs[1][1]["model"] = "random:7@primary"
    monkeypatch.setattr(
        run_module,
        "resolve_model",
        lambda *_args, **_kwargs: pytest.fail("model resolution preceded auxiliary preflight"),
    )
    with pytest.raises(ValueError, match=expected):
        run_resolved(_auxiliary_probe_spec(pairs=pairs), outputs_root=tmp_path)
    assert not (tmp_path / "runs" / "index.jsonl").exists()


@pytest.mark.parametrize(
    "artifact_sets,expected",
    [
        ({"other_features": []}, "unsupported"),
        (
            {"random_encoder_features": _auxiliary_feature_pairs(), "other_features": []},
            "unsupported",
        ),
        ({"random_encoder_features": _auxiliary_feature_pairs()[:2]}, "exactly three"),
        ([], "mapping"),
    ],
)
def test_auxiliary_set_shape_fails_before_model_resolution(
    tmp_path: Path, artifact_sets: Any, expected: str
) -> None:
    with pytest.raises(ValueError, match=expected):
        run_resolved(_auxiliary_probe_spec(artifact_sets=artifact_sets), outputs_root=tmp_path)
    assert not (tmp_path / "runs" / "index.jsonl").exists()


def test_auxiliary_refuses_non_run_primary_and_raw_feature_collision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run:"):
        run_resolved(_auxiliary_probe_spec(model="synthetic:perfect"), outputs_root=tmp_path)
    with pytest.raises(ValueError, match="random_encoder_features"):
        run_resolved(
            _auxiliary_probe_spec(extra_params={"random_encoder_features": []}),
            outputs_root=tmp_path,
        )
    assert not (tmp_path / "runs" / "index.jsonl").exists()


def test_auxiliary_invalid_later_suite_member_stops_all_model_and_artifact_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = _auxiliary_feature_pairs()
    pairs[2][0]["model"] = "random:041@primary"
    pairs[2][1]["model"] = "random:041@primary"
    spec = parse_run(
        {
            "kind": "suite",
            "name": "auxiliary_preflight_barrier",
            "why": "reject a late malformed pair before any suite work",
            "model": "run:source",
            "dataset": "synthetic",
            "params": {
                "instruments": [
                    {"dummy/latent_norm": {}},
                    {
                        "probing/static_probe": {
                            "alpha": 1.0,
                            "scale_targets": False,
                            "artifact_sets": {"random_encoder_features": pairs},
                        }
                    },
                ]
            },
        }
    )
    monkeypatch.setattr(
        run_module,
        "resolve_model",
        lambda *_args, **_kwargs: pytest.fail("model work preceded suite-wide auxiliary preflight"),
    )
    monkeypatch.setattr(
        run_module,
        "resolve_data",
        lambda *_args, **_kwargs: pytest.fail("data work preceded suite-wide auxiliary preflight"),
    )
    with pytest.raises(ValueError, match="seed"):
        run_resolved(spec, outputs_root=tmp_path)
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "runs" / "index.jsonl").exists()
