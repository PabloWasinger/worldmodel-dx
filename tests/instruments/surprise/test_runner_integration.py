"""Integration test for `surprise/voe` through the runner.

Runs `run_resolved` on `model: synthetic:perfect`, `dataset: synthetic`, `instrument:
surprise/voe` -- the single public entry point through which a resolved YAML actually
executes, exercising the real registry discovery, artifact production and `metrics.json`
write-out end to end (mirrors `tests/core/test_runner.py`'s own "instrument run end to
end" test, `test_instrument_run_end_to_end_produces_artifact_metrics_config_and_provenance`,
scoped to this change's own real instrument instead of the dummy one it uses).

`perfect`'s predictor reproduces the true next latent exactly (`tests/core/
test_surprise.py`'s own "the `perfect` real surprise is below 1e-6" known answer). The
runner integration therefore checks the artifact's causal wiring: a changed substituted
target has positive violated error over zero real error, while an unchanged target is an
exact tie. The synthetic fixture can contain zero-motion windows where a violation's target
is unchanged, so a pooled AUROC threshold would conflate target-change availability with
the instrument's separation behavior. The exact 1.0/0.5 known answers, free of per-window
forward-pass noise, remain `tests/instruments/surprise/test_voe.py`'s job over constructed
arrays; this file owns runner discovery, artifact resolution, dispatch, and `metrics.json`.

The runner currently invokes transform controls as a compatibility path; task 4 replaces
that duplicate dispatch with internal result references. This integration test therefore
checks the primary global-v2 measurement and its matched diagnostics through the existing
runner seam without treating duplicate control entries as independent measurements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunKind

_INSTRUMENT = "surprise/voe"
_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"
_VIOLATIONS = ("freeze", "time_reversal", "target_teleport", "cross_episode")

#: Enough test windows across enough episodes for `cross_episode` to always find a
#: different-episode partner within a batch (`instruments/_common/violations.py`;
#: `tests/core/test_surprise.py`'s own concern over the same requirement), while staying
#: small enough for the four extra `encode` calls per window (one per violation,
#: `core/artifacts/surprise.py::_compute_errors`) to run in well under a second.
_BUDGET = Budget(n_windows=64)

_METRICS_FIELDS = {"auroc", "auroc_ci", "auroc_distance_matched", "auroc_valid_action", "n"}


def _instrument_mapping() -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": "surprise_voe_on_synthetic_perfect",
        "why": "known-answer check of the ported VoE instrument on the fixture "
        "(spec.md 'VoE instrument' -> 'Known answers')",
        "instrument": _INSTRUMENT,
        "model": _MODEL_REF,
        "dataset": _DATA_REF,
        "split": "test",
    }


def test_surprise_voe_run_end_to_end_separates_changed_targets_on_perfect(
    tmp_path: Path,
) -> None:
    spec = parse_run(_instrument_mapping())

    record = run_resolved(spec, outputs_root=tmp_path, budget=_BUDGET)

    assert record.kind == RunKind.INSTRUMENT

    # "the run directory holds the resolved config.yaml" (mirrors test_runner.py's own
    # instrument-run-end-to-end assertion).
    run_dir = Path(record.run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["instrument"] == _INSTRUMENT
    assert config["why"] == spec.why

    # One `surprise` artifact was produced and indexed (design "Contracts": `requires.yaml`
    # names a single alias, `surprise`).
    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    artifact_refs = [entry for entry in indexed.inputs if entry.startswith("artifact:")]
    assert len(artifact_refs) == 1
    store = ArtifactStore(tmp_path)
    artifact = store.get(artifact_refs[0].removeprefix("artifact:"))
    assert artifact is not None
    assert "surprise_real" in artifact.arrays

    # metrics.json holds one entry per violation, each with the schema design "Contracts"
    # pins. The artifact arrays provide the causal target-change mask: the integration
    # assertion must follow changed versus unchanged targets instead of pooling both cases.
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    instrument_metrics = metrics[_INSTRUMENT]
    assert "protocol" not in instrument_metrics
    real_error = np.asarray(artifact.arrays["surprise_real"])
    np.testing.assert_allclose(real_error, 0.0)

    for violation in _VIOLATIONS:
        assert violation in instrument_metrics, f"missing violation entry {violation!r}"
        entry = instrument_metrics[violation]
        assert _METRICS_FIELDS <= set(entry), f"{violation} is missing field(s): {entry.keys()}"
        assert entry["protocol"] == "global-v2"
        assert entry["n"] > 0
        pixel_distance = np.asarray(artifact.arrays[f"target_distance_pixels_{violation}"])
        latent_distance = np.asarray(artifact.arrays[f"target_distance_latent_{violation}"])
        changed_pixel = pixel_distance > 0
        changed_latent = latent_distance > 0
        np.testing.assert_array_equal(changed_pixel, changed_latent)
        assert changed_pixel.any(), f"{violation} never changed a target"

        violated_error = np.asarray(artifact.arrays[f"surprise_{violation}"])
        changed = changed_pixel
        unchanged = ~changed
        assert np.all(violated_error[changed] > real_error[changed]), (
            f"{violation} has a changed target without positive violated error"
        )
        np.testing.assert_array_equal(violated_error[unchanged], real_error[unchanged])

    assert instrument_metrics["controls"] == {
        "distance_matched": {
            "kind": "internal",
            "paths": [[violation, "auroc_distance_matched"] for violation in _VIOLATIONS],
        },
        "valid_action": {
            "kind": "internal",
            "paths": [[violation, "auroc_valid_action"] for violation in _VIOLATIONS],
        },
    }

    # a second run reuses the same artifact without producing a new one (mirrors
    # test_runner.py's own reuse assertion for the dummy instrument).
    second_record = run_resolved(
        parse_run(_instrument_mapping()), outputs_root=tmp_path, budget=_BUDGET
    )
    second_indexed = find_run(tmp_path, second_record.run_id)
    assert second_indexed is not None
    second_artifact_refs = [e for e in second_indexed.inputs if e.startswith("artifact:")]
    assert second_artifact_refs == artifact_refs
    assert len(list((tmp_path / "artifacts").iterdir())) == 1
