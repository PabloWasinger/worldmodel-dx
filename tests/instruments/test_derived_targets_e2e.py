"""Runner-integration test for derived targets (`add-derived-targets` tasks.md 4.1;
`specs/site-heads/spec.md` "Derived benchmark", scenario "Derived targets through the
runner").

Failure modes this file guards, past tasks 1-3 (`core/artifacts/targets.py`,
`core/runner/preflight.py::with_derived_targets_entry_params`, `core/artifacts/heads.py`'s
`derived` benchmark and `heads/benchmark`'s circular scoring):

1. The plumbing drops `derived_targets` between the run YAML and the head -- a run whose
   top-level `params.derived_targets` declares `agent_radius`/`agent_bearing` and whose
   `params.head.benchmark` names `derived:<name>` must reach `produce_head` with a resolved
   `DerivedTarget`, not silently fall back to an unresolved or missing one (which would raise
   before any score is written, not leave a stale or wrong score).
2. Excluded counts missing from `metrics.json` -- every one of the four runs below must
   record `n_excluded` (design decision 4: masked windows are reported, never imputed).
3. The depth contrast between sites lost -- `encoder.blocks.0.resid_post` (whose CLS token
   is noise, `synthetic/layered.py`'s own module docstring) must score worse than
   `encoder.blocks.1.resid_post` (whose CLS token carries the state) for both targets: a
   *lower* `agent_radius` R2 and a *higher* `agent_bearing` circular MAE at block 0 than at
   block 1. A bug that always projected the same site's arrays onto every alias, or that
   only ever resolved the first `derived_targets` entry, would collapse this contrast.

Four separate `run_resolved` calls (one `kind: instrument` run per site x target
combination, mirroring `tests/instruments/heads/test_benchmark.py::test_two_head_
configurations_score_through_the_runner_on_the_layered_fixture`'s own runner-integration
pattern) rather than one literal `kind: suite` run: `EvalSuiteRun`'s own schema validator
(`core/runner/schema.py::_instrument_entries_have_strict_shape`) rejects a suite whose
`params.instruments` names the same instrument key (`heads/benchmark`) twice, and the four
entries here differ only in `params.head.site` and `params.head.benchmark`, both entry-level
parameters, not instrument names. Each run's own `why` still names this task, and each
leaves its own indexed, verifiable `metrics.json` (`core/runs/index.py::find_run`) -- the
"repeatable artifact" project rules Testing rules ask an E2E test to leave.

Model `synthetic:layered`, dataset `synthetic` (the runner's own fixed composition,
`resolve.py::_build_synthetic_composition`) -- the same fixture `tests/instruments/heads/
test_benchmark.py` runs its own runner-integration test on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run

_MODEL = "synthetic:layered"
_DATASET = "synthetic"
_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"

#: The run's own top-level `derived_targets` mapping (design.md decision 3), declaring both
#: targets in every run below regardless of which one that run's head benchmarks -- proving
#: that an unused declared target never breaks resolution or projection (spec.md's own
#: proposal.md example, columns narrowed to `SyntheticWorldAdapter.state_layout`'s own
#: `agent_x`/`agent_y`). `min_norm=0.01` keeps nearly every window valid on this fixture
#: (`agent_x`/`agent_y` are rarely exactly at the origin), so the contrast this file checks
#: is depth, not masking.
_DERIVED_TARGETS: dict[str, Any] = {
    "agent_radius": {"op": "norm", "of": ["agent_x", "agent_y"]},
    "agent_bearing": {"op": "direction", "of": ["agent_x", "agent_y"], "min_norm": 0.01},
}


def _run_heads_benchmark(site: str, target_name: str, *, tmp_path: Path) -> dict[str, Any]:
    spec = parse_run(
        {
            "kind": "instrument",
            "name": f"derived_targets_e2e_{site.replace('.', '_')}_{target_name}",
            "why": "tasks.md 4.1: derived targets through the runner",
            "instrument": "heads/benchmark",
            "model": _MODEL,
            "dataset": _DATASET,
            "params": {
                "head": {
                    "site": site,
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": f"derived:{target_name}",
                },
                "derived_targets": _DERIVED_TARGETS,
                "task": "regression",
            },
        }
    )
    record = run_resolved(spec, outputs_root=tmp_path)
    all_metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    metrics = all_metrics["heads/benchmark"]
    assert "skipped" not in metrics, f"{site}/{target_name} was skipped: {metrics.get('skipped')}"

    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert Path(indexed.run_dir).exists()

    return metrics


def test_derived_targets_through_the_runner_reproduce_the_depth_contrast(
    tmp_path: Path,
) -> None:
    """Scenario "Derived targets through the runner": a linear head at
    `encoder.blocks.0.resid_post` and at `encoder.blocks.1.resid_post`, for derived targets
    `agent_radius` (`norm`) and `agent_bearing` (`direction`), both declared in the run's own
    `derived_targets` mapping."""
    block0_radius = _run_heads_benchmark(_BLOCK0, "agent_radius", tmp_path=tmp_path)
    block1_radius = _run_heads_benchmark(_BLOCK1, "agent_radius", tmp_path=tmp_path)
    block0_bearing = _run_heads_benchmark(_BLOCK0, "agent_bearing", tmp_path=tmp_path)
    block1_bearing = _run_heads_benchmark(_BLOCK1, "agent_bearing", tmp_path=tmp_path)

    # Failure mode 2: excluded counts always reach `metrics.json`.
    for metrics in (block0_radius, block1_radius, block0_bearing, block1_bearing):
        assert "n_excluded" in metrics
        assert set(metrics["n_excluded"]) == {"train", "test"}

    # `agent_radius` (`norm`) is linear: no circular fields, ever.
    for metrics in (block0_radius, block1_radius):
        assert "circular_mae_deg" not in metrics
        assert "circular_chance_deg" not in metrics

    # `agent_bearing` (`direction`) is circular: the analytic chance and both circular MAEs
    # are always present.
    for metrics in (block0_bearing, block1_bearing):
        assert metrics["circular_chance_deg"] == 90.0
        assert "circular_mae_deg" in metrics
        assert "control_circular_mae_deg" in metrics

    # Failure mode 3 (the depth contrast) and spec.md's own literal bound: block 0's CLS
    # token is noise (`synthetic/layered.py`'s own module docstring), so its `agent_radius`
    # R2 is at most 0.05.
    assert block0_radius["score"] <= 0.05

    # Block 1's CLS token carries the state: its `agent_radius` R2 is higher than block 0's,
    # and its `agent_bearing` circular MAE is lower than block 0's.
    assert block1_radius["score"] > block0_radius["score"]
    assert block1_bearing["circular_mae_deg"] < block0_bearing["circular_mae_deg"]

    # Failure mode 1: had the run's `derived_targets` failed to reach the head (e.g. an
    # unresolved or missing `derived_target`), `produce_head` would have raised before any
    # of the assertions above ran at all -- reaching this line already proves the plumbing
    # carried the resolved target through every one of the four runs.
