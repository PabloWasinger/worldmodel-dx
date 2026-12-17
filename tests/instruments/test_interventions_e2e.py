"""Runner-integration ("E2E") tests for `add-interventions` task 4.1. Every test below runs a real
instrument
through `run_resolved` on `synthetic:layered` and leaves an indexed `metrics.json`

 -- unlike
`tests/core/test_interventions.py` (tasks 1.1/2.1), which calls `resolve_interventions`/
`apply_interventions` and the producers directly.

Four failure modes this file guards (tasks.md 4.1's own list):

1. **An intervention does not reach an instrument run end to end.** Confirmed empirically
   while writing `test_zero_ablation_degrades_to_the_random_policy_floor` below, before any
   fix: an `ablate: zero` planning request produced the exact same `plans` artifact id as the
   unintervened request, even though task 3.1 already projects the run's own `interventions`
   list onto a model-backed `plans` entry (`preflight.py::with_interventions_entry_params`).
   Two gaps, both in this task's own authorized `core/runner` surface, both fixed here:
   - `preflight.py::validate_plans_declaration`'s own parameter whitelist did not include
     `"interventions"`, so a well-formed request failed static validation before anything
     else ran (`ValueError: plans declaration has unknown parameter(s): interventions`).
   - Past that, `resolve.py::_build_plans_kwargs` *replaces* the plans entry's own parameter
     dict with a fixed keyword set (`adapter`/`windows`/`contract`/`planner`/`cost`/`oracle`/
     `solver`/`screening_stride`) for `produce_plans` (`resolve.py`'s own module docstring:
     "the one place that turns `env` and that dict into the objects `produce_plans` already
     accepts") -- `"interventions"` was never one of those keys, so it was silently dropped
     between static validation and the actual `produce_plans` call, even once validation
     accepted it. Both `closed_loop`'s and `fixed_pool`'s returned dicts now carry
     `"interventions": entry_params.get("interventions", ())` through.
2. **The random control removes as much as the head source.** Guarded by
   `test_project_out_head_source_removes_the_subspace_random_control_does_not` below: the
   head-sourced projection's R2 on a held-out linear probe collapses (<= 0.05) while the
   matched-rank random control's R2 stays high (>= 0.5) -- the two assertions live in one
   test since both runs share the same trained head and are the direct positive/negative
   pair the spec's own two scenarios name together.
3. **Readout steering fails to generalize to a separately trained probe.** Guarded by
   `test_set_readout_target_state_on_the_layered_fixture` below: a second linear head,
   trained with another seed on the *unintervened* activations, still reads the target value
   the first head was steered to, within the spec's own 0.05 mean-absolute-error tolerance.
4. **Planning ignores the ablation.** Guarded by
   `test_zero_ablation_degrades_to_the_random_policy_floor` below (see failure mode 1's own
   fix): the intervened run's success rate falls to the random-policy control's own rate
   (within 0.1), while the oracle and random-policy control artifacts keep the exact ids they
   had without interventions (design decision 5: "Plans controls that never call the model
   are unaffected").

Design decision 8's own escalation clause ("If its success is below the spec's 0.8, the task
escalates instead of loosening the threshold"): the unintervened run's own planner/task
parameters below (`_PLANNER_PARAMS`/`_TASK_PARAMS`, a judgment call this file pins, the same
way `tests/instruments/planning/test_runner_integration.py`'s own module docstring already
pins its planner/task numbers) use `receding_horizon=1` so the unintervened success rate is
comfortably above 0.8 on both CPU and accelerators -- confirmed empirically on CPU across
seeds 0..4 (`[0.875, 1.0, 1.0, 1.0, 1.0]`, min `0.875` over 16 episodes); no threshold was
loosened to reach it, and the test itself asserts the 0.8 floor rather than assuming it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.heads import produce_head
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
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.synthetic.data import SyntheticDataset

_SITE = "encoder.blocks.1.resid_post"
_PROJECTOR_SITE = "projector.out"
_LAYERED_MODEL = "synthetic:layered"
_DATASET_REF = "synthetic"
_DEVICE = "cpu"

# `tests/instruments/heads/test_benchmark.py::_TRAIN_LIMIT`/`_TEST_LIMIT`'s own proven
# window counts for a `column:state` linear head trained on the layered fixture.
_TRAIN_LIMIT = 220
_TEST_LIMIT = 60

# -- planning fixture parameters (design decision 8's own escalation clause; judgment call
# this file pins, `tests/instruments/planning/test_runner_integration.py`'s own precedent) --
_ENV_ID = "synthetic/PushWorld-v1"
_PROTOCOL = "v3"
_SEED = 0
_STRIDE = 3
_PLANNER_PARAMS: dict[str, Any] = {
    "horizon": 6,
    "num_samples": 64,
    "n_steps": 3,
    "topk": 8,
    "var_scale": 1.0,
    "receding_horizon": 1,
    "warm_start": True,
    "cost": "latent_mse",
    "open_loop": False,
}
_TASK_PARAMS: dict[str, Any] = {
    "episodes": 16,
    "goal_offset": 5,
    "eval_budget": 20,
    "min_block_displacement": 0.02,
}
_CONTRACT_PARAMS: dict[str, Any] = {
    "protocol": _PROTOCOL,
    "mode": "closed_loop",
    "selector": "latent_mse",
    "seed": _SEED,
    "planner": _PLANNER_PARAMS,
    "task": _TASK_PARAMS,
}


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """The one-source composition pattern every producer-level interventions test already
    uses (`tests/core/test_interventions.py::_composition`, `tests/instruments/heads/
    test_benchmark.py::_composition`)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-interventions-e2e-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _layered_model(tmp_path):
    model, identity, _scaler = resolve_model(_LAYERED_MODEL, outputs_root=tmp_path)
    return model, identity


def _train_state_head(
    combined: CombinedDataset,
    spec: CompositionSpec,
    model,
    identity,
    store: ArtifactStore,
    *,
    train_windows,
    test_windows,
    seed: int,
) -> Artifact:
    """A linear `column:state` head at `_SITE`, `tokens: cls` (`tests/instruments/heads/
    test_benchmark.py::_produce_head`'s own pattern) -- the head source every scenario below
    reads rows or a `weight`/`bias`/`target` readout from."""
    return produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=seed,
        device=_DEVICE,
        site=_SITE,
        benchmark="column:state",
        kind="linear",
        tokens="cls",
        selected_train_windows=train_windows,
        selected_test_windows=test_windows,
    )


def _head_predict(head: Artifact, x: torch.Tensor) -> torch.Tensor:
    """The head's own prediction path (`core/artifacts/heads.py::produce_head`: standardize
    the raw activation with the fit-split statistics stored in `meta["standardization"]`, then
    apply the trained `nn.Linear`'s raw `weight`/`bias` -- `param.vector` is `weight` row-major
    then `bias`, `out` is `test_pred`'s last axis, matching how `produce_head` builds `test_x_t`
    before feeding it to the head). This checks the head as trained, independently of
    `core/model/interventions.py::_linear_head_weight_bias`'s folded `(W', b')`, which this
    test exists to verify against (design decision 6)."""
    vector = np.asarray(head.arrays["param.vector"], dtype=np.float32)
    out = int(head.arrays["test_pred"].shape[-1])
    f_dim = (vector.shape[0] - out) // out
    weight = torch.as_tensor(vector[: out * f_dim].reshape(out, f_dim))
    bias = torch.as_tensor(vector[out * f_dim :])
    standardization = head.meta["standardization"]
    mean = torch.as_tensor(np.asarray(standardization["mean"], dtype=np.float32))
    std = torch.as_tensor(np.asarray(standardization["std"], dtype=np.float32))
    z = (x - mean) / std
    return z @ weight.T + bias


def _plans_by_contract(record, tmp_path) -> dict[tuple[str, str], Artifact]:
    """`{(mode, selector): Artifact}` for every plans artifact a `certified_success` run
    resolved (`tests/instruments/planning/test_runner_integration.py::
    test_certified_success_runs_through_the_runner_on_the_fixture_contract`'s own pattern)."""
    refs = [
        value.removeprefix("artifact:") for value in record.inputs if value.startswith("artifact:")
    ]
    store = ArtifactStore(tmp_path)
    artifacts = [store.get(reference) for reference in refs]
    assert all(artifact is not None for artifact in artifacts)
    return {
        (
            artifact.meta["inputs"]["contract"]["mode"],
            artifact.meta["inputs"]["contract"]["selector"],
        ): artifact
        for artifact in artifacts
    }


def _certified_success_spec(*, name: str, interventions: list[dict[str, Any]] | None = None):
    params: dict[str, Any] = {"contract": _CONTRACT_PARAMS, "stride": _STRIDE}
    if interventions is not None:
        params["interventions"] = interventions
    return parse_run(
        {
            "kind": "instrument",
            "name": name,
            "why": "add-interventions tasks.md 4.1: interventions must reach planning end to end",
            "instrument": "planning/certified_success",
            "model": _LAYERED_MODEL,
            "dataset": _DATASET_REF,
            "env": _ENV_ID,
            "params": params,
        }
    )


# =================================================================================================
# Scenarios "Removing the state subspace" / "Random control of matched rank" (heads/benchmark,
# probing/layerwise's own retired curve -- unify-probes proposal)
# =================================================================================================


def test_project_out_head_source_removes_the_subspace_random_control_does_not(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "Removing the state subspace": `project_out` at `_SITE`, `where: cls`, with a
    `head` source (all output rows of a linear `column: state` head trained at that site)
    applied while `heads/benchmark` probes `projector.out` drives the probe's R2 to at most
    0.05. spec.md "Random control of matched rank": the same run with a `random` source of the
    same rank instead keeps the probe's R2 at at least 0.5 -- guards "the random control
    removes as much as the head source" (tasks.md 4.1's own failure mode)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path)
    train_windows = select_windows(
        combined, "train", limit=_TRAIN_LIMIT, rng=np.random.default_rng(0)
    )
    test_windows = select_windows(combined, "test", limit=_TEST_LIMIT, rng=np.random.default_rng(0))

    head = _train_state_head(
        combined,
        spec,
        model,
        identity,
        store,
        train_windows=train_windows,
        test_windows=test_windows,
        seed=0,
    )
    rank = int(head.arrays["test_pred"].shape[-1])
    latent_dim = int(model.model.latent_dim)

    def _head_benchmark_spec(
        name: str, source: dict[str, Any], params: dict[str, Any] | None = None
    ):
        return parse_run(
            {
                "kind": "instrument",
                "name": name,
                "why": "add-interventions tasks.md 4.1: subspace removal and its random control",
                "instrument": "heads/benchmark",
                "model": _LAYERED_MODEL,
                "dataset": _DATASET_REF,
                "params": {
                    "head": {
                        "sites": [_PROJECTOR_SITE],
                        "tokens": "cls",
                        "kind": "linear",
                        "benchmark": "column:state",
                        "alpha": 1.0,
                        "scale_targets": False,
                    },
                    "task": "regression",
                    "n_resamples": 20,
                    "interventions": [
                        {
                            "site": _SITE,
                            "op": "project_out",
                            "where": "cls",
                            "source": source,
                            **({"params": params} if params else {}),
                        }
                    ],
                },
            }
        )

    head_run_spec = _head_benchmark_spec(
        "interventions-e2e-project-out-head", {"head": {"artifact": head.hash}}
    )
    head_record = run_resolved(head_run_spec, outputs_root=tmp_path)
    head_metrics = load_metrics(head_record.run_id, outputs_root=tmp_path)["heads/benchmark"]
    assert "skipped" not in head_metrics, f"skipped: {head_metrics.get('skipped')!r}"
    head_r2 = head_metrics[_PROJECTOR_SITE]["score"]
    assert head_r2 <= 0.05, (
        f"head-sourced projection left too much of the state readable: {head_r2}"
    )

    random_run_spec = _head_benchmark_spec(
        "interventions-e2e-project-out-random-control",
        {"random": {"seed": 0, "k": rank}},
        params={"f_dim": latent_dim},
    )
    random_record = run_resolved(random_run_spec, outputs_root=tmp_path)
    random_metrics = load_metrics(random_record.run_id, outputs_root=tmp_path)["heads/benchmark"]
    assert "skipped" not in random_metrics, f"skipped: {random_metrics.get('skipped')!r}"
    random_r2 = random_metrics[_PROJECTOR_SITE]["score"]
    assert random_r2 >= 0.5, (
        f"matched-rank random control removed too much of the state: {random_r2}"
    )

    # `metrics.json` is itself the verifiable, repeatable artifact these two runs leave
    # .
    head_disk = load_metrics(head_record.run_id, outputs_root=tmp_path)
    random_disk = load_metrics(random_record.run_id, outputs_root=tmp_path)
    assert head_disk["heads/benchmark"][_PROJECTOR_SITE]["score"] == head_r2
    assert random_disk["heads/benchmark"][_PROJECTOR_SITE]["score"] == random_r2


# =================================================================================================
# Scenario "Target state on the layered fixture" (activations plus two heads)
# =================================================================================================


def test_set_readout_target_state_on_the_layered_fixture(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """spec.md "Target state on the layered fixture": `set_readout` at `_SITE`, `where: cls`,
    with a linear `column: state` head and a target value `y*` produces `activations` for
    that site whose head applied to the stored steered activations reads `y*` within 1e-3,
    and a second linear head trained with another seed on the *unintervened* activations
    reads `y*` within 0.05 mean absolute error -- guards "readout steering fails to
    generalize to a separately trained probe" (tasks.md 4.1's own failure mode)."""
    combined, spec = _composition(synthetic_dataset)
    model, identity = _layered_model(tmp_path)
    store = ArtifactStore(tmp_path)
    train_windows = select_windows(
        combined, "train", limit=_TRAIN_LIMIT, rng=np.random.default_rng(0)
    )
    test_windows = select_windows(combined, "test", limit=_TEST_LIMIT, rng=np.random.default_rng(0))

    head_one = _train_state_head(
        combined,
        spec,
        model,
        identity,
        store,
        train_windows=train_windows,
        test_windows=test_windows,
        seed=0,
    )
    head_two = _train_state_head(
        combined,
        spec,
        model,
        identity,
        store,
        train_windows=train_windows,
        test_windows=test_windows,
        seed=1,
    )
    assert head_one.hash != head_two.hash, "the two heads must be genuinely different fits"

    # A real, plausible standardized state target (head_one's own first test-window target),
    # not an arbitrary out-of-distribution vector -- a linear head trained only on natural
    # data has no reason to generalize outside the distribution it saw.
    target = torch.as_tensor(np.asarray(head_one.arrays["test_target"][0], dtype=np.float32))

    run_spec = parse_run(
        {
            "kind": "instrument",
            "name": "interventions-e2e-set-readout",
            "why": "add-interventions tasks.md 4.1: readout steering must generalize",
            "instrument": "heads/benchmark",
            "model": _LAYERED_MODEL,
            "dataset": _DATASET_REF,
            "params": {
                "head": {
                    "sites": [_PROJECTOR_SITE],
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                    "alpha": 1.0,
                    "scale_targets": False,
                },
                "task": "regression",
                "n_resamples": 20,
                "interventions": [
                    {
                        "site": _SITE,
                        "op": "set_readout",
                        "where": "cls",
                        "source": {"head": {"artifact": head_one.hash}},
                        "params": {"target": target.tolist()},
                    }
                ],
            },
        }
    )
    # `heads/benchmark` reuses the runner's own `activations` production for `projector.out`
    # (`add-model-sites` design.md decision 8), but the steered array this scenario checks is
    # the intervention's own site, `_SITE` -- produced directly here (not through the
    # instrument) so this test reads the exact stored, steered array the spec names, computed
    # with the runner's own store (`ArtifactStore(tmp_path)`, matching `run_resolved`'s own
    # convention) so a `metrics.json`-producing run below shares its cache.
    artifact = produce_activations(
        store,
        model,
        dict(identity),
        combined,
        spec,
        split="test",
        limit=None,
        seed=0,
        device=_DEVICE,
        sites=[_SITE],
        selected_windows=test_windows,
        interventions=[
            {
                "site": _SITE,
                "op": "set_readout",
                "where": "cls",
                "source": {"head": {"artifact": head_one.hash}},
                "params": {"target": target.tolist()},
            }
        ],
    )
    steered_cls = torch.as_tensor(np.asarray(artifact.arrays[f"act.{_SITE}"], dtype=np.float32))

    readout_one = _head_predict(head_one, steered_cls)
    assert torch.allclose(readout_one, target.expand_as(readout_one), atol=1e-3), (
        f"the steered head itself does not read the target: max abs diff "
        f"{(readout_one - target).abs().max().item()}"
    )

    readout_two = _head_predict(head_two, steered_cls)
    mae = (readout_two - target).abs().mean().item()
    assert mae <= 0.05, f"the separately trained head does not generalize to the target: mae={mae}"

    # This run's own `metrics.json` (`heads/benchmark` on the steered site's projection)
    # leaves the indexed, repeatable artifact this test's own module docstring promises.
    record = run_resolved(run_spec, outputs_root=tmp_path)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)["heads/benchmark"]
    assert "skipped" not in metrics, f"skipped: {metrics.get('skipped')!r}"
    assert _PROJECTOR_SITE in metrics


# =================================================================================================
# Scenario "Zero ablation of the layered latent" (planning/certified_success)
# =================================================================================================


def test_zero_ablation_degrades_to_the_random_policy_floor(tmp_path) -> None:
    """spec.md "Zero ablation of the layered latent": `planning/certified_success` on
    `synthetic:layered` with `ablate: zero` at `_SITE` (`where: all`, design decision 8:
    "makes every latent zero") has a success rate at most the random-policy control's own
    rate plus 0.1; the unintervened run's success is at least 0.8 (design decision 8's own
    escalation clause -- the module docstring above records why this holds without loosening
    the threshold); and the oracle and random control artifact ids equal those of the
    unintervened run (design decision 5: "Plans controls that never call the model are
    unaffected") -- guards "planning ignores the ablation" (tasks.md 4.1's own failure mode)."""
    baseline_spec = _certified_success_spec(name="interventions-e2e-planning-baseline")
    baseline_record = run_resolved(baseline_spec, outputs_root=tmp_path)
    baseline_metrics = load_metrics(baseline_record.run_id, outputs_root=tmp_path)[
        "planning/certified_success"
    ]
    baseline_success = baseline_metrics["success_rate"]
    if baseline_success < 0.8:
        pytest.fail(
            "design decision 8's escalation clause: the unintervened synthetic:layered "
            f"model's certified planning success ({baseline_success}) fell below the spec's "
            "0.8 floor -- stop and escalate instead of loosening this test's threshold "
            "(specs/interventions/spec.md 'Ablation reaches planning')."
        )

    ablate_spec = _certified_success_spec(
        name="interventions-e2e-planning-zero-ablation",
        interventions=[{"site": _SITE, "op": "ablate", "where": "all", "params": {"mode": "zero"}}],
    )
    ablate_record = run_resolved(ablate_spec, outputs_root=tmp_path)
    ablate_metrics = load_metrics(ablate_record.run_id, outputs_root=tmp_path)[
        "planning/certified_success"
    ]
    ablate_success = ablate_metrics["success_rate"]

    baseline_plans = _plans_by_contract(baseline_record, tmp_path)
    ablate_plans = _plans_by_contract(ablate_record, tmp_path)

    # The intervened run's primary plans artifact is a genuinely different production.
    assert (
        ablate_plans[("closed_loop", "latent_mse")].hash
        != baseline_plans[("closed_loop", "latent_mse")].hash
    )

    # Its controls never called the model, so they are byte-identical to the unintervened
    # run's own controls -- not merely equal success rates, the same artifact.
    assert ablate_plans[("control", "oracle")].hash == baseline_plans[("control", "oracle")].hash
    assert ablate_plans[("control", "random")].hash == baseline_plans[("control", "random")].hash

    random_policy_final_success = np.asarray(
        baseline_plans[("control", "random")].arrays["episodes.final_success"], dtype=bool
    )
    random_policy_success_rate = float(random_policy_final_success.mean())

    assert ablate_success <= random_policy_success_rate + 0.1, (
        f"zero ablation did not degrade planning to the random-policy floor: "
        f"ablate={ablate_success}, random_policy={random_policy_success_rate}"
    )

    on_disk = load_metrics(ablate_record.run_id, outputs_root=tmp_path)
    assert on_disk["planning/certified_success"]["success_rate"] == ablate_success
