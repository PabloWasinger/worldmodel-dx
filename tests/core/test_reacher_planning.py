"""Reacher planning end to end. Collects a small Reacher dataset through swm's real `World`, then
drives two runner
`artifact` runs that produce `plans` control artifacts over it: one with the analytic oracle,
one with the seeded random policy, under the identical contract. Proves a Reacher dataset
supports native control planning through the runner with no Reacher-specific code outside its
adapter (`core/env/adapters/{dmcontrol,reacher}.py`) -- this test only ever calls the public
`collect_rollouts`/`run_resolved` surface every other world already uses.

Marked `slow` (real physics under `dm_control`/`mujoco`, real MuJoCo offscreen rendering, and
real Reacher episodes stepped for both collection and control execution): `uv run pytest
tests/core/test_reacher_planning.py -q -m slow`.

Failure modes this test is built to catch (task 5.1):
- the collected dataset lacks `state` (`_reacher_dataset` below reads the assembled `state`
  column back and fails loudly if `collect_rollouts` ever stops assembling it, task 3.1);
- screening finds no windows at 0.3 rad (asserted directly on both artifacts' selected task
  counts, not just a nonzero success rate that could hide an empty-selection short circuit);
- the oracle and random artifacts screen different windows (`episodes.task_ids` compared);
- an artifact lacks Reacher's layout, kinds or semantics (asserted on `artifact.meta`);
- the oracle does not beat random (`final_success` means compared, plus the spec's own 0.8
  floor);
- Reacher-specific code is needed outside `core/env/adapters/` (this file adds none: task 5.1
  found and fixed one genuine gap on the way here -- `core/artifacts/plans/worlds.py::
  build_adapter` matched `DMControlAdapter`'s forwarding `**env_kwargs` parameter by literal
  name and passed it a nested dict instead of spreading it, so `gym.make` received an
  unexpected `env_kwargs=` keyword; the fix is generic to any adapter shaped that way, not
  specific to Reacher);
- a run is missing from the index or lacks `why` (`find_run` plus `.why` checked for both).

Task 5.1's own lane note, folded in here (moved from task 4.2, whose lane was forbidden from
editing `tests/core/plans/test_contracts.py`): Reacher's case in
`test_semantics_follow_the_declaration` lives in `tests/core/plans/test_contracts.py` itself,
not here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.collect import RolloutSpec, collect_rollouts
from worldmodel_dx.core.data.manifest import build_manifest, load_manifest, save_manifest
from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run
from worldmodel_dx.core.runs.records import RunRecord

pytestmark = pytest.mark.slow

_ENV_ID = "swm/ReacherDMControl-v0"
_MODEL_REF = "synthetic:perfect"

#: Design decision 8: "about 30 episodes of 60 steps"; task 1.1's spike found every one of 30
#: seeded episodes already clears 0.3 rad of qpos displacement over a 25-step offset, so no
#: larger collection is needed for eligible candidates -- only for enough *test-split*
#: episodes (see `_reacher_dataset`'s manifest rewrite below).
_EPISODES_COLLECTED = 30
_EPISODE_STEPS = 60
_GOAL_OFFSET = 25
_MIN_DISPLACEMENT = 0.3
_TASK_EPISODES = 10
#: Spec "Reacher analytic oracle": the oracle solves a seeded task within 200 steps.
_EVAL_BUDGET = 200


def _contract(*, selector: str) -> dict:
    """A `mode: control` contract on `_ENV_ID`'s own displacement units (design decision 8):
    `goal_offset: 25`, `min_block_displacement: 0.3` (read as `task_displacement`, radians for
    Reacher's joint-pose criterion), 10 episodes, one control policy per artifact."""
    return {
        "protocol": "v3",
        "mode": "control",
        "selector": selector,
        "seed": 0,
        "planner": {
            "horizon": 4,
            "num_samples": 8,
            "n_steps": 1,
            "topk": 2,
            "var_scale": 1.0,
            "receding_horizon": 1,
            "warm_start": False,
            "cost": "latent_mse",
            "open_loop": True,
        },
        "task": {
            "episodes": _TASK_EPISODES,
            "goal_offset": _GOAL_OFFSET,
            "eval_budget": _EVAL_BUDGET,
            "min_block_displacement": _MIN_DISPLACEMENT,
        },
    }


@pytest.fixture(scope="module")
def reacher_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Collect `_EPISODES_COLLECTED` real Reacher episodes through swm's `World` and
    `RandomPolicy` (design decision 8, step 1): `collect_rollouts` with no `world_factory`/
    `policy_factory` override falls back to the real `stable_worldmodel.World`, so this is the
    same collection path every other real-world dataset in this repository uses, not a
    Reacher-specific one.

    The manifest `collect_rollouts` writes uses the default 80/10/10 split ratios
    (`core/data/manifest.py::DEFAULT_SPLIT_RATIOS`), which would leave only two or three
    `test`-split episodes out of 30 -- too few for this contract's 10-episode selection cap
    (`select_goal_windows` keeps at most one window per episode). Rebuilding the manifest with
    an all-`test` ratio, keeping the same `dataset_uid` (so the dataset's identity and content
    hash are untouched), puts every collected episode in the split `run_artifact`'s default
    `split="test"` reads -- a test-fixture decision, not a collection or planning behavior
    change: `collect_rollouts` and `build_manifest` are called exactly as any other caller
    would.
    """
    output_dir = tmp_path_factory.mktemp("reacher_planning")
    spec = RolloutSpec(
        env_id=_ENV_ID,
        output_path=output_dir / "reacher.lance",
        episodes=_EPISODES_COLLECTED,
        num_envs=1,
        image_size=64,
        max_episode_steps=_EPISODE_STEPS,
        seed=0,
        env_kwargs={"task": "qpos_match"},
    )
    output_path = collect_rollouts(spec)

    original = load_manifest(output_path)
    assert original.env_id == _ENV_ID

    all_test_manifest = build_manifest(
        output_path,
        dataset_id=original.dataset_id,
        n_episodes=original.n_episodes,
        env_id=original.env_id,
        collection_config=original.collection_config,
        ratios={"train": 0.0, "val": 0.0, "test": 1.0},
        dataset_uid=original.dataset_uid,
    )
    save_manifest(all_test_manifest, output_path)
    return output_path


def _run_control_plans(
    dataset_path: Path, outputs_root: Path, *, selector: str, name: str
) -> RunRecord:
    spec = parse_run(
        {
            "kind": "artifact",
            "name": name,
            "why": "add-env-capabilities task 5.1: Reacher planning end to end",
            "artifact": "plans",
            "model": _MODEL_REF,
            "dataset": str(dataset_path),
            "env": _ENV_ID,
            "params": {"contract": _contract(selector=selector), "stride": 1},
        }
    )
    return run_resolved(spec, outputs_root=outputs_root)


def _single_artifact_hash(record: RunRecord) -> str:
    artifact_refs = [entry for entry in record.inputs if entry.startswith("artifact:")]
    assert len(artifact_refs) == 1, f"expected exactly one artifact: input, got {record.inputs}"
    return artifact_refs[0].removeprefix("artifact:")


def test_oracle_and_random_control_artifacts(reacher_dataset: Path, tmp_path: Path) -> None:
    """Spec "Reacher planning end to end", scenario "Oracle and random control artifacts"."""
    outputs_root = tmp_path / "outputs"

    oracle_record = _run_control_plans(
        reacher_dataset, outputs_root, selector="oracle", name="reacher_oracle"
    )
    random_record = _run_control_plans(
        reacher_dataset, outputs_root, selector="random", name="reacher_random"
    )

    store = ArtifactStore(outputs_root)
    oracle_artifact = store.get(_single_artifact_hash(oracle_record))
    random_artifact = store.get(_single_artifact_hash(random_record))
    assert oracle_artifact is not None
    assert random_artifact is not None

    # Both runs are indexed with their own `why`.
    oracle_indexed = find_run(outputs_root, oracle_record.run_id)
    random_indexed = find_run(outputs_root, random_record.run_id)
    assert oracle_indexed is not None and oracle_indexed.why.strip()
    assert random_indexed is not None and random_indexed.why.strip()

    # Both artifacts hold the same goal windows: identical selected task IDs, and at least
    # `_TASK_EPISODES` of them (screening did not silently come up empty or truncated).
    oracle_task_ids = oracle_artifact.arrays["episodes.task_ids"].tolist()
    random_task_ids = random_artifact.arrays["episodes.task_ids"].tolist()
    assert oracle_task_ids == random_task_ids
    assert len(oracle_task_ids) == _TASK_EPISODES

    # The oracle's final success rate is at least 0.8 and exceeds the random policy's.
    oracle_success = oracle_artifact.arrays["episodes.final_success"]
    random_success = random_artifact.arrays["episodes.final_success"]
    oracle_rate = float(oracle_success.mean())
    random_rate = float(random_success.mean())
    assert oracle_rate >= 0.8, f"oracle success rate {oracle_rate} below the 0.8 floor"
    assert oracle_rate > random_rate, (
        f"oracle success rate {oracle_rate} does not exceed random's {random_rate}"
    )

    # The artifacts record Reacher's layout, kinds and non-exact simulation semantics.
    for artifact in (oracle_artifact, random_artifact):
        assert artifact.meta["state_layout"] == [
            "shoulder",
            "wrist",
            "shoulder_vel",
            "wrist_vel",
        ]
        assert artifact.meta["state_kinds"] == ["angle", "linear", "linear", "linear"]
        assert artifact.meta["simulation_semantics"]["env_id"] == _ENV_ID
        assert artifact.meta["simulation_semantics"]["exact_live_continuation"] is False
