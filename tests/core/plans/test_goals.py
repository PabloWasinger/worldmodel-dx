"""Tests for goal-window screening (design "Contracts": goals.py; decision 7; spec.md
"Goal windows", scenario "Screening").

Screens the shared `synthetic_dataset` fixture (`tests/conftest.py`: 64 episodes, seed 0, the
"mixed" policy) the way `select_goal_windows(dataset, manifest, adapter, *, contract, split,
stride, rng)` is meant to: one `CombinedDataset` source built through `SyntheticSource`, over
a manifest whose `split_salt`/`dataset_uid` are fixed below so `manifest.episodes("test")` is
reproducible -- `[10, 16, 26, 27, 38, 63]`, verified once by direct computation over the raw
fixture and pinned as `_TEST_EPISODES` (a comment on that constant shows the computation).

The two screening tests below hold every other axis (dataset, split, stride, goal_offset)
fixed and vary only `min_block_displacement`, since a walk over the raw fixture's own state
array shows those two thresholds discriminate the two mechanisms of the "Screening" scenario
without depending on which candidate `select_goal_windows` happens to choose per episode:

- At `min_block_displacement=0.3`, exactly episodes `{10, 27, 38, 63}` have any candidate start
  whose object displacement reaches 0.3 over `goal_offset=24` steps; episodes 16 and 26 never
  move the object at all (every one of their candidate starts has displacement `0.0`) and so
  have none. This is an ordinary displacement screen.
- At `min_block_displacement=0.0` -- so the displacement screen alone would admit *any*
  candidate, including a `0.0`-displacement one -- the surviving set is the *same*
  `{10, 27, 38, 63}`: episodes 16 and 26 must still be absent, and the only thing that can
  exclude them at this threshold is the "no start the adapter already counts as success" rule
  (spec "Screening": "no start is a success"), since displacement `0.0` is squarely below the
  fixture's own `success_tolerance = 0.06` and every one of their candidates is such a "free"
  success. A `select_goal_windows` that forgot that rule would keep 16 and 26 here.

Both tests then independently re-derive, from the raw fixture array (not from anything
`select_goal_windows` computed), that every returned window's `block_displacement` matches an
object-position L2 distance and that its start is not already a success -- so a wrong
`block_displacement` value, not just a wrong screen, would also fail them.

Task 2.1's red phase: `goals.py` is still the docstring-only stub task 1.2 wrote, so every
import below fails with `ImportError`. Task 2.2 implements `goals.py` against these tests.
"""

from __future__ import annotations

import json
import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from worldmodel_dx.core.artifacts.plans.contracts import (
    EvaluationContract,
    PlannerContract,
    TaskContract,
)
from worldmodel_dx.core.artifacts.plans.goals import (
    GoalWindow,
    load_goal_windows,
    save_goal_windows,
    select_goal_windows,
)
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import CombinedDataset, LoadedSource, parse_selection
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.world import PushWorld

_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"

_DATASET_UID = "goals-fixture-uid"
_SPLIT_SALT = "test-goals-salt"
_GOAL_OFFSET = 24
_STRIDE = 5

# `DatasetManifest(dataset_uid=_DATASET_UID, n_episodes=64, split_salt=_SPLIT_SALT,
# split_ratios=DEFAULT_SPLIT_RATIOS).episodes("test")` -- fixed by `assign_episode_splits`'s
# hash of `(salt, dataset_uid, episode)` alone, independent of the dataset's own content;
# `test_select_goal_windows_screens_by_min_displacement` checks this assumption still holds.
_TEST_EPISODES = (10, 16, 26, 27, 38, 63)

# Episodes 16 and 26 never move the object at all (module docstring); every other test episode
# has some candidate reaching `min_block_displacement=0.3`, so this is what survives screening
# at both thresholds the two tests below use.
_EXPECTED_SURVIVORS = tuple(ep for ep in _TEST_EPISODES if ep not in (16, 26))

# Object position within the fixture's 4-dim state (`SyntheticWorldAdapter.state_layout` =
# `("agent_x", "agent_y", "object_x", "object_y")`), the same slice `criterion_distance` uses.
_OBJECT = slice(2, 4)

_PLANNER = dict(
    horizon=5,
    num_samples=32,
    n_steps=3,
    topk=8,
    var_scale=1.0,
    receding_horizon=1,
    warm_start=True,
    cost="latent_mse",
    open_loop=False,
)


def _contract(*, min_block_displacement: float, episodes: int = 64) -> EvaluationContract:
    planner = PlannerContract(**_PLANNER)
    task = TaskContract(
        episodes=episodes,
        goal_offset=_GOAL_OFFSET,
        eval_budget=64,
        min_block_displacement=min_block_displacement,
    )
    contract = EvaluationContract(
        protocol="v3", mode="closed_loop", selector="latent_mse", seed=0, planner=planner, task=task
    )
    contract.validate()
    return contract


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, DatasetManifest]:
    """One-source composition over `dataset` through `SyntheticSource`, the same pattern
    `tests/core/test_producers.py::_composition` uses, with `dataset_uid`/`split_salt` fixed
    so `manifest.episodes("test")` is `_TEST_EPISODES` (module docstring)."""
    source = SyntheticSource(dataset, dataset_uid=_DATASET_UID, name="goals-fixture")
    manifest = DatasetManifest(
        dataset_id="goals-fixture",
        content_hash="sha256:0",
        dataset_uid=_DATASET_UID,
        n_episodes=len(source.lengths),
        split_salt=_SPLIT_SALT,
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    return combined, manifest


def _states_at(dataset: SyntheticDataset, window: GoalWindow) -> tuple[np.ndarray, np.ndarray]:
    """The raw `(begin, goal)` state pair a window names, read directly off `dataset.state`
    (not through anything `select_goal_windows` itself computed)."""
    max_steps = dataset.config.max_steps
    row = window.episode * max_steps + window.start
    return dataset.state[row], dataset.state[row + window.offset]


def _assert_window_is_consistent(
    window: GoalWindow,
    dataset: SyntheticDataset,
    adapter: SyntheticWorldAdapter,
    *,
    threshold: float,
) -> None:
    """Independently re-derives `block_displacement` and the "not already a success" rule from
    the raw fixture array for one returned window (module docstring)."""
    begin, goal = _states_at(dataset, window)
    expected_displacement = float(np.linalg.norm(goal[_OBJECT] - begin[_OBJECT]))

    assert window.offset == _GOAL_OFFSET
    assert window.block_displacement == pytest.approx(expected_displacement, abs=1e-5)
    assert window.block_displacement >= threshold
    assert not adapter.success(begin, goal)


def test_select_goal_windows_screens_by_min_displacement(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """spec "Screening": every window's displacement meets the contract's minimum, and the
    fixture's two static-object episodes (16, 26) never do (module docstring)."""
    dataset, manifest = _composition(synthetic_dataset)
    assert sorted(manifest.episodes("test")) == list(_TEST_EPISODES), (
        "the split fixture assumption module docstring documents no longer holds"
    )
    adapter = SyntheticWorldAdapter(PushWorld(SyntheticConfig()))
    contract = _contract(min_block_displacement=0.3)

    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="test",
        stride=_STRIDE,
        rng=np.random.default_rng(0),
    )

    assert sorted(w.episode for w in windows) == list(_EXPECTED_SURVIVORS)
    assert len({w.episode for w in windows}) == len(windows)  # spec: no episode appears twice
    for window in windows:
        _assert_window_is_consistent(window, synthetic_dataset, adapter, threshold=0.3)


def test_select_goal_windows_screens_out_free_successes(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """spec "Screening": "no start is a success" -- at `min_block_displacement=0.0` the
    displacement screen alone would admit episodes 16 and 26 (every candidate start there has
    displacement exactly `0.0`, which is `>= 0.0`); they must still be excluded because every
    one of those candidates is already a success (module docstring)."""
    dataset, manifest = _composition(synthetic_dataset)
    adapter = SyntheticWorldAdapter(PushWorld(SyntheticConfig()))
    contract = _contract(min_block_displacement=0.0)

    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="test",
        stride=_STRIDE,
        rng=np.random.default_rng(0),
    )

    episodes = {w.episode for w in windows}
    assert sorted(episodes) == list(_EXPECTED_SURVIVORS)
    assert 16 not in episodes, "every candidate of episode 16 is a free success"
    assert 26 not in episodes, "every candidate of episode 26 is a free success"
    assert len(episodes) == len(windows)  # spec: no episode appears twice
    for window in windows:
        _assert_window_is_consistent(window, synthetic_dataset, adapter, threshold=0.0)


def test_select_goal_windows_maps_noncontiguous_source_ids_to_compact_rows(
    synthetic_dataset: SyntheticDataset,
) -> None:
    """Source episode IDs select the right rows, while windows retain compact execution IDs."""
    source = SyntheticSource(synthetic_dataset, dataset_uid=_DATASET_UID, name="goals-fixture")
    manifest = DatasetManifest(
        dataset_id="goals-fixture",
        content_hash="sha256:0",
        dataset_uid=_DATASET_UID,
        n_episodes=len(source.lengths),
        split_salt=_SPLIT_SALT,
        created="2026-06-10T00:00:00+00:00",
    )
    source_episodes = (10, 27, 38)
    dataset = CombinedDataset([LoadedSource(source, manifest, frozenset(source_episodes))])
    adapter = SyntheticWorldAdapter(PushWorld(SyntheticConfig()))
    contract = _contract(min_block_displacement=0.3)

    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="test",
        stride=_STRIDE,
        rng=np.random.default_rng(0),
    )

    assert len(windows) == len(source_episodes)
    assert {window.episode for window in windows} == {0, 1, 2}
    assert {dataset.episode_uids()[window.episode] for window in windows} == {
        f"{_DATASET_UID}:{episode}" for episode in source_episodes
    }
    for window in windows:
        source_episode = int(dataset.episode_uids()[window.episode].rsplit(":", 1)[1])
        row = source_episode * synthetic_dataset.config.max_steps + window.start
        begin = synthetic_dataset.state[row]
        goal = synthetic_dataset.state[row + window.offset]
        displacement = float(np.linalg.norm(goal[_OBJECT] - begin[_OBJECT]))
        assert window.block_displacement == pytest.approx(displacement, abs=1e-5)
        assert displacement >= 0.3
        assert not adapter.success(begin, goal)


def test_save_and_load_goal_windows_round_trips(tmp_path) -> None:
    windows = [
        GoalWindow(episode=10, start=10, offset=_GOAL_OFFSET, block_displacement=0.371),
        GoalWindow(episode=27, start=0, offset=_GOAL_OFFSET, block_displacement=0.478),
        GoalWindow(episode=63, start=40, offset=_GOAL_OFFSET, block_displacement=1.079),
    ]

    path = save_goal_windows(tmp_path / "goal_windows.json", windows)
    assert path.exists()

    loaded = load_goal_windows(path)
    assert loaded == windows


def test_goal_selection_records_units_and_unvisited_cap_population(
    synthetic_dataset: SyntheticDataset,
) -> None:
    dataset, manifest = _composition(synthetic_dataset)
    adapter = SyntheticWorldAdapter(PushWorld(SyntheticConfig()))
    all_episodes = tuple(sorted(str(uid) for uid in dataset.episode_uids()))

    complete = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=_contract(min_block_displacement=0.3),
        split="test",
        stride=_STRIDE,
        rng=np.random.default_rng(0),
    )
    assert type(complete).__name__ == "GoalSelectionResult"
    assert isinstance(complete.windows, tuple)
    record = complete.to_dict()
    assert record["schema"] == "planning-goal-screening-v1"
    assert record["visited_episodes"]["unit"] == "episodes"
    assert record["candidate_starts"]["unit"] == "candidate_starts"
    assert record["screened_out"]["unit"] == "candidate_starts"
    assert record["already_solved"]["unit"] == "candidate_starts"
    assert record["eligible_candidates"]["unit"] == "candidate_starts"
    assert record["selected_goals"]["unit"] == "goals"
    assert record["not_visited_due_to_episode_cap"]["unit"] == "episodes"
    assert record["visited_episodes"]["count"] == len(complete.visited_episode_ids)
    assert record["candidate_starts"]["count"] == sum(
        item["count"] for item in record["candidate_start_counts"]
    )
    assert record["selected_goals"]["count"] == len(complete.windows)
    assert set(complete.visited_episode_ids).issubset(all_episodes)

    capped = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=_contract(min_block_displacement=0.3, episodes=1),
        split="test",
        stride=_STRIDE,
        rng=np.random.default_rng(0),
    )
    capped_record = capped.to_dict()
    assert len(capped.windows) == 1
    assert capped_record["visited_episodes"]["count"] < len(manifest.episodes("test"))
    assert capped_record["not_visited_due_to_episode_cap"]["count"] > 0
    assert set(capped.visited_episode_ids).isdisjoint(capped.not_visited_due_to_episode_cap)
    assert set(capped.visited_episode_ids) | set(capped.not_visited_due_to_episode_cap) == set(
        uid
        for uid in dataset.episode_uids()
        if int(uid.rsplit(":", 1)[1]) in manifest.episodes("test")
    )

    with pytest.raises(FrozenInstanceError):
        capped.windows = ()


class _ConstantDisplacementAdapter:
    """A minimal fake `GoalCriterion` whose `task_displacement` is a fixed constant, never a
    computation over `state_layout` names (`add-env-capabilities` design decision 3): proves
    `select_goal_windows` screens by calling `adapter.task_displacement(begins, goals)` rather
    than any hardcoded coordinate pair. `success` always refuses, so nothing is dropped as a
    free success and the screen alone decides survival."""

    env_id = "fake/ConstantDisplacement-v1"
    state_layout = ("a", "b")
    state_kinds = ("linear", "linear")
    action_dim = 1
    state_columns = ("state",)

    def __init__(self, displacement: float) -> None:
        self.displacement = displacement

    def reset(self, *, seed=None, options=None):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError

    def get_state(self):
        raise NotImplementedError

    def set_state(self, state) -> None:
        raise NotImplementedError

    def success(self, state, goal_state) -> bool:
        return False

    def criterion_distance(self, state, goal_state) -> float:
        raise NotImplementedError

    def task_displacement(self, start_states: np.ndarray, goal_states: np.ndarray) -> np.ndarray:
        return np.full(len(start_states), self.displacement, dtype=np.float64)


@pytest.mark.parametrize("displacement", [0.0, 10.0])
def test_select_goal_windows_screens_by_calling_adapter_task_displacement(
    synthetic_dataset: SyntheticDataset, displacement: float
) -> None:
    """spec "Screening": screening reads displacement from the adapter, never a hardcoded
    coordinate pair (module docstring, `add-env-capabilities` task 2.2 failure mode "screening
    still reads a hardcoded coordinate pair"). A fake adapter whose `task_displacement` returns
    a fixed constant proves this: at `min_block_displacement=5.0`, every episode survives when
    the constant is `10.0` (above threshold) and none survive when it is `0.0` (below), for
    *every* episode -- including 16 and 26, whose real object never moves, which the real
    `SyntheticWorldAdapter` would still screen out identically at low displacement. A
    `select_goal_windows` that ignored `adapter.task_displacement` and computed its own
    `object_x`/`object_y` norm instead would disagree with this fake's constant and fail here.
    """
    dataset, manifest = _composition(synthetic_dataset)
    adapter = _ConstantDisplacementAdapter(displacement)
    contract = _contract(min_block_displacement=5.0)

    windows = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="test",
        stride=_STRIDE,
        rng=np.random.default_rng(0),
    )

    if displacement >= 5.0:
        assert len(windows) == len(_TEST_EPISODES)
        assert all(w.block_displacement == pytest.approx(displacement) for w in windows)
    else:
        assert len(windows) == 0


@pytest.fixture(scope="module")
def legacy_outputs() -> Path:
    """`WMDX_LEGACY_OUTPUTS`; skips (not just marks) when unset, the same convention
    `test_plans_reference.py` uses so CI never touches the stored outputs tree."""
    value = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not value:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(value)


@pytest.mark.slow
def test_pusht_selection_unchanged(legacy_outputs: Path) -> None:
    """`add-env-capabilities` task 2.2, failure mode "PushT's selected windows, displacements
    or screening counts change": `select_goal_windows` against the same PushT reference source
    and ten-episode `configs/mpc_eval_v3.yaml` contract `test_plans_reference.py`'s closed-loop
    smoke uses (`split="test"`, `stride=5`, `seed=0`) must select the identical windows,
    displacements and screening counts recorded in `tests/fixtures/
    pusht_goal_windows_reference.json` -- computed once, by direct execution of this same code
    path (`goals.py::select_goal_windows` calling `PushTAdapter.task_displacement`, which
    computes the norm over `block_x`/`block_y` exactly as the pre-`add-env-capabilities`
    hardcoded lookup did), before task 2.2's own `_task_position_indices` removal. A future
    change to `goals.py` or `PushTAdapter.task_displacement` that shifts which windows get
    selected, their displacements, or the screening counts fails this test.
    """
    from worldmodel_dx.core.artifacts.plans.worlds import WorldSpec, build_adapter
    from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec, load_composition

    dataset_path = legacy_outputs / "data" / "pusht_weak_10k_64_swm__PushT-v1.lance"
    spec = CompositionSpec(sources=[SourceSpec(str(dataset_path))], num_steps=4, frameskip=5)
    dataset = load_composition(spec)
    manifest = dataset.sources[0].manifest

    world_spec = WorldSpec.from_manifest(manifest)
    assert world_spec.env_id == "swm/PushT-v1"
    adapter = build_adapter(world_spec, render_size=64, frameskip=5)
    adapter.reset(seed=0)

    contract = _contract(min_block_displacement=20.0, episodes=10)

    result = select_goal_windows(
        dataset,
        manifest,
        adapter,
        contract=contract,
        split="test",
        stride=_STRIDE,
        rng=np.random.default_rng(0),
    )

    expected = json.loads((_FIXTURE_DIR / "pusht_goal_windows_reference.json").read_text())

    assert [
        {
            "episode": w.episode,
            "start": w.start,
            "offset": w.offset,
            "block_displacement": w.block_displacement,
        }
        for w in result
    ] == expected["windows"]
    assert list(result.visited_episode_ids) == expected["visited_episode_ids"]
    assert list(result.selected_episode_uids) == expected["selected_episode_uids"]
    assert result.screened_out == expected["screened_out"]
    assert result.already_solved == expected["already_solved"]
    assert result.eligible_candidates == expected["eligible_candidates"]
