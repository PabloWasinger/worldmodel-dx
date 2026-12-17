"""Goal windows: `GoalWindow`, `select_goal_windows`, `save_goal_windows`, `load_goal_windows`
(design "Contracts": goals.py; decision 7, "goal screening lives with the adapter").

Ports `jepa_interp.mpc.goals`'s dataset-mode goal choice (`WMDX_LEGACY_REPO` at `2e5abcb`):
``GoalWindow(episode, start, offset, block_displacement)`` names one evaluation episode --
start at ``start`` of ``episode``, aim ``offset`` steps ahead, at the block displacement that
window covers -- and ``select_goal_windows`` reads states through the data layer (a
`CombinedDataset` and the `DatasetManifest` it was loaded from), screens by block displacement
over ``adapter.state_layout`` names against ``contract.task.min_block_displacement``, and by
``adapter.success`` on the start (a start the adapter already counts as success is not a task:
spec "Goal windows", "no start is a success"), keeping one window per episode as the origin did
so confidence intervals cluster by episode (spec "Goal windows"; decision 7).
``save_goal_windows``/``load_goal_windows`` round-trip the selection so a contract's screening
is computed once.

Two departures from the origin, both because this design carries its own contract instead of a
Hydra config (`contracts.py`, task 2.2):

- No ``validate_goal_offset``/frameskip check: this design's `TaskContract` names no
  frameskip, so the `(goal_offset + 1) % frameskip == 0` rule the origin enforced against
  ``load_chunk``'s reshape has no counterpart here; a caller composing goal windows with a
  particular ``frameskip`` load shape is responsible for a compatible ``goal_offset``.
- The block/object position is looked up by name in ``adapter.state_layout`` instead of a
  fixed ``BLOCK_XY`` slice, since two adapters in this repository name it differently
  (`PushTAdapter`: ``block_x``/``block_y``; `SyntheticWorldAdapter`: ``object_x``/``object_y``).

`port-planning-instruments` task 4.0 (design.md decision 7: "the adapter declares what the
state means") replaced the task-2.2 version's own guess -- a hardcoded `_BLOCK_POSITION_NAMES`
tuple of both known pairs, tried in order against `state_layout` -- with
`adapter.task_position_names`, read directly off the adapter. `add-env-capabilities` task 2.2
(design decision 3) replaces that in turn with `adapter.task_displacement(begins, goals)`, the
`GoalCriterion` capability's own batched displacement: the adapter computes the norm over
whichever state dimensions its task moves (`PushTAdapter`: `block_x`/`block_y`;
`SyntheticWorldAdapter`: `object_x`/`object_y`), so a third adapter needs no change here beyond
declaring `GoalCriterion`.

Row offsets into ``dataset.get_col_data("state")`` come from the cumulative sum of
``dataset.lengths`` (the *combined* per-episode row counts `CombinedDataset` already exposes),
not from the manifest's own episode boundaries, so the lookup is correct regardless of episode
length; ``manifest.episodes(split)`` supplies which combined episode indices to screen, which
requires `dataset` to have been loaded from `manifest`'s own source with every episode selected
-- the shape `worlds.py`'s callers use throughout this artifact.

Implemented by task 2.2, against `tests/core/plans/test_goals.py` (task 2.1): screening by
minimum displacement, screening out free successes, one window per episode, save/load round
trip on the fixture.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, overload

import numpy as np

from worldmodel_dx.core.data.manifest import episode_uid

if TYPE_CHECKING:
    from worldmodel_dx.core.artifacts.plans.contracts import EvaluationContract
    from worldmodel_dx.core.data.composition import CombinedDataset
    from worldmodel_dx.core.data.manifest import DatasetManifest
    from worldmodel_dx.core.env.protocol import EnvAdapter


@dataclass(frozen=True)
class GoalWindow:
    """One evaluation episode: start at `start` of `episode`, aim `offset` steps ahead, at the
    block displacement that window covers."""

    episode: int
    start: int
    offset: int
    block_displacement: float


@dataclass(frozen=True)
class GoalSelectionResult(Sequence[GoalWindow]):
    """Immutable selected goals together with the complete screening population."""

    windows: tuple[GoalWindow, ...]
    visited_episode_ids: tuple[str, ...]
    candidate_start_counts: tuple[tuple[str, int], ...]
    selected_episode_uids: tuple[str, ...]
    screened_out: int
    already_solved: int
    eligible_candidates: int
    not_visited_due_to_episode_cap: tuple[str, ...]
    split: str
    stride: int
    episode_cap: int

    def __len__(self) -> int:
        return len(self.windows)

    def __iter__(self) -> Iterator[GoalWindow]:
        return iter(self.windows)

    @overload
    def __getitem__(self, index: int) -> GoalWindow: ...

    @overload
    def __getitem__(self, index: slice) -> GoalSelectionResult: ...

    def __getitem__(self, index: int | slice) -> GoalWindow | GoalSelectionResult:
        if isinstance(index, slice):
            return GoalSelectionResult(
                windows=self.windows[index],
                visited_episode_ids=self.visited_episode_ids,
                candidate_start_counts=self.candidate_start_counts,
                selected_episode_uids=self.selected_episode_uids[index],
                screened_out=self.screened_out,
                already_solved=self.already_solved,
                eligible_candidates=self.eligible_candidates,
                not_visited_due_to_episode_cap=self.not_visited_due_to_episode_cap,
                split=self.split,
                stride=self.stride,
                episode_cap=self.episode_cap,
            )
        return self.windows[index]

    def to_dict(self) -> dict[str, object]:
        selected = [
            {"episode_uid": uid, "episode": w.episode, "start": w.start, "goal": w.start + w.offset}
            for uid, w in zip(self.selected_episode_uids, self.windows, strict=True)
        ]
        starts = sum(count for _, count in self.candidate_start_counts)
        return {
            "schema": "planning-goal-screening-v1",
            "split": self.split,
            "stride": self.stride,
            "episode_cap": self.episode_cap,
            "visited_episodes": {
                "count": len(self.visited_episode_ids),
                "unit": "episodes",
                "ids": list(self.visited_episode_ids),
            },
            "candidate_start_counts": [
                {"episode_uid": uid, "count": count, "unit": "candidate_starts"}
                for uid, count in self.candidate_start_counts
            ],
            "candidate_starts": {"count": starts, "unit": "candidate_starts"},
            "screened_out": {"count": self.screened_out, "unit": "candidate_starts"},
            "already_solved": {"count": self.already_solved, "unit": "candidate_starts"},
            "eligible_candidates": {"count": self.eligible_candidates, "unit": "candidate_starts"},
            "selected_goals": {"count": len(selected), "unit": "goals", "ids": selected},
            "not_visited_due_to_episode_cap": {
                "count": len(self.not_visited_due_to_episode_cap),
                "unit": "episodes",
                "ids": list(self.not_visited_due_to_episode_cap),
            },
        }


def select_goal_windows(
    dataset: CombinedDataset,
    manifest: DatasetManifest,
    adapter: EnvAdapter,
    *,
    contract: EvaluationContract,
    split: str,
    stride: int,
    rng: np.random.Generator,
) -> GoalSelectionResult:
    """Pick at most one goal window per `split` episode of `manifest` (module docstring; spec
    "Goal windows").

    Screens candidate starts (spaced `stride` steps apart) by block displacement over
    `contract.task.goal_offset` steps against `contract.task.min_block_displacement`, drops any
    candidate whose start `adapter.success`-satisfies its own goal already (a free success), and
    keeps one uniformly random survivor per episode -- one window per episode on purpose (spec
    "Goal windows": "one per episode"; decision 7: confidence intervals cluster by episode).
    Stops once `contract.task.episodes` windows are collected.
    """
    goal_offset = int(contract.task.goal_offset)
    min_displacement = float(contract.task.min_block_displacement)

    states = np.asarray(dataset.get_col_data("state"), dtype=np.float64)
    lengths = list(dataset.lengths)
    row_starts = np.concatenate([[0], np.cumsum(lengths)]).astype(int)

    # Manifest episode IDs are source-local. `CombinedDataset.lengths` and its state rows are
    # compacted to the selected episodes, so translate through the stable UID before indexing.
    compact_by_uid = {uid: compact for compact, uid in enumerate(dataset.episode_uids())}
    selected = []
    for source_episode in manifest.episodes(split):
        uid = episode_uid(manifest.dataset_uid, int(source_episode))
        if uid in compact_by_uid:
            selected.append((uid, compact_by_uid[uid]))
    rng.shuffle(selected)

    windows: list[GoalWindow] = []
    selected_uids: list[str] = []
    visited: list[str] = []
    candidate_counts: list[tuple[str, int]] = []
    screened_out = already_solved = eligible = 0
    for source_uid, episode in selected:
        if len(windows) >= contract.task.episodes:
            break
        visited.append(source_uid)
        if episode >= len(lengths):
            candidate_counts.append((source_uid, 0))
            continue
        length = lengths[episode]
        if length <= goal_offset:
            candidate_counts.append((source_uid, 0))
            continue
        episode_states = states[row_starts[episode] : row_starts[episode + 1]]
        starts = np.arange(0, length - goal_offset, max(1, int(stride)))
        candidate_counts.append((source_uid, int(len(starts))))
        if not len(starts):
            continue

        begins = episode_states[starts]
        goals = episode_states[starts + goal_offset]
        displacement = np.asarray(adapter.task_displacement(begins, goals), dtype=np.float64)

        keep = np.flatnonzero(displacement >= min_displacement)
        screened_out += int(len(starts) - len(keep))
        if not len(keep):
            continue
        # Drop starts that already satisfy the criterion: a free success measures nothing
        # about the model (spec "Goal windows": "no start is a success").
        solved = np.array([adapter.success(begins[i], goals[i]) for i in keep], dtype=bool)
        candidates = keep[~solved]
        already_solved += int(solved.sum())
        eligible += int(len(candidates))
        if not len(candidates):
            continue

        chosen = int(rng.choice(candidates))
        windows.append(
            GoalWindow(
                episode=episode,
                start=int(starts[chosen]),
                offset=goal_offset,
                block_displacement=float(displacement[chosen]),
            )
        )
        selected_uids.append(source_uid)

    not_visited = tuple(uid for uid, _ in selected[len(visited) :])
    return GoalSelectionResult(
        windows=tuple(windows),
        visited_episode_ids=tuple(visited),
        candidate_start_counts=tuple(candidate_counts),
        selected_episode_uids=tuple(selected_uids),
        screened_out=screened_out,
        already_solved=already_solved,
        eligible_candidates=eligible,
        not_visited_due_to_episode_cap=not_visited,
        split=split,
        stride=max(1, int(stride)),
        episode_cap=int(contract.task.episodes),
    )


def save_goal_windows(path: str | Path, windows: list[GoalWindow]) -> Path:
    """Persist an explicit, auditable task set for a controlled comparison, so a contract's
    screening is computed once and reused."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "windows": [asdict(window) for window in windows]}
    output.write_text(json.dumps(payload, indent=2) + "\n")
    return output


def load_goal_windows(path: str | Path) -> list[GoalWindow]:
    """Load a task set written by `save_goal_windows`."""
    payload = json.loads(Path(path).read_text())
    if payload.get("version") != 1 or not isinstance(payload.get("windows"), list):
        raise ValueError("Goal windows file must use schema version 1")
    windows = [GoalWindow(**item) for item in payload["windows"]]
    if not windows:
        raise ValueError("Goal windows cannot be empty")
    episodes = [window.episode for window in windows]
    if len(set(episodes)) != len(episodes):
        raise ValueError("Goal windows require one window per episode")
    if any(window.offset < 1 or window.start < 0 for window in windows):
        raise ValueError("Goal windows require start >= 0 and offset >= 1")
    return windows
