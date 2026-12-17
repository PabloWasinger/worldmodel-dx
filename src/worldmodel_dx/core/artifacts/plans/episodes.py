"""Deterministic reconstruction and model-rate context: `context_indices`,
`replay_to_start(adapter, episode, start)`, `ModelContext` (design "Contracts": episodes.py).

Ports `jepa_interp.mpc.episodes` (`WMDX_LEGACY_REPO` at `2e5abcb`) over `EnvAdapter` instead
of swm's `World`: `replay_to_start` sets the exact state directly via `adapter.set_state`, with
no action replay -- `EnvAdapter.set_state`'s own protocol contract already guarantees the round
trip is exact (`get_state()` afterward returns it bitwise), so the planner and the oracle see
the same live state the dataset recorded from one call, not a replayed trajectory (design
decision 2, "the closed loop runs on the `EnvAdapter`, one environment, sequential episodes" --
"Alternative rejected: swm's vectorized `World`, whose `_set_state` is the checkpoint bug
`simstate.py` was written against"). `ModelContext` carries the `history` frames
`cost.py::LatentMSECost` needs, at model rate.

Two departures from the origin (`tests/core/plans/test_episodes.py`'s own module docstring,
task 4.1):

- `collection_order_actions`/`take_replayable` are dropped: this design's `data.py`
  already stores `action[row]` aligned with `state[row] -> state[row + 1]`
  (`action_alignment == "applied_after_observation"`), and `replay_to_start` sets the state
  directly through `EnvAdapter.set_state`, which the protocol guarantees is exact
  (`get_state()` afterward returns it bitwise) -- there is no replay tolerance left to check.
- `ModelContext.info()` guards the `history_size == 1` case: `actions`'s deque then has
  `maxlen == 0` (no historical action block precedes a single-frame context), so `np.stack`
  on it would raise; `info()` returns an empty `(0, 0)` array instead. This is the fixture's
  own configuration (design "Risks": "the origin's `EnvPool` emitted one frame per step
  (`history_len: 1`)"; `cost.py::LatentMSECost`'s own `history` argument), never exercised in
  the origin's own `history_size=3` default.

Implemented by task 4.2, against a port of `tests/test_mpc_episodes.py` (task 4.1).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from worldmodel_dx.core.env.protocol import EnvAdapter


def context_indices(*, start: int, history_size: int, frameskip: int) -> list[int]:
    """Dataset frame indices for a context ending at `start` (ported verbatim: a pure function
    of its own arguments).

    Early starts repeat frame zero. Goal-window selection normally provides enough history,
    but padding makes the helper total and explicit.
    """
    raw = [
        int(start) - (int(history_size) - 1 - i) * int(frameskip) for i in range(int(history_size))
    ]
    return [max(0, index) for index in raw]


def blocked_action_history(
    indices: Sequence[int], actions: np.ndarray, action_block: int
) -> list[np.ndarray]:
    """One blocked, zero-padded action array per consecutive pair of `indices` (module
    docstring; shared by `ModelContext.from_episode` and `ModelContext.from_rendered_window`,
    which differ only in where their frames come from).

    Public (review fix, `add-lens-goals`, 2026-09-27): `core/artifacts/activations.py`'s own
    `_forward_action_blocks` duplicated this exact convention for a task window's *demonstrated*
    action sequence (`build_task_window_batch`) instead of importing it -- consolidated here,
    the one place both a `ModelContext`'s historical action blocks and a task window's
    demonstrated action blocks are built, with no change to either's own values (the pinned
    plans id/cost tests in `tests/core/test_lens_goals.py` stay green)."""
    blocks = []
    for left, right in zip(indices[:-1], indices[1:], strict=True):
        if right <= left:
            block = np.zeros(action_block * actions.shape[-1], dtype=np.float32)
        else:
            raw = actions[left:right]
            if len(raw) < action_block:
                raw = np.pad(raw, ((action_block - len(raw), 0), (0, 0)))
            block = raw[-action_block:].reshape(-1).astype(np.float32)
        blocks.append(block)
    return blocks


def replay_to_start(adapter: EnvAdapter, episode: dict[str, np.ndarray], start: int) -> np.ndarray:
    """Recreate the exact live state at a recorded row (module docstring; spec.md "Closed loop
    with audited candidates": "An episode SHALL replay exactly to its start").

    Sets `adapter`'s state directly to `episode["state"][start]` -- `EnvAdapter.set_state`'s
    own protocol contract already guarantees the round trip is exact, so unlike the origin's
    action-replay-and-tolerance-check version there is nothing left to reconstruct or verify
    semantically. Returns the adapter's own state after the call (not merely the input value),
    confirming the adapter is genuinely at that row.
    """
    state = np.asarray(episode["state"][int(start)])
    adapter.set_state(state)
    return adapter.get_state()


@dataclass
class ModelContext:
    """Rolling raw observations and actions, exposed at model-step cadence (ported near-
    verbatim: adapter-independent bookkeeping, module docstring)."""

    history_size: int
    action_block: int
    frames: deque
    actions: deque

    @classmethod
    def from_episode(
        cls,
        episode: dict[str, np.ndarray],
        *,
        start: int,
        history_size: int,
        action_block: int,
    ) -> ModelContext:
        """Build a context from one recorded episode's own rows at `context_indices(start=start,
        history_size=history_size, frameskip=action_block)` (module docstring)."""
        indices = context_indices(start=start, history_size=history_size, frameskip=action_block)
        frames = deque(
            [np.asarray(episode["pixels"][index]).transpose(1, 2, 0) for index in indices],
            maxlen=history_size,
        )
        stored = np.asarray(episode["action"])
        blocks = blocked_action_history(indices, stored, action_block)
        return cls(
            history_size=int(history_size),
            action_block=int(action_block),
            frames=frames,
            actions=deque(blocks, maxlen=max(0, history_size - 1)),
        )

    @classmethod
    def from_rendered_window(
        cls,
        adapter: EnvAdapter,
        *,
        episode_states: np.ndarray,
        episode_actions: np.ndarray,
        start: int,
        goal_state: np.ndarray,
        history_size: int,
        action_block: int,
    ) -> ModelContext:
        """Build a context at the same `context_indices(start=start, history_size=history_size,
        frameskip=action_block)` indices and the same blocked action history `from_episode`
        computes, but with each frame rendered fresh through
        `adapter.render_from_state(state, goal_state)` from `episode_states`, never read from a
        dataset-stored pixel frame (`execution.py` module docstring; design decision 1: "context
        indices and action history follow `ModelContext.from_episode`... frames are rendered
        with `adapter.render_from_state`... not read from stored pixels" -- the one deliberate
        difference from the origin, recorded in progress.md).

        `execution.py::run_fixed_pool`'s own way to build a `history_size`-frame context for a
        window with no recorded episode dict handy, only the dataset's own state/action
        columns (module docstring's rendering rule for planning inputs).
        """
        indices = context_indices(start=start, history_size=history_size, frameskip=action_block)
        frames = deque(
            [adapter.render_from_state(episode_states[index], goal_state) for index in indices],
            maxlen=history_size,
        )
        blocks = blocked_action_history(indices, episode_actions, action_block)
        return cls(
            history_size=int(history_size),
            action_block=int(action_block),
            frames=frames,
            actions=deque(blocks, maxlen=max(0, history_size - 1)),
        )

    def append_step(self, frame: np.ndarray, raw_action: np.ndarray) -> None:
        """Add an env step and promote a new model frame at block boundaries (ported
        verbatim)."""
        pending: list[np.ndarray] | None = getattr(self, "_pending", None)
        if pending is None:
            pending = self._pending = []
        pending.append(np.asarray(raw_action, dtype=np.float32))
        if len(pending) < self.action_block:
            return
        self.actions.append(np.stack(pending).reshape(-1))
        self.frames.append(np.asarray(frame))
        pending.clear()

    def info(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(frames, historical_action_blocks)` with batch-free shapes.

        `actions` is `(0, 0)` when `history_size == 1` (module docstring): there is no
        historical action block preceding a single-frame context, and `np.stack` on an empty
        deque would otherwise raise.
        """
        frames = np.stack(self.frames)
        if len(self.actions) == 0:
            return frames, np.zeros((0, 0), dtype=np.float32)
        return frames, np.stack(self.actions)
