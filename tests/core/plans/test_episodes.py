"""Tests for episode reconstruction and model-rate context (design "Contracts": episodes.py;
decision 2; spec.md "Closed loop with audited candidates"). Port of `tests/test_mpc_episodes.py`
at `2e5abcb`, narrowed to this design's own `episodes.py` surface (design.md "Contracts":
"`context_indices`, `replay_to_start(adapter, episode, start)`, `ModelContext`" -- only these
three symbols, not the origin module's wider one):

- `collection_order_actions` is dropped: it undid a writer-specific quirk of swm's
  `World.collect` (the action that produced row 0 was stored rotated to the last row);
  `worldmodel_dx.synthetic.data.collect` never does that -- `action[row]` is already the action
  that produced `state[row + 1]` from `state[row]` (`data.py`'s own docstring:
  `action_alignment == "applied_after_observation"`), exactly the alignment `episodes.py`'s own
  module docstring (task 1.2's stub) and the legacy origin both assume in the first place.
- `take_replayable` is dropped with it: the origin needed a semantic preflight because its
  `replay_to_start` recreated the hidden state by stepping actions through a real env and could
  raise `RuntimeError` on a corrupt episode (a tolerance check against `REPLAY_ATOL`); this
  design's `replay_to_start` sets the state directly through `EnvAdapter.set_state`, which the
  protocol guarantees is exact (`protocol.py`: "`set_state(state)`... `get_state()` afterward
  returns it bitwise") -- there is nothing left that can fail semantically, so nothing left to
  filter.
- `context_indices` is ported verbatim: a pure function of its own arguments, unaffected by
  either departure above.
- `ModelContext` (`frames`/`actions` deques, `append_step`, `.info()`) is ported near-verbatim:
  the class's own rolling-window bookkeeping is adapter-independent. `ModelContext.from_episode`
  keeps the origin's `history_size`/`action_block` parameter names, since `worlds.py` and
  `cost.py` (task 3.2, already implemented) already use `action_block` for the same concept.
- `replay_to_start` is new (task 4.1): the origin's version needed a live env and a replay-
  tolerance check; this one is tested directly against `SyntheticWorldAdapter`, checking the one
  property the stub's own module docstring promises -- after the call, the adapter is genuinely
  *at* the recorded row (not merely a value read back), ready for the planner and the oracle to
  act from.

Task 4.1's red phase: `episodes.py` is still the docstring-only stub task 1.2 wrote, so every
import below fails with `ImportError`. Task 4.2 implements `episodes.py` against these tests.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from worldmodel_dx.core.artifacts.plans.episodes import (
    ModelContext,
    context_indices,
    replay_to_start,
)
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.world import PushWorld


def test_context_indices_end_at_start_and_follow_frameskip() -> None:
    """Origin: `test_context_indices_end_at_start_and_follow_frameskip` -- a pure function,
    ported verbatim (module docstring). Early starts repeat frame zero rather than going
    negative: goal-window selection normally provides enough history, but padding keeps the
    helper total."""
    assert context_indices(start=17, history_size=3, frameskip=5) == [7, 12, 17]
    assert context_indices(start=4, history_size=3, frameskip=5) == [0, 0, 4]


def test_model_context_keeps_raw_actions_until_policy_normalization() -> None:
    """Origin: `test_live_context_keeps_raw_actions_until_policy_normalization`. `append_step`
    accumulates raw per-step actions into one block of `action_block` steps flattened, and only
    promotes a new frame at each block boundary; `.info()` exposes both stacked, with no
    normalization applied here -- that is `cost.py`'s/the solver's job, not the context's own."""
    context = ModelContext(
        history_size=3,
        action_block=2,
        frames=deque([np.zeros((2, 2, 3))] * 3, maxlen=3),
        actions=deque([np.zeros(4)] * 2, maxlen=2),
    )

    context.append_step(np.ones((2, 2, 3)), np.array([3.0, 4.0]))
    context.append_step(np.full((2, 2, 3), 2.0), np.array([5.0, 6.0]))

    frames, actions = context.info()
    np.testing.assert_array_equal(actions[-1], np.array([3.0, 4.0, 5.0, 6.0]))
    np.testing.assert_array_equal(frames[-1], np.full((2, 2, 3), 2.0))


def _episode(*, length: int) -> dict[str, np.ndarray]:
    """A minimal, hand-built per-episode dict: `episode["pixels"]` CHW (matching
    `SyntheticDataset.pixels`'s own `(N, 3, canvas, canvas)` storage, module docstring, so
    `ModelContext.from_episode`'s CHW -> HWC conversion -- the same one the origin's own
    `from_episode` applies -- produces the frame this test expects), `episode["action"]` raw
    per-step. Row `t` is filled with the constant value `t` (pixels) / `[t, -t]` (action) so a
    returned frame or action block identifies which row it came from."""
    pixels = np.stack([np.full((3, 2, 2), float(t)) for t in range(length)])
    action = np.stack([np.array([float(t), -float(t)]) for t in range(length)])
    return {"pixels": pixels, "action": action}


def test_model_context_from_episode_reads_frames_and_action_blocks_at_context_indices() -> None:
    """`ModelContext.from_episode` builds its `frames`/`actions` deques from
    `context_indices(start=start, history_size=history_size, frameskip=action_block)` applied to
    one episode's own recorded rows (module docstring). With `history_size=2, action_block=1`,
    `start=5` names context rows `[4, 5]` (`context_indices(start=5, history_size=2,
    frameskip=1) == [4, 5]`, confirmed directly above): `frames` holds rows 4 and 5, and
    `actions` (`maxlen = history_size - 1 = 1`) holds the single action block between them --
    row 4's own raw action, the one that advanced state 4 to state 5."""
    episode = _episode(length=8)

    context = ModelContext.from_episode(episode, start=5, history_size=2, action_block=1)

    frames, actions = context.info()
    assert frames.shape == (2, 2, 2, 3)  # (T=2, H, W, C)
    np.testing.assert_array_equal(frames[0], np.full((2, 2, 3), 4.0))
    np.testing.assert_array_equal(frames[1], np.full((2, 2, 3), 5.0))
    assert actions.shape == (1, 2)  # (T - 1 = 1, action_block * action_dim = 2)
    np.testing.assert_array_equal(actions[0], np.array([4.0, -4.0]))


def test_replay_to_start_sets_the_adapters_live_state_exactly() -> None:
    """spec.md "Closed loop with audited candidates": "An episode SHALL replay exactly to its
    start" (module docstring: `adapter.set_state`, no action replay or tolerance check needed --
    `EnvAdapter.set_state`'s own protocol contract already guarantees the round trip is exact).

    Rolls a real episode through `SyntheticWorldAdapter` to get a self-consistent
    `episode["state"]`/`episode["action"]` pair, then checks both that `replay_to_start` returns
    the recorded row and that it is the adapter's *live* state afterward, not merely a value it
    read: stepping from there with that row's own recorded action must reproduce a fresh
    `adapter.simulate` call from the same recorded state, which only holds if the adapter's
    internal state was actually set, not just inspected.
    """
    config = SyntheticConfig()
    adapter = SyntheticWorldAdapter(PushWorld(config))
    adapter.reset(seed=0)

    states = [adapter.get_state()]
    actions = []
    for step in range(6):
        action = np.array([0.03, -0.01]) if step % 2 == 0 else np.array([-0.02, 0.02])
        adapter.step(action)
        states.append(adapter.get_state())
        actions.append(action)
    episode = {"state": np.stack(states), "action": np.stack(actions)}

    start = 3
    returned = replay_to_start(adapter, episode, start)

    np.testing.assert_array_equal(returned, episode["state"][start])
    np.testing.assert_array_equal(adapter.get_state(), episode["state"][start])

    next_action = episode["action"][start]
    expected_next_state = adapter.simulate(episode["state"][start], next_action[np.newaxis])[0]
    adapter.step(next_action)
    np.testing.assert_array_equal(adapter.get_state(), expected_next_state)
