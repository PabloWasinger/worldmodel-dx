"""Reference test for `PushTAdapter.success`/`criterion_distance`.

Loads the real MPC v3 artifact `mpc/v3-20260823-part-b-v3-l4-oracle-cog-n100/episodes.npz` of
the run `tp_pusht_4090_converge_20260616-221527` from `WMDX_LEGACY_OUTPUTS` and, for each of its
100 episodes, checks the ported `success`/`criterion_distance` (`adapters/pusht.py`'s
`is_success`/`threshold_units`, decision 4: "port `simstate.py` unchanged") against the stored
`final_success` flag the origin's own `is_success` computed at collection time: `success(state,
goal_state) == final_success` and `(criterion_distance(state, goal_state) < 1) == final_success`,
the same "below one iff success" invariant the contract tests already pin on hand-built states
(`tests/core/test_env_adapter.py`), now pinned against 100 real trajectories instead. This is
what design.md's risk "[Stored `final_success` was computed by the origin's `is_success`, not by
swm's `eval_state`]" asks for: both implement the same rule, and this test is where a silent
drift between them would show up, per episode, before it reaches a plan or a metric.

Constructs one `PushTAdapter` (headless: `tests/conftest.py` sets `SDL_VIDEODRIVER=dummy`) and
calls only its `success`/`criterion_distance` methods on the stored arrays -- `reset()`/`step()`
never run, since both methods are pure functions of the two state vectors passed in
(`core.md`: "Instruments are pure functions over artifacts") and do not read the adapter's own
environment state.

`slow` and skipped outright (`pytest.skip`, not just the marker) when `WMDX_LEGACY_OUTPUTS` is
unset, the same convention `tests/core/test_lewm_reference.py` and `tests/core/test_runs.py`
already use, so CI -- which never sets it -- never touches the stored outputs tree.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from worldmodel_dx.core.env.adapters.pusht import PushTAdapter

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_EPISODES_RELPATH = Path("mpc") / "v3-20260823-part-b-v3-l4-oracle-cog-n100" / "episodes.npz"
_N_EPISODES = 100


@pytest.mark.slow
def test_pusht_success_reproduces_stored_final_success_on_100_episodes() -> None:
    """spec.md "PushT success reproduced on stored episodes": `success(final_state, goal_state)`
    equals the stored `final_success` flag, and `criterion_distance(final_state, goal_state) < 1`
    agrees with it too, for every one of the 100 stored episodes."""
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")

    episodes_path = Path(legacy_outputs) / "train" / _RUN_ID / _EPISODES_RELPATH
    data = np.load(episodes_path)
    final_states = data["final_states"]
    goal_states = data["goal_states"]
    final_success = data["final_success"]
    assert final_states.shape == (_N_EPISODES, 7)
    assert goal_states.shape == (_N_EPISODES, 7)
    assert final_success.shape == (_N_EPISODES,)

    adapter = PushTAdapter(render_size=64, frameskip=1)

    mismatches: list[tuple[int, bool, bool, bool, float]] = []
    for i in range(_N_EPISODES):
        final_state = final_states[i]
        goal_state = goal_states[i]
        expected = bool(final_success[i])

        success = bool(adapter.success(final_state, goal_state))
        distance = float(adapter.criterion_distance(final_state, goal_state))
        distance_agrees = (distance < 1.0) == expected

        if success != expected or not distance_agrees:
            mismatches.append((i, expected, success, distance_agrees, distance))

    assert not mismatches, (
        f"{len(mismatches)}/{_N_EPISODES} episodes disagree with the stored final_success flag "
        f"(episode, expected, success(), criterion_distance<1 agrees, criterion_distance): "
        f"{mismatches}"
    )
