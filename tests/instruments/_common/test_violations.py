"""Tests for `worldmodel_dx.instruments._common.violations` (tasks.md task 2.1).

Task 2.1 asks for two things: the previous repository's own tests of `violations.py`,
ported here, plus a determinism-under-seed test and a history-unchanged test for every
violation. The first part is empty by inspection of the source PR:

    git -C $WMDX_LEGACY_REPO log --oneline origin/main..origin/voe-first-try
        076bb43 voe: rollout free-running + control de distancia (H3)
        1e5ec4a Merge branch 'main' of ... into voe-first-try
        aeab7a3 voe: add VoE/H3 pipeline -- tier-0 violations, citable runner, controls (H3)
        b1ef0e3 loader para windows
        d39e7a4 posix fix -> windows
    git -C $WMDX_LEGACY_REPO show aeab7a3 --stat   # adds src/jepa_interp/voe/violations.py
        (no path under tests/ in the diff)
    git -C $WMDX_LEGACY_REPO ls-tree -r --name-only origin/voe-first-try -- tests
        (29 files, none named after voe or violations)

`aeab7a3` is the commit that introduces `violations.py`; its own diff touches no test
file, and the full `tests/` tree at the branch's head (076bb43, recorded in `progress.md`
as the PR's head commit) carries nothing for `voe` either. So there is nothing to port,
and this file carries only the two properties task 2.1 adds directly.

Names: design.md's "Contracts" fixes the ported registry's four names as `freeze`,
`time_reversal`, `target_teleport` and `cross_episode` (`requires.yaml`:
`artifacts: {surprise: {violations: [freeze, time_reversal, target_teleport,
cross_episode]}}`) -- the third is a rename of the origin's `target_teleport_within_ep`
(`src/jepa_interp/voe/violations.py`'s `TargetTeleportWithinEpViolation.name`); decision 1
("math unchanged") is about the transform each violation computes, not this identifier.

Currently red: `worldmodel_dx.instruments._common.violations` is task 1.1's docstring-only
skeleton, so the import below fails (`ImportError`) before any test runs -- task 2.2 turns
this green by porting `violations.py` itself under these names.
"""

from __future__ import annotations

import pytest
import torch

from worldmodel_dx.instruments._common.violations import (
    CrossEpisodeViolation,
    Window,
    available,
    get,
)

#: The four names design.md's `requires.yaml` fixes for the ported registry.
_VIOLATION_NAMES = ("freeze", "time_reversal", "target_teleport", "cross_episode")

#: Frame count covers every tier-0 violation's own minimum (`time_reversal` needs the most,
#: 3, in the origin's `_require_frames`); batch size and two episode ids give
#: `cross_episode` a different-episode partner for every sample.
_BATCH_SIZE = 4
_NUM_FRAMES = 4
_CHANNELS = 1
_HEIGHT = 2
_WIDTH = 2
_ACTION_DIM = 2
_STATE_DIM = 2
_EPISODE_IDS = (0, 0, 1, 1)


def _sample_window() -> Window:
    """A window whose entries are all distinct (`torch.arange`), so a target-frame swap is
    never accidentally a no-op, and whose two episode ids give `cross_episode` a partner
    for every sample."""
    pixels = torch.arange(
        _BATCH_SIZE * _NUM_FRAMES * _CHANNELS * _HEIGHT * _WIDTH, dtype=torch.float32
    ).reshape(_BATCH_SIZE, _NUM_FRAMES, _CHANNELS, _HEIGHT, _WIDTH)
    action = torch.arange(_BATCH_SIZE * _NUM_FRAMES * _ACTION_DIM, dtype=torch.float32).reshape(
        _BATCH_SIZE, _NUM_FRAMES, _ACTION_DIM
    )
    # Offset so state values never collide with pixel values -- purely for readability
    # under a failed `torch.equal`, not required for correctness.
    state = (
        torch.arange(_BATCH_SIZE * _NUM_FRAMES * _STATE_DIM, dtype=torch.float32) + 1000.0
    ).reshape(_BATCH_SIZE, _NUM_FRAMES, _STATE_DIM)
    episode = torch.tensor(_EPISODE_IDS, dtype=torch.long)
    return Window(pixels=pixels, action=action, state=state, episode=episode)


def test_available_lists_the_four_ported_violations() -> None:
    """design.md's `requires.yaml` fixes this exact set of names."""
    assert available() == sorted(_VIOLATION_NAMES)


@pytest.mark.parametrize("name", sorted(_VIOLATION_NAMES))
def test_violation_is_deterministic_under_its_seed(name: str) -> None:
    """Two calls seeded alike agree bit-for-bit. Only `cross_episode` consumes `rng` (it
    picks a random different-episode partner); the other three ignore it and are
    deterministic by construction, so this holds for all four uniformly."""
    violation = get(name)
    window = _sample_window()

    first = violation(window, rng=torch.Generator().manual_seed(0))
    second = violation(window, rng=torch.Generator().manual_seed(0))

    assert torch.equal(first.pixels, second.pixels)
    assert torch.equal(first.action, second.action)
    assert (first.state is None) == (second.state is None)
    if first.state is not None and second.state is not None:
        assert torch.equal(first.state, second.state)


@pytest.mark.parametrize("name", sorted(_VIOLATION_NAMES))
def test_violation_leaves_history_frames_unchanged(name: str) -> None:
    """A violation rewrites only the target (last) frame. History (frames `:-1`) and the
    whole action sequence -- the real history and the real action the agent actually took
    -- come back identical, in both the returned window and the input (no in-place
    mutation of the caller's tensors)."""
    violation = get(name)
    window = _sample_window()
    original_pixels = window.pixels.clone()
    original_action = window.action.clone()
    original_state = window.state.clone() if window.state is not None else None
    original_episode = window.episode.clone() if window.episode is not None else None

    violated = violation(window, rng=torch.Generator().manual_seed(0))

    # The input window itself is untouched.
    assert torch.equal(window.pixels, original_pixels)
    assert torch.equal(window.action, original_action)
    if original_state is not None:
        assert window.state is not None
        assert torch.equal(window.state, original_state)

    # The output's history frames and whole action sequence match the input exactly.
    assert torch.equal(violated.pixels[:, :-1], original_pixels[:, :-1])
    assert torch.equal(violated.action, original_action)
    if original_state is not None:
        assert violated.state is not None
        assert torch.equal(violated.state[:, :-1], original_state[:, :-1])
    if original_episode is not None:
        assert violated.episode is not None
        assert torch.equal(violated.episode, original_episode)


def test_cross_episode_uses_explicit_partner_payload_without_local_sampling() -> None:
    window = _sample_window()
    partner_pixels = window.pixels.flip(0).clone()
    partner_state = window.state.flip(0).clone() if window.state is not None else None
    partner_episode = window.episode.flip(0).clone() if window.episode is not None else None
    supplied = Window(
        pixels=window.pixels,
        action=window.action,
        state=window.state,
        episode=window.episode,
        partner_pixels=partner_pixels,
        partner_state=partner_state,
        partner_episode=partner_episode,
    )

    first = CrossEpisodeViolation()(supplied, rng=torch.Generator().manual_seed(1))
    second = CrossEpisodeViolation()(supplied, rng=torch.Generator().manual_seed(999))

    assert torch.equal(first.pixels[:, -1], partner_pixels[:, -1])
    assert torch.equal(second.pixels[:, -1], partner_pixels[:, -1])
    assert first.state is not None and partner_state is not None
    assert torch.equal(first.state[:, -1], partner_state[:, -1])
    assert torch.equal(first.action, window.action)
    assert torch.equal(first.pixels[:, :-1], window.pixels[:, :-1])


def test_cross_episode_rejects_explicit_same_episode_partners() -> None:
    window = _sample_window()
    supplied = Window(
        pixels=window.pixels,
        action=window.action,
        state=window.state,
        episode=window.episode,
        partner_pixels=window.pixels.flip(0),
        partner_state=window.state.flip(0) if window.state is not None else None,
        partner_episode=window.episode,
    )

    with pytest.raises(ValueError, match="different episode"):
        CrossEpisodeViolation()(supplied)


def test_window_rejects_partner_payload_with_wrong_rows_or_frames() -> None:
    window = _sample_window()
    with pytest.raises(ValueError, match="partner_pixels"):
        Window(
            pixels=window.pixels,
            action=window.action,
            partner_pixels=window.pixels[:2],
            partner_episode=window.episode,
        )
    with pytest.raises(ValueError, match="partner_state"):
        Window(
            pixels=window.pixels,
            action=window.action,
            partner_pixels=window.pixels,
            partner_state=window.state[:, :-1] if window.state is not None else None,
            partner_episode=window.episode,
        )
