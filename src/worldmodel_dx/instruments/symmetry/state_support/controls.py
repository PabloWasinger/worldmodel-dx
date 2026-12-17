"""Control of `symmetry/state_support` (design decision 6, revised after Pablo's review of
#136).

- `split_half`: every turn is replaced with the unturned originals, for states and actions.
  `measure` compares the even-episode half's originals with the odd-episode half's turns, so on
  these arrays it compares the two halves themselves: the divergence of sampling alone, at
  exactly the measurement's sample sizes and through the same code. A floor computed on smaller
  samples than the measurement is biased upward (the Jensen–Shannon estimate from histograms
  grows as samples shrink), which made a symmetric sample read about 0.5 of its floor.

It returns the replaced arrays as a dict (the runner merges them and re-runs `measure`).
"""

from __future__ import annotations

import numpy as np


def split_half(
    support_states: np.ndarray,
    support_actions: np.ndarray,
    support_states_turns: np.ndarray,
    support_actions_turns: np.ndarray,
    **_unused: np.ndarray,
) -> dict[str, np.ndarray]:
    """Turns replaced with the originals (module docstring). Deterministic: the halves are
    the measurement's own even and odd episodes, so the control needs no generator."""
    n_turns = len(support_states_turns)
    return {
        "support_states_turns": np.stack([np.asarray(support_states)] * n_turns),
        "support_actions_turns": np.stack(
            [np.asarray(support_actions)] * len(support_actions_turns)
        ),
    }
