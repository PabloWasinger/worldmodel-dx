"""`symmetry/state_support`'s measurement (module docstring of the package).

`measure` receives the `support` alias's `states (N, S)`, `states_turns (K, N, S)`,
`actions (N, F, A)`, `actions_turns (K, N, F, A)` and `window_episodes (N,)`, plus the alias's
artifact metadata through `params["meta"]["support"]` (`turns`, `state_layout`,
`state_kinds`). It splits the rows into two halves by episode (even and odd episode ids, so
that windows of one episode never sit on both sides) and returns, per group and per turn, the
Jensen–Shannon divergence in bits between the histogram of the even half's originals and that
of the odd half's turns. `split_half` leaves the turns unturned, so the same code then compares
the two halves themselves: the floor, at exactly the measurement's sample sizes (Pablo's review
of #136: a floor on half-size samples is biased upward, and a symmetric sample read 0.49).

Bins: `bins` per axis. A position or action axis spans the pooled range of the original and
every turned sample, so both histograms of a pair share one grid and a shift cannot hide
behind per-sample edges. Angles use `bins` equal bins over `[0, 2π)`. State rows and raw
action rows with any non-finite entry, in the original or in any turn, are dropped and counted:
a single NaN would otherwise empty a histogram and read as perfect coverage.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from worldmodel_dx.instruments.symmetry.turns import REQUIRED_TURNS

#: Default bin count per axis (design decision 4).
DEFAULT_BINS = 16


def _support_meta(params: Mapping[str, Any] | None) -> Mapping[str, Any]:
    meta = ((params or {}).get("meta") or {}).get("support")
    if meta is None:
        raise ValueError("state_support needs the support artifact's metadata in params")
    return meta


def _check_turns(meta: Mapping[str, Any], n_turns: int) -> None:
    turns = tuple(int(k) for k in meta.get("turns", ()))
    if turns != REQUIRED_TURNS or n_turns != len(REQUIRED_TURNS):
        raise ValueError(
            f"state_support needs the turns {list(REQUIRED_TURNS)} in order, got {list(turns)}"
        )


def state_groups(layout: Sequence[str], kinds: Sequence[str]) -> dict[str, list[int]]:
    """Histogram groups from the state layout: `<name>_x`/`<name>_y` position pairs (2D) and
    `angle` columns (1D), in layout order. Velocity columns match neither and stay out."""
    if len(layout) != len(kinds):
        raise ValueError("state_layout and state_kinds differ in length")
    index = {name: i for i, name in enumerate(layout)}
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(layout):
        if kinds[i] == "angle":
            groups[name] = [i]
        elif name.endswith("_x") and f"{name[:-2]}_y" in index:
            groups[name[:-2]] = [i, index[f"{name[:-2]}_y"]]
    return groups


def _edges(samples: Sequence[np.ndarray], bins: int) -> list[np.ndarray]:
    pooled = np.concatenate(samples)
    edges = []
    for column in pooled.T:
        low, high = float(column.min()), float(column.max())
        if high <= low:
            low, high = low - 0.5, high + 0.5
        edges.append(np.linspace(low, high, bins + 1))
    return edges


def _histogram(sample: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    counts, _ = np.histogramdd(sample, bins=edges)
    return counts.ravel() / counts.sum()


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen–Shannon divergence in bits between two probability vectors, in [0, 1]."""
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / m[mask])))

    return float(min(max(0.5 * _kl(p) + 0.5 * _kl(q), 0.0), 1.0))


def _halves(episodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row masks of the even- and odd-episode halves; both must be non-empty."""
    episodes = np.asarray(episodes).astype(np.int64)
    even = episodes % 2 == 0
    if not even.any() or even.all():
        raise ValueError(
            "state_support splits rows into even and odd episodes and needs both: "
            "the sample has windows from one parity of episodes only"
        )
    return even, ~even


def _divergences(
    original: np.ndarray, turned: np.ndarray, *, bins: int, angle: bool
) -> dict[str, float]:
    if angle:
        edges = [np.linspace(0.0, 2.0 * np.pi, bins + 1)]
        original = np.mod(original, 2.0 * np.pi)
        turned = np.mod(turned, 2.0 * np.pi)
    else:
        edges = _edges([original, *turned], bins)
    reference = _histogram(original, edges)
    return {
        str(k): jensen_shannon(reference, _histogram(turned[j], edges))
        for j, k in enumerate(REQUIRED_TURNS)
    }


def measure(
    support_states: np.ndarray,
    support_states_turns: np.ndarray,
    support_actions: np.ndarray,
    support_actions_turns: np.ndarray,
    support_window_episodes: np.ndarray,
    *,
    params: Mapping[str, Any] | None = None,
    bins: int = DEFAULT_BINS,
) -> dict[str, Any]:
    """Support divergences of the states and actions under the quarter turns (module
    docstring)."""
    meta = _support_meta(params)
    if "state_layout" not in meta or "state_kinds" not in meta:
        raise ValueError(
            "state_support needs the state layout: produce transformed_pairs with targets"
        )
    states = np.asarray(support_states, dtype=np.float64)
    states_turns = np.asarray(support_states_turns, dtype=np.float64)
    actions = np.asarray(support_actions, dtype=np.float64)
    actions_turns = np.asarray(support_actions_turns, dtype=np.float64)
    if states.ndim != 2 or states_turns.ndim != 3 or actions.ndim != 3 or actions_turns.ndim != 4:
        raise ValueError("state_support needs states (N, S) and actions (N, F, A) with turns")
    _check_turns(meta, states_turns.shape[0])
    if actions_turns.shape[0] != states_turns.shape[0]:
        raise ValueError("state_support needs the same turns for states and actions")
    if int(bins) < 2:
        raise ValueError("state_support needs at least two bins per axis")
    bins = int(bins)

    episodes = np.asarray(support_window_episodes)
    if len(episodes) != len(states):
        raise ValueError("state_support needs one episode id per state row")
    finite_states = np.isfinite(states).all(axis=1) & np.isfinite(states_turns).all(axis=(0, 2))
    even, odd = _halves(episodes[finite_states])
    states_a = states[finite_states][even]
    turned_b = states_turns[:, finite_states][:, odd]

    groups = state_groups(meta["state_layout"], meta["state_kinds"])
    if not groups:
        raise ValueError("state_support found no position pair or angle in the state layout")
    angle_names = {
        name
        for name, kind in zip(meta["state_layout"], meta["state_kinds"], strict=True)
        if kind == "angle"
    }
    js: dict[str, dict[str, float]] = {}
    for name, columns in groups.items():
        js[name] = _divergences(
            states_a[:, columns], turned_b[:, :, columns], bins=bins, angle=name in angle_names
        )

    action_dim = actions.shape[-1]
    if action_dim != 2:
        raise ValueError(f"state_support bins 2D actions, got action dimension {action_dim}")
    frames_per_block = actions.shape[1]
    raw = actions.reshape(-1, action_dim)
    raw_turns = actions_turns.reshape(actions_turns.shape[0], -1, action_dim)
    raw_episodes = np.repeat(episodes, frames_per_block)
    keep = np.isfinite(raw).all(axis=1) & np.isfinite(raw_turns).all(axis=(0, 2))
    action_even, action_odd = _halves(raw_episodes[keep])
    js["action"] = _divergences(
        raw[keep][action_even], raw_turns[:, keep][:, action_odd], bins=bins, angle=False
    )

    return {
        "turns": list(REQUIRED_TURNS),
        "js": js,
        "groups": {"states": list(groups), "actions": ["action"]},
        "bins": bins,
        "n_states": int(finite_states.sum()),
        "n_states_dropped": int((~finite_states).sum()),
        "n_states_by_half": [int(even.sum()), int(odd.sum())],
        "n_actions": int(keep.sum()),
        "n_actions_dropped": int((~keep).sum()),
    }
