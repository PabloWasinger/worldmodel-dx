"""Pure helpers for planning controls over arrays already resolved by the core runner."""

from __future__ import annotations

from typing import Any

import numpy as np


def episode_group(episodes: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return a shallow array mapping suitable for a planning measure's ``episodes`` input."""
    if not isinstance(episodes, dict) or any(not isinstance(name, str) for name in episodes):
        raise ValueError("planning control episode input must be a string-keyed mapping")
    return {name: np.asarray(value) for name, value in episodes.items()}
