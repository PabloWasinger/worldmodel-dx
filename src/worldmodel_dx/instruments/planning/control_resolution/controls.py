"""Pure control projections for control-resolution artifacts."""

from __future__ import annotations

from typing import Any

from worldmodel_dx.instruments._common.plans_controls import episode_group


def random_policy(random_plans_episodes: dict[str, Any]) -> dict[str, Any]:
    """Score the runner-resolved random-policy trace with the primary measure."""
    return {"episodes": episode_group(random_plans_episodes)}
