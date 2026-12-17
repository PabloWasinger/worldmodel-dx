"""Configuration for the synthetic push world.

`SyntheticConfig` is the single serializable parameter set that `dynamics.py`, `render.py`,
`world.py`, `oracle.py`, `model.py` and `data.py` all read; nothing in the package hides a
default behind a flag. Positions and radii are normalized to the canvas half-extent, so the
canvas spans [-1, 1] on each axis and `canvas_size` only controls pixel resolution.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SyntheticConfig:
    """Parameters of the push world, its rendering and its dataset windows.

    Attributes:
        canvas_size: Pixel width and height of the square rendered canvas.
        arena_radius: Radius of the circular arena, in canvas half-extent units (< 1).
        agent_radius: Radius of the agent disc, in the same units.
        object_radius: Radius of the pushable object disc, in the same units.
        goal_radius: Radius of the goal marker drawn in the blue channel.
        max_speed: Maximum per-step displacement of the agent (velocity command clip).
        success_tolerance: Maximum object-to-goal distance counted as success.
        max_steps: Episode length before truncation. 72 lets the analytic oracle clear the
            spec's 190-of-200 bar; with 48, the detour around the object plus the push
            exceeds the budget on the hardest seeds (design decision 11).
        history: Number of observations a model window carries.
        frameskip: Step spacing between the observations of a window.
    """

    canvas_size: int = 64
    arena_radius: float = 0.85
    agent_radius: float = 0.08
    object_radius: float = 0.08
    goal_radius: float = 0.05
    max_speed: float = 0.05
    success_tolerance: float = 0.06
    max_steps: int = 72
    history: int = 3
    frameskip: int = 1
