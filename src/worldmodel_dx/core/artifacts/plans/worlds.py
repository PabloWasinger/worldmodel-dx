"""The evaluation world, derived from the manifest: `WorldSpec.from_manifest(manifest)`,
`build_adapter(spec, *, render_size, frameskip) -> EnvAdapter` (design "Contracts": worlds.py;
proposal "What Changes": "the world derived from the manifest's `collection_config`, never
guessed; `PushTAdapter` gains `env_kwargs`").

Ports `jepa_interp.mpc.worlds` (`WMDX_LEGACY_REPO` at `2e5abcb`): a checkpoint must be planned
in the same world its data came from, and the four H4 target worlds are `swm/PushT-v1` with
different constructor kwargs (`damping`, `block_cog`, `init_value.agent.color`,
`init_value.agent.shape`) already recorded in a dataset's manifest under `collection_config`
(`core/data/collect.py::collect_rollouts` writes `collection_config = asdict(RolloutSpec)`,
which carries its own `env_kwargs` field verbatim). `PushTAdapter.__init__` gained
`env_kwargs: dict | None = None`, forwarded to `gym.make`, in task 1.2
(`src/worldmodel_dx/core/env/adapters/pusht.py`); this module is what derives that mapping
from a manifest's `collection_config` instead of a caller supplying it by hand, and refuses a
manifest that carries no `env_id` (spec "World from the manifest") -- guessing the world a
checkpoint was collected in is the one mistake this module exists to prevent.

One departure from the origin: no `image_size`/`max_episode_steps` fields on `WorldSpec` (the
origin's `env_ready_kwargs` dtype coercion and `swm.World` vectorized construction). This
change's `build_adapter` builds one adapter directly (design decision 2: "the closed loop runs
on the `EnvAdapter`, one environment, sequential episodes"), whose own `render_size`/
`frameskip` are caller-supplied constructor arguments, not derived from the manifest -- a
plans run chooses its own render resolution and frameskip independent of whatever collection
used.

Implemented by task 2.2, against `tests/core/plans/test_worlds.py` (task 2.1): a manifest with
`env_kwargs` builds the adapter; a manifest without `env_id` is refused.

`port-planning-instruments` task 4.0 (design.md decision 7: "the world comes from a registry
keyed by `env_id`") replaces the task-2.2 version's unconditional `PushTAdapter` instantiation
with a lookup in `core.env.adapters.ADAPTERS`, and raises on an `env_id` that registry does
not name rather than guess -- the same discipline `WorldSpec.from_manifest` already applies to
a missing `env_id` (spec "World from the manifest"), now extended to an unknown one. Because
the two registered adapters' constructors do not share one shape (`PushTAdapter` takes
`env_id`/`render_size`/`frameskip`/`env_kwargs`; `SyntheticWorldAdapter` takes only
`env_kwargs`, building its own `PushWorld` -- `core/env/adapters/synthetic.py`),
`build_adapter` matches its own common arguments against whichever names the resolved class's
`__init__` actually declares, the same by-name matching `core/runner/resolve.py::
_producer_kwargs` already uses for a producer's signature (`docs/extending.md` "Common
arguments"), so adding a third adapter needs no branch here regardless of its constructor's
shape.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from worldmodel_dx.core.env.adapters import ADAPTERS

if TYPE_CHECKING:
    from worldmodel_dx.core.data.manifest import DatasetManifest
    from worldmodel_dx.core.env.protocol import EnvAdapter


@dataclass(frozen=True)
class WorldSpec:
    """Everything needed to rebuild one collected world as a live env (module docstring)."""

    env_id: str
    env_kwargs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_manifest(cls, manifest: DatasetManifest) -> WorldSpec:
        """Read the world a dataset was collected in, from its manifest.

        Raises if the manifest records no `env_id`: guessing the env kwargs would silently
        plan a checkpoint in the wrong world, which is the one mistake this module exists to
        prevent (spec "World from the manifest": "a manifest without an environment id is
        refused").
        """
        if not manifest.env_id:
            raise ValueError(
                f"Manifest {manifest.dataset_id!r} records no env_id; the world a "
                "checkpoint was collected in cannot be guessed."
            )
        config = dict(manifest.collection_config or {})
        return cls(
            env_id=str(manifest.env_id),
            env_kwargs=dict(config.get("env_kwargs") or {}),
        )


def build_adapter(spec: WorldSpec, *, render_size: int, frameskip: int) -> EnvAdapter:
    """Instantiate the adapter `spec.env_id` names (design decision 2: sequential episodes on
    one `EnvAdapter`, never swm's vectorized `World`; design decision 7: dispatches on
    `env_id` through `ADAPTERS` instead of guessing `PushTAdapter`, module docstring).

    Raises when `spec.env_id` names no registered adapter, the same discipline
    `WorldSpec.from_manifest` applies to a missing `env_id` -- guessing the world a checkpoint
    was collected in is the one mistake this module exists to prevent.
    """
    adapter_cls = ADAPTERS.get(spec.env_id)
    if adapter_cls is None:
        raise ValueError(
            f"env_id {spec.env_id!r} names no registered adapter (known: "
            f"{sorted(ADAPTERS)}); the world a checkpoint was collected in cannot be guessed."
        )
    common_args = {
        "env_id": spec.env_id,
        "render_size": render_size,
        "frameskip": frameskip,
    }
    parameters = inspect.signature(adapter_cls).parameters
    call_kwargs = {name: value for name, value in common_args.items() if name in parameters}
    env_kwargs_param = parameters.get("env_kwargs")
    if env_kwargs_param is not None and env_kwargs_param.kind != inspect.Parameter.VAR_KEYWORD:
        # An adapter with its own explicit `env_kwargs: dict` parameter (e.g. `PushTAdapter`,
        # `SyntheticWorldAdapter`): pass the manifest's mapping through verbatim.
        call_kwargs["env_kwargs"] = dict(spec.env_kwargs)
    elif any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        # An adapter that forwards `env_kwargs` unchanged through its own `**env_kwargs`
        # (`add-env-capabilities` design decision 6: `DMControlAdapter`/`ReacherAdapter`).
        # Spreading here, not nesting under a literal `env_kwargs` key, is what "unchanged"
        # means: swm's own `gym.make(env_id, **env_kwargs)` must see `task="qpos_match"`,
        # never an extra `env_kwargs={...}` keyword it does not accept.
        call_kwargs.update(spec.env_kwargs)
    return adapter_cls(**call_kwargs)
