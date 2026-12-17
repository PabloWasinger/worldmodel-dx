"""Tests for the plans world derivation (design "Contracts": worlds.py; decision 7; spec.md
"World from the manifest").

`WorldSpec.from_manifest(manifest)` reads `env_id`/`env_kwargs` off a `DatasetManifest`'s own
fields, never guessing them (design "Context": "a checkpoint must be planned in the same world
its data came from"); `build_adapter(spec, *, render_size, frameskip)` turns that into a live
`EnvAdapter`. Task 1.2 already gave `PushTAdapter` its own `env_kwargs` plumbing (forwarded to
`gym.make`) and a test that a `block_cog` kwarg reaches the underlying body
(`tests/core/test_env_adapter.py::test_pusht_adapter_forwards_env_kwargs_to_gym_make`); this
module is what derives that mapping from a manifest instead of a caller supplying it by hand,
so `test_manifest_with_env_kwargs_builds_the_adapter` below checks the same thing the same way,
one layer up. `collection_config={"env_kwargs": {...}}` mirrors the real shape
`core/data/collect.py::collect_rollouts` writes (`collection_config = asdict(RolloutSpec)`,
which carries its own `env_kwargs` field verbatim), not an invented one.

Task 2.1's red phase: `worlds.py` is still the docstring-only stub task 1.2 wrote, so both
imports below fail with `ImportError`. Task 2.2 implements `worlds.py` against these tests.

Task 4.0 of `port-planning-instruments` (design.md decision 7: "the world comes from a
registry keyed by `env_id`") adds two more cases, both below: `build_adapter` dispatches on
`env_id` through `core.env.adapters.ADAPTERS` instead of unconditionally instantiating
`PushTAdapter`, so a manifest naming the synthetic world (`SyntheticWorldAdapter.env_id`,
`core/env/adapters/synthetic.py`) must build a working `SyntheticWorldAdapter`, and a manifest
naming no registered world must raise rather than silently fall back to PushT (the "guessing
the world a checkpoint was collected in" mistake this module already refuses for a missing
`env_id`, decision 7's `ADAPTERS`/`task_position_names` note extends to an unknown one too).
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from worldmodel_dx.core.artifacts.plans.worlds import WorldSpec, build_adapter
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.env.protocol import EnvAdapter

RENDER_SIZE = 64
_CREATED = datetime(2026, 6, 10, tzinfo=UTC).isoformat(timespec="seconds")


def _manifest(*, env_id: str | None, collection_config: dict | None) -> DatasetManifest:
    return DatasetManifest(
        dataset_id="worlds-fixture",
        content_hash="sha256:0",
        dataset_uid="worlds-fixture-uid",
        n_episodes=3,
        split_salt="test-worlds-salt",
        created=_CREATED,
        env_id=env_id,
        collection_config=collection_config,
    )


def test_manifest_with_env_kwargs_builds_the_adapter() -> None:
    """spec "World from the manifest", "Derived world": "a manifest records `env_kwargs`" ->
    "the adapter is built with them" -- checked functionally, the way task 1.2's own
    `env_kwargs` test does: `block_cog` must reach the underlying PushT body's
    `center_of_gravity`, since a stray `env_kwargs={}` default could not fake that."""
    block_cog = (10.0, -15.0)
    manifest = _manifest(
        env_id="swm/PushT-v1",
        collection_config={"env_kwargs": {"block_cog": block_cog}},
    )

    spec = WorldSpec.from_manifest(manifest)
    assert spec.env_id == "swm/PushT-v1"
    assert dict(spec.env_kwargs) == {"block_cog": block_cog}

    adapter = build_adapter(spec, render_size=RENDER_SIZE, frameskip=1)
    assert isinstance(adapter, EnvAdapter)

    adapter.reset(seed=0)
    assert tuple(adapter._base.block.center_of_gravity) == block_cog


def test_manifest_without_env_id_is_refused() -> None:
    """spec "World from the manifest", "Derived world": "a manifest without an environment id
    is refused" -- guessing the world a checkpoint was collected in is the one mistake this
    module exists to prevent (design "Context")."""
    manifest = _manifest(env_id=None, collection_config={"env_kwargs": {}})

    with pytest.raises(ValueError, match="env_id"):
        WorldSpec.from_manifest(manifest)


def test_manifest_for_the_synthetic_world_builds_the_adapter() -> None:
    """design.md decision 7: `build_adapter` dispatches on `env_id` through the `ADAPTERS`
    registry instead of unconditionally instantiating `PushTAdapter` -- a manifest naming the
    synthetic world (module docstring) builds a working `SyntheticWorldAdapter`, not a PushT
    one, checked functionally the same way `test_manifest_with_env_kwargs_builds_the_adapter`
    checks PushT: `reset`/`get_state` actually run and agree with `state_layout`."""
    manifest = _manifest(env_id=SyntheticWorldAdapter.env_id, collection_config={})

    spec = WorldSpec.from_manifest(manifest)
    assert spec.env_id == SyntheticWorldAdapter.env_id

    adapter = build_adapter(spec, render_size=RENDER_SIZE, frameskip=1)
    assert isinstance(adapter, EnvAdapter)
    assert isinstance(adapter, SyntheticWorldAdapter)

    adapter.reset(seed=0)
    assert len(adapter.get_state()) == len(adapter.state_layout)


def test_build_adapter_refuses_an_unknown_env_id() -> None:
    """design.md decision 7: "both raise on an unknown world ... rather than guess" -- an
    `env_id` naming no registered adapter must not silently fall back to `PushTAdapter`."""
    manifest = _manifest(env_id="nonexistent/World-v1", collection_config={"env_kwargs": {}})
    spec = WorldSpec.from_manifest(manifest)

    with pytest.raises(ValueError, match="env_id"):
        build_adapter(spec, render_size=RENDER_SIZE, frameskip=1)
