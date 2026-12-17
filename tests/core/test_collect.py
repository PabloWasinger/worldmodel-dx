"""Tests for rollout collection (design "Contracts": collect.py; spec.md "Collection born with
a manifest" requirement; decision 7).

Ports the five origin tests at `2e5abcb`:

- `tests/test_rollouts.py::test_build_output_path_sanitizes_env_name_and_uses_format_suffix`
- `tests/test_rollouts.py::test_collect_random_rollouts_delegates_to_world_contract`
- `tests/test_collect_configs.py::test_dataset_content_decisions_are_mandatory`
- `tests/test_collect_configs.py::test_run_collection_maps_config_to_world_contract`
- `tests/test_collect_configs.py::test_run_collection_requires_explicit_episode_count`

Adds a sixth test, `test_collect_rollouts_writes_a_manifest_beside_the_dataset`, for
spec.md's "Collection born with a manifest" requirement and its "Collect with a fake world"
scenario. Neither origin file exercised manifest writing (`collect_random_rollouts`'s
`if write_manifest and spec.output_path.exists(): ...` branch, decision 7, was untested at
`2e5abcb` too -- confirmed by grepping both origin files for "manifest"/"collection_config"), so
porting only the five origin tests would leave this change's own new spec scenario without a red
test before task 4.2 implements `collect.py`. The five ported tests above keep `FakeWorld.collect`
a pure recorder (no file written) exactly as the origin had it; the sixth test below uses a
`FakeWorld` subclass whose `collect()` actually creates the file at the path it is given, so
`collect_rollouts`'s manifest-writing branch is reachable and checked.

`collect_random_rollouts` is now `collect_rollouts` (design "Contracts"); its signature carries
no `progress` argument, so the origin's `progress=`/`progress=false` overrides have no
counterpart here and are dropped from every assertion.

Design decision 7 does not port the Hydra config of `scripts/collect_rollouts.py` or its
`run_collection(cfg, ...)` mapper (no Hydra config exists for collection in this data layer), so
the three `test_collect_configs.py` tests -- all of them about that config, not about
`collect_rollouts` itself -- move onto `RolloutSpec` directly, per task 4.1's own instruction
("the Hydra config mapping test becomes a `RolloutSpec` test"):

- `test_dataset_content_decisions_are_mandatory` asserted `world.episodes` and
  `world.max_episode_steps` stay `MISSING` in the composed config (never defaulted); with no
  config to compose, the same content decision is a property of the dataclass itself, split
  across `test_rollout_spec_requires_explicit_episode_count` and
  `test_rollout_spec_requires_explicit_max_episode_steps` below (each field's omission raises on
  its own, naming only that field).
- `test_run_collection_maps_config_to_world_contract` -- literally the Hydra config mapping test
  -- becomes `test_collect_rollouts_maps_rollout_spec_to_world_contract_with_tagged_output_path`:
  the same tagged output path (`build_output_path(..., tag="unit")`) and the same world/policy/
  collect arguments the origin asserted on, now reached by constructing the `RolloutSpec`
  directly instead of composing and reading a Hydra config.
- `test_run_collection_requires_explicit_episode_count` ran collection with `episodes` left
  unset and asserted the failure named `episodes`;
  `test_rollout_spec_requires_explicit_episode_count` below is the same content decision,
  checked at construction instead of at collection time.

`RolloutSpec`, `build_output_path` and `collect_rollouts` are still the task-1.1 skeleton (an
empty dataclass, functions raising `NotImplementedError`): every test below fails until task 4.2
implements `collect.py` -- task 4.1's red state.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from worldmodel_dx.core.data.collect import RolloutSpec, build_output_path, collect_rollouts
from worldmodel_dx.core.data.manifest import find_manifest
from worldmodel_dx.core.env.adapters import ADAPTERS


class FakeWorld:
    """A drop-in replacement for swm's `World`: records its constructor kwargs, the policy it is
    handed, every `collect()` call, and whether `close()` ran -- the pieces of the world contract
    `collect_rollouts` drives (design decision 7). Mirrors the origin's per-test `FakeWorld`
    classes in `tests/test_rollouts.py` and `tests/test_collect_configs.py`, shared here since
    every test below needs the same fake."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.policy: object | None = None
        self.collect_args: dict[str, object] | None = None
        self.closed = False

    def set_policy(self, policy: object) -> None:
        self.policy = policy

    def collect(self, **kwargs: object) -> None:
        self.collect_args = kwargs

    def close(self) -> None:
        self.closed = True


class FakePolicy:
    """A drop-in replacement for a swm policy: records the seed it was built with."""

    def __init__(self, seed: int | None) -> None:
        self.seed = seed


def _fake_world_factory() -> tuple[Callable[..., FakeWorld], list[FakeWorld]]:
    """A `world_factory` that records, in order, every `FakeWorld` it builds."""
    created: list[FakeWorld] = []

    def factory(**kwargs: object) -> FakeWorld:
        world = FakeWorld(**kwargs)
        created.append(world)
        return world

    return factory, created


def test_build_output_path_sanitizes_env_name_and_uses_format_suffix(tmp_path: Path) -> None:
    """Ported unchanged from `tests/test_rollouts.py` at 2e5abcb; only the import moved to
    `worldmodel_dx.core.data.collect`."""
    assert build_output_path("swm/TwoRoom-v1", tmp_path, "lance", tag="nightly") == (
        tmp_path / "nightly_swm__TwoRoom-v1.lance"
    )
    assert build_output_path("swm/PushT-v1", tmp_path, "lance") == (
        tmp_path / "swm__PushT-v1.lance"
    )


def test_collect_rollouts_delegates_to_world_contract(tmp_path: Path) -> None:
    """Ports `test_collect_random_rollouts_delegates_to_world_contract` at 2e5abcb: same spec,
    same fakes, same assertions, `collect_random_rollouts` renamed to `collect_rollouts` and the
    origin's `progress=False` (and its key in `collect_args`) dropped -- not part of this
    contract's signature."""
    world_factory, created_worlds = _fake_world_factory()
    created_policies: list[FakePolicy] = []

    def policy_factory(seed: int | None) -> FakePolicy:
        policy = FakePolicy(seed)
        created_policies.append(policy)
        return policy

    spec = RolloutSpec(
        env_id="swm/TwoRoom-v1",
        output_path=tmp_path / "tworoom.lance",
        episodes=3,
        num_envs=2,
        image_size=64,
        max_episode_steps=11,
        seed=7,
        format="lance",
    )

    output_path = collect_rollouts(
        spec,
        world_factory=world_factory,
        policy_factory=policy_factory,
    )

    assert output_path == tmp_path / "tworoom.lance"
    assert created_worlds[0].kwargs == {
        "env_name": "swm/TwoRoom-v1",
        "num_envs": 2,
        "image_shape": (64, 64),
        "max_episode_steps": 11,
    }
    assert created_worlds[0].policy is created_policies[0]
    assert created_policies[0].seed == 7
    # The `world_factory` write path (task 3.1) wraps whatever writer it opens so the
    # canonical-state transform can run there too; `path`/`format` are no longer forwarded to
    # `world.collect` directly, a real writer is opened and handed in instead.
    assert set(created_worlds[0].collect_args) == {"writer", "episodes", "seed"}
    assert created_worlds[0].collect_args["episodes"] == 3
    assert created_worlds[0].collect_args["seed"] == 7
    assert created_worlds[0].closed is True


def test_rollout_spec_requires_explicit_episode_count() -> None:
    """Ports `test_run_collection_requires_explicit_episode_count` at 2e5abcb (there: running
    collection with `world.episodes` left `MISSING` raised, naming `episodes`); with no Hydra
    config, the same content decision is checked directly on `RolloutSpec`: omitting `episodes`
    raises at construction, naming only that field."""
    with pytest.raises(TypeError, match="episodes"):
        RolloutSpec(
            env_id="swm/TwoRoom-v1",
            output_path=Path("/tmp/rollouts.lance"),
            num_envs=1,
            image_size=64,
            max_episode_steps=9,
            seed=0,
        )


def test_rollout_spec_requires_explicit_max_episode_steps() -> None:
    """Ports the `max_episode_steps` half of `test_dataset_content_decisions_are_mandatory` at
    2e5abcb (there: `OmegaConf.is_missing(cfg.world, "max_episode_steps")`; the `episodes` half
    is `test_rollout_spec_requires_explicit_episode_count` above). With no Hydra config, the same
    content decision is checked directly on `RolloutSpec`: omitting `max_episode_steps` raises at
    construction, naming only that field."""
    with pytest.raises(TypeError, match="max_episode_steps"):
        RolloutSpec(
            env_id="swm/TwoRoom-v1",
            output_path=Path("/tmp/rollouts.lance"),
            episodes=2,
            num_envs=1,
            image_size=64,
            seed=0,
        )


def test_collect_rollouts_maps_rollout_spec_to_world_contract_with_tagged_output_path(
    tmp_path: Path,
) -> None:
    """Ports `test_run_collection_maps_config_to_world_contract` at 2e5abcb -- literally "the
    Hydra config mapping test" task 4.1 names -- as a `RolloutSpec` test: the origin composed a
    Hydra config (`world.episodes=2`, `world.max_episode_steps=9`, `output_dir=`, `tag=unit`) and
    had `run_collection` map it onto a `RolloutSpec` before delegating to the world contract; with
    no Hydra config in this data layer (design decision 7), the same tagged output path and the
    same world/policy/collect arguments the origin asserted on are exercised by constructing the
    `RolloutSpec` directly. The origin's `progress=false` and its assertion on
    `created["collect"]["progress"]` have no counterpart: `collect_rollouts` carries no `progress`
    argument."""
    world_factory, created_worlds = _fake_world_factory()

    output_path = build_output_path("swm/TwoRoom-v1", tmp_path, "lance", tag="unit")
    spec = RolloutSpec(
        env_id="swm/TwoRoom-v1",
        output_path=output_path,
        episodes=2,
        num_envs=1,
        image_size=64,
        max_episode_steps=9,
        seed=0,
        format="lance",
    )

    result = collect_rollouts(
        spec,
        world_factory=world_factory,
        policy_factory=lambda seed: f"policy-seed-{seed}",
    )

    assert result == tmp_path / "unit_swm__TwoRoom-v1.lance"
    assert created_worlds[0].kwargs == {
        "env_name": "swm/TwoRoom-v1",
        "num_envs": 1,
        "image_shape": (64, 64),
        "max_episode_steps": 9,
    }
    assert created_worlds[0].policy == "policy-seed-0"
    assert created_worlds[0].collect_args["episodes"] == 2
    assert created_worlds[0].collect_args["seed"] == 0
    assert created_worlds[0].closed is True


class _WritingFakeWorld(FakeWorld):
    """A `FakeWorld` whose `collect()` actually writes an episode through the writer
    `collect_rollouts` hands it, so `collect_rollouts`'s `if write_manifest and
    spec.output_path.exists(): ...` branch (decision 7) is reachable. The five tests above keep
    the plain `FakeWorld` (no file written) exactly as the origin's fakes had it; only this test
    needs a dataset path that exists. Enters the writer itself (`with writer as w: ...`), the way
    the real `World.collect` does (`stable_worldmodel`'s `world.collect` opens the writer context
    manager it is handed before writing)."""

    def collect(self, **kwargs: object) -> None:
        super().collect(**kwargs)
        with kwargs["writer"] as w:
            w.write_episode({"action": [[0.0], [1.0]]})


def test_collect_rollouts_writes_a_manifest_beside_the_dataset(tmp_path: Path) -> None:
    """spec.md "Collection born with a manifest" requirement, "Collect with a fake world"
    scenario: a collection through a fake world factory and a fake policy leaves the dataset path
    and a manifest beside it, and the manifest's `collection_config` equals the spec. New for this
    change (design decision 7); no origin test at `2e5abcb` covered manifest writing (see the
    module docstring)."""
    created_worlds: list[_WritingFakeWorld] = []

    def world_factory(**kwargs: object) -> _WritingFakeWorld:
        world = _WritingFakeWorld(**kwargs)
        created_worlds.append(world)
        return world

    spec = RolloutSpec(
        env_id="swm/TwoRoom-v1",
        output_path=tmp_path / "tworoom.lance",
        episodes=3,
        num_envs=1,
        image_size=64,
        max_episode_steps=11,
        seed=7,
        format="lance",
    )

    output_path = collect_rollouts(
        spec,
        world_factory=world_factory,
        policy_factory=lambda seed: FakePolicy(seed),
    )

    assert output_path == spec.output_path
    assert output_path.exists()

    manifest = find_manifest(output_path)
    assert manifest is not None

    expected_collection_config = dataclasses.asdict(spec)
    expected_collection_config["output_path"] = str(expected_collection_config["output_path"])
    assert manifest.collection_config == expected_collection_config


class _EpisodeWritingFakeWorld(FakeWorld):
    """A `FakeWorld` whose `collect()` writes one fixed episode through the writer it is
    handed, so the canonical-state transform on the `world_factory` write path (task 3.1) is
    reachable and checked against a real Lance writer/reader round trip."""

    def __init__(self, episode: dict, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._episode = episode

    def collect(self, **kwargs: object) -> None:
        super().collect(**kwargs)
        with kwargs["writer"] as w:
            w.write_episode(self._episode)


def test_collect_rollouts_assembles_canonical_state_for_a_multi_column_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Canonical state column", scenario "Assembled state": a fake world whose steps
    carry `qpos` and `qvel` is collected under an env id whose adapter declares
    `("qpos", "qvel")`; every stored step's `state` equals `qpos` followed by `qvel`, and `qpos`
    and `qvel` are stored too."""

    class _FakeAdapter:
        env_id = "fake/QposQvel-v0"
        state_columns = ("qpos", "qvel")

    monkeypatch.setitem(ADAPTERS, _FakeAdapter.env_id, _FakeAdapter)

    episode = {"qpos": [[0.0, 1.0], [2.0, 3.0]], "qvel": [[10.0], [20.0]]}
    created_worlds: list[_EpisodeWritingFakeWorld] = []

    def world_factory(**kwargs: object) -> _EpisodeWritingFakeWorld:
        world = _EpisodeWritingFakeWorld(episode, **kwargs)
        created_worlds.append(world)
        return world

    output_path = tmp_path / "qpos_qvel.lance"
    spec = RolloutSpec(
        env_id=_FakeAdapter.env_id,
        output_path=output_path,
        episodes=1,
        num_envs=1,
        image_size=64,
        max_episode_steps=2,
        seed=0,
        format="lance",
    )

    result = collect_rollouts(
        spec,
        world_factory=world_factory,
        policy_factory=lambda seed: FakePolicy(seed),
        write_manifest=False,
    )

    assert result == output_path

    from stable_worldmodel.data.format import get_format

    reader = get_format("lance").open_reader(output_path)
    assert "state" in reader.column_names
    np.testing.assert_array_equal(
        reader.get_col_data("state"),
        np.concatenate([np.asarray(episode["qpos"]), np.asarray(episode["qvel"])], axis=1),
    )
    np.testing.assert_array_equal(reader.get_col_data("qpos"), np.asarray(episode["qpos"]))
    np.testing.assert_array_equal(reader.get_col_data("qvel"), np.asarray(episode["qvel"]))


def test_collect_rollouts_leaves_an_unregistered_world_unchanged(tmp_path: Path) -> None:
    """spec.md "Canonical state column", scenario "Unregistered world unchanged": a fake world
    collected under an env id with no registered adapter stores exactly the columns it emitted,
    with no `state` column assembled."""
    episode = {"action": [[0.0], [1.0]]}
    created_worlds: list[_EpisodeWritingFakeWorld] = []

    def world_factory(**kwargs: object) -> _EpisodeWritingFakeWorld:
        world = _EpisodeWritingFakeWorld(episode, **kwargs)
        created_worlds.append(world)
        return world

    output_path = tmp_path / "unregistered.lance"
    spec = RolloutSpec(
        env_id="fake/Unregistered-v0",
        output_path=output_path,
        episodes=1,
        num_envs=1,
        image_size=64,
        max_episode_steps=2,
        seed=0,
        format="lance",
    )

    collect_rollouts(
        spec,
        world_factory=world_factory,
        policy_factory=lambda seed: FakePolicy(seed),
        write_manifest=False,
    )

    from stable_worldmodel.data.format import get_format

    reader = get_format("lance").open_reader(output_path)
    assert "state" not in reader.column_names
    assert set(reader.column_names) == {"action"}
    np.testing.assert_array_equal(reader.get_col_data("action"), np.asarray(episode["action"]))
