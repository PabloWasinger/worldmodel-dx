"""Collection born with a manifest (design "Contracts": collect.py; decision 7).

`RolloutSpec` names an environment, an output path and format, how many episodes and
parallel envs to collect, image size, episode length, seed, and `env_kwargs` forwarded to
the environment constructor and recorded verbatim in the manifest's `collection_config`.
`build_output_path` builds a stable local dataset path from an env id, output directory
and format. `collect_rollouts` runs swm's `World` through a world factory and a policy
factory, writes the dataset, and writes its manifest right after -- a collected dataset is
never without its identity (decision 7).

Ported from `$WMDX_LEGACY_REPO/src/jepa_interp/data/rollouts.py`'s `RolloutSpec`,
`build_output_path` and `collect_random_rollouts` (renamed `collect_rollouts`), with three
deliberate departures: no `progress` argument (not part of this contract's signature), no
Hydra config or CLI (design decision 7 -- the Hydra mapping of `scripts/collect_rollouts.py`
is not ported), and the manifest is built with `dataset_id=spec.output_path.stem` and
`n_episodes=spec.episodes` directly, since `manifest.py` here has no `count_episodes`
counterpart to introspect the written dataset (`manifest.py`'s own module docstring). The
main-thread render writer that keeps rendering on a single thread for GL-bound envs is
ported unchanged (decision 7): it only runs when `collect_rollouts` falls back to the real
`stable_worldmodel.World` (`world_factory=None`), never on the fakes the tests above use, so
it needs no dependency on `stable_worldmodel` at import time (`core.md`: an import from it
belongs in `core/env`, `core/data`, or an adapter -- here, a lazy one inside the function).

Skeleton for task 1.1 of the change `add-data-layer`. Bodies implemented in task 4.2.

Canonical `state` column (`add-env-capabilities` task 3.1, `specs/data-contract/spec.md`
"Canonical state column"): a registered adapter's `state_columns` (`core/env/protocol.py`)
names the dataset columns whose concatenation, in order, is `get_state()`. PushT and the
synthetic world declare `("state",)` since their swm env already emits one; a world that
does not (the DMControl family) names its own columns, and collection assembles `state` from
them here -- `_with_canonical_state` is a no-op for an unregistered env id or one declaring
`("state",)`, applied on both write paths so it runs whichever branch `collect_rollouts`
takes: `_MainThreadRenderWriter._clean` (the default, `world_factory=None` path) and
`_CanonicalStateWriter` (the `world_factory` path, wrapping whatever writer that branch
opens). `ADAPTERS` is imported inside `_state_columns_for`, called from `collect_rollouts`,
so this module stays importable without `stable_worldmodel` at import time.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from worldmodel_dx.core.data.manifest import build_manifest, save_manifest

logger = logging.getLogger(__name__)

FORMAT_SUFFIXES = {
    "lance": ".lance",
}


@dataclass(frozen=True)
class RolloutSpec:
    """One collection request: environment, output path and format, episode and worker
    counts, image size, episode length, seed and `env_kwargs`."""

    env_id: str
    output_path: Path
    episodes: int
    num_envs: int
    image_size: int
    max_episode_steps: int
    seed: int | None
    format: str = "lance"
    # Extra keyword arguments forwarded to the environment constructor (`World(**env_kwargs)`),
    # e.g. to pin an env variant at collection time. Captured verbatim in the manifest's
    # `collection_config` so a variant dataset records how it differs from the baseline.
    env_kwargs: dict = field(default_factory=dict)


def build_output_path(
    env_id: str,
    output_dir: str | Path,
    format: str,
    *,
    tag: str | None = None,
) -> Path:
    """Build a stable local output path for a rollout dataset."""
    suffix = FORMAT_SUFFIXES.get(format, f".{format}")
    prefix = f"{tag}_" if tag else ""
    return Path(output_dir) / f"{prefix}{_slugify_env_id(env_id)}{suffix}"


def _state_columns_for(env_id: str) -> tuple[str, ...] | None:
    """The registered adapter's `state_columns` for `env_id`, or `None` when unregistered.

    Lazily imports `ADAPTERS` (`core/env/adapters/__init__.py`) so this module stays
    importable without `stable_worldmodel` (module docstring)."""
    from worldmodel_dx.core.env.adapters import ADAPTERS

    adapter_cls = ADAPTERS.get(env_id)
    if adapter_cls is None:
        return None
    return adapter_cls.state_columns


def _with_canonical_state(ep: dict, state_columns: tuple[str, ...] | None) -> dict:
    """Assemble a canonical `state` column from `state_columns`, keeping the source columns
    (spec "Canonical state column"). A no-op when `state_columns` is `None` (the env id is not
    registered) or already `("state",)` (the world's own env already emits `state`)."""
    if not state_columns or state_columns == ("state",):
        return ep
    n_steps = len(ep[state_columns[0]])
    state = [
        np.concatenate([np.asarray(ep[col][step]).reshape(-1) for col in state_columns])
        for step in range(n_steps)
    ]
    return {**ep, "state": state}


class _CanonicalStateWriter:
    """Wrap a format writer, assembling the canonical `state` column (`_with_canonical_state`)
    before every write. Used on the `world_factory` write path: `_MainThreadRenderWriter`
    below covers the default, main-thread path with the same transform."""

    def __init__(self, inner: Any, state_columns: tuple[str, ...] | None) -> None:
        self._inner = inner
        self._state_columns = state_columns

    def __enter__(self) -> _CanonicalStateWriter:
        self._inner = self._inner.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._inner.__exit__(*exc)

    def write_episode(self, ep: dict) -> None:
        self._inner.write_episode(_with_canonical_state(ep, self._state_columns))

    def write_episodes(self, episodes: Any) -> None:
        self._inner.write_episodes(
            _with_canonical_state(ep, self._state_columns) for ep in episodes
        )


class _MainThreadRenderWriter:
    """Force episode generation (hence env rendering) onto the calling thread.

    `World.collect` hands its writer a *lazy* generator of episodes, and a Lance writer
    streams it from a background thread. For pixel-rendering envs that binds their GL
    context to that background thread, so once the first episode is pulled on the main
    thread and the rest elsewhere, rendering fails. This wrapper pulls every episode here,
    on the calling thread, so all rendering happens on one thread; already-rendered episodes
    are forwarded to the real writer in bounded chunks.

    It also drops columns that are entirely NaN (e.g. an undefined `success` column): a
    Lance table stores fixed-size float32 vectors and rejects NaN on `add`, so an all-NaN
    info column would abort collection. Ported unchanged from the origin (decision 7): it
    only runs against the real `stable_worldmodel.World` (see `collect_rollouts`), never
    against the fakes `tests/core/test_collect.py` uses.

    Also assembles the canonical `state` column (`_with_canonical_state`, task 3.1) before the
    NaN-drop, so an all-NaN check never has to special-case it.
    """

    _CHUNK = 64

    def __init__(self, inner_cm: Any, state_columns: tuple[str, ...] | None = None) -> None:
        self._inner_cm = inner_cm
        self._inner: Any = None
        self._drop_cols: frozenset[str] | None = None
        self._state_columns = state_columns

    def __enter__(self) -> _MainThreadRenderWriter:
        self._inner = self._inner_cm.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._inner_cm.__exit__(*exc)

    def _all_nan_columns(self, ep: dict) -> frozenset[str]:
        dropped = set()
        for col, vals in ep.items():
            if col == "pixels":
                continue
            try:
                arr = np.asarray(vals, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if arr.size and np.isnan(arr).all():
                dropped.add(col)
        return frozenset(dropped)

    def _clean(self, ep: dict) -> dict:
        ep = _with_canonical_state(ep, self._state_columns)
        if self._drop_cols is None:
            self._drop_cols = self._all_nan_columns(ep)
            if self._drop_cols:
                logger.warning(
                    "Dropping all-NaN columns from collection (unstorable in Lance, no "
                    "information): %s",
                    sorted(self._drop_cols),
                )
        if not self._drop_cols:
            return ep
        return {k: v for k, v in ep.items() if k not in self._drop_cols}

    def write_episode(self, ep: dict) -> None:
        self._inner.write_episode(self._clean(ep))

    def write_episodes(self, episodes: Any) -> None:
        chunk: list = []
        for ep in episodes:  # pulled on the calling thread -> render runs here
            chunk.append(self._clean(ep))
            if len(chunk) >= self._CHUNK:
                self._inner.write_episodes(chunk)
                chunk = []
        if chunk:
            self._inner.write_episodes(chunk)


def collect_rollouts(
    spec: RolloutSpec,
    *,
    world_factory: Callable[..., Any] | None = None,
    policy_factory: Callable[..., Any] | None = None,
    write_manifest: bool = True,
) -> Path:
    """Collect `spec` through a world factory and a policy factory, writing the dataset
    and, unless `write_manifest` is false, its manifest right after (decision 7)."""
    use_main_thread_writer = world_factory is None
    if world_factory is None or policy_factory is None:
        from stable_worldmodel import World
        from stable_worldmodel.policy import RandomPolicy

        world_factory = world_factory or World
        policy_factory = policy_factory or RandomPolicy

    spec.output_path.parent.mkdir(parents=True, exist_ok=True)
    state_columns = _state_columns_for(spec.env_id)
    world = world_factory(
        env_name=spec.env_id,
        num_envs=spec.num_envs,
        image_shape=(spec.image_size, spec.image_size),
        max_episode_steps=spec.max_episode_steps,
        **spec.env_kwargs,
    )
    try:
        policy = policy_factory(seed=spec.seed)
        world.set_policy(policy)
        from stable_worldmodel.data.format import get_format

        inner_writer = get_format(spec.format).open_writer(spec.output_path, mode="overwrite")
        if use_main_thread_writer:
            # Pull episode generation onto the calling thread (see
            # `_MainThreadRenderWriter`): GL-rendering envs cannot have their context driven
            # from a background writer thread.
            world.collect(
                writer=_MainThreadRenderWriter(inner_writer, state_columns),
                episodes=spec.episodes,
                seed=spec.seed,
            )
        else:
            # A `world_factory` was supplied explicitly: no main-thread pull needed, but the
            # canonical `state` column (task 3.1) still must be assembled, so the writer is
            # wrapped the same way rather than left to `path=`/`format=` (which would build an
            # unwrapped writer internally and bypass the transform).
            world.collect(
                writer=_CanonicalStateWriter(inner_writer, state_columns),
                episodes=spec.episodes,
                seed=spec.seed,
            )
    finally:
        world.close()

    if write_manifest and spec.output_path.exists():
        collection_config = asdict(spec)
        collection_config["output_path"] = str(collection_config["output_path"])
        manifest = build_manifest(
            spec.output_path,
            dataset_id=spec.output_path.stem,
            n_episodes=spec.episodes,
            env_id=spec.env_id,
            collection_config=collection_config,
            ratios=None,
        )
        save_manifest(manifest, spec.output_path)
    return spec.output_path


def _slugify_env_id(env_id: str) -> str:
    namespaced = env_id.replace("/", "__")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", namespaced)
