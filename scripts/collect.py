"""`scripts/collect.py`: Hydra CLI entry point for dataset collection.

Composes `configs/collect.yaml` (and optional `collect/preset=<name>` presets), validates
mandatory `why:` and collection parameters before touching any environment or filesystem,
delegates dataset and manifest creation to `core/data/collect.py::collect_rollouts`, and
writes a resolved `<stem>.collect.yaml` sidecar beside the dataset.

All testable logic lives in `collect_from_config`, undecorated by `hydra.main`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import yaml
from omegaconf import DictConfig, OmegaConf

from worldmodel_dx.core.data.collect import RolloutSpec, build_output_path, collect_rollouts
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import collect as collect_synthetic

_SYNTHETIC_ENV_ID = "synthetic/PushWorld-v1"
_MIN_MANIFEST_EPISODES = 3


def _require_strict_int(value: Any, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"collect config {name!r} must be an integer >= {minimum}, got {value!r}")
    return value


def _validate_collect_mapping(mapping: dict[str, Any]) -> tuple[RolloutSpec, dict[str, Any]]:
    why = mapping.get("why")
    if not isinstance(why, str) or not why.strip():
        raise ValueError("collect config requires a non-empty 'why' string")

    env_id = mapping.get("env_id")
    if not isinstance(env_id, str) or not env_id.strip():
        raise ValueError("collect config requires a non-empty 'env_id' string")

    output_dir = mapping.get("output_dir")
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError("collect config requires a non-empty 'output_dir'")

    fmt = mapping.get("format", "lance")
    if not isinstance(fmt, str) or not fmt.strip():
        raise ValueError("collect config requires a non-empty 'format'")

    tag = mapping.get("tag")
    if tag is not None and (not isinstance(tag, str) or not tag.strip()):
        raise ValueError("collect config 'tag' must be null or a non-empty string")

    episodes = _require_strict_int(
        mapping.get("episodes"), name="episodes", minimum=_MIN_MANIFEST_EPISODES
    )
    num_envs = _require_strict_int(mapping.get("num_envs"), name="num_envs", minimum=1)
    image_size = _require_strict_int(mapping.get("image_size"), name="image_size", minimum=1)
    max_episode_steps = _require_strict_int(
        mapping.get("max_episode_steps"), name="max_episode_steps", minimum=1
    )

    seed = mapping.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"collect config 'seed' must be an integer or null, got {seed!r}")

    raw_env_kwargs = mapping.get("env_kwargs")
    env_kwargs = {} if raw_env_kwargs is None else raw_env_kwargs
    if not isinstance(env_kwargs, dict):
        raise ValueError("collect config 'env_kwargs' must be a mapping")

    resolved_output_dir = Path(output_dir).expanduser().resolve()
    output_path = build_output_path(env_id, resolved_output_dir, fmt, tag=tag)
    spec = RolloutSpec(
        env_id=env_id,
        output_path=output_path,
        episodes=episodes,
        num_envs=num_envs,
        image_size=image_size,
        max_episode_steps=max_episode_steps,
        seed=seed,
        format=fmt,
        env_kwargs=dict(env_kwargs),
    )
    resolved_record = {
        "why": why,
        "env_id": env_id,
        "output_dir": str(resolved_output_dir),
        "output_path": str(output_path),
        "tag": tag,
        "format": fmt,
        "episodes": episodes,
        "num_envs": num_envs,
        "image_size": image_size,
        "max_episode_steps": max_episode_steps,
        "seed": seed,
        "env_kwargs": dict(env_kwargs),
    }
    return spec, resolved_record


class _SyntheticRolloutWorld:
    """World-contract adapter over `worldmodel_dx.synthetic.data.collect` for Lance collection."""

    def __init__(
        self,
        *,
        env_name: str,
        num_envs: int,
        image_shape: tuple[int, int],
        max_episode_steps: int,
        policy: str = "mixed",
        **kwargs: Any,
    ) -> None:
        self._env_name = env_name
        self._num_envs = num_envs
        self._image_size = int(image_shape[0])
        self._max_episode_steps = int(max_episode_steps)
        self._default_policy = str(policy)
        self._policy_name: str = self._default_policy

    def set_policy(self, policy: Any) -> None:
        if isinstance(policy, str) and policy:
            self._policy_name = policy

    def collect(self, *, writer: Any, episodes: int, seed: int | None) -> None:
        config = SyntheticConfig(
            canvas_size=self._image_size,
            max_steps=self._max_episode_steps,
        )
        dataset = collect_synthetic(
            config,
            self._policy_name,
            n_episodes=int(episodes),
            seed=0 if seed is None else int(seed),
        )
        steps = config.max_steps

        def _episodes() -> Any:
            for ep_idx in range(int(episodes)):
                start = ep_idx * steps
                stop = start + steps
                # LanceWriter expects uint8 frames in (T, H, W, C) order.
                pixels_hwc = np.transpose(dataset.pixels[start:stop], (0, 2, 3, 1))
                yield {
                    "pixels": list(pixels_hwc),
                    "state": list(dataset.state[start:stop].astype(np.float32)),
                    "action": list(dataset.action[start:stop].astype(np.float32)),
                    "goal_state": list(dataset.goal_state[start:stop].astype(np.float32)),
                }

        with writer as active_writer:
            active_writer.write_episodes(_episodes())

    def close(self) -> None:
        return None


def collect_from_config(
    cfg: DictConfig,
    *,
    world_factory: Callable[..., Any] | None = None,
    policy_factory: Callable[..., Any] | None = None,
) -> Path:
    """Validate a composed collection `DictConfig`, run `collect_rollouts`, and record `why:`."""
    mapping: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)  # type: ignore[assignment]
    spec, resolved_record = _validate_collect_mapping(mapping)

    effective_world_factory = world_factory
    effective_policy_factory = policy_factory
    if effective_world_factory is None and spec.env_id == _SYNTHETIC_ENV_ID:
        policy_name = str(spec.env_kwargs.get("policy", "mixed"))
        effective_world_factory = _SyntheticRolloutWorld
        effective_policy_factory = effective_policy_factory or (lambda seed: policy_name)

    output_path = collect_rollouts(
        spec,
        world_factory=effective_world_factory,
        policy_factory=effective_policy_factory,
    )
    if output_path.exists():
        sidecar = output_path.parent / f"{output_path.stem}.collect.yaml"
        sidecar.write_text(yaml.safe_dump(resolved_record, sort_keys=False), encoding="utf-8")
    return output_path


@hydra.main(config_path="../configs", config_name="collect", version_base=None)
def main(cfg: DictConfig) -> None:
    """Hydra entry point: composes `configs/collect.yaml` from `sys.argv` and collects data."""
    output_path = collect_from_config(cfg)
    print(output_path)


if __name__ == "__main__":
    main()
