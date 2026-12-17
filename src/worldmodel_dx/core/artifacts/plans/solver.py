"""`BoundedCEMSolver(model, *, action_low, action_high, action_scaler, ...)` over
`stable_worldmodel.solver.CEMSolver` (design "Contracts": solver.py).

Ports `jepa_interp.mpc.solver::BoundedCEMSolver` (`WMDX_LEGACY_REPO` at `2e5abcb`): candidates
and the returned plan stay inside the action bounds expressed in the solver's own normalized
coordinates (`action_scaler`), which `stable-worldmodel==0.1.0`'s standard CEM does not
enforce and whose iCEM clamps only in the environment's raw bounds -- both can plan a
different control problem from the one the dataset's actions were scaled for (spec "Bounded
CEM over the latent cost"). Confirmed importable in task 1.1
(`stable_worldmodel.solver.CEMSolver`, `stable_worldmodel.policy.PlanConfig`).

Implemented by task 3.2, against `tests/core/plans/test_solver.py` (task 3.1): bounds hold
for candidates and the mean; seeded determinism.

One departure from the origin: `action_low`/`action_high` are supplied to the constructor
directly (the raw physical bounds a caller already knows, e.g. from the environment's own
action space) rather than read back out of the `action_space` `configure()` receives -- the
origin's `_NormalizedBounds.configure` did the latter only because its `action_scaler` was an
sklearn-style transformer callable on the space's own bounds; this repository's own
`(mean, std)` convention (`core/data/windows.py::action_stats`, `core/model/families/lewm/
adapter.py::LewmModel._scale_actions`) needs no `Box` to derive from, and taking the bounds as
constructor arguments keeps `configure()`'s job (wiring the solver to swm's plumbing) separate
from the planner's own choice of physical bounds. `action_scaler=None` means "no scaling",
matching the same convention `cost.py` uses.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_worldmodel.solver import CEMSolver
from stable_worldmodel.solver.utils import prepare_init_action

#: This repository's `(mean, std)` action-scaler convention (module docstring): `None` means
#: "no scaling", a tuple z-scores. `core/data/windows.py::action_stats`'s own return shape.
ActionScaler = tuple[Any, Any] | None


class BoundedCEMSolver(CEMSolver):
    """Standard CEM (`stable_worldmodel.solver.CEMSolver`) with every sampled candidate and
    the returned plan clamped inside the physical action box, expressed in the solver's own
    normalized coordinates (module docstring; spec "Bounded CEM over the latent cost")."""

    def __init__(
        self,
        model: Any,
        *,
        action_low: np.ndarray | Sequence[float],
        action_high: np.ndarray | Sequence[float],
        action_scaler: ActionScaler,
        batch_size: int = 1,
        num_samples: int = 300,
        var_scale: float = 1.0,
        n_steps: int = 30,
        topk: int = 30,
        device: str | torch.device = "cpu",
        seed: int = 1234,
        callbacks: list[Any] | None = None,
    ) -> None:
        if topk < 2:
            raise ValueError("topk must be at least 2 for the sample standard deviation")
        if topk > num_samples:
            raise ValueError("topk must be <= num_samples")
        super().__init__(
            model,
            batch_size=batch_size,
            num_samples=num_samples,
            var_scale=var_scale,
            n_steps=n_steps,
            topk=topk,
            device=device,
            seed=seed,
            callbacks=callbacks,
        )
        self._raw_action_low = np.asarray(action_low, dtype=np.float32).reshape(-1)
        self._raw_action_high = np.asarray(action_high, dtype=np.float32).reshape(-1)
        self.action_scaler = action_scaler

    def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None:
        """Wire the solver to swm's plumbing (parent), then compute the normalized action
        bounds this box clamps every candidate to (module docstring): the raw bounds, scaled
        once through `action_scaler` into the solver's own coordinates, tiled by
        `config.action_block` to match one physical bound per raw step the planned action
        block packs together (the same tiling `self.action_dim` itself already applies)."""
        super().configure(action_space=action_space, n_envs=n_envs, config=config)
        if not isinstance(action_space, Box):
            raise TypeError("BoundedCEMSolver requires a continuous Box action space")

        low = torch.as_tensor(self._raw_action_low, dtype=self.dtype, device=self.device)
        high = torch.as_tensor(self._raw_action_high, dtype=self.dtype, device=self.device)
        if self.action_scaler is not None:
            mean, std = self.action_scaler
            mean = torch.as_tensor(mean, dtype=self.dtype, device=self.device)
            std = torch.as_tensor(std, dtype=self.dtype, device=self.device)
            low = (low - mean) / std
            high = (high - mean) / std
        # A negative `std` would otherwise flip which bound is the lower one.
        low, high = torch.minimum(low, high), torch.maximum(low, high)

        block = int(config.action_block)
        self._action_low = low.repeat(block)
        self._action_high = high.repeat(block)

    def _clamp(self, actions: torch.Tensor) -> torch.Tensor:
        """Clamp `actions` (..., action_dim) into `[self._action_low, self._action_high]`,
        broadcasting the per-dimension bounds over every leading axis."""
        return torch.clamp(actions, self._action_low, self._action_high)

    @torch.inference_mode()
    def solve(
        self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
    ) -> dict[str, Any]:
        """`CEMSolver.solve`, with every sampled candidate and the returned mean clamped into
        the normalized box `configure()` computed -- the parent's own loop does not clamp at
        all (module docstring), so this reimplements the loop rather than delegating to it."""
        started = time.time()
        outputs: dict[str, Any] = {"costs": [], "mean": [], "var": []}
        total_envs = len(next(iter(info_dict.values())))

        init_action = prepare_init_action(
            self.model,
            info_dict,
            init_action,
            self.horizon,
            n_envs=total_envs,
            action_dim=self.action_dim,
        )
        mean, var = self.init_action_distrib(total_envs, init_action)
        mean = self._clamp(mean.to(self.device))
        var = var.to(self.device)

        for callback in self.callbacks:
            callback.reset()

        for start in range(0, total_envs, self.batch_size):
            end = min(start + self.batch_size, total_envs)
            batch_size = end - start
            batch_mean = mean[start:end]
            batch_var = var[start:end]

            expanded_info: dict[str, Any] = {}
            for key, value in info_dict.items():
                batch = value[start:end]
                if torch.is_tensor(value):
                    dtype = self.dtype if batch.is_floating_point() else None
                    batch = (
                        batch.to(device=self.device, dtype=dtype)
                        .unsqueeze(1)
                        .expand(batch_size, self.num_samples, *batch.shape[1:])
                    )
                elif isinstance(value, np.ndarray):
                    batch = np.repeat(batch[:, None, ...], self.num_samples, axis=1)
                expanded_info[key] = batch

            final_batch_cost: list[float] | None = None
            for callback in self.callbacks:
                callback.start_batch()

            for step in range(self.n_steps):
                noise = torch.randn(
                    batch_size,
                    self.num_samples,
                    self.horizon,
                    self.action_dim,
                    generator=self.torch_gen,
                    device=self.device,
                    dtype=self.dtype,
                )
                candidates = self._clamp(noise * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1))
                # Force the first sample to be the current mean (already inside the box).
                candidates[:, 0] = batch_mean

                costs = self.model.get_cost(expanded_info, candidates)
                if not isinstance(costs, torch.Tensor):
                    raise TypeError(f"Expected tensor costs, got {type(costs)}")
                expected_shape = (batch_size, self.num_samples)
                if tuple(costs.shape) != expected_shape:
                    raise ValueError(
                        f"Expected costs shaped {expected_shape}, got {tuple(costs.shape)}"
                    )

                topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = (
                    torch.arange(batch_size, device=self.device).unsqueeze(1).expand(-1, self.topk)
                )
                topk_candidates = candidates[batch_indices, topk_inds]

                previous_mean, previous_var = batch_mean, batch_var
                batch_mean = self._clamp(topk_candidates.mean(dim=1))
                batch_var = topk_candidates.std(dim=1)

                for callback in self.callbacks:
                    callback(
                        step=step,
                        candidates=candidates,
                        costs=costs,
                        topk_vals=topk_vals,
                        topk_inds=topk_inds,
                        topk_candidates=topk_candidates,
                        mean=batch_mean,
                        var=batch_var,
                        prev_mean=previous_mean,
                        prev_var=previous_var,
                    )
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

            mean[start:end] = batch_mean
            var[start:end] = batch_var
            outputs["costs"].extend(final_batch_cost or [])

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"] = [mean.detach().cpu()]
        outputs["var"] = [var.detach().cpu()]
        if self.callbacks:
            outputs["callbacks"] = {}
            for callback in self.callbacks:
                callback.end_solve()
                outputs["callbacks"][callback.output_key] = callback.history

        print(f"Bounded CEM solve time: {time.time() - started:.4f} seconds")
        return outputs
