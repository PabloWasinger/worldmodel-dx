"""The synthetic model: one parameterized encoder/predictor with known-answer presets.

Implements the capabilities `Encodes`, `Predicts` and stable-worldmodel's `Costable` as plain
methods (`encode`, `predict`, `get_cost`), plus `latent_layout = "vector"`, `history` and
`action_dim` attributes, without defining any Protocol (design decision 6; ADR-0019 arrives
with `add-model-protocol`). It is the second adapter of `add-model-protocol`. Implements task
5.2 of the change `add-synthetic-fixture`: `SyntheticModel(nn.Module)` and its `PRESETS`
(`perfect`, `copy`, `mixed`, `warped`, `drifting`, `noisy`, `random`), matching the contract
pinned by `tests/synthetic/test_model.py` (task 5.1).

Encoder (design decision 6), one frame at a time:

    1. `raw = channel_centroids(pixels_hwc).reshape(6)`, i.e. `[agent_x, agent_y, object_x,
       object_y, goal_x, goal_y]` in canvas coordinates -- exact for a lattice-snapped state
       (design decision 3).
    2. `encoder == "random_pixels"` skips step 1: the latent is a fixed, seeded random linear
       projection of the flattened pixels to `latent_dim` dimensions (the `random` preset).
       Otherwise (`encoder == "centroid"`), `mixing` transforms `raw`: "none" (unchanged),
       "orthogonal" (a fixed, seeded 3x3 orthogonal matrix mixing the three (x, y) pairs, never
       splitting a pair -- `(P kron I2) @ raw`, which commutes with the quarter-turn rotation
       `(I3 kron R2)` for any `P`, keeping this preset equivariant), or "warp" (a per-dimension
       monotone cubic `mixed[i] = raw[i] + a[i] * raw[i]**3`, which does not commute with
       rotation, breaking equivariance).
    3. `n_distractors > 0` (centroid encoder only) appends a fixed, seeded random linear
       projection of the flattened pixels.
    4. `noise_std > 0` adds noise from a generator seeded by hashing the exact input pixel
       bytes together with the model's own `seed` (design decision 8): encoding the same pixels
       twice on the same model instance reproduces the same noise bitwise.

Predictor (design decisions 6-7), given `latent_history: (B, T, D)` and `actions: (B, T, 2)`
(only the last frame and the last action matter -- the world's dynamics is Markovian in state):

    - "exact": inverts `mixing` on the last latent's first six dimensions to recover
      `[agent, object, goal]` canvas positions, drops any distractor dimensions, applies
      `dynamics.step_state` then the shared bounded lattice projection to `[agent, object]`
      with the last action,
      recombines with the unchanged goal position, and re-runs the encoder's own mixing /
      distractor / noise pipeline on the result. Reuses `dynamics.step_state` unmodified
      (design decision 7): the model cannot drift from the world's own physics by accident.
    - "copy": the last latent, bitwise, ignoring `actions`.
    - "drift": "copy" plus `drift_epsilon * unit_direction`, a fixed, seeded, exactly
      unit-norm vector in latent space, constant across calls -- `h` autoregressive calls
      displace the latent by exactly `h * drift_epsilon` in norm relative to a non-drifting
      reproduction.

`get_cost(info_dict, action_candidates)` (design decision 9) follows stable-worldmodel's
duck-typed cost signature without importing `stable_worldmodel`: it encodes `info_dict["goal"]`
and `info_dict["pixels"]`, rolls each of the `N` candidate plans' `H` actions through `predict`
autoregressively (each new latent fed back as a length-1 history), decodes both the goal's and
the final latent's object position (dims 2:4 after inverting `mixing`, same as the exact
predictor), and returns their squared distance, `(B, N)`, lower is better. With the `copy`
predictor the landscape is flat, the selection failure the planning instruments measure.

Every fixed matrix, coefficient vector and drift direction is drawn once at construction from
`numpy.random.default_rng(seed)`, independent of any later input, so a model instance is a pure
function of its parameters. Every method accepts array-like input (`numpy.ndarray` or
`torch.Tensor`) and returns a `torch.Tensor` (float32, CPU) -- design decision 10, "the future
protocol speaks torch tensors". Internal arithmetic runs in float64 (`numpy`), only cast to
float32 at the boundary, so the sub-1e-6 exactness the spec asks of the `perfect` preset is not
lost to the wider precision `torch.float32` operations would otherwise introduce.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.dynamics import snap_to_arena, step_state
from worldmodel_dx.synthetic.render import channel_centroids, render_state

_ENCODERS = ("centroid", "random_pixels")
_MIXINGS = ("none", "orthogonal", "warp", "anisotropic", "radii", "partial")

#: `anisotropic` mixing: each (x, y) pair becomes (x, scale * y), "x in metres, y in
#: centimetres" (change `add-equivariance-encoder`).
_ANISOTROPIC_SCALE = 10.0
_PREDICTORS = ("exact", "copy", "drift")

# Newton-Raphson iterations to invert the warp cubic. The warp coefficients are always
# non-negative (see `__init__`), so the cubic's derivative is always >= 1 and convergence is
# quadratic; 50 iterations is a large margin over what double precision ever needs.
_WARP_INVERSION_ITERATIONS = 50


def _as_numpy(value) -> np.ndarray:
    """Return `value` (a `numpy.ndarray` or a `torch.Tensor`) as a `numpy.ndarray`."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_uint8_pixels(pixels: np.ndarray) -> np.ndarray:
    """`pixels` as a genuine uint8 array (`add-input-views` design.md decision 5): a floating
    array is float pixels in uint8/255 units (`encode`'s own contract), rounded back to
    `[0, 255]` -- so every downstream computation (`channel_centroids`'s mask, the pixel
    projections' own `/ 255.0`, the noise hash's own pixel bytes) sees the exact same bytes
    regardless of whether the caller passed uint8 or float input. A uint8 array passes
    through unchanged."""
    if np.issubdtype(pixels.dtype, np.floating):
        return np.round(pixels * 255.0).astype(np.uint8)
    return pixels


def _random_orthogonal_matrix(rng: np.random.Generator, n: int) -> np.ndarray:
    """Return a fixed n-by-n orthogonal matrix drawn from `rng` (QR of a Gaussian matrix).

    The sign of each column is corrected against `R`'s diagonal (the standard fix for QR's
    sign ambiguity), so the result is genuinely a uniformly random orthogonal matrix rather
    than biased toward the identity's sign pattern.
    """
    gaussian = rng.normal(size=(n, n))
    q, r = np.linalg.qr(gaussian)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q * signs


class SyntheticModel(nn.Module):
    """One parameterized encoder/predictor over pixels, with known-answer `PRESETS`.

    See the module docstring for the encoder, predictor and `get_cost` pipelines. `config`
    fixes the canvas size the fixed pixel-projection matrices are built for; encoding pixels
    of a different size raises at matrix-multiply time, not silently.
    """

    #: The named presets (tasks.md 5.2 of `add-synthetic-fixture`, plus three from
    #: `add-equivariance-encoder`), mapped to constructor keyword arguments.
    #: This file asserts the name set, not these exact parameter values (design.md decision 6):
    #: they are otherwise an implementation choice.
    PRESETS: dict[str, dict] = {
        "perfect": {"encoder": "centroid", "mixing": "none", "predictor": "exact"},
        "copy": {"encoder": "centroid", "mixing": "none", "predictor": "copy"},
        "mixed": {"encoder": "centroid", "mixing": "orthogonal", "predictor": "exact"},
        "warped": {"encoder": "centroid", "mixing": "warp", "predictor": "copy"},
        "drifting": {
            "encoder": "centroid",
            "mixing": "none",
            "predictor": "drift",
            "drift_epsilon": 0.05,
        },
        "noisy": {
            "encoder": "centroid",
            "mixing": "none",
            "predictor": "copy",
            "noise_std": 0.01,
        },
        "random": {"encoder": "random_pixels", "predictor": "copy"},
        # Change `add-equivariance-encoder`: three presets that separate the claims the
        # equivariance instrument makes. `stretched` is equivariant but not isometric (an exact
        # linear rotation conjugated by an anisotropic scale); `invariant` ignores orientation
        # (distances only); `partial` keeps the agent equivariant and the object and goal
        # invariant.
        "stretched": {"encoder": "centroid", "mixing": "anisotropic", "predictor": "copy"},
        "invariant": {"encoder": "centroid", "mixing": "radii", "predictor": "copy"},
        "partial": {"encoder": "centroid", "mixing": "partial", "predictor": "copy"},
    }

    def __init__(
        self,
        config: SyntheticConfig,
        *,
        encoder: str = "centroid",
        mixing: str = "none",
        n_distractors: int = 0,
        noise_std: float = 0.0,
        predictor: str = "exact",
        drift_epsilon: float = 0.0,
        latent_dim: int = 6,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if encoder not in _ENCODERS:
            raise ValueError(f"encoder must be one of {_ENCODERS}, got {encoder!r}")
        if mixing not in _MIXINGS:
            raise ValueError(f"mixing must be one of {_MIXINGS}, got {mixing!r}")
        if predictor not in _PREDICTORS:
            raise ValueError(f"predictor must be one of {_PREDICTORS}, got {predictor!r}")

        self.config = config
        self.encoder = encoder
        self.mixing = mixing
        self.n_distractors = n_distractors
        self.noise_std = noise_std
        self.predictor = predictor
        self.drift_epsilon = drift_epsilon
        self.seed = seed

        # `latent_layout`, `history`, `action_dim`: the fixture's own adapter surface (design.md
        # "Contracts implemented"), independent of any preset.
        self.latent_layout = "vector"
        self.history = config.history
        self.action_dim = 2

        self.latent_dim = latent_dim if encoder == "random_pixels" else 6 + n_distractors

        rng = np.random.default_rng(seed)
        n_flat = 3 * config.canvas_size * config.canvas_size

        self._orthogonal_matrix = (
            _random_orthogonal_matrix(rng, 3) if mixing == "orthogonal" else None
        )
        # Non-negative coefficients: the cubic `x + a * x**3` then has derivative `1 + 3*a*x**2
        # >= 1` everywhere, so it is monotone (invertible) for any input, not merely for inputs
        # near zero.
        self._warp_coeffs = rng.uniform(0.5, 1.5, size=6) if mixing == "warp" else None

        self._distractor_matrix = (
            rng.normal(scale=1.0 / np.sqrt(n_flat), size=(n_distractors, n_flat))
            if encoder == "centroid" and n_distractors > 0
            else None
        )
        self._projection_matrix = (
            rng.normal(scale=1.0 / np.sqrt(n_flat), size=(latent_dim, n_flat))
            if encoder == "random_pixels"
            else None
        )

        self._drift_direction = None
        if predictor == "drift":
            direction = rng.normal(size=self.latent_dim)
            self._drift_direction = direction / np.linalg.norm(direction)

    @classmethod
    def from_preset(cls, name: str, config: SyntheticConfig, *, seed: int = 0) -> SyntheticModel:
        """Construct a model from one of `PRESETS` by name."""
        if name not in cls.PRESETS:
            raise ValueError(f"unknown preset {name!r}; choose one of {tuple(cls.PRESETS)}")
        return cls(config, seed=seed, **cls.PRESETS[name])

    # -- encoder ----------------------------------------------------------------------------

    def encode(self, pixels) -> torch.Tensor:
        """Encode a batch of pixel histories, `(B, T, 3, canvas, canvas)`, uint8 or float32 in
        uint8/255 units, to `(B, T, D)`."""
        return torch.as_tensor(self._encode_numpy(_as_numpy(pixels)), dtype=torch.float32)

    def _encode_numpy(self, pixels: np.ndarray) -> np.ndarray:
        """`encode`'s own computation, staying in `numpy`/float64 until the caller casts down.
        `_as_uint8_pixels` restores a float input to `[0, 255]` first (design decision 5), so
        everything below runs exactly as it does for a uint8 input."""
        pixels = _as_uint8_pixels(pixels)
        batch, length = pixels.shape[:2]
        out = np.empty((batch, length, self.latent_dim), dtype=np.float64)
        for b in range(batch):
            for t in range(length):
                frame_hwc = np.transpose(pixels[b, t], (1, 2, 0))
                out[b, t] = self._encode_frame(frame_hwc)
        return out

    def _encode_frame(self, pixels_hwc: np.ndarray) -> np.ndarray:
        """Encode one frame (`(canvas, canvas, 3)`, channels-last) to a `(D,)` latent."""
        if self.encoder == "random_pixels":
            latent = self._project_pixels(pixels_hwc, self._projection_matrix)
        else:
            raw6 = channel_centroids(pixels_hwc).reshape(6)
            latent = self._apply_mixing(raw6)
            if self.n_distractors > 0:
                latent = np.concatenate(
                    [latent, self._project_pixels(pixels_hwc, self._distractor_matrix)]
                )
        if self.noise_std > 0:
            latent = latent + self._noise_values(pixels_hwc, latent.shape[0])
        return latent

    @staticmethod
    def _project_pixels(pixels_hwc: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """A fixed linear projection of the flattened, [0, 1]-normalized pixel array."""
        flat = pixels_hwc.astype(np.float64).reshape(-1) / 255.0
        return matrix @ flat

    def _noise_values(self, pixels_hwc: np.ndarray, size: int) -> np.ndarray:
        """Deterministic noise: seeded by hashing the exact pixel bytes and the model's seed
        (design decision 8), so two encodings of the same pixels are bitwise identical."""
        digest = hashlib.sha256(
            np.ascontiguousarray(pixels_hwc).tobytes() + str(self.seed).encode("utf-8")
        ).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        return rng.normal(scale=self.noise_std, size=size)

    def _apply_mixing(self, raw6: np.ndarray) -> np.ndarray:
        """Apply `self.mixing` to a raw `[agent, object, goal]` six-vector."""
        if self.mixing == "none":
            return raw6.copy()
        if self.mixing == "orthogonal":
            pairs = raw6.reshape(3, 2)
            return (self._orthogonal_matrix @ pairs).reshape(6)
        if self.mixing == "warp":
            return raw6 + self._warp_coeffs * raw6**3
        agent, obj, goal = raw6.reshape(3, 2)
        if self.mixing == "anisotropic":
            return (raw6.reshape(3, 2) * np.array([1.0, _ANISOTROPIC_SCALE])).reshape(6)
        norm = np.linalg.norm
        if self.mixing == "radii":
            return np.array(
                [
                    norm(agent),
                    norm(obj),
                    norm(goal),
                    norm(agent - obj),
                    norm(agent - goal),
                    norm(obj - goal),
                ]
            )
        # "partial": the agent's (x, y), then four rotation-invariant distances.
        return np.array(
            [agent[0], agent[1], norm(obj), norm(goal), norm(agent - obj), norm(obj - goal)]
        )

    def _invert_mixing(self, mixed6: np.ndarray) -> np.ndarray:
        """Invert `_apply_mixing`: recover the raw `[agent, object, goal]` six-vector."""
        if self.mixing == "none":
            return mixed6.copy()
        if self.mixing == "orthogonal":
            pairs = mixed6.reshape(3, 2)
            return (self._orthogonal_matrix.T @ pairs).reshape(6)
        if self.mixing == "anisotropic":
            return (mixed6.reshape(3, 2) / np.array([1.0, _ANISOTROPIC_SCALE])).reshape(6)
        if self.mixing in ("radii", "partial"):
            raise ValueError(f"mixing {self.mixing!r} discards orientation and has no inverse")
        # "warp": Newton-Raphson on the monotone cubic `x + a * x**3 - mixed6 == 0`.
        x = mixed6.copy()
        for _ in range(_WARP_INVERSION_ITERATIONS):
            residual = x + self._warp_coeffs * x**3 - mixed6
            derivative = 1.0 + 3.0 * self._warp_coeffs * x**2
            x = x - residual / derivative
        return x

    # -- predictor ----------------------------------------------------------------------------

    def predict(self, latent_history, actions) -> torch.Tensor:
        """Predict the next latent, `(B, D)`, from `(B, T, D)` latents and `(B, T, 2)` actions.

        Only the last frame and the last action are read (the world's dynamics is Markovian
        in state); every predictor branch keeps the same `D` as `latent_history`'s own.
        """
        latent = _as_numpy(latent_history).astype(np.float64)
        action = _as_numpy(actions).astype(np.float64)
        last_latent = latent[:, -1]
        last_action = action[:, -1]

        if self.predictor == "copy":
            out = last_latent.copy()
        elif self.predictor == "drift":
            out = last_latent + self.drift_epsilon * self._drift_direction[np.newaxis, :]
        else:  # "exact"
            out = np.stack(
                [
                    self._predict_exact_single(last_latent[b], last_action[b])
                    for b in range(last_latent.shape[0])
                ]
            )
        return torch.as_tensor(out, dtype=torch.float32)

    def _predict_exact_single(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray:
        """The `exact` predictor for one `(D,)` latent and one `(2,)` action: invert mixing,
        step the shared world dynamics, re-mix (design decisions 6-7)."""
        raw6 = self._invert_mixing(latent[:6])
        agent_object = raw6[:4]
        goal_position = raw6[4:6]
        next_agent_object = snap_to_arena(
            step_state(agent_object, action, self.config),
            self.config,
            radii=(self.config.agent_radius, self.config.object_radius),
        )
        return self._finish_from_raw6(np.concatenate([next_agent_object, goal_position]))

    def _finish_from_raw6(self, raw6: np.ndarray) -> np.ndarray:
        """Re-run the encoder's own mixing / distractor / noise pipeline on a raw six-vector,
        the way `_encode_frame` does starting from pixels (the `exact` predictor's own inputs
        are already positions, not pixels, so distractors and noise -- which read pixel bytes
        -- render the corresponding frame first, on demand)."""
        latent = self._apply_mixing(raw6)
        pixels_hwc = None
        if self.n_distractors > 0 or self.noise_std > 0:
            pixels_hwc = render_state(raw6[:4], raw6[4:6], self.config)
        if self.n_distractors > 0:
            latent = np.concatenate(
                [latent, self._project_pixels(pixels_hwc, self._distractor_matrix)]
            )
        if self.noise_std > 0:
            latent = latent + self._noise_values(pixels_hwc, latent.shape[0])
        return latent

    # -- planning cost --------------------------------------------------------------------------

    def get_cost(self, info_dict, action_candidates) -> torch.Tensor:
        """stable-worldmodel's duck-typed cost signature (design decision 9), no import of
        `stable_worldmodel`: encode the goal and the observed history, roll every candidate
        plan through `predict` autoregressively, and return the squared object-to-goal
        distance at the horizon end, `(B, N)`, lower is better.
        """
        pixels = _as_numpy(info_dict["pixels"])  # (B, T, 3, canvas, canvas)
        goal_pixels = _as_numpy(info_dict["goal"])  # (B, 3, canvas, canvas)
        candidates = _as_numpy(action_candidates).astype(np.float64)  # (B, N, H, 2)
        batch, n_samples, horizon, _ = candidates.shape

        goal_latent = self._encode_numpy(goal_pixels[:, np.newaxis])[:, 0]  # (B, D)
        goal_object = self._decode_object_positions(goal_latent)  # (B, 2)

        history_latent = self._encode_numpy(pixels)  # (B, T, D)
        latent_dim = history_latent.shape[-1]
        # Expand across the N candidates: every candidate starts from the same observed
        # history, so (B, N, T, D) is (B, T, D) repeated N times along a new axis.
        latent = np.repeat(history_latent[:, np.newaxis], n_samples, axis=1)
        latent = latent.reshape(batch * n_samples, history_latent.shape[1], latent_dim)
        flat_candidates = candidates.reshape(batch * n_samples, horizon, 2)

        for h in range(horizon):
            action = flat_candidates[:, h][:, np.newaxis, :]  # (B*N, 1, 2)
            next_latent = self.predict(
                torch.as_tensor(latent, dtype=torch.float32),
                torch.as_tensor(action, dtype=torch.float32),
            )
            # Each new latent is fed back as a length-1 history (design.md decision 9): no
            # predictor above reads more than the last frame.
            latent = _as_numpy(next_latent).astype(np.float64)[:, np.newaxis, :]

        final_object = self._decode_object_positions(latent[:, 0])  # (B*N, 2)
        final_object = final_object.reshape(batch, n_samples, 2)

        cost = np.sum((final_object - goal_object[:, np.newaxis, :]) ** 2, axis=-1)
        return torch.as_tensor(cost, dtype=torch.float32)

    def _decode_object_positions(self, latent_batch: np.ndarray) -> np.ndarray:
        """Decode the object's canvas position, `(M, 2)`, from a batch of `(M, D)` latents:
        invert `mixing` on the first six dimensions and take dims 2:4 (same as the `exact`
        predictor)."""
        raw6 = np.stack([self._invert_mixing(row[:6]) for row in latent_batch])
        return raw6[:, 2:4]
