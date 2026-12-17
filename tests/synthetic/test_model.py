"""Tests for `worldmodel_dx.synthetic.model` (task 5.1 of `add-synthetic-fixture`).

Pins the not-yet-implemented contract of `model.py` (task 5.2), built on design.md decisions 6-9,
ADR-0019 (`Encodes`, `Predicts`, swm's `Costable`), ADR-0010 (`latent_layout`) and the spec's
"Model encodes pixels and predicts latents with known answers" and "Planning cost with
stable-worldmodel's signature" requirements. `dynamics.py`, `render.py`, `oracle.py`, `world.py`
and `data.py` (tasks 2-4) are already implemented and already tested; this file reuses them
freely to build inputs and independent references, the way `test_oracle.py` and `test_data.py`
reuse `PushWorld`.

    class SyntheticModel(torch.nn.Module):
        latent_layout: str        # "vector" (ADR-0010), always
        history: int              # == config.history
        action_dim: int            # 2 (dynamics.py's [vx, vy])

        PRESETS: dict[str, dict]  # keys exactly {"perfect", "copy", "mixed", "warped",
                                  # "drifting", "noisy", "random"} (tasks.md 5.2)

        def __init__(
            self,
            config: SyntheticConfig,
            *,
            encoder: str = "centroid",     # "centroid" | "random_pixels"
            mixing: str = "none",          # "none" | "orthogonal" | "warp" (centroid only)
            n_distractors: int = 0,
            noise_std: float = 0.0,
            predictor: str = "exact",      # "exact" | "copy" | "drift"
            drift_epsilon: float = 0.0,
            latent_dim: int = 6,           # random_pixels encoder's output width only
            seed: int = 0,
        ) -> None: ...

        @classmethod
        def from_preset(cls, name: str, config: SyntheticConfig, *, seed: int = 0)
            -> "SyntheticModel": ...

        def encode(self, pixels) -> torch.Tensor: ...   # (B, T, 3, canvas, canvas) -> (B, T, D)
        def predict(self, latent_history, actions) -> torch.Tensor: ...  # (B,T,D)+(B,T,2) -> (B,D)
        def get_cost(self, info_dict, action_candidates) -> torch.Tensor: ...  # -> (B, N)

Every method accepts array-like input (`numpy.ndarray` or `torch.Tensor`) and returns a
`torch.Tensor` (float32, CPU) -- design decision 10, "the future protocol speaks torch tensors".

Encoder (design decision 6), given one frame's pixels (channels-first, `render_state`'s own HWC
output transposed):

    1. `raw = render.channel_centroids(pixels_hwc).reshape(6)`, i.e.
       `[agent_x, agent_y, object_x, object_y, goal_x, goal_y]` in canvas coordinates -- this is
       exact for a lattice-snapped state (design decision 3), which is why the "perfect" preset's
       error stays below 1e-6 rather than merely small.
    2. `encoder == "random_pixels"`: skip step 1 entirely; the latent is a fixed (seeded) random
       linear projection of the flattened pixel array to `latent_dim` dimensions ("random"
       preset). Otherwise (`encoder == "centroid"`), `mixing` transforms `raw`:
         - "none": unchanged.
         - "orthogonal": `raw` is reshaped to three (x, y) pairs -- [agent, object, goal] -- and
           mixed *across pairs only* by a fixed, seeded 3x3 orthogonal matrix `P` (each output
           pair is a linear combination of the three input pairs, the same combination for both
           coordinates of a pair): `mixed = (P kron I2) @ raw`. Mixing whole (x, y) pairs, never
           splitting a pair's two coordinates apart, is what keeps this preset equivariant with
           the *same* rotation the unmixed encoder uses (see below) regardless of `P`.
         - "warp": each of the six dims gets its own monotone cubic, `mixed[i] = raw[i] +
           a[i] * raw[i]**3`, coefficients `a` fixed and seeded, one independent value per
           dimension (not shared between the x and y of one pair) -- this is what breaks
           equivariance, since rotation mixes a pair's x and y but the cubic does not.
    3. `n_distractors > 0` (centroid encoder only): append a fixed, seeded random linear
       projection of the flattened pixels, `n_distractors` dimensions, to `mixed`.
    4. `noise_std > 0`: add noise drawn from a generator seeded by hashing the exact input pixel
       bytes together with the model's own `seed` (design decision 8) -- encoding the same pixel
       array twice, on the same model instance, reproduces the same noise bitwise; different
       pixels or a different model `seed` do not.

A batch of `T` frames is encoded independently per frame; `encode` returns `(B, T, D)` with
`D = 6 + n_distractors` for the centroid encoder, or `latent_dim` for `random_pixels`.

Quarter-turn equivariance in latent space (spec: "Equivariant encoder"). `render.rotate_pixels`
rotates a rendered frame by `k` quarter turns; the *known* rotation the spec refers to is the
same for the unmixed and the orthogonally-mixed encoder: applying the exact CCW quarter-turn map
`(x, y) -> (-y, x)` independently to each of the three (agent, object, goal) coordinate pairs of
the first six latent dimensions ("no mixing" is that map's own case, `P = I3`; orthogonal mixing
commutes with it exactly because it never separates a pair's coordinates -- `(P kron I2)` and
`(I3 kron R2)` commute for any `P`). This file computes that reference rotation independently
(not by importing `dynamics.rotate_state`, which operates on the 4-dim state, not the 6-dim
latent), mirroring `test_dynamics.py`'s own independent `_reference_quarter_turn` helper.

Predictor (design decision 6-7), given `latent_history: (B, T, D)` and `actions: (B, T, 2)`
(design decision 6's "the last action" is `actions[:, -1]`; earlier context frames are read by
no predictor here, since the world's dynamics is Markovian in state -- design decision 7's "the
model cannot drift from the world by accident" is exactly `dynamics.step_state`/`dynamics.snap`,
imported and called unmodified):

    - "exact": invert `mixing` on `latent_history[:, -1]`'s first six dimensions to recover
      `[agent, object, goal]` canvas positions, drop distractor dimensions, apply
      `dynamics.step_state` then `dynamics.snap` to `[agent, object]` with `actions[:, -1]`,
      recombine with the (unchanged) goal position, and re-run the encoder's own mixing /
      distractor / noise pipeline on the result to produce `(B, D)`.
    - "copy": `latent_history[:, -1]`, bitwise, ignoring `actions` entirely.
    - "drift": "copy", plus `drift_epsilon * unit_direction`, where `unit_direction` is a fixed
      (seeded), exactly unit-norm vector in latent space, constant across calls and independent
      of the input -- design decision 6's "additive drift along a fixed direction". This is what
      makes `h` autoregressive calls displace the latent by exactly `h * drift_epsilon` in norm
      relative to a non-drifting reproduction (the spec's "Drifting preset" scenario).

`get_cost(info_dict, action_candidates)` (design decision 9; spec: "Planning cost with
stable-worldmodel's signature"). `info_dict["pixels"]` is `(B, T, 3, canvas, canvas)` with
`T == model.history`; `info_dict["goal"]` is `(B, 3, canvas, canvas)`, one frame (the rendering of
the goal configuration, `world.py`'s own `info["goal"]` transposed to channels-first).
`action_candidates` is `(B, N, H, 2)`. The model encodes `info_dict["goal"]` (as a one-frame
history) and decodes its object position (dims 2:4 after inverting `mixing`, same as the exact
predictor); it encodes `info_dict["pixels"]`, then calls `predict` autoregressively for each of
the `N` candidate plans' `H` actions (feeding each new latent back as a length-1 history, since no
predictor above reads more than the last frame), decodes the final latent's object position the
same way, and returns the squared distance between the two, `(B, N)`, lower is better.

Preset table (tasks.md 5.2's `PRESETS`, mapped to the parameters above; this file asserts the
name set, not these exact parameter values, which are otherwise an implementation choice):

    perfect  : centroid, mixing=none,       predictor=exact
    copy     : centroid, mixing=none,       predictor=copy
    mixed    : centroid, mixing=orthogonal, predictor=exact
    warped   : centroid, mixing=warp,       predictor=copy
    drifting : centroid, mixing=none,       predictor=drift, drift_epsilon > 0
    noisy    : centroid, mixing=none,       predictor=copy,  noise_std > 0
    random   : random_pixels,               predictor=copy
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import collect
from worldmodel_dx.synthetic.dynamics import snap
from worldmodel_dx.synthetic.model import SyntheticModel
from worldmodel_dx.synthetic.oracle import oracle_action
from worldmodel_dx.synthetic.render import channel_centroids, render_state, rotate_pixels
from worldmodel_dx.synthetic.world import PushWorld

ALL_PRESET_NAMES = (
    "perfect",
    "copy",
    "mixed",
    "warped",
    "drifting",
    "noisy",
    "random",
    "stretched",
    "invariant",
    "partial",
)


def make_config(canvas_size: int = 32, max_steps: int = 12, history: int = 3) -> SyntheticConfig:
    """A small, fast config for model tests (mirrors `test_data.py`'s `make_config`)."""
    return replace(SyntheticConfig(), canvas_size=canvas_size, max_steps=max_steps, history=history)


def _batch(pixels_hwc: np.ndarray) -> np.ndarray:
    """`(canvas, canvas, 3)` HWC -> `(1, 1, 3, canvas, canvas)`: one batch, one-frame history."""
    return pixels_hwc.transpose(2, 0, 1)[np.newaxis, np.newaxis]


def _random_state(rng: np.random.Generator, config: SyntheticConfig) -> np.ndarray:
    """A random, lattice-snapped state with agent and object not overlapping (no push)."""
    contact = config.agent_radius + config.object_radius
    allowed_agent = config.arena_radius - config.agent_radius
    allowed_object = config.arena_radius - config.object_radius
    while True:
        agent = rng.uniform(-allowed_agent, allowed_agent, size=2)
        obj = rng.uniform(-allowed_object, allowed_object, size=2)
        if np.linalg.norm(agent) > allowed_agent or np.linalg.norm(obj) > allowed_object:
            continue
        if np.linalg.norm(agent - obj) <= contact + 1e-3:
            continue
        return snap(np.concatenate([agent, obj]), config)


def _random_goal_position(rng: np.random.Generator, config: SyntheticConfig) -> np.ndarray:
    """A random, lattice-snapped goal marker position within the arena."""
    allowed = config.arena_radius - config.goal_radius
    while True:
        position = rng.uniform(-allowed, allowed, size=2)
        if np.linalg.norm(position) <= allowed:
            return snap(position, config)


def _reference_quarter_turn(vector: np.ndarray, k: int) -> np.ndarray:
    """Independent CCW quarter-turn reference, exactly `test_dynamics.py`'s own helper.

    Not implemented in terms of any `dynamics`/`render` rotation code, so the equivariance tests
    below do not become tautologies.
    """
    x, y = float(vector[0]), float(vector[1])
    for _ in range(k % 4):
        x, y = -y, x
    return np.array([x, y], dtype=np.float64)


def _rotate_latent6(raw6: np.ndarray, k: int) -> np.ndarray:
    """Reference `R6 = blockdiag(R2, R2, R2)`: rotate each [agent, object, goal] pair by `k`."""
    pairs = [_reference_quarter_turn(raw6[i : i + 2], k) for i in (0, 2, 4)]
    return np.concatenate(pairs)


# ---------------------------------------------------------------------------
# Planted directions without mixing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_distractors", [0, 3])
def test_planted_directions_without_mixing(n_distractors: int) -> None:
    config = make_config()
    rng = np.random.default_rng(0)
    state = _random_state(rng, config)
    goal_position = _random_goal_position(rng, config)
    pixels = render_state(state, goal_position, config)

    model = SyntheticModel(config, mixing="none", n_distractors=n_distractors, seed=5)
    latent = model.encode(_batch(pixels))[0, 0].detach().numpy()

    expected = channel_centroids(pixels).reshape(6)
    assert latent.shape == (6 + n_distractors,)
    np.testing.assert_allclose(latent[:6], expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Equivariant encoder: unmixed and orthogonally mixed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mixing", ["none", "orthogonal"])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_unmixed_and_orthogonal_encoders_are_quarter_turn_equivariant(mixing: str, k: int) -> None:
    config = make_config()
    rng = np.random.default_rng(1)
    state = _random_state(rng, config)
    goal_position = _random_goal_position(rng, config)
    pixels = render_state(state, goal_position, config)
    rotated_pixels = rotate_pixels(pixels, k)

    model = SyntheticModel(config, mixing=mixing, seed=7)
    latent = model.encode(_batch(pixels))[0, 0].detach().numpy()
    rotated_latent = model.encode(_batch(rotated_pixels))[0, 0].detach().numpy()

    expected = _rotate_latent6(latent[:6], k)
    np.testing.assert_allclose(rotated_latent[:6], expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Warped encoder breaks equivariance
# ---------------------------------------------------------------------------


def test_warped_encoder_breaks_equivariance() -> None:
    config = make_config()
    # Fixed, non-zero, well-separated coordinates on all three entities (not drawn at random):
    # the per-dimension cubic warp only fails to commute with rotation when a pair's two
    # coordinates carry different coefficients and are themselves non-zero (see module
    # docstring); values this far from zero and from each other give that a wide margin above
    # the 1e-3 threshold for any reasonable (non-degenerate) seeded coefficients.
    state = snap(np.array([0.30, -0.45, -0.55, 0.25]), config)
    goal_position = snap(np.array([0.60, -0.35]), config)
    pixels = render_state(state, goal_position, config)
    rotated_pixels = rotate_pixels(pixels, k=1)

    model = SyntheticModel(config, mixing="warp", seed=3)
    latent = model.encode(_batch(pixels))[0, 0].detach().numpy()
    rotated_latent = model.encode(_batch(rotated_pixels))[0, 0].detach().numpy()

    expected = _rotate_latent6(latent[:6], k=1)
    error = float(np.linalg.norm(rotated_latent[:6] - expected))
    assert error > 1e-3


# ---------------------------------------------------------------------------
# Copy preset copies the last latent bitwise
# ---------------------------------------------------------------------------


def test_copy_preset_copies_the_last_latent_bitwise() -> None:
    config = make_config(history=3)
    rng = np.random.default_rng(4)
    frames = []
    for _ in range(config.history):
        state = _random_state(rng, config)
        goal_position = _random_goal_position(rng, config)
        frames.append(render_state(state, goal_position, config).transpose(2, 0, 1))
    pixels = np.stack(frames)[np.newaxis]  # (1, history, 3, canvas, canvas)

    model = SyntheticModel.from_preset("copy", config, seed=0)
    latent_history = model.encode(pixels)
    actions = rng.uniform(-config.max_speed, config.max_speed, size=(1, config.history, 2))

    prediction = model.predict(latent_history, actions)

    np.testing.assert_array_equal(
        prediction.detach().numpy(), latent_history[:, -1].detach().numpy()
    )


# ---------------------------------------------------------------------------
# Drifting preset accumulates h times epsilon
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", [1, 2, 3])
def test_drifting_preset_accumulates_h_times_epsilon(h: int) -> None:
    config = make_config(history=1)
    epsilon = 0.01

    # Agent and object not overlapping, so a zero action is a genuine fixed point of the exact
    # predictor: step_state moves nothing, snap is idempotent on an already-snapped state, so the
    # perfect preset's encoding is unchanged by any number of zero-action predict() calls.
    state = snap(np.array([0.2, -0.1, -0.3, 0.15]), config)
    goal_position = snap(np.array([0.4, 0.05]), config)
    pixels = _batch(render_state(state, goal_position, config))
    zero_action = np.zeros((1, 1, 2))

    perfect = SyntheticModel(config, mixing="none", predictor="exact", seed=0)
    drifting = SyntheticModel(
        config, mixing="none", predictor="drift", drift_epsilon=epsilon, seed=0
    )

    perfect_latent = perfect.encode(pixels)
    drifting_latent = drifting.encode(pixels)
    for _ in range(h):
        perfect_latent = perfect.predict(perfect_latent, zero_action).unsqueeze(1)
        drifting_latent = drifting.predict(drifting_latent, zero_action).unsqueeze(1)

    distance = torch.linalg.norm((drifting_latent - perfect_latent).squeeze(1), dim=-1).item()
    assert distance == pytest.approx(h * epsilon, abs=1e-6)


# ---------------------------------------------------------------------------
# Noise and distractors are deterministic
# ---------------------------------------------------------------------------


def test_noisy_preset_is_deterministic_across_two_encodings() -> None:
    config = make_config()
    rng = np.random.default_rng(2)
    state = _random_state(rng, config)
    goal_position = _random_goal_position(rng, config)
    pixels = _batch(render_state(state, goal_position, config))

    model = SyntheticModel.from_preset("noisy", config, seed=11)

    first = model.encode(pixels).detach().numpy()
    second = model.encode(pixels).detach().numpy()
    np.testing.assert_array_equal(first, second)


def test_distractor_dimensions_are_deterministic_across_two_encodings() -> None:
    config = make_config()
    rng = np.random.default_rng(6)
    state = _random_state(rng, config)
    goal_position = _random_goal_position(rng, config)
    pixels = _batch(render_state(state, goal_position, config))

    model = SyntheticModel(config, mixing="none", n_distractors=4, seed=9)

    first = model.encode(pixels).detach().numpy()
    second = model.encode(pixels).detach().numpy()
    np.testing.assert_array_equal(first, second)


# ---------------------------------------------------------------------------
# Perfect preset predicts the next latent, below 1e-6
# ---------------------------------------------------------------------------


def test_perfect_predictor_matches_a_live_near_boundary_transition() -> None:
    """The exact predictor uses the same bounded projection as a live world transition."""
    config = make_config(canvas_size=64, history=1)
    direction = np.array(
        [np.cos(0.11184069846779662), np.sin(0.11184069846779662)], dtype=np.float64
    )
    state = np.array(
        [
            *(config.arena_radius - config.agent_radius) * direction,
            -0.4,
            0.0,
        ],
        dtype=np.float64,
    )
    goal_state = np.array([0.0, 0.0, -0.5, 0.0], dtype=np.float64)
    action = np.array([-0.005, 0.01], dtype=np.float64)
    world = PushWorld(config)
    pixels, _info = world.reset(options={"state": state, "goal_state": goal_state})
    model = SyntheticModel.from_preset("perfect", config, seed=0)

    predicted = (
        model.predict(model.encode(_batch(pixels)), action[np.newaxis, np.newaxis])
        .detach()
        .numpy()[0]
    )
    next_pixels, _reward, _terminated, _truncated, _info = world.step(action)
    expected = model.encode(_batch(next_pixels)).detach().numpy()[0, 0]

    assert float(np.linalg.norm(predicted - expected)) < 1e-6


def test_perfect_preset_predicts_the_next_latent_below_1e6() -> None:
    config = make_config(max_steps=12, history=2)
    dataset = collect(config, "random", n_episodes=3, seed=0)
    windows = dataset.windows(history=config.history, frameskip=1)

    # Exclude windows whose last observation is an episode's terminal row: there is no "true
    # next frame" within the episode to compare against (see test_data.py's own module docstring
    # on the terminal row's action being undecided).
    valid = np.flatnonzero(windows.step_idx[:, -1] < (config.max_steps - 1))
    assert valid.size > 0

    model = SyntheticModel.from_preset("perfect", config, seed=0)
    actions = windows.action[:, :, 0, :]  # squeeze the frameskip=1 axis

    latent_history = model.encode(windows.pixels)
    predicted = model.predict(latent_history, actions).detach().numpy()

    max_steps = config.max_steps
    for m in valid:
        episode = int(windows.episode_idx[m])
        next_row = episode * max_steps + int(windows.step_idx[m, -1]) + 1
        true_next_pixels = dataset.pixels[next_row][np.newaxis, np.newaxis]
        expected = model.encode(true_next_pixels)[0, 0].detach().numpy()

        error = float(np.linalg.norm(predicted[m] - expected))
        assert error < 1e-6


# ---------------------------------------------------------------------------
# Planning cost: shape
# ---------------------------------------------------------------------------


def test_cost_shape() -> None:
    config = make_config(canvas_size=16, history=1)
    model = SyntheticModel.from_preset("perfect", config, seed=0)

    pixels = np.zeros((2, 1, 3, config.canvas_size, config.canvas_size), dtype=np.uint8)
    goal = np.zeros((2, 3, config.canvas_size, config.canvas_size), dtype=np.uint8)
    candidates = np.zeros((2, 8, 5, 2), dtype=np.float32)

    cost = model.get_cost({"pixels": pixels, "goal": goal}, candidates)
    assert tuple(cost.shape) == (2, 8)


# ---------------------------------------------------------------------------
# Perfect preset ranks the oracle plan first
# ---------------------------------------------------------------------------


def test_perfect_preset_ranks_the_oracle_plan_first() -> None:
    config = make_config(history=1)
    world = PushWorld(config)

    # Agent already almost at the push point behind the object; object far (0.8) from the goal
    # along a straight line, so the oracle's first moves push it directly toward the goal and a
    # short horizon of random wandering has no comparable chance of closing that gap.
    start_state = np.array([-0.5, 0.0, -0.3, 0.0])
    goal_state = np.array([-0.5, 0.0, 0.5, 0.0])
    _pixels, info = world.reset(options={"state": start_state, "goal_state": goal_state})
    goal_state = info["goal_state"].astype(np.float64)

    horizon = 16
    plan = []
    for _ in range(horizon):
        state = world.get_state()
        action = oracle_action(state, goal_state, config)
        plan.append(action)
        world.step(action)
    oracle_plan = np.stack(plan)  # (horizon, 2)

    rng = np.random.default_rng(123)
    random_plans = rng.uniform(-config.max_speed, config.max_speed, size=(31, horizon, 2))
    candidates = np.concatenate([oracle_plan[np.newaxis], random_plans], axis=0)[np.newaxis]
    # (1, 32, horizon, 2); sample index 0 is the oracle's own plan.

    # `info` is the reset call's own return value, a fresh dict/arrays untouched by the later
    # `world.step` calls above (each `step` returns its own new `info`, never mutating this one).
    info_dict = {
        "pixels": info["pixels"].transpose(2, 0, 1)[np.newaxis, np.newaxis],
        "goal": info["goal"].transpose(2, 0, 1)[np.newaxis],
    }

    model = SyntheticModel.from_preset("perfect", config, seed=0)
    cost = model.get_cost(info_dict, candidates)[0].detach().numpy()

    assert int(np.argmin(cost)) == 0


# ---------------------------------------------------------------------------
# Copy preset cost is flat
# ---------------------------------------------------------------------------


def test_copy_preset_cost_is_flat() -> None:
    config = make_config(canvas_size=16, history=1)
    rng = np.random.default_rng(8)
    state = _random_state(rng, config)
    goal_position = _random_goal_position(rng, config)
    pixels = render_state(state, goal_position, config)
    goal_pixels = render_state(np.concatenate([state[:2], goal_position]), goal_position, config)

    info_dict = {
        "pixels": pixels.transpose(2, 0, 1)[np.newaxis, np.newaxis],
        "goal": goal_pixels.transpose(2, 0, 1)[np.newaxis],
    }
    candidates = rng.uniform(-config.max_speed, config.max_speed, size=(1, 6, 5, 2))

    model = SyntheticModel.from_preset("copy", config, seed=0)
    cost = model.get_cost(info_dict, candidates)[0].detach().numpy()

    np.testing.assert_allclose(cost, cost[0], atol=1e-6)


# ---------------------------------------------------------------------------
# The seven named presets (tasks.md 5.2)
# ---------------------------------------------------------------------------


def test_presets_cover_exactly_the_seven_named_variants() -> None:
    assert set(SyntheticModel.PRESETS) == set(ALL_PRESET_NAMES)


@pytest.mark.parametrize("preset", ALL_PRESET_NAMES)
def test_every_preset_encodes_and_predicts_without_error(preset: str) -> None:
    config = make_config(history=2)
    rng = np.random.default_rng(100 + ALL_PRESET_NAMES.index(preset))
    frames = []
    for _ in range(config.history):
        state = _random_state(rng, config)
        goal_position = _random_goal_position(rng, config)
        frames.append(render_state(state, goal_position, config).transpose(2, 0, 1))
    pixels = np.stack(frames)[np.newaxis]

    model = SyntheticModel.from_preset(preset, config, seed=0)
    assert model.latent_layout == "vector"
    assert model.history == config.history
    assert model.action_dim == 2

    latent_history = model.encode(pixels)
    assert tuple(latent_history.shape[:2]) == (1, config.history)

    actions = rng.uniform(-config.max_speed, config.max_speed, size=(1, config.history, 2))
    next_latent = model.predict(latent_history, actions)
    assert tuple(next_latent.shape) == (1, latent_history.shape[-1])
