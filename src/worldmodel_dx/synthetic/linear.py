"""`LinearSyntheticModel`: the closed-form hookable fixture (`add-jacobian-lens` design.md
decision 7).

Every site from `encoder.blocks.0.resid_post` onward is a fixed, seeded `torch` linear map of
the previous site's own (possibly steered) tensor -- unlike `synthetic/layered.py`, which
computes the encoder's own latent in `numpy` and only its own tail is differentiable, here the
whole chain from `encoder.blocks.0.resid_post` through `predictor.out` is one `torch`
computation, so `core/model/sites.py::site_jacobians` has an exact closed form to check itself
against at every site pair (`tests/core/test_jacobian_lens.py`). The one non-`torch`,
non-differentiated step is the very first one: the world's own state features `u`, read from
pixels via `synthetic/render.py::channel_centroids` in `numpy` (design.md decision 7, "the
input is never differentiated").

Shapes (module-level constants below fix these; a caller never needs to know them, since every
site exposes its own matrix as a plain attribute for a test's own closed-form check):

    - `u`: `(state_dim,)` = `channel_centroids(frame).reshape(state_dim)`, the same
      `[agent_x, agent_y, object_x, object_y, goal_x, goal_y]` six-vector
      `synthetic/model.py`'s own centroid encoder reads.
    - `u_used = u[:USED_DIM]`, a strict subset of `u`'s own dimensions (design.md decision 7:
      "a strict subset of the state dimensions") -- `A @ u_used` is one half of
      `encoder.blocks.0`'s own CLS token; the other half, `R @ u`, is an orthogonal (hence
      invertible) copy of every dimension of `u`, so every dimension of `u` is *decodable* at
      block 0, but only the dimensions inside `u_used` are *read* by anything downstream
      (`encoder.blocks.1` reads only `A @ u_used`'s own half of block 0's CLS, never `R @ u`'s)
      -- the fixture's own "Decodable but not used" and "Better than the probe at equal norm"
      constructions (design.md decision 7's own two bullets).
    - `encoder.blocks.1`'s CLS is `M1 @ (block 0's own CLS, first half) + S @ u` -- `S @ u` is a
      skip path straight from the input, not through block 0's own (possibly steered) CLS, so a
      `site_jacobians` delta injected at block 0 never reaches `encoder.blocks.1.resid_post`
      through this term; it *does* reach it through `M1`, which is exactly the closed form
      `tests/core/test_jacobian_lens.py` checks.
    - `projector.out = P @ encoder.blocks.1`'s own (possibly steered) CLS.
    - `predictor.blocks.0.resid_post`, `(B, C, D_PROJ)`: `Cmix @ latent_history` along the
      context axis, `Cmix` a fixed, seeded, causal (lower-triangular) `(C, C)` matrix -- a
      linear mix of every context position up to and including each output position, never a
      later one.
    - `predictor.out = predictor.blocks.0`'s own (possibly steered) last context position,
      through `Wpos`, plus the last action through `Wact`, plus `bias`.

Every `frame_tokens` site carries `TOKENS_PER_BLOCK` tokens: token 0 is the CLS computed above;
tokens 1.. are zero (design.md decision 7 allows either zeros or seeded noise for the patch
tokens this fixture never reads -- zeros keep the fixture's own construction fully
deterministic without an extra noise source to seed).

`get_cost` (`Costable`) is not implemented: every site here is an arbitrary fixed linear map,
disconnected from the synthetic world's own physics (`dynamics.step_state`) beyond sharing its
state-vector's shape and units -- unlike `synthetic/layered.py`, which wraps a real
`SyntheticModel` and can therefore roll out a meaningful planning cost, this fixture exists
only to give `site_jacobians` known-answer Jacobians (design.md decision 7's own purpose), and
a fabricated cost over it would not be a fixture invariant any test could check.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.render import channel_centroids

#: The world's own raw state vector: `[agent_x, agent_y, object_x, object_y, goal_x, goal_y]`
#: (`synthetic/model.py`'s own centroid encoder, `channel_centroids`'s own docstring).
STATE_DIM = 6

#: `u_used`'s own width (design.md decision 7: "a strict subset of the state dimensions") --
#: strictly less than `STATE_DIM`, so at least one dimension of `u` is decodable through `R`
#: but never read by anything downstream of `encoder.blocks.0`.
USED_DIM = 3

#: `encoder.blocks.0`'s own CLS width: `A @ u_used` (`D_A` dims) concatenated with `R @ u`
#: (`STATE_DIM` dims) -- literally the CLS's own two halves (module docstring), so `D_A ==
#: STATE_DIM` keeps "first half"/"second half" exact, not merely approximate.
D_A = STATE_DIM

#: `encoder.blocks.1`'s own CLS width -- equal to `D_PROJ` and `>= STATE_DIM` (design.md
#: decision 7: "so every state dimension reaches the latent"): the skip path `S @ u`
#: (`STATE_DIM` columns) needs at least `STATE_DIM` output rows to stay full column rank, and
#: `encoder.blocks.1.resid_post -> projector.out`'s equal width lets `probing/logit_lens` read
#: that exact pair too (spec.md "Logit differs from jacobian off the identity"). `16`, not the
#: minimal `STATE_DIM`-sized width, because `add-jacobian-lens` task 5.1's own "Random control"
#: scenario (`specs/interventions/spec.md`) needs enough ambient dimensions for a random
#: direction's mean absolute cosine similarity to the `jlens` row to fall comfortably under the
#: spec's own quarter-of-the-jlens-shift margin -- `encoder.blocks.1.resid_post ->
#: projector.out`'s own transport (`self.P`) is a square orthogonal map here, so *every*
#: direction is read with equal gain, and only the ambient dimension (not any transport
#: bottleneck) separates a random edit's expected shift from the `jlens` row's own (optimal, by
#: construction) shift; empirically, `D_BLOCK1 = 8`'s own expected ratio (~0.29) exceeds 0.25,
#: `16`'s own (~0.20) does not.
D_BLOCK1 = 16

#: `projector.out`'s own width -- also `predictor.out`'s own width (module docstring:
#: `predictor.out` reads `predictor.blocks.0`'s own last position, itself a linear mix of
#: `projector.out` values, so keeping the two widths equal needs no extra reshaping matrix).
#: Equal to `D_BLOCK1` (module docstring above) so `self.P` is square.
D_PROJ = D_BLOCK1

#: Tokens per `frame_tokens` site: one CLS (module docstring) plus three zero patch tokens,
#: mirroring `synthetic/layered.py::_TOKENS_PER_BLOCK`.
TOKENS_PER_BLOCK = 4

#: This fixture's own fixed action width (mirrors `synthetic/layered.py`'s own `action_dim`).
_ACTION_DIM = 2


def _as_numpy(value) -> np.ndarray:
    """`value` (a `numpy.ndarray` or a `torch.Tensor`) as a `numpy.ndarray`."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_uint8_pixels(pixels: np.ndarray) -> np.ndarray:
    """`pixels` as a genuine uint8 array (mirrors `synthetic/model.py::_as_uint8_pixels` and
    `synthetic/layered.py::_as_uint8_pixels`): a floating array is float pixels in uint8/255
    units, rounded back to `[0, 255]`."""
    if np.issubdtype(pixels.dtype, np.floating):
        return np.round(pixels * 255.0).astype(np.uint8)
    return pixels


def _random_orthogonal_matrix(generator: torch.Generator, n: int) -> torch.Tensor:
    """A fixed `n`-by-`n` orthogonal matrix drawn from `generator` (QR of a Gaussian matrix),
    sign-corrected against `R`'s own diagonal -- the `torch` analogue of
    `synthetic/model.py::_random_orthogonal_matrix`, used here so `R` is a genuine (not
    sign-biased) random orthogonal matrix, hence invertible (`R.T @ R == I`): every dimension of
    `u` stays decodable through `R @ u` (module docstring)."""
    gaussian = torch.randn(n, n, generator=generator)
    q, r = torch.linalg.qr(gaussian)
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1.0
    return q * signs


def _causal_mix_matrix(generator: torch.Generator, context: int) -> torch.Tensor:
    """A fixed, seeded, causal (lower-triangular) `(context, context)` matrix for
    `predictor.blocks.0`'s own linear mix (module docstring): position `t`'s own output reads
    positions `0..t` only, never a later one. The diagonal is shifted away from zero (`+0.5`)
    so every position's own self-coefficient -- what `predictor.blocks.0 -> predictor.out`'s
    own closed-form Jacobian multiplies by -- is never vanishingly small."""
    raw = torch.randn(context, context, generator=generator)
    mix = torch.tril(raw)
    mix = mix + 0.5 * torch.eye(context)
    return mix


class LinearSyntheticModel(nn.Module):
    """The closed-form hookable fixture (module docstring). Every site from
    `encoder.blocks.0.resid_post` onward is a fixed, seeded `torch` linear map, exposed as a
    plain attribute (`self.A`, `self.R`, `self.M1`, `self.S`, `self.P`, `self.Cmix`,
    `self.Wpos`, `self.Wact`, `self.bias`) so a test computes its own closed-form Jacobian
    independently of `core/model/sites.py::site_jacobians`.
    """

    def __init__(self, config: SyntheticConfig, *, seed: int = 0) -> None:
        super().__init__()
        self.config = config
        self.seed = seed

        # The fixture's own adapter surface (mirrors `SyntheticModel`'s/`LayeredSyntheticModel`'s
        # own attributes).
        self.latent_layout = "vector"
        self.history = config.history
        self.action_dim = _ACTION_DIM
        self.latent_dim = D_PROJ

        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("A", torch.randn(D_A, USED_DIM, generator=generator) / USED_DIM**0.5)
        self.register_buffer("R", _random_orthogonal_matrix(generator, STATE_DIM))
        self.register_buffer("M1", torch.randn(D_BLOCK1, D_A, generator=generator) / D_A**0.5)
        self.register_buffer(
            "S", torch.randn(D_BLOCK1, STATE_DIM, generator=generator) / STATE_DIM**0.5
        )
        # `P` is square (`D_PROJ == D_BLOCK1`): a random orthogonal matrix (module docstring
        # above), not the identity, hence invertible -- `_random_orthogonal_matrix`'s own
        # sign correction against its own diagonal makes the identity a measure-zero draw, and
        # this fixture's fixed seed is not it (`tests/core/test_jacobian_lens.py` never checks
        # for the identity, only that `P` is what `projector.out`'s own Jacobian equals).
        self.register_buffer("P", _random_orthogonal_matrix(generator, D_PROJ))
        self.register_buffer("Cmix", _causal_mix_matrix(generator, config.history))
        self.register_buffer("Wpos", torch.randn(D_PROJ, D_PROJ, generator=generator) / D_PROJ**0.5)
        self.register_buffer(
            "Wact", torch.randn(D_PROJ, _ACTION_DIM, generator=generator) / _ACTION_DIM**0.5
        )
        self.register_buffer("bias", 0.1 * torch.randn(D_PROJ, generator=generator))

        # Hook points (mirrors `synthetic/layered.py`'s own construction): identity submodules,
        # so `hooks.py`'s forward hooks fire on them and any edit (`steer_sites`, including
        # `site_jacobians`'s own zero-valued `delta`) propagates to everything computed
        # downstream in this module.
        self.encoder = nn.ModuleDict({"blocks": nn.ModuleList([nn.Identity(), nn.Identity()])})
        self.projector = nn.Identity()
        self.predictor = nn.ModuleDict({"blocks": nn.ModuleList([nn.Identity()])})
        self.predictor_out = nn.Identity()

    # -- encoder ------------------------------------------------------------------------------

    def _state_features(self, pixels_np: np.ndarray) -> torch.Tensor:
        """`(B, T, 3, canvas, canvas)` uint8 pixels -> `(B*T, STATE_DIM)` `u`, one row per
        frame in `b * length + t` order (module docstring: the same row order
        `core/model/sites.py::site_jacobians`'s own `_fold_to_window` reshape assumes).
        `numpy`/`channel_centroids`, cast to `torch.float32` at the boundary -- design.md
        decision 7: "the input is never differentiated". Landed on `self.A`'s own device/dtype
        (this fixture's own buffers never move off the device they were created on, since no
        caller ever calls `.to(device)` on this module), so it composes with `self.A`/`self.R`
        regardless of what device the caller's own `pixels` tensor happened to be on -- the
        keep-compute-on-GPU fix this fixture needs (a genuine `torch` computation, unlike
        `synthetic/model.py`'s own `numpy`-only encoder)."""
        batch, length = pixels_np.shape[:2]
        u = np.empty((batch * length, STATE_DIM), dtype=np.float64)
        for b in range(batch):
            for t in range(length):
                frame_hwc = np.transpose(pixels_np[b, t], (1, 2, 0))
                u[b * length + t] = channel_centroids(frame_hwc).reshape(STATE_DIM)
        return torch.as_tensor(u, dtype=self.A.dtype, device=self.A.device)

    def _make_tokens(self, cls: torch.Tensor) -> torch.Tensor:
        """`cls`, `(N, D)`, as a `(N, TOKENS_PER_BLOCK, D)` `frame_tokens` tensor: token 0 is
        `cls`; tokens 1.. are zero (module docstring)."""
        n, width = cls.shape
        tokens = cls.new_zeros(n, TOKENS_PER_BLOCK, width)
        tokens[:, 0, :] = cls
        return tokens

    def encode(self, pixels, mode: str | None = None) -> torch.Tensor:
        """`(B, T, 3, canvas, canvas)` pixels, uint8 or float32 in uint8/255 units, under
        `mode` (this fixture declares only `"per_frame"`) -> `(B, T, D_PROJ)` float32 latents,
        routed through `encoder.blocks.{0,1}` and `projector` (module docstring)."""
        mode = mode if mode is not None else "per_frame"
        if mode != "per_frame":
            raise ValueError(f"LinearSyntheticModel does not support mode {mode!r}")

        pixels_np = _as_uint8_pixels(_as_numpy(pixels))
        batch, length = pixels_np.shape[:2]
        u = self._state_features(pixels_np)  # (N, STATE_DIM), N = batch * length

        u_used = u[:, :USED_DIM]
        a_part = u_used @ self.A.T  # (N, D_A)
        r_part = u @ self.R.T  # (N, STATE_DIM)
        cls0 = torch.cat([a_part, r_part], dim=-1)  # (N, D_A + STATE_DIM)

        block0_out = self.encoder.blocks[0](self._make_tokens(cls0))
        cls0_hooked = block0_out[:, 0, :]  # possibly steered

        a_half = cls0_hooked[:, :D_A]
        cls1 = a_half @ self.M1.T + u @ self.S.T  # (N, D_BLOCK1); `S @ u` is a skip path, not
        # read from `cls0_hooked` (module docstring): a `site_jacobians` delta at block 0 only
        # reaches here through `M1`.

        block1_out = self.encoder.blocks[1](self._make_tokens(cls1))
        cls1_hooked = block1_out[:, 0, :]  # possibly steered

        projector_out = self.projector(cls1_hooked @ self.P.T)  # (N, D_PROJ)
        return projector_out.reshape(batch, length, D_PROJ)

    # -- predictor ----------------------------------------------------------------------------

    def predict(self, latent_history, actions) -> torch.Tensor:
        """`(B, C, D_PROJ)` latents and `(B, C, action_dim)` actions -> `(B, D_PROJ)`, routed
        through `predictor.blocks.0` and `predictor_out` (module docstring). Both inputs land on
        `self.Cmix`'s own device/dtype (this fixture's own buffers never move off the device
        they were created on): a caller's own `latent_history`/`actions` -- e.g. `activations.py`
        moving them onto the runner's selected device before calling `predict` -- would otherwise
        mismatch `self.Cmix`/`self.Wpos`/`self.Wact` here, exactly the MPS device-placement gap
        this fixture used to hit (`predict` is a genuine `torch` computation, unlike
        `synthetic/model.py`'s own `numpy`-only predictor)."""
        latent_history = torch.as_tensor(
            latent_history, dtype=self.Cmix.dtype, device=self.Cmix.device
        )
        actions = torch.as_tensor(actions, dtype=self.Cmix.dtype, device=self.Cmix.device)
        context = latent_history.shape[1]
        cmix = self.Cmix[:context, :context]
        mixed = torch.einsum("ts,bsd->btd", cmix, latent_history)  # (B, C, D_PROJ)

        mixed_hooked = self.predictor.blocks[0](mixed)  # possibly steered
        mixed_last = mixed_hooked[:, -1, :]  # (B, D_PROJ)
        last_action = actions[:, -1, :]  # (B, action_dim)

        predicted = mixed_last @ self.Wpos.T + last_action @ self.Wact.T + self.bias
        return self.predictor_out(predicted)
