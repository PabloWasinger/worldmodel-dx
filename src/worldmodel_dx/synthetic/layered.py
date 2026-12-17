"""`LayeredSyntheticModel`: the known-answer hookable fixture (`add-model-sites` design.md
decision 5).

Wraps a `SyntheticModel` built like the `mixed` preset (`encoder="centroid",
mixing="orthogonal", predictor="exact"`) with 26 distractor dimensions (`D = 32`, so a random
low-rank projection leaves most of the latent intact) -- computing in `numpy`/float64 exactly
as that fixture does, the same way `SyntheticModel` itself does. Two encoder blocks of four
`frame_tokens` each route the resulting latent, and independently seeded noise, through
`nn.Identity` hook points, so `core/model/hooks.py`'s forward hooks fire on them and any edit
registered there propagates to everything computed downstream in this module -- without this
module ever importing or modifying `hooks.py` itself:

    - `encoder.blocks.0`: token 2 carries the model's own latent; tokens 0 (CLS), 1 and 3 are
      noise. The state is there, but not in the CLS token.
    - `encoder.blocks.1`: token 0 (CLS) carries the latent; tokens 1 to 3 are noise.
    - `projector`: block 1's CLS, read from block 1's *hooked* output -- so a `steer_sites` edit
      registered at `encoder.blocks.1.resid_post` (`core/model/sites.py`) reaches `encode`'s own
      return value.
    - `predictor.blocks.0`: the context latents handed to `predict`, `(B, C, D)`.
    - `predictor_out`: the exact prediction `predict` returns.

"Noise" is Gaussian, seeded by hashing the exact frame's pixel bytes together with the model's
own seed and a token-position salt (`_token_noise`, mirroring `SyntheticModel._noise_values`):
deterministic, and carrying no state of its own -- encoding the same pixels twice reproduces
the same noise (and hence the same tokens) bitwise.

`encode`, `predict` and `get_cost` all run through these hook points: `get_cost` calls this
module's own `encode`/`predict` (not `SyntheticModel`'s), so a site captured or steered while
`get_cost` scores candidates sees exactly what `encode`/`predict` themselves see (spec.md
"Planning cost runs through the sites").

`encode(pixels, mode="clip")` (`add-input-views` design.md decision 7, task 2.1) additionally
assembles, at each encoder block's hook point, one clip token (the mean, over frames, of the
block's own token 0) followed by every frame's tokens 1 to 3 in frame order -- `(B, 1 + T*3,
D)` -- so a site captured or steered there sees the clip-mode tensor. The *returned* latents in
clip mode are computed separately, straight from block 1's per-frame CLS values (`latent_flat`,
before either block's tokens are assembled): slot `s` is the causal mean of those per-frame
values over frames `0..s`, passed through `self.projector` exactly as the per-frame path does.
This keeps the returned latents' known answer (`spec.md` "Causal slots") independent of a
`steer_sites` edit at `encoder.blocks.1.resid_post`, whose effect in clip mode is confined to
that site's own capture (its `tokens: cls` readout, `core/model/activations.py`, task 3.1) --
`encoder.blocks.{0,1}`'s clip-mode identity calls fire their hooks for that capture, but their
return value is not read back into the returned latents.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn

from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.model import SyntheticModel

#: The fixture's own fixed shape (design.md decision 5): 26 distractor dimensions on top of the
#: 6-dimensional mixed state, `K = 4` tokens (CLS + 3) per encoder block.
_N_DISTRACTORS = 26
_TOKENS_PER_BLOCK = 4


def _as_numpy(value) -> np.ndarray:
    """`value` (a `numpy.ndarray` or a `torch.Tensor`) as a `numpy.ndarray`."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_uint8_pixels(pixels: np.ndarray) -> np.ndarray:
    """`pixels` as a genuine uint8 array (`add-input-views` design.md decision 5, float
    input only -- mirrors `synthetic/model.py::_as_uint8_pixels`): a floating array is float
    pixels in uint8/255 units, rounded back to `[0, 255]` so `self.model.encode` and this
    module's own `_token_noise` (which hashes the exact pixel bytes) see the same bytes
    `encode` would have been given as uint8 input. A uint8 array passes through unchanged."""
    if np.issubdtype(pixels.dtype, np.floating):
        return np.round(pixels * 255.0).astype(np.uint8)
    return pixels


def _token_noise(pixels_hwc: np.ndarray, *, seed: int, salt: str, dim: int) -> np.ndarray:
    """Deterministic Gaussian noise for one token: seeded by hashing the exact pixel bytes,
    the model's own `seed` and a `salt` distinguishing block and token position (mirrors
    `SyntheticModel._noise_values`'s own construction), so it carries no state of its own and
    two encodings of the same pixels reproduce it bitwise."""
    digest = hashlib.sha256(
        np.ascontiguousarray(pixels_hwc).tobytes() + f"|{seed}|{salt}".encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return rng.normal(size=dim)


class LayeredSyntheticModel(nn.Module):
    """The known-answer hookable fixture (module docstring). Computes like `SyntheticModel`'s
    `mixed` preset, plus 26 distractor dimensions, routed through `nn.Identity` hook points at
    `encoder.blocks.{0,1}`, `projector`, `predictor.blocks.0` and `predictor_out` -- the module
    paths `LayeredSyntheticModelAdapter.sites()` (`core/model/adapters/synthetic.py`) declares,
    relative to that adapter's own `model` attribute.
    """

    def __init__(self, config: SyntheticConfig, *, seed: int = 0) -> None:
        super().__init__()
        self.model = SyntheticModel(
            config,
            encoder="centroid",
            mixing="orthogonal",
            n_distractors=_N_DISTRACTORS,
            predictor="exact",
            seed=seed,
        )
        self.config = config
        self.seed = seed

        # The fixture's own adapter surface (mirrors `SyntheticModel`'s own attributes).
        self.latent_layout = "vector"
        self.history = config.history
        self.action_dim = 2
        self.latent_dim = self.model.latent_dim

        # Hook points (module docstring): identity submodules, so `hooks.py`'s forward hooks
        # fire on them and any edit propagates to everything this module computes afterward.
        self.encoder = nn.ModuleDict({"blocks": nn.ModuleList([nn.Identity(), nn.Identity()])})
        self.projector = nn.Identity()
        self.predictor = nn.ModuleDict({"blocks": nn.ModuleList([nn.Identity()])})
        self.predictor_out = nn.Identity()

    # -- encoder ------------------------------------------------------------------------------

    def encode(self, pixels, mode: str | None = None) -> torch.Tensor:
        """`(B, T, 3, canvas, canvas)` pixels, uint8 or float32 in uint8/255 units
        (`add-input-views` design.md decision 5, float input only), under `mode`
        (`"per_frame"` or `"clip"`, defaulting to `"per_frame"`) -> `(B, S, D)` float32
        latents, `D = self.latent_dim`, `S = T` for either mode this fixture declares --
        routed through `encoder.blocks.{0,1}` and `projector` (module docstring; clip mode,
        design.md decision 7)."""
        mode = mode if mode is not None else "per_frame"
        pixels_np = _as_uint8_pixels(_as_numpy(pixels))
        batch, length = pixels_np.shape[:2]
        latent_flat = self.model.encode(pixels_np).reshape(batch * length, self.latent_dim)

        block0_tokens = self._build_tokens(pixels_np, latent_flat, cls_index=2, salt="block0")
        block1_tokens = self._build_tokens(pixels_np, latent_flat, cls_index=0, salt="block1")

        if mode == "per_frame":
            self.encoder.blocks[0](block0_tokens)  # fires the hook; not read downstream
            block1_out = self.encoder.blocks[1](block1_tokens)
            cls1 = block1_out[:, 0, :]
            projector_out = self.projector(cls1)
            return projector_out.reshape(batch, length, self.latent_dim)

        if mode == "clip":
            clip0 = self._assemble_clip_tokens(block0_tokens, batch, length)
            clip1 = self._assemble_clip_tokens(block1_tokens, batch, length)
            self.encoder.blocks[0](clip0)  # fires the hook; not read downstream
            self.encoder.blocks[1](clip1)  # fires the hook; not read downstream

            per_frame_cls = latent_flat.reshape(batch, length, self.latent_dim)
            causal_sum = torch.cumsum(per_frame_cls, dim=1)
            counts = torch.arange(1, length + 1, dtype=per_frame_cls.dtype).view(1, length, 1)
            causal_mean = (causal_sum / counts).reshape(batch * length, self.latent_dim)
            return self.projector(causal_mean).reshape(batch, length, self.latent_dim)

        raise ValueError(f"LayeredSyntheticModel does not support mode {mode!r}")

    def _assemble_clip_tokens(
        self, block_tokens: torch.Tensor, batch: int, length: int
    ) -> torch.Tensor:
        """`block_tokens` (`(B*T, 4, D)`, one encoder block's own per-frame tokens) as the
        clip-mode tensor `(B, 1 + T*3, D)` (design.md decision 7): token 0 is the mean, over
        frames, of the block's own token 0; tokens 1 onward are every frame's tokens 1 to 3,
        in frame order."""
        tokens = block_tokens.reshape(batch, length, _TOKENS_PER_BLOCK, self.latent_dim)
        clip_token = tokens[:, :, 0, :].mean(dim=1, keepdim=True)  # (B, 1, D)
        patch_tokens = tokens[:, :, 1:, :].reshape(
            batch, length * (_TOKENS_PER_BLOCK - 1), self.latent_dim
        )
        return torch.cat([clip_token, patch_tokens], dim=1)

    def _build_tokens(
        self,
        pixels_np: np.ndarray,
        latent_flat: torch.Tensor,
        *,
        cls_index: int,
        salt: str,
    ) -> torch.Tensor:
        """`(B*T, 4, D)` `frame_tokens`: `latent_flat` at token `cls_index`, independently
        seeded noise (`_token_noise`) at every other token position."""
        batch, length = pixels_np.shape[:2]
        n_frames = batch * length
        tokens = torch.zeros(n_frames, _TOKENS_PER_BLOCK, self.latent_dim, dtype=torch.float32)
        tokens[:, cls_index, :] = latent_flat
        for b in range(batch):
            for t in range(length):
                frame_index = b * length + t
                frame_hwc = np.transpose(pixels_np[b, t], (1, 2, 0))
                for token_index in range(_TOKENS_PER_BLOCK):
                    if token_index == cls_index:
                        continue
                    noise = _token_noise(
                        frame_hwc,
                        seed=self.seed,
                        salt=f"{salt}.{token_index}",
                        dim=self.latent_dim,
                    )
                    tokens[frame_index, token_index, :] = torch.as_tensor(
                        noise, dtype=torch.float32
                    )
        return tokens

    # -- predictor ----------------------------------------------------------------------------

    def predict(self, latent_history, actions) -> torch.Tensor:
        """`(B, C, D)` latents and `(B, C, 2)` actions -> `(B, D)`, routed through
        `predictor.blocks.0` and `predictor_out` (module docstring)."""
        context = self.predictor.blocks[0](
            latent_history
            if isinstance(latent_history, torch.Tensor)
            else torch.as_tensor(latent_history, dtype=torch.float32)
        )
        predicted = self.model.predict(context, actions)
        return self.predictor_out(predicted)

    # -- planning cost --------------------------------------------------------------------------

    def get_cost(self, info_dict, action_candidates) -> torch.Tensor:
        """`get_cost`'s own signature (`SyntheticModel.get_cost`'s own docstring), computed
        through this module's own `encode`/`predict` -- not `SyntheticModel`'s -- so a site
        captured or steered while scoring candidates sees the same computation `encode`/
        `predict` see (spec.md "Planning cost runs through the sites")."""
        pixels = _as_numpy(info_dict["pixels"])  # (B, T, 3, canvas, canvas)
        goal_pixels = _as_numpy(info_dict["goal"])  # (B, 3, canvas, canvas)
        candidates = _as_numpy(action_candidates).astype(np.float64)  # (B, N, H, 2)
        batch, n_samples, horizon, _ = candidates.shape

        goal_latent = _as_numpy(self.encode(goal_pixels[:, np.newaxis]))[:, 0]  # (B, D)
        goal_object = self.model._decode_object_positions(goal_latent)  # (B, 2)

        history_latent = _as_numpy(self.encode(pixels))  # (B, T, D)
        latent = np.repeat(history_latent[:, np.newaxis], n_samples, axis=1)
        latent = latent.reshape(batch * n_samples, history_latent.shape[1], self.latent_dim)
        flat_candidates = candidates.reshape(batch * n_samples, horizon, 2)

        for h in range(horizon):
            action = flat_candidates[:, h][:, np.newaxis, :]  # (B*N, 1, 2)
            next_latent = self.predict(
                torch.as_tensor(latent, dtype=torch.float32),
                torch.as_tensor(action, dtype=torch.float32),
            )
            latent = _as_numpy(next_latent).astype(np.float64)[:, np.newaxis, :]

        final_object = self.model._decode_object_positions(latent[:, 0])
        final_object = final_object.reshape(batch, n_samples, 2)

        cost = np.sum((final_object - goal_object[:, np.newaxis, :]) ** 2, axis=-1)
        return torch.as_tensor(cost, dtype=torch.float32)
