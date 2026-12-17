"""The LeWM adapter to the model protocol (design "Contracts", decisions 2, 3 and 7).

Implements `LewmModel(jepa, *, img_size, history, action_dim, action_scaler=None)`, which
wraps the vendored `JEPA` graph (`jepa.py`) and declares `Encodes`, `Predicts`, `RollsOut`,
`Costable` and `Hookable` (`protocol.py`), never `Decodes`. `encode` applies the training pixel
pipeline (uint8 to float in [0, 1], ImageNet mean and std, resize to `img_size`), runs the
vendored `JEPA.encode` per frame and returns the projector output `(B, T, D)`. `predict` embeds
actions with the action encoder and returns the predictor's last step. `roll_out` reproduces
`JEPA.rollout` on the flat layout. `get_cost` calls `JEPA.get_cost` unchanged. `sites()` is the
LeWM site map (`add-model-sites` design.md decision 3), its block counts derived from the
loaded graph's own depth so the map never lists a block the graph does not have; its encoder
sites come from the shared `hf_vit` skeleton (`add-lewm-sub-sites` design.md decision 1),
so every encoder block also declares `attn_out`, `mlp_out` and `resid_mid`. `action_scaler`
z-scores actions (`(mean, std)`) or is the identity (`None`); a frozen adapter calls `eval()`
and `requires_grad_(False)`. Populated by the change `add-model-protocol`; `sites()` by
`add-model-sites`; the encoder sub-block sites by `add-lewm-sub-sites`.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torchvision.transforms import v2

from worldmodel_dx.core.model.backbones.skeletons import SKELETONS
from worldmodel_dx.core.model.families.lewm.jepa import JEPA
from worldmodel_dx.core.model.protocol import ModelDeclaration, Site

# `mpc/policy.py::pixel_transform` / `training/transforms.py`'s own constants (design
# decision 2): uint8 -> float in [0, 1] -> ImageNet normalize -> resize, in that order.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class LewmModel(ModelDeclaration, nn.Module):
    """Wraps a vendored `JEPA` graph as a model-protocol adapter (design "Contracts",
    decisions 2, 3, 7). Declares `Encodes`, `Predicts`, `RollsOut` and `Costable`, never
    `Decodes` (no decoder is vendored by this change -- design.md "Out of scope").

    `action_scaler` is `None` (identity) or a `(mean, std)` pair the caller z-scores raw
    actions with before this adapter's own methods hand them to the vendored graph (design
    decision 3: the origin's own action statistics need the training composition, which
    `add-data-layer` ports -- this adapter takes them as an input, never looks them up).

    Frozen (design decision 7): `eval()` and `requires_grad_(False)`, so a frozen adapter's
    `state_dict()` -- BatchNorm running stats included -- does not move across a forward.
    """

    def __init__(
        self,
        jepa: JEPA,
        *,
        img_size: int,
        history: int,
        action_dim: int,
        action_scaler: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.jepa = jepa
        self.img_size = img_size
        self.latent_layout = "vector"
        self.history = history
        self.action_dim = action_dim
        self.action_scaler = action_scaler
        self._pixel_transform = v2.Compose(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=list(_IMAGENET_MEAN), std=list(_IMAGENET_STD)),
                v2.Resize(int(img_size), antialias=True),
            ]
        )
        self.eval()
        self.requires_grad_(False)

    # -- shared helpers -----------------------------------------------------------------

    @property
    def device(self) -> torch.device:
        """The device this adapter's own parameters live on. Every tensor a caller hands to
        `encode`/`predict`/`roll_out`/`get_cost`, and `action_scaler`'s `(mean, std)`, are
        moved here before use -- the adapter is the one place every caller is covered from,
        so a producer never needs to track where `resolve_model` placed the model (a run
        loaded onto a non-CPU accelerator, task 1.1)."""
        return next(self.jepa.parameters()).device

    def _pixel_pipeline(self, pixels: torch.Tensor) -> torch.Tensor:
        """The training pixel pipeline (`mpc/policy.py::pixel_transform`'s order) applied to
        a `(..., C, H, W)` tensor, whatever its leading dims -- flattened to one batch axis
        for the transform, then restored. Moves `pixels` to `self.device` first, so a caller
        supplying CPU tensors (the common case: datasets and env adapters stay on CPU) still
        works against a model resolved onto an accelerator."""
        pixels = pixels.to(self.device)
        leading = pixels.shape[:-3]
        flat = pixels.reshape(-1, *pixels.shape[-3:])
        flat = self._pixel_transform(flat)
        return flat.reshape(*leading, *flat.shape[-3:])

    def _scale_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Z-score `actions` with `self.action_scaler`, or return them unchanged when it is
        `None` (design decision 3). Moves `actions` and the scaler's `mean`/`std` to
        `self.device` first -- the scaler is a plain tensor pair, not a registered buffer, so
        it does not follow an `nn.Module.to(device)` call on its own, and a caller's own
        `actions` tensor is not guaranteed to already be on the model's device either."""
        actions = actions.to(self.device)
        if self.action_scaler is None:
            return actions
        mean, std = self.action_scaler
        return (actions - mean.to(self.device)) / std.to(self.device)

    # -- model protocol -------------------------------------------------------------------

    def encode(self, pixels: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """`(B, T, C, H, W)` pixels, uint8 or float32 in uint8/255 units, under `mode`
        (`add-input-views` design.md decisions 3, 5) -> `(B, T, D)` float32 latents: the
        training pixel pipeline, then the vendored `JEPA.encode`'s projector output (design
        decision 2). `_pixel_transform`'s `v2.ToDtype(float32, scale=True)` already leaves a
        float input unchanged (`scale=True` only rescales when converting from an integer
        dtype), so no separate float handling is needed here. This adapter declares only
        `per_frame` (`ModelDeclaration.encode_modes`'s own default), so `mode` (once resolved
        from `None`) must be `"per_frame"`."""
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"LewmModel does not support mode {mode!r}; choose one of {self.encode_modes}"
            )
        frames = self._pixel_pipeline(pixels)
        info = self.jepa.encode({"pixels": frames})
        return info["emb"]

    def predict(self, latent_history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """`(B, history, D)` latents and `(B, history, A)` actions -> `(B, 1, D)`: embed
        `actions` with the action encoder, run the vendored `JEPA.predict`, and keep only its
        last step (design decision 2)."""
        latent_history = latent_history.to(self.device)
        act_emb = self.jepa.action_encoder(self._scale_actions(actions))
        preds = self.jepa.predict(latent_history, act_emb)
        return preds[:, -1:, :]

    def roll_out(self, latent_history: torch.Tensor, action_sequence: torch.Tensor) -> torch.Tensor:
        """`(B, history, D)` latents and `(B, H, A)` actions -> `(B, H, D)`: reproduces
        `JEPA.rollout`'s autoregressive recurrence on the flat layout (design decision 2) --
        no sample dimension, and starting from an already-encoded `latent_history` instead of
        re-encoding pixels. Each step predicts from the last `self.history` latents and a
        matching action window (seeded with zero placeholders before any real action has
        entered it, the same convention `adapters/synthetic.py`'s `roll_out` uses), then
        slides both windows forward by one.
        """
        batch = latent_history.shape[0]
        latents = latent_history.to(self.device)
        actions = torch.zeros(
            batch,
            self.history,
            action_sequence.shape[-1],
            dtype=action_sequence.dtype,
            device=action_sequence.device,
        )
        steps = []
        for step in range(action_sequence.shape[1]):
            actions = torch.cat([actions[:, 1:], action_sequence[:, step : step + 1]], dim=1)
            next_latent = self.predict(latents[:, -self.history :], actions)
            steps.append(next_latent)
            latents = torch.cat([latents, next_latent], dim=1)
        return torch.cat(steps, dim=1)

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        """`info_dict` (`pixels` `(B, history, C, H, W)`, `goal` `(B, C, H, W)`) and
        `(B, N, H, A)` candidates -> `(B, N)`: delegates to the vendored `JEPA.get_cost`
        unchanged (design decision 2), one real-batch item at a time.

        `JEPA`'s own `rollout`/`criterion` break for a real batch above 1 (the origin bug
        `mpc/cost.py::JepaCostModel` exists to work around -- its module docstring calls out
        `goal_emb`'s shape colliding with the sample axis when the outer batch is not 1); this
        adapter reproduces the same workaround its own tests demonstrate -- loop the true
        batch through at `B == 1`, `JEPA.get_cost`'s own correctly-supported case, and
        concatenate.

        Every candidate starts from the same observed history, so `pixels` and `goal` are
        repeated across the `N` candidates (`JEPA.rollout`'s own sample axis). Its rollout
        also treats `info["pixels"]`'s frame count as a number of *already known* actions to
        split off the front of the action sequence -- so `action_candidates` is prefixed with
        `self.history` zero actions, which that split consumes, leaving the `N` real
        candidates as the future actions actually rolled out and scored.
        """
        pixels = self._pixel_pipeline(info_dict["pixels"])
        goal = self._pixel_pipeline(info_dict["goal"])
        action_candidates = action_candidates.to(self.device)
        batch, n_candidates, horizon, action_dim = action_candidates.shape

        history_pad = torch.zeros(
            batch,
            n_candidates,
            self.history,
            action_dim,
            dtype=action_candidates.dtype,
            device=self.device,
        )
        padded_candidates = self._scale_actions(torch.cat([history_pad, action_candidates], dim=2))

        costs = []
        for b in range(batch):
            item_pixels = (
                pixels[b : b + 1].unsqueeze(1).expand(1, n_candidates, *pixels.shape[1:]).clone()
            )
            item_goal = (
                goal[b : b + 1]
                .unsqueeze(1)
                .unsqueeze(2)
                .expand(1, n_candidates, 1, *goal.shape[1:])
                .clone()
            )
            item = {"pixels": item_pixels, "goal": item_goal, "action": history_pad[b : b + 1]}
            costs.append(self.jepa.get_cost(item, padded_candidates[b : b + 1]))
        return torch.cat(costs, dim=0)

    def sites(self, mode: str | None = None) -> Mapping[str, Site]:
        """The LeWM site map (`add-model-sites` design.md decision 3): module paths relative
        to this adapter's own `jepa` attribute, so `core/model/sites.py::capture_sites`/
        `steer_sites` resolve them with `self.get_submodule(...)`. Block counts come from the
        loaded graph's own depth (`len(...)` on the encoder's and predictor's own layer
        lists), never a hardcoded number -- so the map never lists a block the graph does not
        have (spec.md "no `.blocks.2.` entry" on a depth-2 graph). This adapter declares only
        `per_frame` (`ModelDeclaration.encode_modes`'s own default), so `mode` (once resolved
        from `None`) must be `"per_frame"` -- there is no mode-dependent variation to apply
        (`add-input-views` design.md decision 6, task 2.1).

        The encoder sites (`encoder.embed`, `encoder.blocks.{i}.{resid_post,attn_out,mlp_out,
        resid_mid}`, `encoder.norm`) come from the shared `hf_vit` skeleton's own site map
        (`add-lewm-sub-sites` design.md decision 1) built under `root="jepa.encoder"` -- LeWM's
        vendored encoder (`families/lewm/vit_hf.py`) is the same HF `ViTModel` the skeleton
        wraps, so its roles resolve to the same module paths this adapter declared by hand
        before this change."""
        mode = mode if mode is not None else self.encode_modes[0]
        if mode not in self.encode_modes:
            raise ValueError(
                f"LewmModel does not support mode {mode!r}; choose one of {self.encode_modes}"
            )
        n_encoder_blocks = len(self.jepa.encoder.encoder.layer)
        n_predictor_blocks = len(self.jepa.predictor.transformer.layers)

        sites: dict[str, Site] = dict(
            SKELETONS["hf_vit"].site_map("jepa.encoder", n_encoder_blocks)
        )
        sites["projector.out"] = Site("jepa.projector", "encode", "frame")
        sites["action_encoder.out"] = Site("jepa.action_encoder", "predict", "sequence")
        sites["predictor.input"] = Site(
            "jepa.predictor.transformer.input_proj", "predict", "sequence"
        )
        for i in range(n_predictor_blocks):
            sites[f"predictor.blocks.{i}.resid_post"] = Site(
                f"jepa.predictor.transformer.layers.{i}", "predict", "sequence"
            )
        sites["predictor.norm"] = Site("jepa.predictor.transformer.norm", "predict", "sequence")
        sites["predictor.out"] = Site("jepa.pred_proj", "predict", "sequence_flat")
        return sites
