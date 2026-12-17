"""TopK sparse autoencoder training (`add-sae` design.md decisions 1 and 2;
`specs/sae/spec.md` "TopK SAE with dead-feature loss", "Normalization in raw units").

`fit_sae` trains one TopK SAE and selects its learning rate on a held-out validation split,
exactly the discipline `produce_head` (`core/artifacts/heads.py`) uses for supervised heads,
adapted to this unsupervised recipe: for every candidate learning rate, `_train_topk_sae`
trains on `x_fit` and records the validation NMSE curve; the lowest final validation NMSE
wins, and the returned weights come from retraining that configuration on `x_fit` plus
`x_val` (never on any test-split data -- the caller passes only train-split activations).

Inputs here are already the *normalized* `x̃` (design decision 2: "Normalization in raw
units"); the producer (task 2.1) computes `μ`/`s` and maps this module's raw-unit-free
weights into raw-unit atoms and offset itself. This module knows nothing about raw units.

Implemented by task 1.1.

`produce_sae` (task 2.1, design decision 3; `specs/sae/spec.md` "Normalization in raw units"
(the producer half), "Training discipline", "SAE artifact content and identity") is the
producer: it trains one `fit_sae` on one named site's train-split activations, with the same
held-out discipline `produce_head` (`core/artifacts/heads.py`) uses for supervised heads --
`heads._split_fit_val` partitions the train split's episodes 90/10, `fit_sae` itself selects
the learning rate on the validation split and retrains on fit plus validation (task 1.1's own
contract, this module's own docstring above) -- adapted to this unsupervised recipe by needing
no labels at all, only the activations themselves. `tokens: all` (and, for an encode-stage
site, the frame axis every `tokens` value carries) flattens into samples via `_flatten_samples`,
each sample keeping its window's own episode for the split, so an episode's samples always land
together in fit or in validation, never split across them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.heads import _split_fit_val
from worldmodel_dx.core.artifacts.identity import artifact_id, producer_execution_identity
from worldmodel_dx.core.artifacts.output_schema import OutputSchema
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.data.composition import CombinedDataset, CompositionSpec

#: AuxK's `k_aux` default (design decision 1): "min(512, K // 2)", following `saev`.
_DEFAULT_ALPHA = 1 / 32

#: `produce_sae`'s own artifact schema version (design decision 3).
_VERSION = 1

#: `produce_sae`'s own default learning-rate grid (design decision 3).
_DEFAULT_LRS: tuple[float, ...] = (1e-4, 3e-4, 1e-3)

#: Linear warmup fraction of `steps` before the learning rate goes constant (design decision 1).
_WARMUP_FRACTION = 0.05


@dataclass(frozen=True)
class SAEWeights:
    """A trained TopK SAE's normalized-space parameters (design decision 1): `w_enc` is
    `(F, K)`, `w_dec` is `(K, F)` with unit-norm rows, `b_enc` is `(K,)`, `b_dec` is `(F,)`.
    `k` is carried alongside the arrays because `encode`/`decode` need it and a producer's
    stored artifact has nowhere else uncontested to keep it."""

    w_enc: np.ndarray
    b_enc: np.ndarray
    w_dec: np.ndarray
    b_dec: np.ndarray
    k: int


@dataclass(frozen=True)
class SAEFitResult:
    """`fit_sae`'s return: the retrained-on-fit-plus-val `weights`, that retrain's per-epoch
    `train_loss` curve, the winning learning rate's per-epoch validation-NMSE curve from the
    *selection* run (`val_nmse`), every candidate's final validation NMSE in request order
    (`grid_val_nmse`, `specs/sae/spec.md` "Selection on validation"), and the winning rate
    itself (`lr`)."""

    weights: SAEWeights
    train_loss: list[float]
    val_nmse: list[float]
    grid_val_nmse: list[float]
    lr: float


class TopKSAE(nn.Module):
    """`code = TopK_k(ReLU(W_enc (x̃ - b_dec) + b_enc))`, `x̂̃ = code W_dec + b_dec` (design
    decision 1). `w_dec` rows are unit-norm at init and after every optimizer step
    (`renormalize_decoder`); `remove_decoder_grad_parallel_component` strips the gradient
    component parallel to each row before the step, so the step only ever rotates a row, never
    stretches it (Prisma `sae.py:275-297`, Stevens §8)."""

    def __init__(
        self,
        in_dim: int,
        n_features: int,
        k: int,
        *,
        b_dec_init: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_features = n_features
        self.k = k
        w_dec = torch.empty(n_features, in_dim)
        nn.init.kaiming_uniform_(w_dec, a=math.sqrt(5))
        w_dec = w_dec / w_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.w_dec = nn.Parameter(w_dec)
        # `W_enc = W_decᵀ` at init, a clone so the two parameters diverge under training
        # (design decision 1).
        self.w_enc = nn.Parameter(w_dec.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(
            b_dec_init.clone().detach() if b_dec_init is not None else torch.zeros(in_dim)
        )

    def pre_activation(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_dec) @ self.w_enc + self.b_enc

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return topk_activation(self.pre_activation(x), self.k)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return codes @ self.w_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes = self.encode(x)
        return self.decode(codes), codes

    @torch.no_grad()
    def renormalize_decoder(self) -> None:
        self.w_dec.data /= self.w_dec.data.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def remove_decoder_grad_parallel_component(self) -> None:
        """Failure mode "the parallel gradient not removed": mutates `self.w_dec.grad` in
        place, called after `.backward()` and before `optimizer.step()`."""
        if self.w_dec.grad is None:
            return
        with torch.no_grad():
            self.w_dec.grad = remove_parallel_grad_component(self.w_dec.data, self.w_dec.grad)


def topk_activation(pre_activation: torch.Tensor, k: int) -> torch.Tensor:
    """`TopK_k(ReLU(pre_activation))` along the last dimension (design decision 1): at most
    `k` non-zero entries per row, all non-negative, because `ReLU` runs first and `TopK`
    only ever keeps or zeroes a `ReLU` output (failure mode "more than `k` active codes, or
    negative codes")."""
    relu = torch.relu(pre_activation)
    k = min(k, relu.shape[-1])
    values, indices = torch.topk(relu, k, dim=-1)
    codes = torch.zeros_like(relu)
    codes.scatter_(-1, indices, values)
    return codes


def remove_parallel_grad_component(w_dec: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """The component of `grad` parallel to each row of unit-norm `w_dec`, removed: for a unit
    row `w`, a step along `w`'s own direction only changes its length, which
    `renormalize_decoder` would undo anyway, so removing that component first keeps the
    optimizer's momentum/Adam statistics from chasing a direction the renormalization erases
    every step (design decision 1; Prisma `sae.py:275-297`, Stevens §8)."""
    proj = (grad * w_dec).sum(dim=-1, keepdim=True) * w_dec
    return grad - proj


def update_dead_steps(
    dead_steps: torch.Tensor, codes: torch.Tensor, batch_size: int
) -> torch.Tensor:
    """Per-feature count of samples since it last fired (design decision 1's `dead_window`):
    reset to 0 for a feature that fired (non-zero code) anywhere in this batch, otherwise
    advanced by `batch_size`."""
    fired = (codes != 0).any(dim=0)
    return torch.where(fired, torch.zeros_like(dead_steps), dead_steps + batch_size)


def auxk_loss(
    pre_activation: torch.Tensor,
    residual: torch.Tensor,
    dead_steps: torch.Tensor,
    dead_window: int,
    k_aux: int,
    w_dec: torch.Tensor,
) -> torch.Tensor:
    """Design decision 1's dead-feature loss: the MSE with which the top `k_aux`
    pre-activations *among features dead for `dead_window` samples* reconstruct the
    *detached* residual `x̃ - x̂̃`. Detaching `residual` keeps this term from
    backpropagating into the main reconstruction (failure mode "AuxK ... backpropagating into
    the main reconstruction"); zeroing every non-dead column of `pre_activation` before the
    top-k keeps a live feature from ever entering the AuxK reconstruction (failure mode "AuxK
    reading non-dead features"). Returns a zero scalar when no feature is currently dead."""
    dead_mask = dead_steps >= dead_window
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return pre_activation.new_zeros(())
    residual = residual.detach()
    relu = torch.relu(pre_activation)
    masked = torch.where(dead_mask.unsqueeze(0), relu, torch.zeros_like(relu))
    aux_codes = topk_activation(masked, min(k_aux, n_dead))
    aux_recon = aux_codes @ w_dec
    return torch.mean((aux_recon - residual) ** 2)


def _nmse(model: TopKSAE, x: torch.Tensor) -> float:
    """`Σ‖x - x̂‖² / Σ‖x - x̄‖²`, `x̄` the mean of `x` itself (`specs/sae/spec.md`'s NMSE,
    used here for validation selection rather than the instrument's test-mean baseline)."""
    with torch.no_grad():
        x_hat, _codes = model(x)
        sse_recon = torch.sum((x - x_hat) ** 2)
        baseline = x.mean(dim=0, keepdim=True)
        sse_baseline = torch.sum((x - baseline) ** 2)
        return float((sse_recon / sse_baseline.clamp_min(1e-12)).item())


def _train_topk_sae(
    x: np.ndarray,
    *,
    k: int,
    n_features: int,
    lr: float,
    steps: int,
    batch_size: int,
    k_aux: int,
    alpha: float,
    dead_window: int,
    seed: int,
    device: torch.device,
    x_val: np.ndarray | None,
) -> tuple[TopKSAE, list[float], list[float]]:
    """One training run: `steps` gradient steps over seeded-permutation batches of `x`
    (design decision 1's "batches ... sampled from a seeded permutation"), Adam with linear
    warmup over `_WARMUP_FRACTION * steps` then constant. Returns the trained model and its
    per-epoch train-loss and (when `x_val` is given) validation-NMSE curves, one epoch being
    one full pass over `x`."""
    torch.manual_seed(seed)
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    x_val_t = (
        torch.as_tensor(x_val, dtype=torch.float32, device=device) if x_val is not None else None
    )
    n, in_dim = x_t.shape
    model = TopKSAE(in_dim, n_features, k, b_dec_init=x_t.mean(dim=0)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    warmup_steps = max(1, round(_WARMUP_FRACTION * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup_steps)
    )
    dead_steps = torch.zeros(n_features, device=device)
    generator = torch.Generator().manual_seed(seed)

    train_losses: list[float] = []
    val_nmse_curve: list[float] = []
    step = 0
    while step < steps:
        permutation = torch.randperm(n, generator=generator)
        epoch_loss = 0.0
        epoch_count = 0
        for start in range(0, n, batch_size):
            if step >= steps:
                break
            idx = permutation[start : start + batch_size]
            xb = x_t[idx]
            optimizer.zero_grad()
            pre = model.pre_activation(xb)
            codes = topk_activation(pre, k)
            x_hat = model.decode(codes)
            residual = xb - x_hat
            recon_loss = torch.mean(residual**2)
            aux = auxk_loss(pre, residual, dead_steps, dead_window, k_aux, model.w_dec)
            loss = recon_loss + alpha * aux
            loss.backward()
            model.remove_decoder_grad_parallel_component()
            optimizer.step()
            scheduler.step()
            model.renormalize_decoder()
            dead_steps = update_dead_steps(dead_steps, codes.detach(), xb.shape[0])
            epoch_loss += float(loss.item()) * xb.shape[0]
            epoch_count += xb.shape[0]
            step += 1
        train_losses.append(epoch_loss / max(epoch_count, 1))
        if x_val_t is not None:
            val_nmse_curve.append(_nmse(model, x_val_t))
    return model, train_losses, val_nmse_curve


def fit_sae(
    x_fit: np.ndarray,
    x_val: np.ndarray,
    *,
    k: int,
    expansion: int,
    lrs: Sequence[float],
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    k_aux: int | None = None,
    alpha: float = _DEFAULT_ALPHA,
    dead_window: int | None = None,
) -> SAEFitResult:
    """Train a TopK SAE with `K = expansion * F` features (`specs/sae/spec.md` "TopK SAE with
    dead-feature loss"). For every rate in `lrs`, trains on `x_fit` (`_train_topk_sae`) and
    scores the final epoch's validation NMSE on `x_val`; the lowest-NMSE rate is retrained,
    from a fresh seeded init, on `x_fit` concatenated with `x_val` (`specs/sae/spec.md`
    "Training discipline": selection never touches the retrain's own data twice in a way that
    leaks -- fit and validation are both training data for the final artifact, exactly as
    `produce_head`'s heads retrain fit-plus-validation).

    `k_aux` defaults to `min(512, K // 2)` and `dead_window` to `len(x_fit)` -- one epoch
    (design decision 1) -- when not given explicitly.

    `x_fit`/`x_val` are expected to already be normalized (`x̃`, design decision 2); this
    function does not center or scale them."""
    x_fit = np.asarray(x_fit, dtype=np.float32)
    x_val = np.asarray(x_val, dtype=np.float32)
    if x_fit.ndim != 2 or x_val.ndim != 2 or x_fit.shape[-1] != x_val.shape[-1]:
        raise ValueError("x_fit and x_val must be 2D with the same feature dimension")
    in_dim = x_fit.shape[-1]
    n_features = expansion * in_dim
    resolved_k_aux = k_aux if k_aux is not None else min(512, n_features // 2)
    resolved_dead_window = dead_window if dead_window is not None else x_fit.shape[0]

    grid_val_nmse: list[float] = []
    best_lr: float | None = None
    best_score = math.inf
    best_val_curve: list[float] = []
    for lr in lrs:
        _model, _train_loss, val_curve = _train_topk_sae(
            x_fit,
            k=k,
            n_features=n_features,
            lr=lr,
            steps=steps,
            batch_size=batch_size,
            k_aux=resolved_k_aux,
            alpha=alpha,
            dead_window=resolved_dead_window,
            seed=seed,
            device=device,
            x_val=x_val,
        )
        final_val = val_curve[-1] if val_curve else math.inf
        grid_val_nmse.append(final_val)
        if final_val < best_score:
            best_score = final_val
            best_lr = float(lr)
            best_val_curve = val_curve
    assert best_lr is not None

    x_fit_val = np.concatenate([x_fit, x_val], axis=0)
    final_model, final_train_loss, _empty = _train_topk_sae(
        x_fit_val,
        k=k,
        n_features=n_features,
        lr=best_lr,
        steps=steps,
        batch_size=batch_size,
        k_aux=resolved_k_aux,
        alpha=alpha,
        dead_window=resolved_dead_window,
        seed=seed,
        device=device,
        x_val=None,
    )

    weights = SAEWeights(
        w_enc=final_model.w_enc.detach().cpu().numpy(),
        b_enc=final_model.b_enc.detach().cpu().numpy(),
        w_dec=final_model.w_dec.detach().cpu().numpy(),
        b_dec=final_model.b_dec.detach().cpu().numpy(),
        k=k,
    )
    return SAEFitResult(
        weights=weights,
        train_loss=final_train_loss,
        val_nmse=best_val_curve,
        grid_val_nmse=grid_val_nmse,
        lr=best_lr,
    )


def encode(weights: SAEWeights, x: np.ndarray) -> np.ndarray:
    """`TopK_k(ReLU(W_enc (x - b_dec) + b_enc))` from a fitted `SAEWeights`, standalone from
    any training state (used by tests here, and by the `sae` units kind, design decision 4)."""
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float32))
    pre = (x_t - torch.as_tensor(weights.b_dec)) @ torch.as_tensor(weights.w_enc) + torch.as_tensor(
        weights.b_enc
    )
    return topk_activation(pre, weights.k).numpy()


def decode(weights: SAEWeights, codes: np.ndarray) -> np.ndarray:
    """`code @ W_dec + b_dec` from a fitted `SAEWeights`."""
    codes_t = torch.as_tensor(np.asarray(codes, dtype=np.float32))
    return (codes_t @ torch.as_tensor(weights.w_dec) + torch.as_tensor(weights.b_dec)).numpy()


# =====================================================================================
# Producer (task 2.1, design.md decision 3)
# =====================================================================================


def _flatten_samples(raw: np.ndarray, window_episodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten an `act.<site>` array's leading frame axis (and, for `tokens: all`, its token
    axis too) into samples, each keeping its own window's episode (design decision 3: "`all`
    flattens tokens into samples; each sample keeps its episode for the split").

    `raw` is `(N, F)` (a site with no frame axis at all), `(N, T, F)` (`tokens: cls`/`mean`, one
    vector per frame) or `(N, T, K, F)` (`tokens: all`, one vector per frame per token); `N` is
    the window count and matches `len(window_episodes)`. `numpy`'s C-order `reshape(-1, F)`
    enumerates the trailing axes fastest and the window axis slowest, so repeating each window's
    episode by the number of samples it contributes (`numpy.repeat`, which repeats each element
    that many times *consecutively*) lines back up with the flattened rows exactly."""
    width = raw.shape[-1]
    samples_per_window = 1
    for axis_size in raw.shape[1:-1]:
        samples_per_window *= axis_size
    samples = raw.reshape(-1, width)
    sample_episodes = np.repeat(np.asarray(window_episodes), samples_per_window)
    return samples, sample_episodes


#: The exact, fixed set of arrays every `produce_sae` call stores (design decision 3's own
#: list): never conditional on `k`/`expansion`/any other request parameter, so `output_schema`
#: (below) needs none of them and accepts any producer kwargs unused.
_OUTPUT_NAMES: tuple[str, ...] = (
    "W_enc",
    "b_enc",
    "W_dec",
    "b_dec",
    "mu",
    "scale",
    "curve.train_loss",
    "curve.val_nmse",
    "grid.val_nmse",
    "feature.max_code",
    "feature.fire_count",
)


def output_schema(**_kwargs: Any) -> OutputSchema:
    """Declare `produce_sae`'s exact stored array names (design decision 3), the pure
    contract `core/runner/resolve.py::_output_schema_for_producer` needs before any model or
    dataset loads. The set never depends on the request (`site`/`tokens`/`k`/`expansion`/...),
    so every keyword the runner's static preflight might bind is accepted and ignored."""
    return OutputSchema.from_names(_OUTPUT_NAMES)


def produce_sae(
    store: ArtifactStore,
    model: object,
    model_identity: dict[str, Any],
    dataset: CombinedDataset,
    spec: CompositionSpec,
    *,
    site: str,
    tokens: str = "cls",
    k: int,
    expansion: int,
    lrs: Sequence[float] = _DEFAULT_LRS,
    steps: int = 2000,
    batch_size: int = 4096,
    k_aux: int | None = None,
    alpha: float = _DEFAULT_ALPHA,
    limit: int | None,
    seed: int,
    device: torch.device,
) -> Artifact:
    """The SAE artifact for `site`/`tokens`/`k`/`expansion`, produced or reused through `store`
    (design decision 3). Trains `activations` for the train split only (`specs/sae/spec.md`
    "Test never read") of `site`, flattens them into samples (`_flatten_samples`), splits the
    train split's own episodes 90/10 into fit and validation (`heads._split_fit_val`, imported --
    the same clustering discipline `produce_head` uses), normalizes with the fit split's mean
    `μ` and one scalar `s` (design decision 2: `s` chosen so the mean squared norm of
    `(x - μ) / s` equals `F`), and calls `fit_sae` once with the normalized fit/validation
    arrays -- `fit_sae` itself selects the learning rate on validation and retrains on fit plus
    validation (task 1.1's own contract).

    The artifact stores the trained weights in normalized-space form (`W_enc`, `b_enc`,
    `W_dec`, `b_dec`), `mu`/`scale` (so callers can build the raw-unit `atoms`/`offset` design
    decision 2 defines: `atoms = scale * W_dec`, `offset = mu + scale * b_dec`), the training
    and validation curves, the grid's validation NMSE, and each feature's maximum code and fire
    count over the fit-plus-validation data the final model actually trained on.

    Its identity covers the train activations artifact's own id (which already embeds `model`,
    `dataset`, `limit` and `seed`), `site`, `tokens`, `k`, `expansion`, the resolved `k_aux`,
    `alpha`, `lrs`, `steps`, `batch_size`, `seed` and the producer's own execution identity --
    never a test-split artifact, which this function never produces or reads."""
    train_activations = produce_activations(
        store=store,
        model=model,
        model_identity=model_identity,
        dataset=dataset,
        spec=spec,
        split="train",
        limit=limit,
        seed=seed,
        device=device,
        sites=[site],
        tokens=tokens,
    )

    raw = train_activations.arrays[f"act.{site}"].astype(np.float32)
    window_episodes = train_activations.arrays["window_episodes"]
    samples, sample_episodes = _flatten_samples(raw, window_episodes)

    in_dim = samples.shape[-1]
    n_features = expansion * in_dim
    resolved_k_aux = k_aux if k_aux is not None else min(512, n_features // 2)
    lrs = tuple(float(lr) for lr in lrs)

    fit_clusters, val_clusters = _split_fit_val(sample_episodes, seed=seed)
    fit_mask = np.isin(sample_episodes, list(fit_clusters))
    val_mask = np.isin(sample_episodes, list(val_clusters))
    x_fit_raw = samples[fit_mask]
    x_val_raw = samples[val_mask]

    # Normalization in raw units (design decision 2): a single global mean `mu` and scalar
    # `scale`, fit-split only, so `atoms`/`offset` built from them stay affine for any raw `x`
    # (`specs/sae/spec.md` "Affine in raw units") -- never a per-example normalizer.
    mu = x_fit_raw.mean(axis=0).astype(np.float32)
    centered = (x_fit_raw - mu).astype(np.float64)
    mean_sq_norm = float(np.mean(np.sum(centered**2, axis=-1)))
    scale = float(np.sqrt(mean_sq_norm / in_dim)) if mean_sq_norm > 0.0 else 1.0

    x_fit = ((x_fit_raw - mu) / scale).astype(np.float32)
    x_val = ((x_val_raw - mu) / scale).astype(np.float32)

    inputs: dict[str, Any] = {
        "activations": train_activations.hash,
        "site": site,
        "tokens": tokens,
        "k": k,
        "expansion": expansion,
        "k_aux": resolved_k_aux,
        "alpha": alpha,
        "lrs": list(lrs),
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "execution": producer_execution_identity(model, device, storage_dtype=np.dtype(np.float32)),
    }
    artifact_hash = artifact_id("sae", _VERSION, inputs)

    def produce() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        result = fit_sae(
            x_fit,
            x_val,
            k=k,
            expansion=expansion,
            lrs=lrs,
            steps=steps,
            batch_size=batch_size,
            seed=seed,
            device=device,
            k_aux=resolved_k_aux,
            alpha=alpha,
        )
        weights = result.weights

        # Design decision 3: "feature.max_code (on fit plus val)" / "feature.fire_count (on fit
        # plus val)" -- the same data the final retrain (inside `fit_sae`) actually trained on.
        x_fit_val = np.concatenate([x_fit, x_val], axis=0)
        codes_fit_val = encode(weights, x_fit_val)
        max_code = codes_fit_val.max(axis=0).astype(np.float32)
        fire_count = (codes_fit_val > 0).sum(axis=0).astype(np.float32)

        arrays: dict[str, np.ndarray] = {
            "W_enc": weights.w_enc.astype(np.float32),
            "b_enc": weights.b_enc.astype(np.float32),
            "W_dec": weights.w_dec.astype(np.float32),
            "b_dec": weights.b_dec.astype(np.float32),
            "mu": mu.astype(np.float32),
            "scale": np.asarray(scale, dtype=np.float32),
            "curve.train_loss": np.asarray(result.train_loss, dtype=np.float32),
            "curve.val_nmse": np.asarray(result.val_nmse, dtype=np.float32),
            "grid.val_nmse": np.asarray(result.grid_val_nmse, dtype=np.float32),
            "feature.max_code": max_code,
            "feature.fire_count": fire_count,
        }
        metadata: dict[str, Any] = {
            "inputs": inputs,
            "selected_lr": result.lr,
            "fit_clusters": sorted(fit_clusters),
            "val_clusters": sorted(val_clusters),
        }
        return arrays, metadata

    return store.get_or_produce(artifact_hash, produce)
