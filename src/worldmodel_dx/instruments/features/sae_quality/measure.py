"""`measure(sae_W_enc, sae_b_enc, sae_W_dec, sae_b_dec, sae_mu, sae_scale, sae_feature,
train_act, test_act, *, sae, dense_threshold=0.01, pca_seed=0, random_dictionary_seed=0) ->
{"nmse", "l0_mean", "live_fraction", "dense_fraction", "log_frequency_counts",
"live_max_code_mean", "pca_nmse", "random_dictionary_nmse", ...}` (design.md decision 6;
`specs/sae/spec.md` "SAE quality instrument"): a pure function over the `sae` producer's own
stored arrays and the `train`/`test` `activations` arrays of the SAE's own site (`sae["site"]`,
the run's own `sae` mapping -- the same dict `core/runner/preflight.py::with_sae_entry_params`
projects onto the `sae` alias's own producer call, task 2.1) that imports no model, no
environment and no Hydra.

Encodes/decodes the *test*-split activations of the SAE's site with the stored weights
(`core/artifacts/sae.py::encode`/`decode`, pure functions over `SAEWeights`, never re-derived
here), reports the reconstruction quality and per-feature firing statistics, then reports two
baselines computed the same way `core/artifacts/sae.py`'s own known-answer tests do (never
through the runner's control-substitution machinery, which would need `measure`'s own TopK-SAE
reconstruction math to apply unchanged to a PCA basis it was never built for): PCA with `k`
components fitted on *train*, evaluated on test (design decision 6's own "fitted on train and
evaluated on test" -- failure mode "PCA fitted on test"), and a seeded random unit dictionary
of the SAE's own size and `k` (design decision 4 -- failure mode "a random dictionary with
another `k` or size").

`requires.yaml`'s `control_results: {pca: [pca_nmse], random_dictionary:
[random_dictionary_nmse]}` documents these two fields as the runner's own internal-control
convention (`heads/benchmark`'s own `control_results: {control: [control_score]}`); `pca_nmse`/
`random_dictionary_nmse` are literal fields of this function's own return value, computed once,
never re-derived by re-invoking `measure` on substituted arrays.

Implemented by task 4.1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.artifacts.sae import (
    SAEWeights,
    topk_activation,
)
from worldmodel_dx.core.artifacts.sae import (
    decode as sae_decode,
)
from worldmodel_dx.core.artifacts.sae import (
    encode as sae_encode,
)

#: Design decision 6's own "the dense fraction (firing on more than 1% of samples)".
_DEFAULT_DENSE_THRESHOLD = 0.01

#: Eight bins spanning `log10(frequency)` in `[-8, 0]` (Prisma's own eight-bin feature-density
#: histogram, design decision 6's own "the counts per log10-frequency bin"): a firing frequency
#: below `1e-8` (including a feature that never fires) is clipped into the lowest bin rather
#: than producing `-inf`, and only *live* features (`fire_count > 0`) enter this histogram at
#: all (failure mode "statistics computed over dead features") -- the count of dead features is
#: reported separately as `dead_count`.
_LOG_FREQUENCY_BIN_EDGES = np.linspace(-8.0, 0.0, 9)


def _flatten(raw: np.ndarray) -> np.ndarray:
    """Flatten every leading axis of an `act.<site>` array into samples (`core/artifacts/
    sae.py::_flatten_samples`'s own reshape, without the episode bookkeeping this instrument
    has no use for: it never splits by episode, only by the `train`/`test` aliases' own
    already-fixed splits)."""
    array = np.asarray(raw)
    return array.reshape(-1, array.shape[-1]).astype(np.float32)


def _reconstruct(
    weights: SAEWeights, x_raw: np.ndarray, mu: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """`x_hat` (raw units) and `codes` for raw activations `x_raw`, through the stored SAE
    weights: normalize (`x̃ = (x - μ) / s`, design decision 2), encode, decode, denormalize
    (`x̂ = μ + s·x̂̃`)."""
    x_tilde = (x_raw - mu) / scale
    codes = sae_encode(weights, x_tilde)
    x_hat_tilde = sae_decode(weights, codes)
    x_hat = mu + scale * x_hat_tilde
    return x_hat.astype(np.float32), codes


def _nmse(x: np.ndarray, x_hat: np.ndarray) -> float:
    """`Σ‖x - x̂‖² / Σ‖x - x̄‖²`, `x̄` the mean of `x` *itself* (`specs/sae/spec.md`'s own NMSE:
    "with `x̄` the test mean") -- never against zero (failure mode "NMSE against zero instead
    of the test mean"), which would instead measure raw signal power."""
    baseline = x.mean(axis=0, keepdims=True)
    sse_recon = float(np.sum((x - x_hat) ** 2))
    sse_baseline = float(np.sum((x - baseline) ** 2))
    return sse_recon / max(sse_baseline, 1e-12)


def _pca_nmse(x_train: np.ndarray, x_test: np.ndarray, n_components: int) -> float:
    """PCA with `n_components` (the SAE's own `k`) fitted on `x_train`, evaluated on `x_test`
    (design decision 6's own control; `core/artifacts/sae.py`'s own test helper of the same
    name uses this identical construction for its "beats PCA" known answer). Fitting only ever
    reads `x_train`: `x_test` is used solely to project through the already-fitted basis and
    score the reconstruction (failure mode "PCA fitted on test")."""
    n_components = min(n_components, x_train.shape[0], x_train.shape[1])
    mean = x_train.mean(axis=0)
    centered = x_train - mean
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components]
    test_centered = x_test - mean
    projected = test_centered @ components.T
    reconstructed = projected @ components + mean
    return _nmse(x_test, reconstructed)


def _random_dictionary_nmse(
    x_test: np.ndarray, mu: np.ndarray, *, n_features: int, k: int, seed: int
) -> float:
    """A seeded random unit dictionary of *the SAE's own* `n_features` (`K`) and `k` (design
    decision 4; failure mode "a random dictionary with another `k` or size"): `TopK_k(ReLU(Â
    (x - μ)))` for seeded Gaussian unit rows `Â`, reconstructed as `codes @ Â + μ` -- the exact
    construction `core/model/units.py::_build_sae`'s own `randomize` branch uses for the `sae`
    units kind's random-dictionary control, reproduced here in pure torch/numpy (no `Units`,
    no model) since `measure` imports no model code."""
    generator = torch.Generator().manual_seed(seed)
    in_dim = x_test.shape[-1]
    atoms = torch.randn(n_features, in_dim, generator=generator)
    atoms = atoms / atoms.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x_t = torch.as_tensor(x_test, dtype=torch.float32)
    mu_t = torch.as_tensor(mu, dtype=torch.float32)
    centered = x_t - mu_t
    pre = torch.relu(centered @ atoms.t())
    codes = topk_activation(pre, k)
    recon = (codes @ atoms + mu_t).numpy()
    return _nmse(x_test, recon)


def _feature_stats(codes: np.ndarray, *, dense_threshold: float) -> dict[str, Any]:
    """Per-feature firing statistics over `codes` (`(n_samples, n_features)`, design decision
    6's own metric list): `l0_mean` (mean nonzero codes per sample), `live_fraction` (features
    firing at least once -- never confused with `dense_fraction`, "firing on more than
    `dense_threshold` of samples": the failure mode "dense and live thresholds swapped" is
    guarded by keeping the two conditions (`fire_count > 0` vs `frequency > dense_threshold`)
    textually distinct and independently named), `log_frequency_counts`/`dead_count`, and
    `live_max_code_mean` -- the mean of each *live* feature's own maximum code, dead features
    (whose maximum is always 0) excluded from that mean (failure mode "statistics computed
    over dead features")."""
    n_samples, _n_features = codes.shape
    l0_mean = float(np.mean(np.count_nonzero(codes, axis=1))) if n_samples else 0.0
    fire_count = np.count_nonzero(codes, axis=0)
    frequency = fire_count / max(n_samples, 1)
    live_mask = fire_count > 0
    live_fraction = float(np.mean(live_mask)) if live_mask.size else 0.0
    dense_fraction = float(np.mean(frequency > dense_threshold)) if live_mask.size else 0.0
    max_code = codes.max(axis=0) if n_samples else np.zeros(codes.shape[1], dtype=np.float32)
    live_max_code_mean = float(max_code[live_mask].mean()) if live_mask.any() else None
    log_frequency = np.log10(np.clip(frequency[live_mask], 1e-8, 1.0))
    counts, _edges = np.histogram(log_frequency, bins=_LOG_FREQUENCY_BIN_EDGES)
    return {
        "l0_mean": l0_mean,
        "live_fraction": live_fraction,
        "dense_fraction": dense_fraction,
        "live_max_code_mean": live_max_code_mean,
        "log_frequency_counts": [int(c) for c in counts],
        "dead_count": int(np.sum(~live_mask)),
        "n_features": int(codes.shape[1]),
    }


def measure(
    sae_W_enc: np.ndarray,
    sae_b_enc: np.ndarray,
    sae_W_dec: np.ndarray,
    sae_b_dec: np.ndarray,
    sae_mu: np.ndarray,
    sae_scale: np.ndarray,
    sae_feature: dict[str, np.ndarray],
    train_act: dict[str, np.ndarray],
    test_act: dict[str, np.ndarray],
    *,
    sae: dict[str, Any],
    dense_threshold: float = _DEFAULT_DENSE_THRESHOLD,
    pca_seed: int = 0,
    random_dictionary_seed: int = 0,
) -> dict[str, Any]:
    """Quality of the trained `sae` alias on the *test*-split activations of its own site
    (`sae["site"]`, the run's own `sae` mapping -- design decision 6, `specs/sae/spec.md` "SAE
    quality instrument"). `sae_feature` (the grouped `feature.max_code`/`feature.fire_count`
    arrays, `core/runner/run.py::_named_arrays`' own dotted-name grouping) is accepted for
    parity with the artifact's own stored per-feature statistics but not read here: this
    instrument recomputes every per-feature statistic itself, from the *test* split (design
    decision 6's own metric list is a test-split quality report, not a training-time one)."""
    del sae_feature
    site = sae["site"]
    k = int(sae["k"])

    weights = SAEWeights(
        w_enc=np.asarray(sae_W_enc, dtype=np.float32),
        b_enc=np.asarray(sae_b_enc, dtype=np.float32),
        w_dec=np.asarray(sae_W_dec, dtype=np.float32),
        b_dec=np.asarray(sae_b_dec, dtype=np.float32),
        k=k,
    )
    mu = np.asarray(sae_mu, dtype=np.float32)
    scale = float(np.asarray(sae_scale).item())
    n_features = weights.w_dec.shape[0]

    x_train = _flatten(train_act[site])
    x_test = _flatten(test_act[site])

    x_hat, codes = _reconstruct(weights, x_test, mu, scale)
    nmse = _nmse(x_test, x_hat)
    stats = _feature_stats(codes, dense_threshold=dense_threshold)

    pca_nmse = _pca_nmse(x_train, x_test, k)
    random_dictionary_nmse = _random_dictionary_nmse(
        x_test, mu, n_features=n_features, k=k, seed=random_dictionary_seed
    )
    del pca_seed  # PCA is deterministic (SVD); accepted only for interface symmetry with
    # `random_dictionary_seed`, so a run can name both without one being rejected as unknown.

    return {
        "site": site,
        "k": k,
        "n_test": int(x_test.shape[0]),
        "nmse": nmse,
        **stats,
        "pca_nmse": pca_nmse,
        "random_dictionary_nmse": random_dictionary_nmse,
    }
