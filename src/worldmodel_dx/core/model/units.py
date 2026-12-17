"""The units contract: one contract for "a set of directions at a site and a way to read
them".

`neuron` and `head` are the two kinds this change registers; `jspace` and `sae` (later
changes) add their own `UNIT_KINDS` entries the same way a head benchmark is one entry of
`heads.py::_BENCHMARKS` -- a report or an intervention op written once against `Units`
therefore works for every kind without knowing which one it got.

`_linear_head_weight_bias` moves here from `core/model/interventions.py` (design decision 1:
"the fold reuses `interventions.py::_linear_head_weight_bias`, which moves to `units.py` and
is re-exported from `interventions.py` so that there is a single fold") -- every caller
(the `head` source, `set_readout`, `jlens`, and this module's own `head` unit kind) applies
the same folded `(W', b')`, and `interventions.py` keeps its previous import path through a
re-export so no caller there changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.model.jspace import (
    clip_vocabulary,
    nonneg_matching_pursuit,
    pullback,
    random_vocabulary,
)
from worldmodel_dx.core.model.protocol import Hookable

#: Registered unit kinds, keyed by `spec["kind"]` (design decision 1: "a new kind is one
#: entry of the registry, the way a head benchmark is one entry of `heads.py::_BENCHMARKS`").
UNIT_KINDS: dict[str, UnitKind] = {}


@dataclass(frozen=True)
class AtomWindows:
    """One clip window per atom, for kinds whose atoms come from data (`jspace`, later): the
    `split` they were drawn from and the dataset window `indices` (design decision 1). `None`
    on `Units.atom_windows` for a kind whose atoms are not data-derived (`neuron`, `head`)."""

    split: str
    indices: tuple[int, ...]


@dataclass(frozen=True)
class Units:
    """A resolved set of directions at a site and a way to read them (design decision 1).

    Attributes:
        site: The canonical site name (as declared by `model.sites()`) these units read.
        kind: The registry key of `UNIT_KINDS` this `Units` was built from.
        atoms: `(K, F)` float32 -- one row per unit, in the site's own ambient space.
        encode: `(..., F) -> (..., K)`, the unit's own reading of an activation.
        offset: `(F,)` -- where full removal lands in later ops (`add-jspace`): zeros for
            `neuron` and `head`.
        signed: Whether a unit's reading can be negative (`neuron`, `head`: yes).
        atom_windows: The clip window each atom came from, or `None` for a kind whose atoms
            are not data-derived.
        component_is_exact: Whether `component(x) = encode(x) @ atoms` is an exact
            decomposition of `x` for this kind (`add-jspace` design decision 4): `True` for
            `neuron`, `jspace` and `sae` (a coefficient on the kind's own atoms), `False` for
            `head` (a prediction, not a projection, unless its rows happen to be orthonormal).
            Ops that need an exact decomposition (`scale_units`, design decision 5) read this
            instead of hardcoding a kind list.
        identity: `{kind, site, artifacts, selection, atoms_sha256}` (design decision 1),
            canonicalized so key order never changes it -- built from plain values (sorted
            lists, not dicts read in insertion order), never from `spec` itself, so a spec
            with its own keys reordered resolves to the identical mapping.
        code_max: `(K,)` -- each unit's stored maximum code, for a kind whose codes have a
            meaningful upper bound (`sae`, `add-sae` design decision 4: "`code_max =
            feature.max_code[features]`"); `None` for a kind that does not carry one
            (`neuron`, `head`, `jspace`). `set_code`'s `times_max` (design decision 5) reads
            this and is rejected when it is `None` (`add-sae` task 3.1's own "`code_max`
            missing" failure mode).
    """

    site: str
    kind: str
    atoms: torch.Tensor
    encode: Callable[[torch.Tensor], torch.Tensor]
    offset: torch.Tensor
    signed: bool
    atom_windows: AtomWindows | None
    identity: Mapping[str, Any]
    component_is_exact: bool = False
    code_max: torch.Tensor | None = None

    def component(self, x: torch.Tensor) -> torch.Tensor:
        """`encode(x) @ atoms` (design decision 1): exact for a kind whose reading is a
        coefficient on its own atoms (`neuron` here; `jspace`/`sae` later) -- for `head` this
        is defined but not a projection unless its rows are orthonormal."""
        return self.encode(x) @ self.atoms


@dataclass(frozen=True)
class UnitKind:
    """One registry entry (design decision 1).

    Attributes:
        validate: `(spec, *, model, store) -> None` -- static checks only, no forward pass;
            called by preflight, before any model loads its own compute.
        build: `(spec, *, model, store, f_dim=None) -> Units` -- called only after `validate`
            passes. `f_dim` is the site's ambient width, from the caller of `resolve_units`
            (design decision 1: "`Site` declares no width, so `resolve_units` takes it from
            the caller"); a kind that needs it (`neuron`) validates it here, a kind that
            doesn't (`head`) ignores it or cross-checks it against its own width.
    """

    validate: Callable[..., None]
    build: Callable[..., Units]


def register_unit_kind(
    name: str,
    *,
    validate: Callable[..., None],
    build: Callable[..., Units],
) -> None:
    """Add one entry to `UNIT_KINDS` (design decision 1)."""
    UNIT_KINDS[name] = UnitKind(validate=validate, build=build)


def resolve_units(
    spec: Mapping[str, Any], *, model: Any, store: Any = None, f_dim: int | None = None
) -> Units:
    """Validate `spec` against its kind's own `UnitKind.validate`, then build it (design
    decision 1: "`resolve_units(spec, *, model, store, f_dim=None)` validates, then builds").
    An unknown `spec["kind"]` fails here, before any kind-specific check or forward pass runs,
    naming the kind and listing the registered ones.

    `f_dim` is the site's ambient width. `Site` declares no width field (`add-model-sites`
    design.md decision 2), so a caller that knows the width of the activations it will read
    (the exemplars producer passes the activations' last axis, an intervention passes the
    site tensor's width) passes it here; a kind that needs it (`neuron`) is rejected without
    a forward pass when it is missing or an index falls outside `[0, f_dim)`
    (`specs/feature-units/spec.md`'s "Units preflight" requirement, "Neuron index out of
    range" scenario)."""
    kind = spec.get("kind")
    entry = UNIT_KINDS.get(kind)
    if entry is None:
        raise ValueError(f"unknown units kind {kind!r}; kinds must be one of {sorted(UNIT_KINDS)}")
    entry.validate(spec, model=model, store=store)
    return entry.build(spec, model=model, store=store, f_dim=f_dim)


def _atoms_sha256(atoms: torch.Tensor) -> str:
    """The sha256 of `atoms`' contiguous float32 CPU bytes (design decision 1: identity
    carries "the sha256 of its atoms"), mirroring `interventions.py::_sha256_of`."""
    array = atoms.detach().cpu().contiguous().to(torch.float32).numpy()
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


# =====================================================================================
# `neuron` (design decision 1)
# =====================================================================================


def _as_index_list(index: Any) -> list[int]:
    """`index` (one int, or a list/tuple of ints) as a plain `list[int]`."""
    if isinstance(index, (list, tuple)):
        return [int(value) for value in index]
    return [int(index)]


def _validate_neuron(spec: Mapping[str, Any], *, model: Any, store: Any = None) -> None:
    """`{kind: neuron, site, index}` (design decision 1). Fails, before any forward pass,
    when `model` is not `Hookable`, `site` is not one of `model.sites()` (naming it and
    listing the declared sites -- the "Unknown site" scenario), or `index` is missing, empty,
    or not a non-negative int (or list of them)."""
    if not isinstance(model, Hookable):
        raise TypeError(f"model {model!r} is missing the required Hookable capability")
    site = spec.get("site")
    if not site:
        raise ValueError("neuron units spec needs 'site'")
    site_map = model.sites()
    if site not in site_map:
        raise ValueError(f"unknown site name {site!r}; declared sites: {sorted(site_map)}")
    index = spec.get("index")
    if index is None:
        raise ValueError("neuron units spec needs 'index'")
    indices = _as_index_list(index)
    if not indices:
        raise ValueError("neuron units spec 'index' must be non-empty")
    for value in indices:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"neuron units 'index' entries must be non-negative ints, got {index!r}"
            )


def _build_neuron(
    spec: Mapping[str, Any], *, model: Any, store: Any = None, f_dim: int | None = None
) -> Units:
    """`atoms` are the requested rows of the site's own identity; `encode(x) = x[..., index]`
    exactly (design decision 1).

    A site's ambient width `F` is nowhere declared statically (`Site` carries no feature-dim
    field, `add-model-sites` design.md decision 2), so `resolve_units` takes it from its own
    caller as `f_dim` (design decision 1, the `neuron` bullet: "the exemplars producer passes
    the activations' last axis, and an intervention passes the site tensor's width") instead
    of discovering it with a forward pass -- a probe was rejected because it needs a per-model-
    family input shape (design decision 1). This function therefore never calls
    `model.encode`: a missing `f_dim` fails naming the site whose width was not given, and an
    index outside `[0, f_dim)` fails naming the valid range, both before `atoms` is built
    (`specs/feature-units/spec.md`'s "Units preflight" requirement, "Neuron index out of
    range" scenario)."""
    site = spec["site"]
    indices = _as_index_list(spec["index"])
    if f_dim is None:
        raise ValueError(
            f"neuron units spec needs 'f_dim' from its caller (site {site!r}'s width is not "
            "declared statically)"
        )
    for value in indices:
        if not (0 <= value < f_dim):
            raise ValueError(
                f"neuron units 'index' {value} is out of range for site {site!r}: "
                f"valid indices are 0..{f_dim - 1}"
            )
    atoms = torch.eye(f_dim, dtype=torch.float32)[indices]

    def encode(x: torch.Tensor) -> torch.Tensor:
        return x[..., indices]

    identity = {
        "kind": "neuron",
        "site": site,
        "artifacts": [],
        "selection": {"index": list(indices)},
        "atoms_sha256": _atoms_sha256(atoms),
    }
    return Units(
        site=site,
        kind="neuron",
        atoms=atoms,
        encode=encode,
        offset=torch.zeros(f_dim, dtype=torch.float32),
        signed=True,
        atom_windows=None,
        identity=identity,
        component_is_exact=True,
    )


# =====================================================================================
# `head` (design decision 1)
# =====================================================================================


def _linear_head_weight_bias(store: Any, artifact_id: str) -> tuple[torch.Tensor, torch.Tensor]:
    """`(W', b')` of a linear head artifact, folded so they apply directly to the site's raw,
    unstandardized activations (moved here verbatim from `core/model/interventions.py`,
    design decision 1; that module's own docstring, reproduced here since every caller reads
    this one now): `param.vector` is `named_parameters` order (`nn.Linear`'s own `weight`
    then `bias`), `out` is `test_pred`'s last axis, and `F = (len(param.vector) - out) / out`
    give the head's raw `(W, b)`, trained on `z = (x - mean) / std`
    (`core/artifacts/heads.py::produce_head`'s own `test_x_t` construction). Since
    `W @ z + b = W @ ((x - mean) / std) + b = (W / std) @ x - (W / std) @ mean + b`, folding
    gives `W' = W / std` (column-wise, one divisor per input feature) and
    `b' = b - W' @ mean`, so every caller (the `head` source, `set_readout`, `jlens`, this
    module's own `head` unit kind) applies `(W', b')` to the raw activation exactly as the
    head reads it -- no caller re-derives this. Raises if the artifact lacks
    `meta["standardization"]`, rather than folding a head silently without it (a head without
    standardization is a producer bug, not a valid intervention source:
    `heads.py::produce_head` always records it for a trained linear head)."""
    artifact = store.get(artifact_id)
    if artifact is None:
        raise ValueError(f"head source: artifact {artifact_id!r} not found in the store")
    kind = artifact.meta.get("inputs", {}).get("kind")
    if kind != "linear":
        raise ValueError(
            f"head source: artifact {artifact_id!r} is not a linear head (kind={kind!r})"
        )
    standardization = artifact.meta.get("standardization")
    if standardization is None:
        raise ValueError(
            f"head source: artifact {artifact_id!r} has no 'standardization' metadata; a "
            "linear head's weight cannot be folded to raw-activation units without it"
        )
    vector = np.asarray(artifact.arrays["param.vector"], dtype=np.float32)
    out = int(artifact.arrays["test_pred"].shape[-1])
    if out <= 0 or (vector.shape[0] - out) % out != 0:
        raise ValueError(
            f"head source: artifact {artifact_id!r} has an inconsistent param.vector "
            f"({vector.shape[0]}) for out={out}"
        )
    f_dim = (vector.shape[0] - out) // out
    weight = torch.as_tensor(vector[: out * f_dim].reshape(out, f_dim))
    bias = torch.as_tensor(vector[out * f_dim :])
    mean = torch.as_tensor(np.asarray(standardization["mean"], dtype=np.float32))
    std = torch.as_tensor(np.asarray(standardization["std"], dtype=np.float32))
    if mean.shape != (f_dim,) or std.shape != (f_dim,):
        raise ValueError(
            f"head source: artifact {artifact_id!r} standardization shape mismatch: "
            f"mean={tuple(mean.shape)} std={tuple(std.shape)} for F={f_dim}"
        )
    folded_weight = weight / std
    folded_bias = bias - folded_weight @ mean
    return folded_weight, folded_bias


def _validate_head(spec: Mapping[str, Any], *, model: Any, store: Any = None) -> None:
    """`{kind: head, artifact, outputs?}` (design decision 1). Fails, before any model
    forward pass, when `store` is missing, the artifact is not found, its own `kind` is not
    `linear` (naming that kind -- the "Non-linear head" scenario), or an `outputs` entry is
    out of the head's own `test_pred` range -- every check reads the artifact already in
    `store`, never the model."""
    if store is None:
        raise ValueError("head units spec needs 'store'")
    artifact_id = spec.get("artifact")
    if not artifact_id:
        raise ValueError("head units spec needs 'artifact'")
    artifact = store.get(artifact_id)
    if artifact is None:
        raise ValueError(f"head units: artifact {artifact_id!r} not found in the store")
    kind = artifact.meta.get("inputs", {}).get("kind")
    if kind != "linear":
        raise ValueError(
            f"head units: artifact {artifact_id!r} is not a linear head (kind={kind!r})"
        )
    outputs = spec.get("outputs")
    if outputs is not None:
        out = int(artifact.arrays["test_pred"].shape[-1])
        for value in outputs:
            if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value < out):
                raise ValueError(
                    f"head units 'outputs' entries must be in range 0..{out - 1}, got {outputs!r}"
                )


def _build_head(
    spec: Mapping[str, Any], *, model: Any, store: Any = None, f_dim: int | None = None
) -> Units:
    """`atoms` are the requested rows of the head's own folded weight; `encode(x)` is the
    head's own prediction, with its standardization folded in (design decision 1: "the site
    is the head's own site").

    `head`'s own width comes from its artifact's trained shape, never a forward pass or its
    caller (design decision 1's `neuron` bullet contrasts the two: "an intervention passes the
    site tensor's width" only where `resolve_units` cannot otherwise know it). When a caller
    passes `f_dim` anyway, it is cross-checked against the head's own width rather than
    ignored outright, so a mismatched caller fails loudly instead of silently reading past the
    head's own trained input."""
    artifact_id = spec["artifact"]
    outputs: Sequence[int] | None = spec.get("outputs")
    artifact = store.get(artifact_id)
    site = artifact.meta["inputs"]["site"]
    weight, bias = _linear_head_weight_bias(store, artifact_id)
    if outputs is not None:
        rows = torch.stack([weight[i] for i in outputs], dim=0)
        biases = torch.stack([bias[i] for i in outputs], dim=0)
    else:
        rows = weight
        biases = bias
    own_f_dim = rows.shape[-1]
    if f_dim is not None and f_dim != own_f_dim:
        raise ValueError(
            f"head units: caller passed f_dim={f_dim} but artifact {artifact_id!r}'s own "
            f"width is {own_f_dim}"
        )

    def encode(x: torch.Tensor) -> torch.Tensor:
        w = rows.to(dtype=x.dtype, device=x.device)
        b = biases.to(dtype=x.dtype, device=x.device)
        return x @ w.transpose(-2, -1) + b

    identity = {
        "kind": "head",
        "site": site,
        "artifacts": [artifact_id],
        "selection": {"outputs": list(outputs) if outputs is not None else None},
        "atoms_sha256": _atoms_sha256(rows),
    }
    return Units(
        site=site,
        kind="head",
        atoms=rows,
        encode=encode,
        offset=torch.zeros(own_f_dim, dtype=torch.float32),
        signed=True,
        atom_windows=None,
        identity=identity,
        component_is_exact=False,
    )


# =====================================================================================
# `jspace` (`add-jspace` design decision 4)
# =====================================================================================


def _last_observed(array: np.ndarray) -> np.ndarray:
    """`(N, T, D) -> (N, D)`, the last observed step of a raw activations array; an already
    `(N, D)` array passes through unchanged. Deliberately not imported from
    `instruments/_common/probes.py::last_observed_step` -- core never imports from
    instruments (`core/model/jspace.py`'s own module docstring: "the reverse, core importing
    from instruments, would invert the layering")."""
    if array.ndim == 3:
        return array[:, -1, :]
    if array.ndim == 2:
        return array
    raise ValueError(f"Expected a (N, D) or (N, T, D) array, got shape {array.shape}")


def _validate_jspace(spec: Mapping[str, Any], *, model: Any, store: Any = None) -> None:
    """`{kind: jspace, lens, vocabulary, site, n_atoms?, randomize?}` (design decision 4).
    Fails, from stored metadata only, before any model loads: the lens artifact is missing,
    `site` is not one of the lens's own sources (naming both -- the "Site outside the lens"
    scenario), the vocabulary artifact is missing, is not `train` activations, or does not
    hold the lens target site (naming both sites -- the "Vocabulary on the wrong site"
    scenario), or `n_atoms` is not a positive int."""
    if store is None:
        raise ValueError("jspace units spec needs 'store'")
    lens_id = spec.get("lens")
    if not lens_id:
        raise ValueError("jspace units spec needs 'lens'")
    lens = store.get(lens_id)
    if lens is None:
        raise ValueError(f"jspace units: lens artifact {lens_id!r} not found in the store")
    lens_inputs = lens.meta.get("inputs", {})
    sources = lens_inputs.get("sources", [])
    target = lens_inputs.get("target")
    site = spec.get("site")
    if not site:
        raise ValueError("jspace units spec needs 'site'")
    if site not in sources:
        raise ValueError(
            f"unknown site {site!r} for lens {lens_id!r}; lens sources: {sorted(sources)}"
        )
    vocab_id = spec.get("vocabulary")
    if not vocab_id:
        raise ValueError("jspace units spec needs 'vocabulary'")
    vocabulary = store.get(vocab_id)
    if vocabulary is None:
        raise ValueError(f"jspace units: vocabulary artifact {vocab_id!r} not found in the store")
    vocab_inputs = vocabulary.meta.get("inputs", {})
    vocab_split = vocab_inputs.get("split")
    if vocab_split != "train":
        raise ValueError(
            f"jspace units: vocabulary artifact {vocab_id!r} split is {vocab_split!r}, "
            "expected 'train'"
        )
    vocab_sites = vocab_inputs.get("sites", [])
    if target not in vocab_sites:
        raise ValueError(
            f"jspace units: vocabulary artifact {vocab_id!r} does not hold lens target "
            f"{target!r} (holds sites: {sorted(vocab_sites)})"
        )
    n_atoms = spec.get("n_atoms", 25)
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, int) or n_atoms < 1:
        raise ValueError(f"jspace units 'n_atoms' must be a positive int, got {n_atoms!r}")
    randomize = spec.get("randomize")
    if randomize is not None and "seed" not in randomize:
        raise ValueError("jspace units 'randomize' needs 'seed'")


def _build_jspace(
    spec: Mapping[str, Any], *, model: Any, store: Any = None, f_dim: int | None = None
) -> Units:
    """Build `jspace` units (design decision 4): the vocabulary's train activations at the
    lens target site, at the lens position, centered on `target_mean` and normalized
    (`clip_vocabulary`) -- or, with `randomize`, a seeded random vocabulary of the same size
    (`random_vocabulary`) -- pulled back through the lens's own `jacobian.<site>`
    (`pullback`). `encode(h)` is `nonneg_matching_pursuit(h - source_mean, atoms, n_atoms)`'s
    coefficients exactly (the "Reading matches the solver" scenario); `offset` is the lens's
    own `source_mean`; `atom_windows` is the vocabulary's own kept window indices, or `None`
    when randomized."""
    lens_id = spec["lens"]
    vocab_id = spec["vocabulary"]
    site = spec["site"]
    n_atoms = int(spec.get("n_atoms", 25))
    randomize = spec.get("randomize")

    lens = store.get(lens_id)
    vocabulary = store.get(vocab_id)
    target = lens.meta["inputs"]["target"]

    jacobian = torch.as_tensor(np.asarray(lens.arrays[f"jacobian.{site}"], dtype=np.float32))
    source_mean = torch.as_tensor(np.asarray(lens.arrays[f"source_mean.{site}"], dtype=np.float32))
    target_mean = torch.as_tensor(np.asarray(lens.arrays["target_mean"], dtype=np.float32))

    target_act = torch.as_tensor(
        _last_observed(np.asarray(vocabulary.arrays[f"act.{target}"])).astype(np.float32)
    )

    if randomize is not None:
        seed = int(randomize["seed"])
        n = int(target_act.shape[0])
        d_target = int(target_act.shape[-1])
        U = random_vocabulary(n, d_target, seed)
        atom_windows: AtomWindows | None = None
        randomize_identity: Mapping[str, Any] | None = {"seed": seed}
    else:
        U, kept_index, _n_dropped = clip_vocabulary(target_act, target_mean)
        window_indices = np.asarray(vocabulary.arrays["window_indices"])
        kept_windows = window_indices[kept_index.detach().cpu().numpy()]
        atom_windows = AtomWindows(
            split=vocab_inputs_split(vocabulary),
            indices=tuple(int(w) for w in kept_windows),
        )
        randomize_identity = None

    atoms, _norms = pullback(U, jacobian)

    def encode(x: torch.Tensor) -> torch.Tensor:
        """`(..., F) -> (..., K)` (`Units.encode`'s own contract), for any leading dims:
        `nonneg_matching_pursuit` only accepts `(B, d)` (`core/model/jspace.py`'s own
        docstring), so every leading dim of `x` is flattened into one batch axis before the
        solver runs and restored on its output afterward -- the same flatten/restore
        `core/artifacts/exemplars.py::_token_readings` used to do at its own call site before
        this fix moved it to the units boundary, where every caller gets it for free."""
        centered = x - source_mean.to(dtype=x.dtype, device=x.device)
        leading_shape = centered.shape[:-1]
        flat = centered.reshape(-1, centered.shape[-1])
        coef, _residual = nonneg_matching_pursuit(
            flat, atoms.to(dtype=x.dtype, device=x.device), n_atoms
        )
        return coef.reshape(*leading_shape, coef.shape[-1])

    identity = {
        "kind": "jspace",
        "site": site,
        "artifacts": [lens_id, vocab_id],
        "selection": {"n_atoms": n_atoms, "randomize": randomize_identity},
        "atoms_sha256": _atoms_sha256(atoms),
    }
    return Units(
        site=site,
        kind="jspace",
        atoms=atoms,
        encode=encode,
        offset=source_mean,
        signed=False,
        atom_windows=atom_windows,
        identity=identity,
        component_is_exact=True,
    )


def vocab_inputs_split(vocabulary: Any) -> str:
    """The `train` split name stored on a vocabulary artifact's own `meta["inputs"]`
    (`_build_jspace`'s own helper, split out only for readability)."""
    return str(vocabulary.meta["inputs"]["split"])


# =====================================================================================
# `sae` (`add-sae` design.md decision 4;
# project rules "SAE units")
# =====================================================================================

#: The arrays an `sae` producer artifact must carry (`core/artifacts/sae.py::produce_sae`'s
#: own stored schema) -- checked here so a units spec pointed at some other artifact fails
#: naming the missing array, before any model forward pass.
_SAE_REQUIRED_ARRAYS: tuple[str, ...] = (
    "W_enc",
    "b_enc",
    "W_dec",
    "b_dec",
    "mu",
    "scale",
    "feature.max_code",
)


def _validate_sae(spec: Mapping[str, Any], *, model: Any, store: Any = None) -> None:
    """`{kind: sae, artifact, features?, randomize?}` (design decision 4). Fails, from stored
    metadata only, before any model loads: the artifact is missing, it does not carry every
    array `produce_sae` stores (naming the missing one -- the "not an SAE artifact" case),
    `features` is empty or holds an index outside `[0, K)` where `K` is the decoder's own row
    count, or `randomize` is given without a `seed` (failure mode "a random kind that is not
    seeded")."""
    if store is None:
        raise ValueError("sae units spec needs 'store'")
    artifact_id_ = spec.get("artifact")
    if not artifact_id_:
        raise ValueError("sae units spec needs 'artifact'")
    artifact = store.get(artifact_id_)
    if artifact is None:
        raise ValueError(f"sae units: artifact {artifact_id_!r} not found in the store")
    missing = [name for name in _SAE_REQUIRED_ARRAYS if name not in artifact.arrays]
    if missing:
        raise ValueError(
            f"sae units: artifact {artifact_id_!r} is not an SAE artifact "
            f"(missing arrays: {missing})"
        )
    n_features = int(np.asarray(artifact.arrays["W_dec"]).shape[0])
    features = spec.get("features")
    if features is not None:
        indices = _as_index_list(features)
        if not indices:
            raise ValueError("sae units 'features' must be non-empty when given")
        for value in indices:
            if not (0 <= value < n_features):
                raise ValueError(
                    f"sae units 'features' index {value} is out of range for artifact "
                    f"{artifact_id_!r}: valid indices are 0..{n_features - 1}"
                )
    randomize = spec.get("randomize")
    if randomize is not None and "seed" not in randomize:
        raise ValueError("sae units 'randomize' needs 'seed'")


def _build_sae(
    spec: Mapping[str, Any], *, model: Any, store: Any = None, f_dim: int | None = None
) -> Units:
    """Build `sae` units (design decision 4): raw-unit atoms `scale * W_dec[features]`,
    `encode` running the SAE's own full-`K` TopK before restricting to `features` (task 3.1's
    own "features restricting before TopK, which changes which codes fire" failure mode),
    offset `mu + scale * b_dec`, and `code_max = feature.max_code[features]`.

    With `randomize`, the atoms are seeded Gaussian unit rows of the same `(K, F)` shape and
    `encode` is TopK of `ReLU` of their correlations with the input centered on `mu` -- the
    random-dictionary control (design decision 4); `code_max` is `None` there since a random
    dictionary was never fit and carries no stored maximum.

    Imports `topk_activation` locally (not at module scope): `core/artifacts/sae.py` itself
    imports `core/artifacts/activations.py`, which imports this module's own `resolve_units`
    (`core/model/interventions.py`'s own re-export chain), so a module-level import here would
    be circular -- by the time any caller actually resolves `sae` units, `core/artifacts/sae.py`
    has always already finished importing."""
    from worldmodel_dx.core.artifacts.sae import topk_activation

    artifact_id_ = spec["artifact"]
    artifact = store.get(artifact_id_)
    site = artifact.meta["inputs"]["site"]
    k = int(artifact.meta["inputs"]["k"])
    features = spec.get("features")
    randomize = spec.get("randomize")

    w_dec = torch.as_tensor(np.asarray(artifact.arrays["W_dec"], dtype=np.float32))
    b_dec = torch.as_tensor(np.asarray(artifact.arrays["b_dec"], dtype=np.float32))
    mu = torch.as_tensor(np.asarray(artifact.arrays["mu"], dtype=np.float32))
    scale = float(np.asarray(artifact.arrays["scale"]).item())
    n_features, own_f_dim = w_dec.shape
    if f_dim is not None and f_dim != own_f_dim:
        raise ValueError(
            f"sae units: caller passed f_dim={f_dim} but artifact {artifact_id_!r}'s own "
            f"width is {own_f_dim}"
        )
    indices = _as_index_list(features) if features is not None else list(range(n_features))

    if randomize is not None:
        seed = int(randomize["seed"])
        generator = torch.Generator().manual_seed(seed)
        raw_atoms = torch.randn(n_features, own_f_dim, generator=generator)
        raw_atoms = raw_atoms / raw_atoms.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        atoms = raw_atoms[indices]
        offset = mu

        def encode(x: torch.Tensor) -> torch.Tensor:
            centered = x - mu.to(dtype=x.dtype, device=x.device)
            pre_full = torch.relu(
                centered @ raw_atoms.to(dtype=x.dtype, device=x.device).transpose(-2, -1)
            )
            codes_full = topk_activation(pre_full, k)
            return codes_full[..., indices]

        selected_code_max = None
        randomize_identity: Mapping[str, Any] | None = {"seed": seed}
    else:
        w_enc = torch.as_tensor(np.asarray(artifact.arrays["W_enc"], dtype=np.float32))
        b_enc = torch.as_tensor(np.asarray(artifact.arrays["b_enc"], dtype=np.float32))
        max_code = torch.as_tensor(
            np.asarray(artifact.arrays["feature.max_code"], dtype=np.float32)
        )
        atoms = scale * w_dec[indices]
        offset = mu + scale * b_dec

        def encode(x: torch.Tensor) -> torch.Tensor:
            x_tilde = (x - mu.to(dtype=x.dtype, device=x.device)) / scale
            pre_full = (x_tilde - b_dec.to(dtype=x.dtype, device=x.device)) @ w_enc.to(
                dtype=x.dtype, device=x.device
            ) + b_enc.to(dtype=x.dtype, device=x.device)
            codes_full = topk_activation(pre_full, k)
            return codes_full[..., indices]

        selected_code_max = max_code[indices]
        randomize_identity = None

    identity = {
        "kind": "sae",
        "site": site,
        "artifacts": [artifact_id_],
        "selection": {"features": list(indices), "randomize": randomize_identity},
        "atoms_sha256": _atoms_sha256(atoms),
    }
    return Units(
        site=site,
        kind="sae",
        atoms=atoms,
        encode=encode,
        offset=offset,
        signed=False,
        atom_windows=None,
        identity=identity,
        component_is_exact=True,
        code_max=selected_code_max,
    )


# =====================================================================================
# `inlp` (`add-inlp` design.md decision 7;
# project rules "INLP units")
# =====================================================================================


def _inlp_ranks(artifact: Any, artifact_id_: str, site: str) -> np.ndarray:
    """`rank.<site>` of an `inlp` artifact, or a `ValueError` naming the artifact and the
    missing site when it never ran that site -- read from stored arrays only, no forward
    pass."""
    key = f"rank.{site}"
    if key not in artifact.arrays:
        sites = sorted(artifact.meta.get("sites", {}))
        raise ValueError(
            f"inlp units: site {site!r} is not in artifact {artifact_id_!r}; "
            f"artifact sites: {sites}"
        )
    return np.asarray(artifact.arrays[key], dtype=np.int64)


def _validate_inlp(spec: Mapping[str, Any], *, model: Any, store: Any = None) -> None:
    """`{kind: inlp, artifact, site, rounds?}` (design decision 7). Fails, from stored
    metadata only, before any forward pass: `store` is missing, the artifact is not found,
    `site` is not one of the artifact's own sites (naming it and listing the artifact's sites
    -- the "Site not in the artifact" scenario), or `rounds` is not a positive int or exceeds
    the artifact's own round count (naming the artifact and its round count -- the "Rounds out
    of range" scenario)."""
    if store is None:
        raise ValueError("inlp units spec needs 'store'")
    artifact_id_ = spec.get("artifact")
    if not artifact_id_:
        raise ValueError("inlp units spec needs 'artifact'")
    artifact = store.get(artifact_id_)
    if artifact is None:
        raise ValueError(f"inlp units: artifact {artifact_id_!r} not found in the store")
    site = spec.get("site")
    if not site:
        raise ValueError("inlp units spec needs 'site'")
    ranks = _inlp_ranks(artifact, artifact_id_, site)
    n_rounds = int(ranks.shape[0])
    rounds = spec.get("rounds")
    if rounds is not None:
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            raise ValueError(f"inlp units 'rounds' must be a positive int, got {rounds!r}")
        if rounds > n_rounds:
            raise ValueError(
                f"inlp units: 'rounds' {rounds} exceeds artifact {artifact_id_!r}'s own "
                f"round count {n_rounds}"
            )


def _build_inlp(
    spec: Mapping[str, Any], *, model: Any, store: Any = None, f_dim: int | None = None
) -> Units:
    """Build `inlp` units (design decision 7): `atoms` are the rows of `Q[:, :k]ᵀ`, `k` the
    cumulative rank of the first `rounds` rounds (all rounds when absent -- the failure mode
    "atoms taken from columns beyond `rounds`" is exactly slicing `basis` past `k`);
    `encode(x) = (x - mean) @ Q[:, :k]`; `offset` is the artifact's own train `mean` (the
    failure mode "offset zero instead of the train mean"); `component_is_exact` is `True`
    since `Q`'s columns are orthonormal (`run_inlp_sequence`'s own QR construction), so
    `component(x) = encode(x) @ atoms` is the exact orthogonal projection `scale_units`
    (design decision 5's amnesic counterfactual) and `set_readout` both rely on."""
    artifact_id_ = spec["artifact"]
    site = spec["site"]
    rounds = spec.get("rounds")
    artifact = store.get(artifact_id_)
    ranks = _inlp_ranks(artifact, artifact_id_, site)
    n_rounds = int(ranks.shape[0])
    used_rounds = int(rounds) if rounds is not None else n_rounds
    k = int(ranks[:used_rounds].sum()) if used_rounds > 0 else 0

    basis_full = torch.as_tensor(np.asarray(artifact.arrays[f"basis.{site}"], dtype=np.float32))
    mean = torch.as_tensor(np.asarray(artifact.arrays[f"mean.{site}"], dtype=np.float32))
    q = basis_full[:, :k]
    own_f_dim = q.shape[0]
    if f_dim is not None and f_dim != own_f_dim:
        raise ValueError(
            f"inlp units: caller passed f_dim={f_dim} but artifact {artifact_id_!r}'s own "
            f"width is {own_f_dim}"
        )
    atoms = q.transpose(0, 1).contiguous()

    def encode(x: torch.Tensor) -> torch.Tensor:
        m = mean.to(dtype=x.dtype, device=x.device)
        qd = q.to(dtype=x.dtype, device=x.device)
        return (x - m) @ qd

    identity = {
        "kind": "inlp",
        "site": site,
        "artifacts": [artifact_id_],
        "selection": {"rounds": used_rounds},
        "atoms_sha256": _atoms_sha256(atoms),
    }
    return Units(
        site=site,
        kind="inlp",
        atoms=atoms,
        encode=encode,
        offset=mean,
        signed=True,
        atom_windows=None,
        identity=identity,
        component_is_exact=True,
    )


register_unit_kind("neuron", validate=_validate_neuron, build=_build_neuron)
register_unit_kind("head", validate=_validate_head, build=_build_head)
register_unit_kind("jspace", validate=_validate_jspace, build=_build_jspace)
register_unit_kind("sae", validate=_validate_sae, build=_build_sae)
register_unit_kind("inlp", validate=_validate_inlp, build=_build_inlp)
