"""Declarative interventions at named model sites.

One vocabulary of edits -- `add`, `project_out`, `ablate`, `scale`, `set_readout` -- applied at
the positions `where` selects, on top of the sites `core/model/sites.py` already declares.
`resolve_interventions` turns declarations (plain dicts) into `ResolvedIntervention`s: it loads
`vector`/`random` sources directly, and `head`/`mean` sources from an `ArtifactStore` (design
decision 4); `apply_interventions` is a context manager, built on `sites.py::steer_sites`, that
composes every resolved intervention for a site, in list order, into one edit function per site
(design decision 1: "Composition on one site is the caller's -- here, list order -- and it
enters identity").

Producers (task 2 of this change) call `resolve_interventions` once per request, add
`[r.identity for r in resolved]` to their identity inputs under the key `"interventions"` only
when the list is non-empty (so an absent-interventions request keeps its current artifact id),
and wrap every model call in `apply_interventions`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.model.protocol import Hookable, Site
from worldmodel_dx.core.model.sites import steer_sites

#: `(W', b')` of a linear head artifact, folded to the site's raw activation units. Moved to
#: `core/model/units.py` (`add-unit-exemplars` design.md decision 1: "the fold reuses
#: `interventions.py::_linear_head_weight_bias`, which moves to `units.py` and is re-exported
#: from `interventions.py` so that there is a single fold") -- re-exported here under its
#: previous name so every call site below, and every external importer, is unchanged.
from worldmodel_dx.core.model.units import Units, _linear_head_weight_bias, resolve_units
from worldmodel_dx.core.model.views import View

#: Ops this module implements (design decision 2; `scale_units` -- `add-jspace` design.md
#: decision 5 -- resolves its `units` through `resolve_units`, never through `SOURCE_KINDS`;
#: `set_code` -- `add-sae` design.md decision 5 -- resolves its `units` the same way).
OPS: tuple[str, ...] = (
    "add",
    "project_out",
    "ablate",
    "scale",
    "set_readout",
    "scale_units",
    "set_code",
)

#: `ablate`'s `mode` values (design decision 2).
ABLATE_MODES: tuple[str, ...] = ("zero", "mean")

#: `where` values allowed per `Site.layout` (design decision 3). `clip_tokens`
#: (`add-input-views` design.md decision 6, task 3.1) shares `frame_tokens`'s own values:
#: `where` keeps its meaning on the raw tensor -- `cls` edits the prefix's own clip token,
#: `patches` edits every slot's own patch tokens, `all` edits the whole raw tensor.
WHERE_BY_LAYOUT: dict[str, tuple[str, ...]] = {
    "frame_tokens": ("all", "cls", "patches"),
    "clip_tokens": ("all", "cls", "patches"),
    "frame": ("all",),
    "sequence": ("all", "last"),
    "sequence_flat": ("all",),
}

#: Source kinds `resolve_interventions` accepts (design decision 4; `jlens`:
#: `add-jacobian-lens` design.md decision 5).
SOURCE_KINDS: tuple[str, ...] = ("head", "jlens", "mean", "random", "vector")


@dataclass(frozen=True)
class ResolvedIntervention:
    """One intervention, fully resolved to tensors ready for `apply_interventions`.

    Attributes:
        site: The canonical site name (as declared by `model.sites()`).
        op: One of `OPS`.
        where: One of `WHERE_BY_LAYOUT[layout]`.
        layout: The site's `Site.layout`, resolved once here so `apply_interventions` never
            needs the model again.
        prefix: The site's `Site.prefix` (backbone-adapter design.md decision 5), resolved
            once here so `where: patches` covers the site's own leading tokens instead of a
            hardcoded `1:`. Defaults to `1`, matching every site declared before that field
            existed.
        tensors: The op's resolved tensor arguments (e.g. `{"v": ...}`, `{"Q": ...}`,
            `{"weight": ..., "bias": ..., "target": ...}`).
        scalars: The op's resolved scalar arguments (e.g. `{"alpha": 1.0}`, `{"mode": "zero"}`).
        units: The resolved `Units` for `scale_units` (`add-jspace` design decision 5), `None`
            for every other op -- kept off `tensors`/`scalars` since it is neither a plain
            tensor nor a JSON-safe scalar.
        identity: A JSON-safe description of this intervention for a producer's own identity
            inputs (design decision 1): op, where, site, every scalar, the source's own
            description (artifact id, seed, or inline length) and each tensor's sha256.
    """

    site: str
    op: str
    where: str
    layout: str
    prefix: int = 1
    tensors: Mapping[str, torch.Tensor] = field(default_factory=dict)
    scalars: Mapping[str, Any] = field(default_factory=dict)
    units: Units | None = None
    identity: Mapping[str, Any] = field(default_factory=dict)


# =====================================================================================
# where / layout (design decision 3)
# =====================================================================================


def _validate_where(site_name: str, layout: str, where: str, *, cls: bool = True) -> None:
    """Validate `where` against `layout`'s allowed values (design decision 3), and -- for
    `frame_tokens` -- against the resolved site's own `cls` (backbone-adapter design.md
    decision 5, "Token reduction and positions respect the declared prefix"): `where: cls` is
    rejected, naming `site_name` and the missing CLS token, on a site that declares none."""
    allowed = WHERE_BY_LAYOUT.get(layout)
    if allowed is None:
        raise ValueError(f"site {site_name!r} has an unsupported layout {layout!r}")
    if where not in allowed:
        raise ValueError(
            f"site {site_name!r} has layout {layout!r}; where must be one of {allowed}, "
            f"got {where!r}"
        )
    if where == "cls" and not cls:
        raise ValueError(f"where='cls' requires a CLS token; site {site_name!r} declares none")


def _resolve_site(model: object, site_name: str, mode: str | None = None) -> Site:
    """`model.sites(mode)[site_name]`, after checking `model` is `Hookable` and declares
    `site_name` -- the same checks `sites.py::_resolve_sites` makes, so a bad site name fails
    the same way here as it would inside `steer_sites`. `mode` (`add-input-views` design.md
    decision 6, task 3.1) resolves the site against a model's own mode-specific site map --
    e.g. `clip_tokens` layout in clip mode -- defaulting to the model's native mode."""
    if not isinstance(model, Hookable):
        raise TypeError(f"model {model!r} is missing the required Hookable capability")
    # `mode is None` calls `model.sites()` with no argument at all (not `model.sites(None)`),
    # so a `Hookable` double whose `sites()` takes no mode parameter -- valid before this
    # change added one -- still works when no view is in play; a caller that actually wants a
    # specific mode passes it explicitly.
    site_map = model.sites(mode) if mode is not None else model.sites()
    if site_name not in site_map:
        raise ValueError(f"unknown site name {site_name!r}; declared sites: {sorted(site_map)}")
    return site_map[site_name]


def _apply_at(
    x: torch.Tensor, *, where: str, layout: str, fn: Callable, prefix: int = 1
) -> torch.Tensor:
    """Apply `fn` (a same-shape edit over the last axis) at the positions `where` selects for
    `layout` (design decision 3): the whole tensor for `frame`/`sequence_flat` (only `all` is
    valid there); `frame_tokens`/`clip_tokens` (`add-input-views` design.md decision 6, task
    3.1: `where` keeps its meaning on the raw tensor) select token 0 (`cls`) or tokens
    `prefix:` (`patches`, backbone-adapter design.md decision 5 -- `prefix=1` matches every
    site declared before that field existed, so this is exactly the previous `1:`; for
    `clip_tokens`, `prefix:` covers every slot's own patch tokens, never the clip token);
    `sequence` selects position -1 on axis 1 (`last`). Positions not selected are left
    untouched."""
    if layout in ("frame", "sequence_flat"):
        return fn(x)
    if layout in ("frame_tokens", "clip_tokens"):
        if where == "all":
            return fn(x)
        out = x.clone()
        if where == "cls":
            out[:, 0, :] = fn(x[:, 0, :])
        else:  # "patches"
            out[:, prefix:, :] = fn(x[:, prefix:, :])
        return out
    if layout == "sequence":
        if where == "all":
            return fn(x)
        out = x.clone()
        out[:, -1, :] = fn(x[:, -1, :])  # "last"
        return out
    raise ValueError(f"unsupported layout {layout!r}")


# =====================================================================================
# ops (design decision 2) -- each returns `fn(x) -> x`, over the last axis, in float32
# =====================================================================================


def op_add(v: torch.Tensor, alpha: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """`x + alpha * v`."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        return x + alpha * v.to(dtype=x.dtype, device=x.device)

    return fn


def op_project_out(Q: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """`x - (x @ Q) Q^T`, `Q`: `(F, k)` with orthonormal columns."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        q = Q.to(dtype=x.dtype, device=x.device)
        coeffs = x @ q
        return x - coeffs @ q.transpose(-2, -1)

    return fn


def op_ablate(mode: str, mu: torch.Tensor | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    """`0` for `mode="zero"`, `mu` for `mode="mean"`."""
    if mode not in ABLATE_MODES:
        raise ValueError(f"ablate mode must be one of {ABLATE_MODES}, got {mode!r}")
    if mode == "mean" and mu is None:
        raise ValueError("ablate mode 'mean' needs a resolved 'mean' source")

    def fn(x: torch.Tensor) -> torch.Tensor:
        if mode == "zero":
            return torch.zeros_like(x)
        return mu.to(dtype=x.dtype, device=x.device).expand_as(x).clone()

    return fn


def op_scale(factor: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """`factor * x`."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        return factor * x

    return fn


def op_set_readout(
    weight: torch.Tensor, bias: torch.Tensor, target: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """`x + (y* - (x W^T + b)) (W^+)^T`, the minimal-norm edit that makes a linear head with
    parameters `weight` (`(out, F)`), `bias` (`(out,)`) read `target` (`y*`, `(out,)`) -- the
    Moore-Penrose pseudoinverse `W^+` gives the minimal-norm solution to the (generally
    underdetermined, `F > out`) linear system for the edit (design decision 2)."""
    pinv = torch.linalg.pinv(weight.to(torch.float64)).to(torch.float32)  # (F, out)

    def fn(x: torch.Tensor) -> torch.Tensor:
        w = weight.to(dtype=x.dtype, device=x.device)
        b = bias.to(dtype=x.dtype, device=x.device)
        y_star = target.to(dtype=x.dtype, device=x.device)
        pred = x @ w.transpose(-2, -1) + b
        residual = y_star - pred
        return x + residual @ pinv.to(dtype=x.dtype, device=x.device).transpose(-2, -1)

    return fn


def op_scale_units(
    units: Units, a: float, b: float, select: Sequence[int] | None
) -> Callable[[torch.Tensor], torch.Tensor]:
    """`x' = offset + a*c + b*(x - offset - c)`, `c = coef @ atoms` with `coef = units.encode(x)`
    zeroed outside `select` (`add-jspace` design decision 5). `select=None` keeps every unit,
    so `c` is the units' full component and `a = b = 1` is exactly the identity. With `select`,
    `x - offset - c` still subtracts only the selected units (`coef` is zeroed outside `select`
    before `c` is computed), so `a = 0` on a subset removes exactly those atoms and leaves the
    rest of `x` untouched."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        offset = units.offset.to(dtype=x.dtype, device=x.device)
        atoms = units.atoms.to(dtype=x.dtype, device=x.device)
        coef = units.encode(x)
        if select is not None:
            mask = torch.zeros(coef.shape[-1], dtype=coef.dtype, device=coef.device)
            mask[list(select)] = 1.0
            coef = coef * mask
        c = coef @ atoms
        return offset + a * c + b * (x - offset - c)

    return fn


def op_set_code(
    units: Units, values: Mapping[int, float]
) -> Callable[[torch.Tensor], torch.Tensor]:
    """`x' = x + Σ_{j ∈ values} (c_j - code_j(x)) a_j` (`add-sae` design decision 5): only the
    units named in `values` are edited, each to its own resolved target `c_j` (a plain number,
    or `m` times the unit's stored maximum, already resolved to a number by
    `resolve_interventions` before this closure is built). The edit is additive on top of `x`
    -- never a replacement of `x` by the units' own reconstruction (the "the edit replacing `x`
    with the reconstruction" failure mode) -- so every unit not named in `values`, and
    everything the units do not reconstruct at all, is left exactly as `x` already has it."""

    def fn(x: torch.Tensor) -> torch.Tensor:
        atoms = units.atoms.to(dtype=x.dtype, device=x.device)
        codes = units.encode(x)
        delta = torch.zeros_like(x)
        for index, target in values.items():
            atom = atoms[index]
            current = codes[..., index]
            delta = delta + (target - current).unsqueeze(-1) * atom
        return x + delta

    return fn


def _build_edit(resolved: ResolvedIntervention) -> Callable[[torch.Tensor], torch.Tensor]:
    """The op's own `fn(x) -> x`, restricted to `resolved.where`/`resolved.layout` by
    `_apply_at`."""
    op = resolved.op
    if op == "add":
        inner = op_add(resolved.tensors["v"], float(resolved.scalars.get("alpha", 1.0)))
    elif op == "project_out":
        inner = op_project_out(resolved.tensors["Q"])
    elif op == "ablate":
        inner = op_ablate(resolved.scalars["mode"], resolved.tensors.get("mu"))
    elif op == "scale":
        inner = op_scale(float(resolved.scalars["factor"]))
    elif op == "set_readout":
        inner = op_set_readout(
            resolved.tensors["weight"], resolved.tensors["bias"], resolved.tensors["target"]
        )
    elif op == "scale_units":
        inner = op_scale_units(
            resolved.units,
            float(resolved.scalars["a"]),
            float(resolved.scalars["b"]),
            resolved.scalars.get("select"),
        )
    elif op == "set_code":
        inner = op_set_code(resolved.units, resolved.scalars["values"])
    else:
        raise ValueError(f"unknown op {op!r}; ops must be one of {OPS}")

    def edit(x: torch.Tensor) -> torch.Tensor:
        return _apply_at(
            x, where=resolved.where, layout=resolved.layout, fn=inner, prefix=resolved.prefix
        )

    return edit


# =====================================================================================
# sources (design decision 4)
# =====================================================================================


def _orthonormalize(vectors: torch.Tensor) -> torch.Tensor:
    """`vectors`: `(k, F)`, any (possibly non-orthonormal, possibly rank-deficient) rows ->
    `(F, r)` orthonormal columns spanning their span, `r <= k` (QR, reduced mode, in float64
    for numerical stability, cast back to float32)."""
    q, _ = torch.linalg.qr(vectors.to(torch.float64).transpose(-2, -1), mode="reduced")
    return q.to(torch.float32)


def _resolve_random(seed: int, k: int, f_dim: int) -> torch.Tensor:
    """A seeded Gaussian draw, `(k, F)`, orthonormalized into `(F, k)` orthonormal columns
    (design decision 4) -- deterministic in `seed` alone, so two resolutions with the same
    seed and `k` are bitwise identical (the reproducibility failure mode)."""
    generator = torch.Generator().manual_seed(int(seed))
    raw = torch.randn(int(k), int(f_dim), generator=generator)
    return _orthonormalize(raw)


def _resolve_vector(values: Sequence[float], f_dim: int | None) -> torch.Tensor:
    vector = torch.as_tensor(list(values), dtype=torch.float32)
    if f_dim is not None and vector.shape != (f_dim,):
        raise ValueError(f"vector source must have length {f_dim}, got {tuple(vector.shape)}")
    return vector


def _resolve_inlp_rows(
    store: Any, artifact_id: str, site: str, rounds: int | None
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """`(weight, bias, used_rounds, rank_per_round)` of an `inlp` artifact's first `rounds`
    rounds at `site` (`add-inlp` design.md decision 8): the stacked raw-unit `weight.<site>`/
    `bias.<site>` rows of those rounds, plus the resolved round count and each round's own rank
    (constant across a sequence's rounds -- its task is fixed for the whole run). `rounds=None`
    uses every round the artifact ran."""
    artifact = store.get(artifact_id)
    if artifact is None:
        raise ValueError(f"inlp source: artifact {artifact_id!r} not found in the store")
    rank_key = f"rank.{site}"
    if rank_key not in artifact.arrays:
        sites = sorted(artifact.meta.get("sites", {}))
        raise ValueError(
            f"inlp source: site {site!r} is not in artifact {artifact_id!r}; "
            f"artifact sites: {sites}"
        )
    ranks = np.asarray(artifact.arrays[rank_key], dtype=np.int64)
    n_rounds = int(ranks.shape[0])
    used_rounds = int(rounds) if rounds is not None else n_rounds
    if used_rounds < 1 or used_rounds > n_rounds:
        raise ValueError(
            f"inlp source: 'rounds' {used_rounds} exceeds artifact {artifact_id!r}'s own "
            f"round count {n_rounds}"
        )
    rank_per_round = int(ranks[0])
    k = int(ranks[:used_rounds].sum())
    weight = torch.as_tensor(np.asarray(artifact.arrays[f"weight.{site}"], dtype=np.float32)[:k])
    bias = torch.as_tensor(np.asarray(artifact.arrays[f"bias.{site}"], dtype=np.float32)[:k])
    return weight, bias, used_rounds, rank_per_round


def _resolve_head_rows(store: Any, artifact_id: str, outputs: Sequence[int] | None) -> torch.Tensor:
    """The requested output rows of a linear head's weight, `(len(outputs), F)` (design
    decision 4: "rows of a linear head's weight, by artifact id"); every row when `outputs` is
    absent."""
    weight, _bias = _linear_head_weight_bias(store, artifact_id)
    if outputs is None:
        return weight
    rows = [weight[i] for i in outputs]
    return torch.stack(rows, dim=0)


def _resolve_jlens_rows(
    store: Any,
    lens_artifact_id: str,
    head_artifact_id: str,
    site: str,
    outputs: Sequence[int] | None,
) -> torch.Tensor:
    """The requested head rows of a `jacobian_lens` artifact's `site`, pulled back through that
    site's own Jacobian (`add-jacobian-lens` design.md decision 5): `Jᵀ w` for each folded head
    row `w`, `(len(outputs), F)` (`F` = `site`'s own width), every row when `outputs` is absent
    -- the same row-selection convention `_resolve_head_rows` uses for a plain `head` source.

    `jacobian.<site>` is stored `(d_target, d_source)` (`core/artifacts/jacobian_lens.py`'s own
    module docstring); a head row `w`, `(d_target,)`, gives `w @ J = (Jᵀ w)ᵀ`, the same vector
    `Jᵀ w` `resolve_interventions`'s own row-stacking (`op == 'add'` takes exactly one row,
    `op == 'project_out'` orthonormalizes every row) then treats identically to a plain `head`
    source's own rows."""
    lens_artifact = store.get(lens_artifact_id)
    if lens_artifact is None:
        raise ValueError(f"jlens source: lens artifact {lens_artifact_id!r} not found in the store")
    lens_sources = lens_artifact.meta.get("inputs", {}).get("sources", [])
    if site not in lens_sources:
        raise ValueError(
            f"jlens source: site {site!r} is not a source of lens {lens_artifact_id!r}; "
            f"lens sources: {sorted(lens_sources)}"
        )
    lens_target = lens_artifact.meta.get("inputs", {}).get("target")
    head_artifact = store.get(head_artifact_id)
    if head_artifact is None:
        raise ValueError(f"jlens source: head artifact {head_artifact_id!r} not found in the store")
    head_site = head_artifact.meta.get("inputs", {}).get("site")
    if head_site != lens_target:
        raise ValueError(
            f"jlens source: head {head_artifact_id!r} is on site {head_site!r}, which does not "
            f"match lens {lens_artifact_id!r}'s own target {lens_target!r}"
        )
    jacobian = torch.as_tensor(
        np.asarray(lens_artifact.arrays[f"jacobian.{site}"], dtype=np.float32)
    )  # (d_target, d_source)
    weight, _bias = _linear_head_weight_bias(store, head_artifact_id)  # (out, d_target)
    rows = weight if outputs is None else torch.stack([weight[i] for i in outputs], dim=0)
    return rows @ jacobian  # (k, d_target) @ (d_target, d_source) -> (k, d_source), row i = Jᵀ w_i


def _reduce_mean_positions(
    raw: torch.Tensor, *, where: str, layout: str, prefix: int = 1
) -> torch.Tensor:
    """`raw`: the site's own array (`tokens="all"` for a token site), averaged over every axis
    but the last (windows, frames, and the token/context axis restricted to `where`) -- the
    `mean` source (design decision 4: "averaged over windows and the `where` positions").
    `patches` covers tokens `prefix:` (backbone-adapter design.md decision 5); `prefix=1`
    matches every site declared before that field existed, so this is exactly the previous
    `1:`."""
    if layout in ("frame", "sequence_flat"):
        return raw.reshape(-1, raw.shape[-1]).mean(dim=0)
    if layout == "frame_tokens":
        if where == "cls":
            selected = raw[..., 0, :]
        elif where == "patches":
            selected = raw[..., prefix:, :]
        else:  # "all"
            selected = raw
        return selected.reshape(-1, raw.shape[-1]).mean(dim=0)
    if layout == "clip_tokens":
        # `_resolve_mean` always reads a `clip_tokens` site with `tokens="all"`
        # (`add-input-views` design.md decision 6), which already excludes the prefix's own
        # clip token (`activations.py::_reduce_clip_tokens`) -- so `raw` here holds only
        # per-slot patch tokens, and no further prefix slicing applies (unlike `frame_tokens`,
        # whose own `tokens="all"` keeps the prefix). `where` does not further narrow it: a
        # `mean` source over a clip site averages every one of its own patch tokens.
        return raw.reshape(-1, raw.shape[-1]).mean(dim=0)
    if layout == "sequence":
        selected = raw[..., -1, :] if where == "last" else raw
        return selected.reshape(-1, raw.shape[-1]).mean(dim=0)
    raise ValueError(f"unsupported layout {layout!r}")


def _resolve_mean(
    *,
    site: str,
    where: str,
    layout: str,
    prefix: int = 1,
    model: object,
    store: Any,
    dataset: Any,
    composition: Any,
    model_identity: Mapping[str, Any],
    split: str,
    device: Any,
    benchmark_adapter: Any = None,
    benchmark_frames: int | None = None,
    mode: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The site's mean at `where`'s positions, computed from an activations artifact produced
    *without* interventions resolved (design decision 4: "no recursion"), plus that mean's own
    identity (`add-benchmarks` design decision 10).

    Two branches, chosen by whether `benchmark_adapter` is given -- never by whether `dataset`
    is (`add-benchmarks` spec.md "A `mean` source SHALL be the site's mean over the benchmark's
    train split, even when the run also names a dataset"):

    - `benchmark_adapter` given: the mean comes from `produce_benchmark_activations` over the
      benchmark's own train split (never `split`, and never `dataset`/`composition`, even when
      given) with `frames=benchmark_frames` and the site at `tokens="all"`, no interventions.
      Identity: `{"kind": "mean", "source": "benchmark", "split": "train", "activations": <id>}`.
    - otherwise (the window branch, unchanged): the mean comes from `produce_activations` over
      `dataset`'s `split`. Identity: `{"kind": "mean", "split": split, "activations": <id>}`.

    `mode` (`add-input-views` design.md decision 6, task 3.1 review fix) is the same mode
    `resolve_interventions` resolved this source's own site against: it is threaded into a
    `View(mode=mode)` and passed to `produce_activations`/`produce_benchmark_activations` as
    `view`, so the raw tensor `_reduce_mean_positions` reduces is captured under that same
    mode -- a `clip_tokens` layout (`mode="clip"`) then already excludes the prefix's own clip
    token (`activations.py::_reduce_clip_tokens`), instead of silently averaging a
    `frame_tokens` capture (the default view's layout) that still carries the CLS/clip token as
    if it were already stripped. `mode=None` keeps the previous, no-view call exactly.

    Requires `store`/`model_identity` always; the window branch also requires `dataset`/
    `composition`, the benchmark branch also requires `benchmark_frames` -- a caller missing
    what its branch needs gets a clear error naming it."""
    view = View(mode=mode) if mode is not None else None
    if benchmark_adapter is not None:
        missing = [
            name
            for name, value in (
                ("store", store),
                ("model_identity", model_identity),
                ("benchmark_frames", benchmark_frames),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                f"mean source over a benchmark needs {missing} to produce its activations artifact"
            )

        from worldmodel_dx.core.artifacts.activations import produce_benchmark_activations

        artifact = produce_benchmark_activations(
            store,
            model,
            dict(model_identity),
            benchmark_adapter,
            split="train",
            frames=benchmark_frames,
            limit=None,
            seed=0,
            device=device,
            sites=[site],
            tokens="all",
            view=view,
        )
        raw = torch.as_tensor(np.asarray(artifact.arrays[f"act.{site}"], dtype=np.float32))
        mu = _reduce_mean_positions(raw, where=where, layout=layout, prefix=prefix)
        identity: dict[str, Any] = {
            "kind": "mean",
            "source": "benchmark",
            "split": "train",
            "activations": artifact.hash,
        }
        return mu, identity

    missing = [
        name
        for name, value in (
            ("store", store),
            ("dataset", dataset),
            ("composition", composition),
            ("model_identity", model_identity),
        )
        if value is None
    ]
    if missing:
        raise ValueError(f"mean source needs {missing} to produce its activations artifact")

    from worldmodel_dx.core.artifacts.activations import produce_activations

    tokens = "all" if layout in ("frame_tokens", "clip_tokens") else "cls"
    artifact = produce_activations(
        store,
        model,
        dict(model_identity),
        dataset,
        composition,
        split=split,
        limit=None,
        seed=0,
        device=device,
        sites=[site],
        tokens=tokens,
        view=view,
    )
    raw = torch.as_tensor(np.asarray(artifact.arrays[f"act.{site}"], dtype=np.float32))
    mu = _reduce_mean_positions(raw, where=where, layout=layout, prefix=prefix)
    identity = {"kind": "mean", "split": split, "activations": artifact.hash}
    return mu, identity


def _sha256_of(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().to(torch.float32).numpy()
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _resolve_source(
    spec: Mapping[str, Any],
    *,
    op: str,
    site: str,
    where: str,
    layout: str,
    prefix: int,
    f_dim: int | None,
    model: object,
    store: Any,
    dataset: Any,
    composition: Any,
    model_identity: Mapping[str, Any] | None,
    split: str,
    device: Any,
    benchmark_adapter: Any = None,
    benchmark_frames: int | None = None,
    mode: str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """One resolved source tensor and its identity description (design decision 4). For `add`
    the tensor is `(F,)`; for `project_out` it is `(F, k)` orthonormal columns, orthonormalized
    here regardless of whether the caller's rows were already orthonormal (the "non-orthonormal
    sources" failure mode). `benchmark_adapter`/`benchmark_frames` (`add-benchmarks` design
    decision 10) reach only the `mean` branch below. `mode` (task 3.1 review fix) also reaches
    only the `mean` branch, forwarded to `_resolve_mean` so its re-fetched activations are
    captured under the same mode `site`/`layout` were resolved against."""
    kinds = [k for k in SOURCE_KINDS if k in spec]
    if len(kinds) != 1:
        raise ValueError(f"a source must have exactly one of {SOURCE_KINDS}, got {spec!r}")
    kind = kinds[0]
    payload = spec[kind]

    if kind == "vector":
        vector = _resolve_vector(payload, f_dim)
        identity: dict[str, Any] = {"kind": "vector", "length": int(vector.shape[0])}
        if op == "project_out":
            return _orthonormalize(vector.unsqueeze(0)), identity
        return vector, identity

    if kind == "random":
        if f_dim is None:
            raise ValueError("a 'random' source needs params['f_dim']")
        seed = int(payload["seed"])
        k = int(payload.get("k", 1))
        q = _resolve_random(seed, k, f_dim)
        identity = {"kind": "random", "seed": seed, "k": k}
        if op == "add":
            return q[:, 0], identity
        return q, identity

    if kind == "jlens":
        if store is None:
            raise ValueError("jlens source needs 'store'")
        lens_artifact_id = payload["artifact"]
        head_artifact_id = payload["head"]
        outputs = payload.get("outputs")
        identity = {
            "kind": "jlens",
            "artifact": lens_artifact_id,
            "head": head_artifact_id,
            "outputs": outputs,
        }
        rows = _resolve_jlens_rows(store, lens_artifact_id, head_artifact_id, site, outputs)
        if op == "project_out":
            return _orthonormalize(rows), identity
        if rows.shape[0] != 1:
            raise ValueError(
                f"jlens source for op {op!r} must resolve to exactly one row; got "
                f"{rows.shape[0]} (pass 'outputs' with one entry)"
            )
        return rows[0], identity

    if kind == "head":
        if store is None:
            raise ValueError("head source needs 'store'")
        artifact_id = payload["artifact"]
        outputs = payload.get("outputs")
        identity = {"kind": "head", "artifact": artifact_id, "outputs": outputs}
        if op == "project_out":
            rows = _resolve_head_rows(store, artifact_id, outputs)
            return _orthonormalize(rows), identity
        rows = _resolve_head_rows(store, artifact_id, outputs)
        if rows.shape[0] != 1:
            raise ValueError(
                f"head source for op {op!r} must resolve to exactly one row; got "
                f"{rows.shape[0]} (pass 'outputs' with one entry)"
            )
        return rows[0], identity

    # kind == "mean"
    mu, identity = _resolve_mean(
        site=site,
        where=where,
        layout=layout,
        prefix=prefix,
        model=model,
        store=store,
        dataset=dataset,
        composition=composition,
        model_identity=model_identity,
        split=split,
        device=device,
        benchmark_adapter=benchmark_adapter,
        benchmark_frames=benchmark_frames,
        mode=mode,
    )
    return mu, identity


# =====================================================================================
# resolve_interventions / apply_interventions (design decision 1)
# =====================================================================================


def resolve_interventions(
    specs: Sequence[Mapping[str, Any]],
    *,
    model: object,
    store: Any = None,
    dataset: Any = None,
    composition: Any = None,
    model_identity: Mapping[str, Any] | None = None,
    split: str = "train",
    device: Any = "cpu",
    benchmark_adapter: Any = None,
    benchmark_frames: int | None = None,
    mode: str | None = None,
) -> list[ResolvedIntervention]:
    """Turn declared `specs` (each `{"site", "op", "where", "source"?, "params"?}`) into
    `ResolvedIntervention`s, in the given order (design decision 1). `store`/`dataset`/
    `composition`/`model_identity` are needed only by specs whose source is `head` or `mean`;
    a spec that needs one without it raises `ValueError` naming what is missing, before any
    other spec is touched -- this module's own preflight (design decision 3's `where`/layout
    check runs here too, for every spec, before its source or tensors are resolved).

    `benchmark_adapter`/`benchmark_frames` (`add-benchmarks` design decision 10) are passed by
    a caller that reads a benchmark (`produce_benchmark_activations`): a `mean` source then
    always comes from the benchmark's train split, never from `dataset`, even when `dataset` is
    also given.

    `mode` (`add-input-views` design.md decision 6, task 3.1) resolves every spec's own site
    against that mode's site map -- so a request under a clip-mode view resolves `clip_tokens`
    sites, with the correct `layout`/`prefix`/`slot_tokens` for `where`'s own validation and
    `apply_interventions`'s edit (defaults to the model's native mode)."""
    resolved: list[ResolvedIntervention] = []
    for raw_spec in specs:
        site = raw_spec["site"]
        op = raw_spec["op"]
        where = raw_spec["where"]
        if op not in OPS:
            raise ValueError(f"unknown intervention op {op!r}; ops must be one of {OPS}")
        resolved_site: Site = _resolve_site(model, site, mode)
        layout = resolved_site.layout
        prefix = resolved_site.prefix
        _validate_where(site, layout, where, cls=resolved_site.cls)

        params = dict(raw_spec.get("params", {}))
        source = raw_spec.get("source")
        tensors: dict[str, torch.Tensor] = {}
        scalars: dict[str, Any] = {}
        units_obj: Units | None = None
        identity: dict[str, Any] = {"site": site, "op": op, "where": where}

        # A 'vector'/'head' source carries its own length; only a 'random' source (no vectors
        # given) needs the ambient dimension stated explicitly, via `params['f_dim']`.
        f_dim = int(params["f_dim"]) if "f_dim" in params else None

        if op == "add":
            if source is None:
                raise ValueError("op 'add' needs a source")
            v, source_identity = _resolve_source(
                source,
                op="add",
                site=site,
                where=where,
                layout=layout,
                prefix=prefix,
                f_dim=f_dim,
                model=model,
                store=store,
                dataset=dataset,
                composition=composition,
                model_identity=model_identity,
                split=split,
                device=device,
                benchmark_adapter=benchmark_adapter,
                benchmark_frames=benchmark_frames,
                mode=mode,
            )
            alpha = float(params.get("alpha", 1.0))
            tensors["v"] = v
            scalars["alpha"] = alpha
            identity["source"] = source_identity
            identity["alpha"] = alpha
            identity["tensor_sha256"] = {"v": _sha256_of(v)}
        elif op == "project_out":
            if source is None:
                raise ValueError("op 'project_out' needs a source")
            q, source_identity = _resolve_source(
                source,
                op="project_out",
                site=site,
                where=where,
                layout=layout,
                prefix=prefix,
                f_dim=f_dim,
                model=model,
                store=store,
                dataset=dataset,
                composition=composition,
                model_identity=model_identity,
                split=split,
                device=device,
                benchmark_adapter=benchmark_adapter,
                benchmark_frames=benchmark_frames,
                mode=mode,
            )
            tensors["Q"] = q
            identity["source"] = source_identity
            identity["tensor_sha256"] = {"Q": _sha256_of(q)}
        elif op == "scale":
            factor = float(params["factor"])
            scalars["factor"] = factor
            identity["factor"] = factor
        elif op == "ablate":
            # `ablate_mode` ("zero"/"mean", `ABLATE_MODES`) is a different axis than this
            # function's own `mode` parameter (the view/encode mode `_resolve_site` above
            # resolved `site` against) -- named separately so assigning it here never shadows
            # `mode` for a later spec in this same `specs` loop (task 3.1 review fix: the
            # shadow previously would have made every later spec's own `_resolve_site` call
            # resolve against "zero"/"mean" instead of the run's actual view mode).
            ablate_mode = params["mode"]
            if ablate_mode not in ABLATE_MODES:
                raise ValueError(f"ablate mode must be one of {ABLATE_MODES}, got {ablate_mode!r}")
            scalars["mode"] = ablate_mode
            identity["mode"] = ablate_mode
            if ablate_mode == "mean":
                mu, source_identity = _resolve_mean(
                    site=site,
                    where=where,
                    layout=layout,
                    prefix=prefix,
                    model=model,
                    store=store,
                    dataset=dataset,
                    composition=composition,
                    model_identity=model_identity,
                    split=split,
                    device=device,
                    benchmark_adapter=benchmark_adapter,
                    benchmark_frames=benchmark_frames,
                    mode=mode,
                )
                tensors["mu"] = mu
                identity["source"] = source_identity
                identity["tensor_sha256"] = {"mu": _sha256_of(mu)}
        elif op == "set_readout":
            if source is None or ("head" not in source and "inlp" not in source):
                raise ValueError("op 'set_readout' needs a 'head' or 'inlp' source")
            if "head" in source:
                artifact_id = source["head"]["artifact"]
                if store is None:
                    raise ValueError("op 'set_readout' needs 'store' to load its head artifact")
                weight, bias = _linear_head_weight_bias(store, artifact_id)
                target = torch.as_tensor(list(params["target"]), dtype=torch.float32)
                if target.shape != (weight.shape[0],):
                    raise ValueError(
                        f"set_readout target must have length {weight.shape[0]} (the head's "
                        f"output size), got {tuple(target.shape)}"
                    )
                identity["source"] = {"kind": "head", "artifact": artifact_id}
                identity["target"] = target.tolist()
            else:
                # `inlp` source (`add-inlp` design.md decision 8): `W`/`b` stack the first
                # `rounds` rounds' raw-unit weight/bias rows; `target` is one probe's output
                # (`params['target']`, length `rank_per_round`) or `(sin, cos)` of
                # `params['target_angle']` degrees, tiled `used_rounds` times so every stacked
                # probe reads the same value -- design decision 8's "Every probe reads the
                # target" scenario.
                if store is None:
                    raise ValueError("op 'set_readout' needs 'store' to load its inlp artifact")
                inlp_payload = source["inlp"]
                inlp_artifact_id = inlp_payload["artifact"]
                inlp_site = inlp_payload.get("site", site)
                rounds = inlp_payload.get("rounds")
                weight, bias, used_rounds, rank_per_round = _resolve_inlp_rows(
                    store, inlp_artifact_id, inlp_site, rounds
                )
                if "target_angle" in params:
                    inlp_artifact = store.get(inlp_artifact_id)
                    site_meta = (
                        inlp_artifact.meta.get("sites", {}).get(inlp_site, {})
                        if inlp_artifact is not None
                        else {}
                    )
                    if not site_meta.get("circular"):
                        benchmark = (
                            inlp_artifact.meta.get("inputs", {}).get("benchmark")
                            if inlp_artifact is not None
                            else None
                        )
                        raise ValueError(
                            "op 'set_readout' target_angle needs a circular benchmark; "
                            f"artifact {inlp_artifact_id!r} site {inlp_site!r} benchmark "
                            f"{benchmark!r} is not circular"
                        )
                    angle = float(params["target_angle"])
                    theta = np.deg2rad(angle)
                    one_probe_target = torch.tensor(
                        [float(np.sin(theta)), float(np.cos(theta))], dtype=torch.float32
                    )
                else:
                    one_probe_target = torch.as_tensor(list(params["target"]), dtype=torch.float32)
                if one_probe_target.shape != (rank_per_round,):
                    raise ValueError(
                        f"set_readout target must have length {rank_per_round} (the inlp "
                        f"probe's own output size), got {tuple(one_probe_target.shape)}"
                    )
                target = one_probe_target.repeat(used_rounds)
                identity["source"] = {
                    "kind": "inlp",
                    "artifact": inlp_artifact_id,
                    "site": inlp_site,
                    "rounds": used_rounds,
                }
                identity["target"] = target.tolist()
            tensors["weight"] = weight
            tensors["bias"] = bias
            tensors["target"] = target
            identity["tensor_sha256"] = {
                "weight": _sha256_of(weight),
                "bias": _sha256_of(bias),
                "target": _sha256_of(target),
            }
        elif op == "scale_units":
            # `units` resolves through `resolve_units`, never through `SOURCE_KINDS` (design
            # decision 5: "the resolution of `units` goes through `resolve_units`, never
            # through `SOURCE_KINDS`") -- `head` units are refused here (production's own
            # check, on top of preflight's static one) because their reading is a prediction,
            # not a projection onto their own atoms (`Units.component_is_exact`).
            units_spec = raw_spec.get("units")
            if not isinstance(units_spec, Mapping):
                raise ValueError("op 'scale_units' needs a 'units' mapping")
            units_obj = resolve_units(units_spec, model=model, store=store, f_dim=f_dim)
            if not units_obj.component_is_exact:
                raise ValueError(
                    f"op 'scale_units' refuses units kind {units_obj.kind!r}: its reading is "
                    "not an exact decomposition onto its own atoms"
                )
            a = float(raw_spec.get("a", 1.0))
            b = float(raw_spec.get("b", 1.0))
            select = raw_spec.get("select")
            select_list = [int(i) for i in select] if select is not None else None
            scalars["a"] = a
            scalars["b"] = b
            scalars["select"] = select_list
            identity["units"] = units_obj.identity
            identity["a"] = a
            identity["b"] = b
            identity["select"] = select_list
        elif op == "set_code":
            # `units` resolves through `resolve_units`, the same as `scale_units` (design
            # decision 5) -- `head` units are refused here (production's own check, on top of
            # preflight's static one) since their reading is not a projection onto their own
            # atoms (`Units.component_is_exact`).
            units_spec = raw_spec.get("units")
            if not isinstance(units_spec, Mapping):
                raise ValueError("op 'set_code' needs a 'units' mapping")
            units_obj = resolve_units(units_spec, model=model, store=store, f_dim=f_dim)
            if not units_obj.component_is_exact:
                raise ValueError(
                    f"op 'set_code' refuses units kind {units_obj.kind!r}: its reading is not "
                    "an exact decomposition onto its own atoms"
                )
            values_spec = raw_spec.get("values")
            if not isinstance(values_spec, Mapping) or not values_spec:
                raise ValueError("op 'set_code' needs a non-empty 'values' mapping")
            resolved_values: dict[int, float] = {}
            values_identity: dict[str, Any] = {}
            for raw_index, raw_value in values_spec.items():
                index = int(raw_index)
                if isinstance(raw_value, Mapping):
                    if "times_max" not in raw_value:
                        raise ValueError(
                            f"op 'set_code' value for index {index} must be a number or "
                            "{'times_max': m}, got " + repr(raw_value)
                        )
                    if units_obj.code_max is None:
                        raise ValueError(
                            "op 'set_code' value 'times_max' needs units with a stored code "
                            f"maximum ('code_max'); units kind {units_obj.kind!r} has none"
                        )
                    multiplier = float(raw_value["times_max"])
                    target = multiplier * float(units_obj.code_max[index])
                    resolved_values[index] = target
                    values_identity[str(index)] = {"times_max": multiplier, "value": target}
                else:
                    target = float(raw_value)
                    resolved_values[index] = target
                    values_identity[str(index)] = {"value": target}
            scalars["values"] = resolved_values
            identity["units"] = units_obj.identity
            identity["values"] = values_identity

        resolved.append(
            ResolvedIntervention(
                site=site,
                op=op,
                where=where,
                layout=layout,
                prefix=prefix,
                tensors=tensors,
                scalars=scalars,
                units=units_obj,
                identity=identity,
            )
        )
    return resolved


@contextmanager
def apply_interventions(
    model: object, resolved: Sequence[ResolvedIntervention], mode: str | None = None
) -> Iterator[None]:
    """Wrap a model call: composes every `ResolvedIntervention` targeting the same site, in
    list order, into one edit function, then delegates to `sites.py::steer_sites` (design
    decision 1). An empty `resolved` yields with no hook registered at all. `mode`
    (`add-input-views` design.md decision 6, task 3.1) must be the same mode `resolved`'s own
    sites were resolved against (`resolve_interventions`'s own `mode`), so `steer_sites`
    registers the edit at the module path that mode's own site map declares -- defaults to the
    model's native mode."""
    if not resolved:
        yield
        return

    by_site: dict[str, list[ResolvedIntervention]] = {}
    for item in resolved:
        by_site.setdefault(item.site, []).append(item)

    edits: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
    for site, items in by_site.items():
        fns = [_build_edit(item) for item in items]

        def compose(x: torch.Tensor, fns: list = fns) -> torch.Tensor:
            for fn in fns:
                x = fn(x)
            return x

        edits[site] = compose

    with steer_sites(model, edits, mode):
        yield
