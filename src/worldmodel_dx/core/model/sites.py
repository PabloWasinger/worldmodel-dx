"""Capture and steer by canonical site name (`add-model-sites` design.md decision 4).

`capture_sites(model, names)` and `steer_sites(model, edits)` resolve canonical names through
`model.sites()` and delegate to `core/model/hooks.py::capture`/`steer`, keyed by each site's
own `module` path -- this module never registers a hook itself, and never modifies
`hooks.py` (task 1.1's own instruction). Both validate every name against the declared site
map *before* either delegates to `hooks.py`, so an unknown name (spec.md "Unknown site names
fail before any forward pass") or a non-`Hookable` model never leaves a hook registered.

`site_jacobians` (`add-jacobian-lens` design.md decision 1, 2026-09-26) is the one
differentiation primitive over named sites: the average Jacobian of a `target` site with
respect to each of `sources`, at the window's last observed position (design.md decision 2).
It is a reimplementation, over this module's own `Hookable` sites instead of HuggingFace
transformer layers, of the estimator in Anthropic's `anthropics/jacobian-lens` at 581d398,
`jlens/fitting.py` (Apache-2.0, Copyright 2026 Anthropic PBC): one-hot cotangents at every
target dimension, `torch.autograd.grad` through a zero-valued `steer_sites` offset at each
source.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from worldmodel_dx.core.model import hooks
from worldmodel_dx.core.model.protocol import Hookable, Site


class _SiteView(Mapping[str, torch.Tensor]):
    """A read-only view of a `hooks.capture` dict, re-keyed from module paths to the site
    names `capture_sites` was called with -- proxies every lookup, so it reflects values as
    `hooks.capture`'s own dict is populated during the `with`-block, rather than snapshotting
    it once at construction time."""

    def __init__(self, raw: dict[str, torch.Tensor], module_by_name: dict[str, str]) -> None:
        self._raw = raw
        self._module_by_name = module_by_name

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._raw[self._module_by_name[name]]

    def __iter__(self) -> Iterator[str]:
        return iter(self._module_by_name)

    def __len__(self) -> int:
        return len(self._module_by_name)


def _resolve_sites(model: object, names: list[str], mode: str | None = None) -> Mapping[str, Site]:
    """`model.sites(mode)`, after checking `model` is `Hookable` and every name in `names` is
    declared -- raised before any hook is registered (spec.md "Unknown site names fail before
    any forward pass"): `TypeError` naming the missing `Hookable` capability (failure mode "a
    non-hookable model fails late or with the wrong error"), or `ValueError` naming every
    unknown name and listing the declared sites (failure mode "a name the model does not
    declare registers hooks before failing"). `mode` (`add-input-views` design.md decision 6,
    task 2.1) selects which mode's site map to resolve names against, defaulting to the
    model's own native mode."""
    if not isinstance(model, Hookable):
        raise TypeError(
            f"model {model!r} is missing the required Hookable capability (no sites() method)"
        )
    site_map = model.sites(mode)
    unknown = [name for name in names if name not in site_map]
    if unknown:
        raise ValueError(f"unknown site name(s) {unknown!r}; declared sites: {sorted(site_map)}")
    return site_map


@contextmanager
def capture_sites(
    model: object, names: list[str], mode: str | None = None, *, detach: bool = True
) -> Iterator[Mapping[str, torch.Tensor]]:
    """Capture the outputs (or, for a `read="input"` site, the input) of named sites during
    forward passes, keyed by canonical name.

    Every name in `names` is validated against `model.sites(mode)` before any hook is
    registered (see `_resolve_sites`); `mode` (`add-input-views` design.md decision 6)
    defaults to the model's own native mode. Delegates to `hooks.capture` over the sites' own
    `module` paths, passing each site's `read` and `index` through (backbone-adapter design.md
    decision 4); the yielded mapping proxies that dict, re-keyed to the canonical names.

    `detach` (`add-jacobian-lens` design.md decision 1) defaults to `True`, matching
    `hooks.capture`'s own default and every caller before this change. `detach=False` passes
    through to `hooks.capture` unchanged, so the yielded tensors stay attached to their
    autograd graph -- `site_jacobians` is the one caller that needs this, for its own `target`
    capture.
    """
    site_map = _resolve_sites(model, names, mode)
    module_by_name = {name: site_map[name].module for name in names}
    input_modules = tuple(site_map[name].module for name in names if site_map[name].read == "input")
    index_by_module = {
        site_map[name].module: site_map[name].index
        for name in names
        if site_map[name].index is not None
    }
    with hooks.capture(
        model,
        list(module_by_name.values()),
        inputs=input_modules,
        indices=index_by_module,
        detach=detach,
    ) as raw:
        yield _SiteView(raw, module_by_name)


def steer_sites(
    model: object,
    edits: dict[str, Callable[[torch.Tensor], torch.Tensor]],
    mode: str | None = None,
):
    """Replace named sites' outputs with `edit_fn(output)` (design.md decision 4: `when="post"`
    -- a site's output, never its input).

    Every name in `edits` is validated against `model.sites(mode)` before any hook is
    registered; `mode` (`add-input-views` design.md decision 6) defaults to the model's own
    native mode. A `read="input"` site is rejected here, before any hook exists, naming the
    site and the steerable alternative that carries the same edit (its `steer_via`, when
    declared) -- editing a norm's input changes what its submodule computes but not the
    residual carried past it (backbone-adapter design.md decision 4). Delegates to
    `hooks.steer` over the sites' own `module` paths, passing each site's `index` through, so a
    shape-changing edit is rejected and every hook is removed on exit, exactly as `hooks.steer`
    already guarantees.
    """
    site_map = _resolve_sites(model, list(edits), mode)
    for name in edits:
        site = site_map[name]
        if site.read == "input":
            alternative = f" (steer {site.steer_via!r} instead)" if site.steer_via else ""
            raise ValueError(
                f"site {name!r} is read-only (read='input'): steering it would edit what its "
                f"submodule computes, not the value it carries downstream{alternative}"
            )
    module_edits = {site_map[name].module: edit_fn for name, edit_fn in edits.items()}
    index_by_module = {
        site_map[name].module: site_map[name].index
        for name in edits
        if site_map[name].index is not None
    }
    return hooks.steer(model, module_edits, when="post", indices=index_by_module)


@dataclass(frozen=True)
class SiteJacobians:
    """`site_jacobians`'s own result (`add-jacobian-lens` design.md decision 1).

    Attributes:
        jacobian: Per source name, `(B, d_target, d_source)` -- the target's Jacobian with
            respect to that source, one row per window, at the position design.md decision 2
            selects. All-zero for a name in `disconnected`.
        source_value: Per source name, `(B, d_source)` -- the source's own value at that same
            position, read from the same forward pass (design.md decision 3: "the same forward
            pass, at the same positions" a producer accumulates means from).
        target_value: `(B, d_target)` -- the target's own value at its position.
        disconnected: Names in `jacobian` whose gradient was `None` for every target dimension
            (spec.md "Disconnected sources"): the source's output never reaches `target` in
            this `call`.
    """

    jacobian: Mapping[str, torch.Tensor]
    source_value: Mapping[str, torch.Tensor]
    target_value: torch.Tensor
    disconnected: frozenset[str]


def _reduce_layout(tensor: torch.Tensor, site: Site) -> torch.Tensor:
    """One site's own raw capture (or a gradient of the same shape) to `(N, F)`, `N` a multiple
    of the window batch (design.md decision 2): a `frame_tokens` site keeps its CLS token
    (`site.cls`, raised if the site declares none, mirroring `activations.py::_reduce_tokens`'s
    own "CLS requested where none exists" check); a `sequence` site keeps its last context
    position; `frame` and `sequence_flat` are used as-is (decision 2: "`sequence_flat` target
    as-is"). `clip_tokens` is out of scope (design.md "Non-Goals": "lenses for `clip` encode
    mode")."""
    if site.layout == "frame_tokens":
        if not site.cls:
            raise ValueError(
                f"site_jacobians requires a CLS token; site {site.module!r} declares none "
                f"(layout={site.layout!r}, cls={site.cls})"
            )
        return tensor[:, 0, :]
    if site.layout == "sequence":
        return tensor[:, -1, :]
    if site.layout in ("frame", "sequence_flat"):
        return tensor
    raise NotImplementedError(
        f"site_jacobians does not support layout {site.layout!r} (clip_tokens is out of scope)"
    )


def _fold_to_window(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    """Fold a `(N, F)` tensor whose leading axis is a multiple of `batch` back to `(B, T, F)`
    and keep the last frame -- the window's own last observed position (design.md decision 2)
    -- for a `frame_tokens`/`frame` capture that spans `T > 1` frames flattened `B*T` (the same
    row order `synthetic/linear.py` and `synthetic/layered.py` build: `b * length + t`, so a
    plain reshape recovers `(B, T)` correctly). A no-op when `tensor` already has one row per
    window (`N == batch`, `T == 1`)."""
    if tensor.shape[0] == batch:
        return tensor
    if tensor.shape[0] % batch != 0:
        raise ValueError(
            f"site_jacobians: a capture's batch ({tensor.shape[0]}) is not a multiple of the "
            f"target's own window batch ({batch})"
        )
    frames = tensor.shape[0] // batch
    width = tensor.shape[-1]
    return tensor.reshape(batch, frames, width)[:, -1, :]


def site_jacobians(
    model: object,
    sources: list[str],
    target: str,
    call: Callable[[], object],
    mode: str | None = None,
    *,
    firings: str = "once",
) -> SiteJacobians:
    """The average-Jacobian primitive every `jacobian_lens` consumer differentiates through
    (`add-jacobian-lens` design.md decision 1, 2026-09-26). Reimplemented, over this module's
    own `Hookable` sites, from Anthropic's `anthropics/jacobian-lens` at 581d398,
    `jlens/fitting.py` (Apache-2.0, Copyright 2026 Anthropic PBC): one-hot cotangents at every
    target dimension, mean over positions -- here, `torch.autograd.grad` through a zero-valued
    `steer_sites` offset at each source, at the single position design.md decision 2 selects.

    Mechanism:

    - Each name in `sources` is steered (`steer_sites`) with `x -> x + delta`, where `delta =
      torch.zeros_like(x, requires_grad=True)` is created the first time that source's hook
      fires. Since `steer_sites` inherits `steer_via`, `read` and every layout from
      `core/model/sites.py`'s own site map, so does this primitive: `∂target/∂delta` equals
      `∂target/∂x` at that site, computed exactly as any other steer.
    - `firings` (`add-lens-goals` design.md decision 3, 2026-09-27) governs a source whose hook
      fires more than once inside one `call()` -- e.g. a predict-stage source visited once per
      step of an `H`-step rollout (`plans/cost.py::rollout_latents`'s own free-running loop,
      which `jacobian_lens` calls under a horizon). `"once"` (the default, unchanged from
      `add-jacobian-lens`) raises, naming the source (design.md "Lazy `δ` and a source that
      fires more than once") -- `call` is expected to run each source's forward pass exactly
      once (`encode`, or `encode` then `predict` on its own output). `"sum"` instead reuses one
      lazy `delta` across every firing of that source (created on the first firing, added again,
      unchanged, at each later one -- so every firing needs the same shape), which makes
      autograd sum the contributions: `∂target/∂delta = Σ_t ∂target/∂x_t` over every firing `t`.
      This matches what an `add` intervention at that site does, since `apply_interventions`
      (`add-interventions` design.md decision 5) edits the site's output at *every* call, not
      just the first -- so a "sum" Jacobian is the linearization of that same intervention's
      effect, not an arbitrary choice among firings.
    - `target` is captured without detaching (`capture_sites(..., detach=False)`), so it stays
      attached to the `delta`s' autograd graph; `hooks.capture` already keeps only the *last*
      output when a submodule fires more than once inside the `with`-block (`hooks.py`'s own
      "If the same submodule runs multiple times ... only the last output is retained"), so a
      multi-firing `target` (e.g. `predictor.out` across a rollout) is read at its last firing
      with no extra code here -- the value the rollout's final step actually produced, still
      attached to every `delta` (including a `"sum"` source's) that contributed to it through
      the rollout's own chain of `predict` calls.
    - The whole call runs under `torch.enable_grad()`. Parameters are never unfrozen
      (`requires_grad_(True)` is never called on a parameter): gradients flow only through
      activations, so fitting a lens leaves every parameter, its `requires_grad` and its
      `.grad` exactly as `call` found them (spec.md "The model stays frozen").
    - Position (design.md decision 2): `target` and each source are reduced to one row per
      window via `_reduce_layout` (CLS for a `frame_tokens` site, the last context position for
      a `sequence` site, as-is for `frame`/`sequence_flat`) and, for a source whose own capture
      spans more frames than `target`'s own window batch (an encode-stage site captured over a
      predict-stage target's full context), `_fold_to_window` keeps only the last of them. This
      is the one-step analogue of Anthropic's "current and future target positions": the source
      is the CLS of the last context frame, the target is the one-step-ahead prediction.
    - For each of `target`'s `d_target` dimensions, one `torch.autograd.grad(target[:,
      d].sum(), deltas, retain_graph=True, allow_unused=True)`: windows are independent in
      eval mode, so the summed cotangent yields each window's own gradient row, `d_target`
      backward passes total. `allow_unused` returning `None` for a source means it never
      reached `target` in this `call` (spec.md "Disconnected sources"): its Jacobian is all
      zeros and it is named in `SiteJacobians.disconnected`, rather than raising.

    Args:
        model: A `Hookable` model.
        sources: Canonical site names to differentiate `target` with respect to.
        target: The canonical site name whose gradient is taken; design.md decision 3: usually
            `projector.out` or a predictor site.
        call: Runs the model under this primitive's own hooks; its return value is not read
            (`target`'s own capture is) -- kept model-agnostic (`encode`, or `encode` then
            `predict`), so this primitive never imports either itself.
        mode: The site map `capture_sites`/`steer_sites` resolve every name against
            (`add-input-views` design.md decision 6), defaulting to the model's own native
            mode.
        firings: `"once"` (default) or `"sum"` -- see "Mechanism" above (`add-lens-goals`
            design.md decision 3).

    Returns:
        A `SiteJacobians` (see its own docstring).
    """
    if firings not in ("once", "sum"):
        raise ValueError(f"site_jacobians: firings must be 'once' or 'sum', got {firings!r}")

    site_map = _resolve_sites(model, [*sources, target], mode)

    fire_counts: dict[str, int] = dict.fromkeys(sources, 0)
    deltas: dict[str, torch.Tensor] = {}
    raw_source: dict[str, torch.Tensor] = {}

    def make_edit(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def edit_fn(out: torch.Tensor) -> torch.Tensor:
            fire_counts[name] += 1
            if firings == "once" and fire_counts[name] > 1:
                raise ValueError(
                    f"site_jacobians: source {name!r} fired more than once inside one call() "
                    "(firings='once')"
                )
            # `"sum"` reuses one lazy delta across every firing (docstring "Mechanism"): created
            # on the first firing, the same tensor is added again, unchanged, at every later one,
            # so autograd sums each firing's own contribution to `target`.
            delta = deltas.get(name)
            if delta is None:
                delta = torch.zeros_like(out, requires_grad=True)
                deltas[name] = delta
            raw_source[name] = out.detach()
            return out + delta

        return edit_fn

    edits = {name: make_edit(name) for name in sources}

    with torch.enable_grad():
        with steer_sites(model, edits, mode):
            with capture_sites(model, [target], mode, detach=False) as target_acts:
                call()
                target_raw = target_acts[target]

    missing = [name for name in sources if fire_counts[name] == 0]
    if missing:
        raise ValueError(f"site_jacobians: source(s) {missing!r} never fired inside call()")

    target_pos = _reduce_layout(target_raw, site_map[target])
    batch = target_pos.shape[0]
    d_target = target_pos.shape[-1]

    delta_list = [deltas[name] for name in sources]
    jac_rows: dict[str, list[torch.Tensor]] = {name: [] for name in sources}
    # A source is disconnected only when NO target dimension's gradient reaches it (spec.md
    # "Disconnected sources"): a source reached by some but not all target dimensions (a mixed-
    # connectivity source) is connected, with an exact zero row for each dimension it does not
    # reach. Tracked as "ever connected" rather than "ever disconnected", so a single
    # unreachable dimension no longer marks the whole source disconnected.
    connected: set[str] = set()
    for d in range(d_target):
        target_d = target_pos[:, d].sum()
        if target_d.requires_grad:
            grads = torch.autograd.grad(target_d, delta_list, retain_graph=True, allow_unused=True)
        else:
            # No source's delta reaches this target dimension at all (not merely "this one
            # source" -- `target_d` carries no grad_fn), so `torch.autograd.grad` would raise
            # rather than report each source `None`: every source is disconnected for this
            # dimension (spec.md "Disconnected sources").
            grads = (None,) * len(sources)
        for name, grad in zip(sources, grads, strict=True):
            if grad is None:
                # Created on the same device/dtype as this source's own delta (never a bare
                # CPU float32 default): a source reached by some target dimensions but not
                # others otherwise mixes devices inside the `torch.stack` below, which raises
                # on MPS/CUDA (never on CPU, where every tensor is already on the same device).
                jac_rows[name].append(
                    torch.zeros(
                        batch,
                        deltas[name].shape[-1],
                        device=deltas[name].device,
                        dtype=deltas[name].dtype,
                    )
                )
            else:
                connected.add(name)
                jac_rows[name].append(_fold_to_window(_reduce_layout(grad, site_map[name]), batch))

    disconnected = {name for name in sources if name not in connected}
    jacobian = {name: torch.stack(jac_rows[name], dim=1).detach() for name in sources}
    source_value = {
        name: _fold_to_window(_reduce_layout(raw_source[name], site_map[name]), batch)
        for name in sources
    }
    return SiteJacobians(
        jacobian=jacobian,
        source_value=source_value,
        target_value=target_pos.detach(),
        disconnected=frozenset(disconnected),
    )
