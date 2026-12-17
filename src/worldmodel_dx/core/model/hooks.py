"""Forward hooks for capturing and intervening on submodule activations.

This module exposes two context managers that wrap PyTorch's
``register_forward_hook`` mechanism into a uniform API for the project:

- :func:`capture` -- read-only access to the outputs of named submodules.
- :func:`steer`   -- replace outputs of named submodules with
  ``edit_fn(output)``.

Both are keyed by submodule name. Dotted paths are supported (e.g.
``"encoder.layers.5"``) and resolved via
:meth:`torch.nn.Module.get_submodule`. The context-manager pattern
guarantees hooks are removed on exit, even on exception, avoiding the
classic "leaked hook" bug where a forward hook silently survives across
unrelated forwards.

Design decisions (locked on 2026-06-06):

1. ``capture`` clones AND detaches by default. Safe against downstream
   in-place modification; memory cost is marginal for typical ``(B, D)``
   activations.
2. ``edit_fn`` signature is ``fn(output) -> output``. Keeps call-sites clean;
   ~95% of interventions are ``out + v`` or ``P(out)`` and need no other
   context.
3. One edit function per submodule name. Composition is the caller's
   responsibility (``lambda out: P(out + v)``).
4. Forward (output) hooks by default; ``steer(..., when="pre")`` adds input
   pre-hooks for interventions on a submodule's *input* (additive extension,
   2026-06-28). Needed when the natural intervention site is a submodule's
   input rather than its output -- e.g. perturbing the embedding fed to the
   predictor, where editing the predictor's *output* would compute
   ``g(P(z) + v)`` instead of the intended ``g(P(z + v))``.
5. No stateful machinery here. If an experiment needs to act only on step k
   of a rollout, the closure of the ``edit_fn`` is the right place for state.
6. ``steer`` validates that ``edit_fn`` returns a tensor of the same shape
   as the original output. Catches typical broadcasting bugs immediately.
7. ``capture`` gains ``inputs`` and ``indices`` (backbone-adapter design
   decision 4, 2026-09-26). ``inputs`` names submodules whose *first
   positional input* should be read via a forward pre-hook, instead of their
   output -- needed for a site like ``resid_mid`` that is honestly a
   norm's input, not any submodule's output. ``indices`` names, for a
   submodule whose output is a tuple, which element to read; the other
   elements are left alone. A non-tensor element raises, naming the
   submodule and the index, so a silent pass-through never happens.
8. ``steer`` gains ``indices`` for the same reason, restricted to
   ``when="post"``: it reads the tuple, replaces only the named element with
   ``edit_fn(element)`` and rebuilds the tuple, leaving the others untouched.
9. ``capture`` gains ``detach: bool = True`` (`add-jacobian-lens` design.md decision 1,
   2026-09-26). The default keeps decision 1's own guarantee unchanged for every existing
   caller. ``detach=False`` stores the captured tensor as-is -- no ``.detach()``, no
   ``.clone()`` -- so it stays attached to whatever autograd graph produced it;
   `core/model/sites.py::site_jacobians` is the one caller that needs this, to differentiate a
   captured target with respect to a `steer`-injected offset elsewhere in the same forward
   pass.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager

import torch
from torch import nn


def _remove_handles(handles: list[torch.utils.hooks.RemovableHandle]) -> None:
    """Remove handles accumulated during a context-manager setup attempt."""
    for handle in handles:
        handle.remove()


def _read_element(
    captured_name: str,
    output: object,
    index: int | None,
    *,
    action: str,
) -> torch.Tensor:
    """Pick the tensor `action` (``"capture"`` or ``"steer"``) should act on: `output` itself
    when `index` is `None`, or `output[index]` when `output` is a tuple. Raises naming the
    submodule and the index on anything that is not a tensor, so a non-tensor element never
    passes silently (backbone-adapter design decision 4)."""
    if index is None:
        value = output
        where = "output"
    else:
        if not isinstance(output, tuple):
            raise TypeError(
                f"{action}: submodule {captured_name!r} did not return a tuple; cannot read "
                f"element {index} of a {type(output).__name__}."
            )
        if index >= len(output) or index < -len(output):
            raise IndexError(
                f"{action}: submodule {captured_name!r} returned a tuple of length "
                f"{len(output)}; element {index} does not exist."
            )
        value = output[index]
        where = f"output[{index}]"
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"{action}: submodule {captured_name!r} {where} is a non-tensor "
            f"({type(value).__name__}); only tensor elements are supported."
        )
    return value


@contextmanager
def capture(
    model: nn.Module,
    names: list[str],
    *,
    inputs: tuple[str, ...] = (),
    indices: Mapping[str, int] | None = None,
    detach: bool = True,
) -> Iterator[dict[str, torch.Tensor]]:
    """Capture the outputs (or, for names in `inputs`, the first positional input) of named
    submodules during forward passes.

    Inside the ``with``-block, every forward through ``model`` populates the
    yielded dict with one entry per name. If the same submodule runs multiple
    times inside the block, only the last output is retained. Hooks are
    removed on exit, even on exception.

    Captured tensors are detached from autograd and cloned by default (design decision 1), so
    they outlive the with-block and are not affected by any in-place operations downstream.

    Args:
        model: The module that will run forward inside the with-block.
        names: Dotted names of submodules whose outputs (or inputs) should be captured.
        inputs: Names, a subset of `names`, whose *first positional input* is captured via a
            forward pre-hook instead of their output.
        indices: Maps a name in `names` (not in `inputs`) to the tuple element of its output to
            read; the submodule must return a tuple of at least that length.
        detach: `True` (default, design decision 1) clones and detaches every captured
            tensor. `False` (design decision 9, `add-jacobian-lens`) stores it as-is, still
            attached to its autograd graph -- for a caller that differentiates through the
            capture in the same forward pass (`sites.py::site_jacobians`).

    Yields:
        A dict ``{name: tensor}`` populated as the model runs forward.

    Example:
        >>> with capture(jepa, ["encoder", "predictor"]) as acts:
        ...     jepa(frames, actions)
        >>> acts["encoder"].shape
        torch.Size([B, D])
    """
    input_names = set(inputs)
    indices = indices or {}
    activations: dict[str, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _store(value: torch.Tensor) -> torch.Tensor:
        return value.detach().clone() if detach else value

    for name in names:
        try:
            submodule = model.get_submodule(name)

            if name in input_names:

                def make_pre_hook(captured_name: str):
                    def hook(_module, args):
                        if not args:
                            raise ValueError(
                                f"capture: submodule {captured_name!r} received no "
                                f"positional inputs to read."
                            )
                        first = args[0]
                        if not isinstance(first, torch.Tensor):
                            raise TypeError(
                                f"capture: submodule {captured_name!r} input is a non-tensor "
                                f"({type(first).__name__}); only tensor inputs are supported."
                            )
                        activations[captured_name] = _store(first)

                    return hook

                handles.append(submodule.register_forward_pre_hook(make_pre_hook(name)))
            else:
                index = indices.get(name)

                def make_hook(captured_name: str, idx: int | None):
                    def hook(_module, _args, output):
                        value = _read_element(captured_name, output, idx, action="capture")
                        activations[captured_name] = _store(value)

                    return hook

                handles.append(submodule.register_forward_hook(make_hook(name, index)))
        except BaseException:
            _remove_handles(handles)
            raise

    try:
        yield activations
    finally:
        _remove_handles(handles)


@contextmanager
def steer(
    model: nn.Module,
    edits: dict[str, Callable[[torch.Tensor], torch.Tensor]],
    *,
    when: str = "post",
    indices: Mapping[str, int] | None = None,
) -> Iterator[None]:
    """Replace a named submodule's output (or input) with ``edit_fn(x)``.

    Inside the ``with``-block, every forward through a target submodule has
    its activation replaced by ``edit_fn(x)``; everything downstream sees the
    modified value as if it were natural. Hooks are removed on exit, even on
    exception.

    ``when`` selects the intervention site:

    - ``"post"`` (default): edit the submodule's **output** via a forward
      hook. ``edit_fn`` receives the output tensor, or, for a name in
      `indices`, the named element of a tuple output -- the tuple is then
      rebuilt with only that element replaced, leaving the others untouched.
    - ``"pre"``: edit the submodule's **input** via a forward pre-hook.
      ``edit_fn`` receives the submodule's first positional input tensor; any
      further positional inputs are passed through unchanged. Use this when
      the natural intervention site is an input, e.g. perturbing the
      embedding fed to ``predictor(emb, act_emb)`` (steering/erasure) without
      touching ``act_emb``. `indices` is not read in this mode.

    In both modes ``edit_fn`` must return a tensor of the same shape as the
    one it received; mismatches raise :class:`ValueError` at hook time.

    Args:
        model: The module that will run forward inside the with-block.
        edits: Mapping from submodule name to an edit function.
        when: ``"post"`` (output hook) or ``"pre"`` (input pre-hook).
        indices: For `when="post"`, maps a name in `edits` to the tuple element of its output
            to edit; the submodule must return a tuple of at least that length.

    Yields:
        Nothing; the with-block is for side-effect only.

    Example:
        >>> def add_v(out):
        ...     return out + alpha * v
        >>> with steer(jepa, {"encoder": add_v}):  # edit encoder output
        ...     z_next = jepa(frames, actions)
        >>> with steer(jepa, {"predictor": add_v}, when="pre"):  # edit input
        ...     z_next = jepa.predict(emb, act_emb)
    """
    if when not in ("post", "pre"):
        raise ValueError(f"steer: 'when' must be 'post' or 'pre', got {when!r}")

    indices = indices or {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for name, edit_fn in edits.items():
        try:
            submodule = model.get_submodule(name)
        except BaseException:
            _remove_handles(handles)
            raise

        if when == "post":
            index = indices.get(name)

            def make_hook(
                target_name: str,
                fn: Callable[[torch.Tensor], torch.Tensor],
                idx: int | None,
            ):
                def hook(_module, _args, output):
                    target = _read_element(target_name, output, idx, action="steer")
                    new_target = fn(target)
                    _check_edit(target_name, target, new_target, site="output")
                    if idx is None:
                        return new_target
                    elements = list(output)
                    elements[idx] = new_target
                    return tuple(elements)

                return hook

            try:
                handles.append(submodule.register_forward_hook(make_hook(name, edit_fn, index)))
            except BaseException:
                _remove_handles(handles)
                raise
        else:  # when == "pre"

            def make_pre_hook(
                target_name: str,
                fn: Callable[[torch.Tensor], torch.Tensor],
            ):
                def hook(_module, args):
                    if not args:
                        raise ValueError(
                            f"steer: submodule {target_name!r} received no "
                            f"positional inputs to edit (when='pre')."
                        )
                    first = args[0]
                    if not isinstance(first, torch.Tensor):
                        raise TypeError(
                            f"steer: first input to submodule {target_name!r} "
                            f"is a non-tensor ({type(first).__name__}); only "
                            f"tensor inputs are supported with when='pre'."
                        )
                    new_first = fn(first)
                    _check_edit(target_name, first, new_first, site="input")
                    return (new_first, *args[1:])

                return hook

            try:
                handles.append(submodule.register_forward_pre_hook(make_pre_hook(name, edit_fn)))
            except BaseException:
                _remove_handles(handles)
                raise

    try:
        yield
    finally:
        _remove_handles(handles)


def _check_edit(
    target_name: str,
    original: torch.Tensor,
    edited: object,
    *,
    site: str,
) -> None:
    """Validate that an ``edit_fn`` returned a same-shape tensor."""
    if not isinstance(edited, torch.Tensor):
        raise TypeError(
            f"steer: edit_fn for {target_name!r} returned a non-tensor ({type(edited).__name__})."
        )
    if edited.shape != original.shape:
        raise ValueError(
            f"steer: edit_fn for {target_name!r} changed the {site} "
            f"shape: was {tuple(original.shape)}, returned {tuple(edited.shape)}."
        )
