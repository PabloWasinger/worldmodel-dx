"""Producer-name shim for the `head` artifact type (`add-site-heads` design.md decision 1;
task 2.2, "`head` never reaches the aliases").

`core/runner/resolve.py::producer_for` resolves an artifact type `name` to `produce_<name>`
inside `worldmodel_dx.core.artifacts.<name>` -- the convention every other producer in this
package follows by naming its module after the artifact type (`activations.py::
produce_activations`, `latents.py::produce_latents`, ...). `heads.py` is named for the
change's own capability (`site-heads`), not for the singular artifact type its `produce_head`
actually emits (`artifact_id("head", ...)`, `output_schema(*, kind, benchmark=None)`), so
`producer_for("head")` would not find it without this re-export: a run declaring
`artifact: head` -- the run parameter `head` (design decision 7) is projected into exactly
those aliases -- resolves through this module instead of through `heads.py` directly.
"""

from __future__ import annotations

from worldmodel_dx.core.artifacts.heads import HEAD_KINDS, output_schema, produce_head

__all__ = ["HEAD_KINDS", "output_schema", "produce_head"]
