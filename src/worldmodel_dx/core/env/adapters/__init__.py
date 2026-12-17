"""core.env.adapters: adapters to the environment protocol (`protocol.py`) over concrete
environments.

`pusht.py` over stable-worldmodel's PushT; `synthetic.py` over the synthetic fixture's
`PushWorld`; `dmcontrol.py`/`reacher.py` over stable-worldmodel's `DMControlWrapper` family,
`ReacherAdapter` its first instance (`add-env-capabilities` task 4.1/4.2).

`ADAPTERS: dict[str, type[EnvAdapter]]`, `env_id -> adapter class`, added by
`port-planning-instruments` task 4.0 (design.md decision 7: "the world comes from a registry
keyed by `env_id`"). The one place a new world is registered: `core/artifacts/plans/
worlds.py::build_adapter` consults this instead of unconditionally instantiating
`PushTAdapter`, and raises on an `env_id` this dict does not name rather than guess. Adding a
new adapter means adding its class here under its own `env_id`; nothing else needs to know a
new world exists (`docs/extending.md` "Add a world adapter").
"""

from __future__ import annotations

from worldmodel_dx.core.env.adapters.pusht import PushTAdapter
from worldmodel_dx.core.env.adapters.reacher import ReacherAdapter
from worldmodel_dx.core.env.adapters.synthetic import SyntheticWorldAdapter
from worldmodel_dx.core.env.protocol import EnvAdapter

ADAPTERS: dict[str, type[EnvAdapter]] = {
    PushTAdapter.env_id: PushTAdapter,
    SyntheticWorldAdapter.env_id: SyntheticWorldAdapter,
    ReacherAdapter.env_id: ReacherAdapter,
}
