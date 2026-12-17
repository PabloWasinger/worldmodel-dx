"""Public capability protocols for models and environments.

Re-exports the runtime-checkable model capability protocols (`Encodes`, `Predicts`,
`RollsOut`, `Decodes`, `Costable`, `Hookable`, `Site`, `ModelDeclaration`,
`model_capabilities_of`) and environment capability protocols (`EnvAdapter`,
`GoalCriterion`, `Simulates`, `RendersState`, `Symmetric`, `OraclePolicy`,
`env_capabilities_of`).
"""

from __future__ import annotations

from worldmodel_dx.core.env.protocol import (
    EnvAdapter,
    GoalCriterion,
    OraclePolicy,
    RendersState,
    Simulates,
    Symmetric,
)
from worldmodel_dx.core.env.protocol import (
    capabilities_of as env_capabilities_of,
)
from worldmodel_dx.core.model.protocol import (
    Costable,
    Decodes,
    Encodes,
    Hookable,
    ModelDeclaration,
    Predicts,
    RollsOut,
    Site,
)
from worldmodel_dx.core.model.protocol import (
    capabilities_of as model_capabilities_of,
)

__all__ = [
    "Costable",
    "Decodes",
    "Encodes",
    "EnvAdapter",
    "GoalCriterion",
    "Hookable",
    "ModelDeclaration",
    "OraclePolicy",
    "Predicts",
    "RendersState",
    "RollsOut",
    "Simulates",
    "Site",
    "Symmetric",
    "env_capabilities_of",
    "model_capabilities_of",
]
