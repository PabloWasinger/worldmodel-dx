"""core.artifacts.plans: the plans artifact (design "Contracts"; change `add-artifacts-plans`).

Planning episodes under a copied contract (`contracts.py`), goal windows screened through the
env adapter (`goals.py`), the world derived from the dataset manifest (`worlds.py`), a bounded
CEM over the model's latent cost (`solver.py`, `cost.py`), closed-loop execution with audited
candidate pools under common random numbers (`episodes.py`, `policy.py`, `execution.py`), the
producer that writes the artifact (`producer.py`), and the import of the origin's stored v3
bundles (`legacy.py`). Ports `src/jepa_interp/mpc/` at `2e5abcb` (`WMDX_LEGACY_REPO`); see
`docs/ARCHITECTURE.md`.

Instruments read this artifact's arrays and its contract, never the environment (design
"Contracts": "`core/artifacts/plans` implements the `plans` artifact").

Each module below is, as of task 1.2, a stub docstring naming the contract it implements and
the task that fills it in; nothing here is re-exported yet, only imported (task 1.2 verifies
"the package imports").
"""
